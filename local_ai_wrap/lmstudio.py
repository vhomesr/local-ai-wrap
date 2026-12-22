"""LM Studio under the wrapper: a `lms` client, the driver, views, validation.

Two classes, two allowlists, one rule: what each may do is a whitelist of
subcommands, not a ban list of verbs. `LmsClient._run` refuses anything outside
READ_ONLY, so observation cannot mutate anything even by accident;
`LmStudioDriver._exec` refuses anything outside MUTATING -- `load`, `unload`,
`server start`, `server stop` -- so there is no kill path and no daemon or
engine control reachable from this package (docs/LMSTUDIO.md, Driver seam).

Three verified properties shape the design:
- lifecycle is daemon-side, so residency is read from `lms ps --json` and the
  HTTP server is a separate resource with its own status;
- `lms daemon status --json` reports `isDaemon`, which is what distinguishes a
  headless llmster from the desktop app hosting the same service;
- the mutating commands do not document `--json` (`lms load --help`), so the
  driver judges them by exit code while the client parses JSON.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # annotations only: keeps this module free of an import cycle
    from .app import Backend, Config

# --- policy vocabularies ---------------------------------------------------

SUPERVISORS = {"auto", "external", "llmster"}
JIT_POLICIES = {"require_off", "allow"}
ENGINE_DRIFT_MODES = {"reload", "refuse", "ignore"}
CATALOG_SOURCES = {"auto", "api", "cli"}
CUDA_FAMILIES = {"auto", "cpu", "vulkan", "11", "12", "13"}
RESIDENT_AUTO = "auto"
PACK_PREFIX = "llama.cpp-"
# LM Studio writes this file inside a backend directory when the operator deletes
# it, and reaps the directory later. `lms runtime ls` hides such packs; see
# LmsClient.installed_engines.
DELETION_MARKER = "MARKED_FOR_DELETION"
# `type` is LM Studio's own word for what a store entry is. Measured on 0.4.32+3:
# "llm" for every chat model and "embedding" for nomic-embed-text. Anything else
# (a future "whisper", say) is refused rather than guessed at, because loading it
# costs minutes to arrive at an engine error -- but a *missing* `type` is not
# refused, since the index does not promise the key.
CHAT_TYPES = {"llm"}
# A multimodal projector is indexed as `type: "llm"` (measured:
# gemma-4-e2b-it-mmproj.gguf, 476M, architecture "clip", 986 MB). Only the file
# name admits what it is, so the name is the rule.
MMPROJ_HINT = "mmproj"
GGUF_ARCH_KEY = "general.architecture"

# Only these `lms` invocations may be spawned. Deliberately a whitelist of
# tuples rather than a denylist of verbs: `lms` grows subcommands between
# releases and a denylist would fail open.
#
# `runtime ls` is here because it is the only way to ask LM Studio which engine
# pack it will actually use: `lms runtime ls --help` has no `--json` and no quiet
# mode (measured), so unlike the other four it prints a table and must be parsed
# rather than decoded. `lms runtime select` is NOT here: selection is the
# operator's decision, and `select` cannot pin a version anyway.
READ_ONLY = {("ls",), ("ps",), ("daemon", "status"), ("server", "status"),
             ("runtime", "ls")}

# Commands this module names in an error or a remedy. Each one was typed at the
# installed CLI and confirmed to exist (docs/LMSTUDIO.md, "Proving the CLI cannot
# do something"); a golden test re-checks them, because a remedy that does not
# exist is worse than no remedy -- it sends the operator somewhere that fails.
NAMED_COMMANDS = {("runtime", "ls"), ("runtime", "select"), ("runtime", "get")}

# Keys the design contract (docs/LMSTUDIO.md) names but this build does not
# read. load_config refuses them with a message naming the phase, so a config
# copied out of the design doc fails at check-config instead of quietly doing
# nothing. gpu/parallel left this list in phase 2 (they are `lms load` flags).
FUTURE_RUNTIME_KEYS = {"vram_budget_mib", "allow_daemon_restart", "estimate"}
FUTURE_LOAD_KEYS = {"speculative"}


class LmsError(RuntimeError):
    """Any failure talking to LM Studio. Callers turn this into data, never a 500."""


# --- configuration ---------------------------------------------------------

@dataclass
class LmsLoad:
    """`lms load` parameters, 1:1 with the flags the driver emits.

    Unset means "ask LM Studio", not "off": --gpu and --parallel are simply not
    put on the command line, which is the vendor's own automatic placement.
    """
    context_length: int = 8192
    gpu: str | None = None            # None | off | max | "0.5"
    parallel: int | None = None       # None | >= 1


@dataclass
class LmsRuntime:
    """The [runtime.lmstudio] table: one per machine, the shared supervisor."""
    bin: str = str(Path.home() / ".lmstudio" / "bin" / "lms.exe")
    home: str = str(Path.home() / ".lmstudio")
    supervisor: str = "auto"            # auto | external | llmster
    require_is_daemon: bool = False
    server_port: int = 1234
    server_ownership: str = "auto"        # auto | never (phase 2: who starts the REST server)
    catalog_source: str = "auto"          # auto | api | cli; api = /api/v1/models
    jit: str = "require_off"            # require_off | allow
    engine: str = "latest-cuda"         # or "llama.cpp-...-avx2", or "...@2.89.0"
    cuda_family: str = "auto"           # auto | cpu | vulkan | 11 | 12 | 13
    engine_drift: str = "reload"        # reload | refuse | ignore
    timeout_s: float = 20.0
    loadable_archs: list[str] = field(default_factory=list)
    excluded_archs: list[str] = field(default_factory=list)
    model_roots: list[str] = field(default_factory=list)
    load: LmsLoad = field(default_factory=LmsLoad)

    # Paths that are read, never written.
    @property
    def packs_dir(self) -> Path:
        return Path(self.home) / "extensions" / "backends"

    @property
    def internal_dir(self) -> Path:
        return Path(self.home) / ".internal"

    @property
    def llmster_location(self) -> Path:
        return self.internal_dir / "llmster-install-location.json"

    def model_search_paths(self) -> list[Path]:
        return [Path(r) for r in self.model_roots] + [Path(self.home) / "models"]


def _one_of(value, allowed: set[str], key: str, kind: str) -> str:
    text = str(value)
    if text not in allowed:
        raise ValueError(f"runtime.lmstudio.{key} = {text!r} must be one of "
                         f"{sorted(allowed)}")
    return text


def _str_list(value, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(f"runtime.lmstudio.{key} must be an array of strings")
    out = [str(v).strip() for v in value]
    if any(not v for v in out):
        raise ValueError(f"runtime.lmstudio.{key} contains an empty entry")
    return out


def _reject_unknown(table: dict, allowed: set[str], future: set[str], where: str) -> None:
    unknown = set(table) - allowed
    if not unknown:
        return
    deferred = sorted(unknown & future)
    if deferred:
        raise ValueError(
            f"{where}: not implemented by this build: {deferred} "
            "(designed in docs/LMSTUDIO.md; remove them or wait for that phase)")
    raise ValueError(f"{where}: unknown keys {sorted(unknown)}")


def runtime_from_config(table: Any) -> LmsRuntime:
    """Build LmsRuntime from the [runtime.lmstudio] table. Raises ValueError."""
    if not isinstance(table, dict):
        raise ValueError("[runtime.lmstudio] must be a table")
    _reject_unknown(table, _RUNTIME_KEYS, FUTURE_RUNTIME_KEYS, "runtime.lmstudio")
    load_table = table.get("load") or {}
    if not isinstance(load_table, dict):
        raise ValueError("runtime.lmstudio.load must be a table")
    _reject_unknown(load_table, {"context_length", "gpu", "parallel"},
                    FUTURE_LOAD_KEYS, "runtime.lmstudio.load")
    context_length = int(load_table.get("context_length", 8192))
    if context_length < 1:
        raise ValueError("runtime.lmstudio.load.context_length must be >= 1")
    # Normalised here, so the driver emits what the operator meant and a bad
    # value is a config error rather than an lms argument error at 03:00.
    gpu = None if load_table.get("gpu") is None else _gpu_arg(load_table["gpu"])
    parallel = (None if load_table.get("parallel") is None
                else int(_positive_int(load_table["parallel"], "load.parallel")))
    try:
        timeout_s = float(table.get("timeout_s", 20.0))
    except (TypeError, ValueError):
        raise ValueError("runtime.lmstudio.timeout_s must be a number") from None
    if timeout_s <= 0:
        raise ValueError("runtime.lmstudio.timeout_s must be > 0")
    for key in ("bin", "home"):
        if not str(table.get(key, "")).strip() and key in table:
            raise ValueError(f"runtime.lmstudio.{key} must not be empty")
    return LmsRuntime(
        bin=str(table.get("bin") or LmsRuntime.bin),
        home=str(table.get("home") or LmsRuntime.home),
        supervisor=_one_of(table.get("supervisor", "auto"), SUPERVISORS,
                           "supervisor", "runtime"),
        require_is_daemon=bool(table.get("require_is_daemon", False)),
        server_port=int(table.get("server_port", 1234)),
        server_ownership=_one_of(table.get("server_ownership", "auto"),
                                 SERVER_OWNERSHIPS, "server_ownership", "runtime"),
        catalog_source=_one_of(table.get("catalog_source", "auto"),
                               CATALOG_SOURCES, "catalog_source", "runtime"),
        jit=_one_of(table.get("jit", "require_off"), JIT_POLICIES, "jit", "runtime"),
        engine=str(table.get("engine", "latest-cuda")).strip(),
        cuda_family=_one_of(table.get("cuda_family", "auto"), CUDA_FAMILIES,
                            "cuda_family", "runtime"),
        engine_drift=_one_of(table.get("engine_drift", "reload"),
                             ENGINE_DRIFT_MODES, "engine_drift", "runtime"),
        timeout_s=timeout_s,
        loadable_archs=_str_list(table.get("loadable_archs"), "loadable_archs"),
        excluded_archs=_str_list(table.get("excluded_archs"), "excluded_archs"),
        model_roots=[str(p) for p in (table.get("model_roots") or [])],
        load=LmsLoad(context_length=context_length, gpu=gpu, parallel=parallel),
    )


_RUNTIME_KEYS = {"bin", "home", "supervisor", "require_is_daemon", "server_port",
                 "server_ownership", "catalog_source",
                 "jit", "engine", "cuda_family", "engine_drift", "timeout_s",
                 "loadable_archs", "excluded_archs", "model_roots", "load"}


# --- the read-only CLI client ---------------------------------------------

def _parse_json(text: str, what: str):
    """Parse lms output, tolerating a banner before the payload."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    for i in sorted(starts):
        try:
            return json.loads(text[i:])
        except ValueError:
            continue
    raise LmsError(f"lms {what} did not print JSON: {text[:200]!r}")


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_MULTI_SPACE = re.compile(r"\s{2,}")
_SELECTED_MARKS = {"✓", "✔", "x", "*", "true", "yes"}
_PACK_VERSION = re.compile(r"\d+(\.\d+)*")


def parse_runtime_ls(text: str) -> list[dict]:
    """Parse `lms runtime ls`, which has no --json (measured on 0.4.32+3).

    The table is aligned rather than delimited, so columns are runs of two or
    more spaces and a row is anything holding `name@version`. The `SELECTED`
    column holds a check mark for exactly the pack LM Studio will use -- the
    vendor's own answer to "which engine is active", which the wrapper compares
    against what it read out of the app's private preference file rather than
    trusting either one alone. A row whose columns cannot be read is skipped:
    one unparsable line must not lose the other 22.
    """
    rows: list[dict] = []
    for raw in _ANSI.sub("", text).splitlines():
        line = raw.strip()
        if "@" not in line:
            continue                                   # header, blank, banner
        cols = [c.strip() for c in _MULTI_SPACE.split(line) if c.strip()]
        pack, _, version = cols[0].rpartition("@")
        if not pack or not _PACK_VERSION.fullmatch(version):
            continue
        selected, fmt = False, None
        for col in cols[1:]:
            if col.lower() in _SELECTED_MARKS:
                selected = True
            elif fmt is None:
                fmt = col
        rows.append({"pack": cols[0], "name": pack, "version": version,
                     "selected": selected, "format": fmt})
    return rows


class LmsClient:
    """Spawns `lms` for status questions only."""

    def __init__(self, rt: LmsRuntime, argv: list[str] | None = None):
        self.rt = rt
        self.argv = list(argv) if argv is not None else [rt.bin]

    def _spawn(self, subcommand: tuple[str, ...], *flags: str) -> str:
        """Run one whitelisted read-only `lms` call; return stdout as text."""
        if subcommand not in READ_ONLY:
            raise LmsError(
                f"refusing to run `lms {' '.join(subcommand)}`: this module is "
                "read-only (docs/LMSTUDIO.md phase 1)")
        cmd = [*self.argv, *subcommand, *flags]
        what = " ".join(subcommand)
        try:
            # UTF-8 explicitly: `lms` writes it, while Python's default here is
            # the ANSI codepage -- a box-drawing byte in a status line would
            # otherwise die in a reader thread (observed on Windows) and model
            # names with accents would arrive mangled.
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace",
                                  timeout=self.rt.timeout_s)
        except FileNotFoundError:
            raise LmsError(f"lms binary not found: {self.argv[0]} "
                           "(set runtime.lmstudio.bin)") from None
        except OSError as e:
            raise LmsError(f"cannot run {self.argv[0]}: {e}") from None
        except subprocess.TimeoutExpired:
            raise LmsError(f"lms {what} timed out after "
                           f"{self.rt.timeout_s}s") from None
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise LmsError(f"lms {what} failed rc={proc.returncode}: {detail[:300]}")
        return proc.stdout or ""

    def _run(self, subcommand: tuple[str, ...], *flags: str):
        return _parse_json(self._spawn(subcommand, *flags, "--json"),
                           " ".join(subcommand))

    # -- CLI probes
    def daemon_status(self) -> dict:
        out = self._run(("daemon", "status"))
        return out if isinstance(out, dict) else {"status": "unknown"}

    def ls(self) -> list[dict]:
        return [m for m in self._run(("ls",)) if isinstance(m, dict)]

    def api_models(self) -> list[dict]:
        """Read LM Studio's catalog endpoint and normalize its v1 model records.

        This is deliberately GET-only, only called after `lms server status`
        reports the configured server up. Discovery never starts the REST server
        just to populate a catalog.
        """
        url = f"http://127.0.0.1:{self.rt.server_port}/api/v1/models"
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.rt.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError, urllib.error.URLError) as e:
            raise LmsError(f"LM Studio catalog GET /api/v1/models failed: {e}") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise LmsError("LM Studio GET /api/v1/models did not return a models array")
        out = []
        for raw in payload["models"]:
            if not isinstance(raw, dict) or not raw.get("key"):
                continue
            caps = raw.get("capabilities")
            caps = caps if isinstance(caps, dict) else {}
            quant = raw.get("quantization")
            if isinstance(quant, dict):
                quant = {"name": quant.get("name"),
                         "bits": quant.get("bits_per_weight")}
            out.append({
                **raw,
                "modelKey": raw["key"],
                "displayName": raw.get("display_name"),
                "sizeBytes": raw.get("size_bytes"),
                "paramsString": raw.get("params_string"),
                "maxContextLength": raw.get("max_context_length"),
                "quantization": quant,
                "vision": caps.get("vision"),
                "trainedForToolUse": caps.get("trained_for_tool_use"),
            })
        return out

    def ps(self) -> list[dict]:
        return [m for m in self._run(("ps",)) if isinstance(m, dict)]

    def server_status(self) -> dict:
        out = self._run(("server", "status"))
        return out if isinstance(out, dict) else {"running": False}

    def runtime_ls(self) -> list[dict]:
        """Installed engine packs, as the table `lms runtime ls` prints them."""
        return parse_runtime_ls(self._spawn(("runtime", "ls")))

    # -- file observations (no subprocess at all)
    def installed_engines(self) -> list[dict]:
        """Engine packs on disk as <name>-<version> directories.

        A directory holding `MARKED_FOR_DELETION` is not an installed pack: LM
        Studio keeps the 600 MB on disk after the operator deletes a backend and
        reaps it later, and `lms runtime ls` already hides such packs (measured:
        two tombstoned `nvidia-cuda-avx2` packs are on disk but not in the
        table). Counting them would let `best_engine` name a pack the vendor will
        never select -- drift that no operator can clear, and one that resolves
        itself into a *missing* pack whenever the garbage is collected.
        """
        root = self.rt.packs_dir
        out: list[dict] = []
        if not root.is_dir():
            return out
        for d in sorted(root.iterdir()):
            if not d.is_dir() or not d.name.startswith(PACK_PREFIX):
                continue
            m = re.match(r"(.+)-(\d+\.\d+\.\d+)$", d.name)
            if not m:
                continue
            if (d / DELETION_MARKER).exists():
                continue
            out.append({"name": m.group(1), "version": m.group(2),
                        "device": _device_of(m.group(1)), "path": str(d)})
        return out

    def selected_engine(self) -> dict | None:
        """The app's own choice, read from backend-preferences-v2.json."""
        prefs = self._read_json(self.rt.internal_dir / "backend-preferences-v2.json")
        if not isinstance(prefs, dict):
            return None
        family = (prefs.get("formatDefaults") or {}).get("gguf")
        version = ((prefs.get("versions") or {}).get(family)
                   if isinstance(family, str) else None)
        if not family:
            return None
        return {"name": family, "version": version}

    def server_settings(self) -> dict:
        cfg = self._read_json(self.rt.internal_dir / "http-server-config.json")
        return cfg if isinstance(cfg, dict) else {}

    def cli_prefs(self) -> dict:
        prefs = self._read_json(self.rt.internal_dir / "cli-pref.json")
        return prefs if isinstance(prefs, dict) else {}

    @staticmethod
    def _read_json(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


# --- the write side ---------------------------------------------------------

# The driver's allowlist, deliberately separate from READ_ONLY and just as
# deliberate: these are the only `lms` invocations that may change anything.
# `lms` grows subcommands between releases (`get`, `import`, `runtime update`),
# and none of them belongs to a wrapper whose contract is residency plus the
# REST server. There is no `daemon` entry: no kill path, no restart (the
# no-kill rule is a property of this class, not of its callers' discipline).
MUTATING = {("load",), ("unload",), ("server", "start"), ("server", "stop")}

SERVER_OWNERSHIPS = {"auto", "never"}

# Every flag this module puts on a mutating command line, verified against
# `lms load --help`, `lms unload --help` and `lms server start --help`
# (LM Studio 0.4.32+3, lms 8099d2a). A golden test re-checks them against an
# installed CLI, so a flag rename breaks CI instead of a production load.
EMITTED_FLAGS = {
    ("load",): ("--identifier", "--ttl", "-c", "--gpu", "--parallel", "-y"),
    ("unload",): (),
    ("server", "start"): ("--port",),
    ("server", "stop"): (),
}


def _positive_int(value, key: str) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a whole number, got {value!r}") from None
    if number < 1:
        raise ValueError(f"{key} must be >= 1, got {number}")
    return str(number)


def _name(value, what: str) -> str:
    """A non-empty command-line name, or LmsError. `None` is not a name."""
    text = "" if value is None else str(value).strip()
    if not text:
        raise LmsError(f"refusing to run with an empty {what}")
    return text


def _ttl_arg(seconds) -> str:
    try:
        number = int(seconds)
    except (TypeError, ValueError):
        raise ValueError(f"ttl must be a whole number of seconds, got {seconds!r}") from None
    if number < 1:
        raise ValueError(
            "ttl must be >= 1 second: with no --ttl the model never unloads and "
            "pins VRAM until LM Studio itself restarts (docs/LMSTUDIO.md, Sleep)")
    return str(number)


def _gpu_arg(value) -> str:
    """`lms load --gpu` takes "off", "max" or a number between 0 and 1."""
    text = str(value).strip().lower()
    if text in ("off", "max"):
        return text
    try:
        ratio = float(text)
    except ValueError:
        raise ValueError('load.gpu must be "off", "max" or a number between 0 and '
                         f"1, got {value!r}") from None
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"load.gpu must be between 0 and 1, got {value!r}")
    return f"{ratio:g}"


class LmStudioDriver:
    """Changes LM Studio's state, in four ways only.

    Start the REST server, stop it if this process started it, load a model with
    a TTL, unload an identifier of ours. Admission -- routing rules, the
    architecture scan, one-model-one-owner -- happens *before* the call, because
    `lms load` on a 22 GiB model takes minutes and a wrapper should never
    discover at load time what check-config could have said.

    `client` stays injected rather than inherited: observation must remain
    incapable of mutation even inside this class.
    """

    def __init__(self, rt: LmsRuntime, client: LmsClient | None = None,
                 argv: list[str] | None = None, sleep=time.sleep,
                 poll_s: float = 2.0):
        self.rt = rt
        self.client = client if client is not None else LmsClient(rt, argv=argv)
        self.argv = list(argv) if argv is not None else [rt.bin]
        self.sleep = sleep
        self.poll_s = poll_s
        # The REST server is runtime-wide, not per-backend, so ownership is one
        # flag for the process. What we did not start, we do not stop.
        self.server_started_by_us = False
        # identifier -> the engine pack in effect when it was loaded. The engine is
        # chosen at load time, so this is the only way to know a resident model is
        # running on an engine the operator has since replaced.
        self._loaded_engine: dict[str, dict] = {}
        # Reentrant: ensure_resident holds it across the whole read-decide-act
        # sequence, then calls load()/unload(), which take it again. One
        # mutation story at a time -- two threads switching the same identifier
        # is how a wrapper ends up unloading a model it is still loading.
        self._lock = threading.RLock()

    # -- subprocess ---------------------------------------------------------
    def _exec(self, subcommand: tuple[str, ...], *flags: str,
              timeout_s: float | None = None) -> str:
        sub = tuple(subcommand)
        if sub not in MUTATING:
            allowed = sorted(" ".join(s) for s in MUTATING)
            raise LmsError(
                f"refusing to run `lms {' '.join(sub)}`: not in the driver's "
                f"allowlist {allowed} (docs/LMSTUDIO.md, Driver seam)")
        cmd = [*self.argv, *sub, *flags]
        # No --json: unlike the status commands these do not document it
        # (`lms load --help`, 0.4.32+3), so success is the exit code and the
        # text is kept only for the error message.
        limit = self.rt.timeout_s if timeout_s is None else float(timeout_s)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=limit)
        except FileNotFoundError:
            raise LmsError(f"lms binary not found: {self.argv[0]} "
                           "(set runtime.lmstudio.bin)") from None
        except OSError as e:
            raise LmsError(f"cannot run {self.argv[0]}: {e}") from None
        except subprocess.TimeoutExpired:
            raise LmsError(f"lms {' '.join(sub)} timed out after {limit}s") from None
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise LmsError(f"lms {' '.join(sub)} failed rc={proc.returncode}: "
                           f"{detail[:300]}")
        return (proc.stdout or "").strip()

    # -- the REST server ----------------------------------------------------
    def server_up(self) -> str:
        """Start LM Studio's REST server if it is down. Idempotent.

        Returns "running" (it already was) or "started". The supervisor is asked
        first and a stopped one is fatal: `lms server start` would have nothing
        to talk to, and starting LM Studio's supervisor is not this wrapper's
        job (docs/LMSTUDIO.md, Supervisor modes).
        """
        sup = self.client.daemon_status()
        if sup.get("status") != "running":
            raise LmsError(
                "supervisor not running: `lms server start` would have nothing to "
                "talk to. Start it (`lms daemon up`, or open the app); the "
                "wrapper never starts the supervisor itself")
        mode = _supervisor_mode(sup)
        wants_daemon = self.rt.require_is_daemon or self.rt.supervisor == "llmster"
        if wants_daemon and mode != "llmster":
            raise LmsError(
                "supervisor mode mismatch (expected llmster, desktop app is "
                "hosting); install llmster or set require_is_daemon = false")
        if (self.client.server_status() or {}).get("running"):
            return "running"
        self._exec(("server", "start"), "--port", str(self.rt.server_port))
        self.server_started_by_us = True
        return "started"

    def server_down(self) -> bool:
        """Stop the REST server, but only if this process started it.

        The desktop app or a colleague's session may be using the same server:
        stopping what we did not start is how a wrapper becomes the reason
        someone else's tooling broke.
        """
        if not self.server_started_by_us:
            return False
        self._exec(("server", "stop"))
        self.server_started_by_us = False
        return True

    # -- residency ----------------------------------------------------------
    def assert_jit(self) -> None:
        """Refuse to act while JIT loading is on.

        Re-read every time: the desktop app can flip it while this process runs,
        and with JIT on any client request loads a model the wrapper never asked
        for -- which would make every rule in this module advisory.
        """
        if self.rt.jit != "require_off":
            return
        if self.client.server_settings().get("justInTimeModelLoading") is True:
            raise LmsError(
                "LM Studio just-in-time model loading is enabled: any client "
                "request would load a model the wrapper did not ask for. Turn it "
                'off in Server Settings, or set jit = "allow" if you mean it')

    def engine_verdict(self) -> dict:
        """Policy, installed packs, and what LM Studio says it will load with.

        The `lms runtime ls` table costs one call; everything else here is a file
        read. A failing table degrades to the preferences file rather than
        blocking a load that would have worked: it is corroboration, not a gate.
        """
        rows = self.client.installed_engines()
        vendor = None
        try:
            vendor = next((r for r in self.client.runtime_ls() if r["selected"]),
                          None)
        except LmsError:
            pass
        return engine_state(self.rt, rows, self.client.selected_engine(), vendor)

    def assert_engine(self) -> dict:
        """Refuse a load the engine policy cannot satisfy, before paying for it.

        An uninstalled pack is fatal under every drift mode: `lms load` would fail
        minutes later with a worse message, and the whole point of admission is
        that the cheap answer comes first (docs/LMSTUDIO.md, Engine policy). Drift
        is fatal only under `refuse` -- `reload` re-loads below, `ignore` proceeds
        with the engine the operator selected by hand.
        """
        state = self.engine_verdict()
        if not state["ok"]:
            raise LmsError(state["why"] + (f"; remedy: {state['remedy']}"
                                           if state["remedy"] else ""))
        if state["drift"] and self.rt.engine_drift == "refuse":
            want = state["want"] or {}
            have = state["vendor_selected"] or state["selected"] or {}
            raise LmsError(
                f"engine drift: LM Studio will load with "
                f"{have.get('name')}@{have.get('version')}, policy wants "
                f"{want.get('name')}@{want.get('version')}. Choose the engine in "
                f"LM Studio (`lms runtime ls`, then `lms runtime select <alias>`), "
                'or set engine_drift = "ignore" to accept the operator\'s choice '
                'or "reload" to unload and load again under it')
        return state

    def _needs_reload(self, identifier: str, state: dict) -> bool:
        """True when the selected engine changed since we loaded this identifier.

        The pack is chosen when the model loads, so a resident model runs on the
        engine that was current then -- not the one the operator picked
        afterwards. Only `reload` asks; the others either refuse above or have
        said they do not care.
        """
        if self.rt.engine_drift != "reload":
            return False
        loaded = self._loaded_engine.get(identifier)
        truth = state.get("vendor_selected") or state.get("selected")
        if not loaded or not truth:
            return False
        return ((truth.get("name"), truth.get("version"))
                != (loaded.get("name"), loaded.get("version")))

    def row_for(self, identifier: str, rows: list[dict] | None = None) -> dict | None:
        """Our own `lms ps` row, or None. `ps` is the only truth about residency."""
        rows = self.client.ps() if rows is None else rows
        return next((r for r in rows if r.get("identifier") == identifier), None)

    def load(self, model_key: str, identifier: str, ttl_s=None, context_length=None,
             gpu=None, parallel=None, timeout_s=None) -> str:
        """`lms load <key> --identifier <id> --ttl <s> -c <ctx> --gpu.. --parallel.. -y`.

        `-y` is deliberate: without it a model key matching two variants makes
        the CLI prompt, and a prompt inside a service is a hang.
        """
        self.assert_jit()
        state = self.assert_engine()
        key = _name(model_key, "model_key")
        ident = _name(identifier, "identifier: without it two instances of one "
                                  "model are indistinguishable, and unload becomes "
                                  "guesswork")
        flags: list[str] = []
        try:
            if context_length is not None:
                flags += ["-c", _positive_int(context_length, "load.context_length")]
            if gpu is not None:
                flags += ["--gpu", _gpu_arg(gpu)]
            if parallel is not None:
                flags += ["--parallel", _positive_int(parallel, "load.parallel")]
            if ttl_s is not None:
                flags += ["--ttl", _ttl_arg(ttl_s)]
        except ValueError as e:
            # Config parsing raises ValueError; everything this class reports to
            # a caller is LmsError, so a bad value becomes a 502 with a reason.
            raise LmsError(f"cannot load {key!r} as {ident!r}: {e}") from None
        flags += ["--identifier", ident, "-y"]
        with self._lock:
            out = self._exec(("load",), key, *flags, timeout_s=timeout_s)
            # Remember the engine this model is actually running on -- the one
            # selected now, not the one the policy asked for, since under
            # engine_drift = "ignore" those may differ.
            self._loaded_engine[ident] = (state.get("vendor_selected")
                                          or state.get("selected")
                                          or state.get("want") or {})
            return out

    def unload(self, identifier: str, timeout_s=None) -> str:
        """`lms unload <identifier>` -- never `--all`, never an unnamed unload.

        `lms unload` with no argument prompts interactively, and `--all` would
        evict models other backends or the GUI are using. The wrapper owns its
        identifiers; those are the only ones it touches.
        """
        ident = _name(identifier, "identifier: `lms unload` with no argument "
                                  "prompts, and --all would evict models this "
                                  "wrapper does not own")
        with self._lock:
            out = self._exec(("unload",), ident, timeout_s=timeout_s)
            # No longer resident, so no longer tied to the engine it loaded on.
            self._loaded_engine.pop(ident, None)
            return out

    def drain(self, identifier: str, timeout_s: float = 30.0, in_flight=None,
              poll_s: float = 0.5) -> bool:
        """True when the identifier is idle with nothing queued, or already gone.

        False means the window expired, and the caller then refuses the unload
        rather than cutting a generation short: drain, then stop -- never kill.
        `in_flight` is the wrapper's own counter, injected as a callable because
        request accounting is not this class's business.
        """
        deadline = time.time() + timeout_s
        while True:
            row = self.row_for(identifier)
            if row is None:
                return True
            queued = row.get("queued") or 0
            ours = in_flight() if callable(in_flight) else (in_flight or 0)
            if row.get("status") in (None, "idle") and not queued and not ours:
                return True
            if time.time() >= deadline:
                return False
            self.sleep(poll_s)

    def ensure_resident(self, identifier: str, model_key: str, *, ours=(),
                        ttl_s=None, context_length=None, gpu=None, parallel=None,
                        allow_foreign=False, timeout_s=None) -> dict:
        """Make `model_key` the model loaded under `identifier`. Idempotent.

        The never-two rules, cheapest first: already resident and correct -> do
        nothing; ours but a different key -> unload before loading, always;
        somebody else's model resident -> refuse unless `allow_foreign`, because
        a second model on one GPU is an out-of-memory crash waiting to happen,
        not a scheduling detail. Everything below the first line happens under
        the driver's lock: two concurrent requests that both found the
        identifier unloaded must not both reach `lms load`, and one must not
        unload while the other is loading. Returns {"action", "row"}.
        """
        with self._lock:
            self.assert_jit()
            # Only `reload` needs the engine question before deciding to keep a
            # resident model; the other two modes answer it inside load(), so the
            # common path pays one `lms runtime ls` rather than two.
            state = self.engine_verdict() if self.rt.engine_drift == "reload" else None
            rows = self.client.ps()
            row = self.row_for(identifier, rows)
            action = "loaded"
            if row is not None and row.get("modelKey") == model_key:
                if state is None or not self._needs_reload(identifier, state):
                    return {"action": "kept", "row": row}
                action = "reloaded"        # same model, an engine it did not load on
            mine = set(ours) | {identifier}
            foreign = [r for r in rows if r.get("identifier") not in mine]
            if foreign and not allow_foreign:
                who = ", ".join(f"{r.get('modelKey')!r} as {r.get('identifier')!r}"
                                for r in foreign)
                raise LmsError(
                    f"cannot load {model_key!r} for {identifier!r}: LM Studio "
                    "already has "
                    f"{who}, which this wrapper did not start. Unload it in LM "
                    "Studio, or set allow_foreign_resident = true on the backend "
                    "if the card has room for both")
            if row is not None:                    # ours, wrong key: never two
                self.unload(identifier, timeout_s=timeout_s)
            self.load(model_key, identifier, ttl_s=ttl_s,
                      context_length=context_length, gpu=gpu, parallel=parallel,
                      timeout_s=timeout_s)
            wait_s = self.rt.timeout_s if timeout_s is None else float(timeout_s)
            deadline = time.time() + wait_s
            while True:
                row = self.row_for(identifier)
                if row is not None and row.get("modelKey") == model_key:
                    return {"action": action, "row": row}
                if time.time() >= deadline:
                    break
                self.sleep(min(self.poll_s, max(0.0, deadline - time.time())))
            raise LmsError(
                f"lms load {model_key!r} returned without {identifier!r} appearing "
                "in `lms ps` within "
                f"{wait_s:.0f}s: LM Studio refused it or is still loading it")

    def unload_if_ours(self, identifier: str, drain_timeout_s: float = 30.0,
                       in_flight=None) -> str:
        """Drain then unload our own identifier: unloaded | busy | absent."""
        if self.row_for(identifier) is None:
            return "absent"
        if not self.drain(identifier, drain_timeout_s, in_flight):
            return "busy"
        self.unload(identifier)
        return "unloaded"


_DEVICE_PATTERNS = (("cuda13", "cuda13"), ("cuda12", "cuda12"), ("cuda11", "cuda11"),
                    ("cuda", "cuda"), ("vulkan", "vulkan"))


def _device_of(pack_name: str) -> str:
    for needle, device in _DEVICE_PATTERNS:
        if needle in pack_name:
            return device
    return "cpu"


def _version_key(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in version.split("."))
    except ValueError:
        return (0,)


def best_engine(engines: list[dict], cuda_family: str) -> dict | None:
    """Rank installed packs for the latest-cuda policy. Pure: unit-testable."""
    if not engines:
        return None
    def matches(e: dict) -> bool:
        device = e["device"]
        if cuda_family == "cpu":
            return device == "cpu"
        if cuda_family == "vulkan":
            return device == "vulkan"
        if cuda_family in {"11", "12", "13"}:
            return device == f"cuda{cuda_family}"
        return device.startswith("cuda")            # "auto"
    ranked = sorted((e for e in engines if matches(e)),
                    key=lambda e: (_version_key(e["version"]), e["name"]),
                    reverse=True)
    if ranked:
        return ranked[0]
    if cuda_family == "auto":                        # no GPU pack at all: last resort
        return sorted(engines, key=lambda e: (_version_key(e["version"]),
                                              e["name"]), reverse=True)[0]
    return None


def engine_state(rt: LmsRuntime, engines: list[dict], selected: dict | None,
                 vendor_selected: dict | None = None) -> dict:
    """What the engine policy wants, what is selected, and the gap between them.

    Two sources say what is selected, and they are not the same kind of thing:
    `selected` is the app's private `backend-preferences-v2.json`, `vendor_selected`
    is the check mark in `lms runtime ls`. The table is what LM Studio will load
    with, so drift is measured against it when present and against the file
    otherwise; when the two disagree, that is reported rather than resolved -- a
    hand-edited preferences file is the operator's, not ours to overrule.

    Reports only. The remedy is printed as the command an operator runs; the
    wrapper never invokes it (`select` cannot pin a version anyway -- it takes an
    alias or `--latest`, so an exact pin can only be installed and then chosen in
    the app).
    """
    state: dict[str, Any] = {"policy": rt.engine, "cuda_family": rt.cuda_family,
                             "installed_count": len(engines), "drift": False,
                             "ok": True, "why": None, "want": None,
                             "selected": selected,
                             "vendor_selected": vendor_selected,
                             "conflict": None, "remedy": None}
    if not engines:
        state["ok"] = False
        state["why"] = f"no llama.cpp engine packs under {rt.packs_dir}"
        return state
    if "@" in rt.engine:
        name, _, version = rt.engine.partition("@")
        pinned = next((e for e in engines
                       if e["name"] == name and e["version"] == version), None)
        state["want"] = {"name": name, "version": version}
        if pinned is None:
            state["ok"] = False
            state["why"] = (f"engine pack missing: {name}@{version} "
                            f"(not installed under {rt.packs_dir})")
            state["remedy"] = f"lms runtime get {name}@{version}"
        else:
            state["remedy"] = f"lms runtime select {name}"
    elif rt.engine.startswith(PACK_PREFIX):
        family = [e for e in engines if e["name"] == rt.engine]
        want = sorted(family, key=lambda e: (_version_key(e["version"]),),
                      reverse=True)[:1]
        state["want"] = want[0] if want else {"name": rt.engine, "version": None}
        if not family:
            state["ok"] = False
            state["why"] = f"engine pack family not installed: {rt.engine}"
            state["remedy"] = f"lms runtime get {rt.engine}"
        else:
            state["remedy"] = f"lms runtime select {rt.engine}"
    else:
        want = best_engine(engines, rt.cuda_family)
        state["want"] = want
        if want is None:
            state["ok"] = False
            state["why"] = (f"no installed engine matches cuda_family = "
                            f"{rt.cuda_family!r}; have "
                            f"{sorted({e['device'] for e in engines})}")
            state["remedy"] = f"lms runtime get llama.cpp:{rt.cuda_family}"
        else:
            state["remedy"] = f"lms runtime select {want['name']}"
    truth = vendor_selected or selected
    if vendor_selected and selected and (
            vendor_selected.get("name") != selected.get("name")
            or vendor_selected.get("version") != selected.get("version")):
        state["conflict"] = (f"{selected.get('name')}@{selected.get('version')} "
                             "per backend-preferences-v2.json, "
                             f"{vendor_selected.get('name')}@"
                             f"{vendor_selected.get('version')} per `lms runtime ls`")
    if state["want"] and truth:
        state["drift"] = (truth.get("name") != state["want"]["name"]
                          or truth.get("version") != state["want"].get("version"))
    return state


# --- observation -----------------------------------------------------------

@dataclass
class Observation:
    """One snapshot of LM Studio. Every field degrades to empty plus an error."""
    supervisor: dict = field(default_factory=dict)
    server: dict = field(default_factory=dict)
    store: list[dict] = field(default_factory=list)
    catalog_source: str | None = None
    loaded: list[dict] = field(default_factory=list)
    engines: dict = field(default_factory=dict)
    engine_rows: list = field(default_factory=list)
    runtime_ls_rows: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    cli_prefs: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    probed: bool = False

    @property
    def running(self) -> bool:
        return self.supervisor.get("status") == "running"

    def store_by_key(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for m in self.store:
            key = m.get("modelKey") or m.get("indexedModelIdentifier")
            if key:
                out[str(key)] = m
        return out

    def loaded_by_identifier(self) -> dict[str, dict]:
        return {str(r["identifier"]): r for r in self.loaded if r.get("identifier")}


def observe(rt: LmsRuntime, client: LmsClient) -> Observation:
    """Ask LM Studio for the truth. Never raises: failures land in .errors.

    Probes are ordered so a stopped supervisor is never woken by a status
    question: `daemon status` decides whether the remaining CLI calls happen.
    File-based observations continue regardless -- engine packs and settings are
    readable while everything is shut down.
    """
    obs = Observation()
    obs.settings = client.server_settings()
    obs.cli_prefs = client.cli_prefs()
    rows = client.installed_engines()
    obs.engine_rows = rows

    def with_engines(vendor: dict | None = None) -> Observation:
        # Engine state is computed last so the check mark from `lms runtime ls`
        # can be compared with the preferences file instead of one of them being
        # trusted blindly. The daemon-down path has no table to read, so it gets
        # the file-derived answer alone.
        obs.engines = engine_state(rt, rows, client.selected_engine(), vendor)
        return obs

    try:
        obs.supervisor = client.daemon_status()
    except LmsError as e:
        obs.errors.append(str(e))
        return with_engines()
    if not obs.running:
        if rt.catalog_source == "api":
            obs.errors.append(
                "catalog_source = 'api' but LM Studio's supervisor is stopped")
        return with_engines()            # do not wake the daemon for ls/ps/server
    for label, probe in (("ps", client.ps),
                         ("server status", client.server_status),
                         ("runtime ls", client.runtime_ls)):
        try:
            result = probe()
        except LmsError as e:
            obs.errors.append(str(e))
            continue
        if label == "ps":
            obs.loaded = result
        elif label == "runtime ls":
            obs.runtime_ls_rows = result
        else:
            obs.server = result

    # The vendor API is the catalog authority when selected and available.
    # `auto` prefers it without waking the REST server; while the server is down
    # it falls back to the CLI catalog, which is readable without starting it.
    source = rt.catalog_source
    use_api = source == "api" or (source == "auto" and
                                  bool(obs.server.get("running")))
    if use_api and obs.server.get("running"):
        try:
            obs.store = client.api_models()
            obs.catalog_source = "api"
        except LmsError as e:
            obs.errors.append(str(e))
            if source == "api":
                obs.probed = True
                return with_engines(next((r for r in obs.runtime_ls_rows
                                          if r["selected"]), None))
    elif source == "api":
        obs.errors.append(
            "catalog_source = 'api' but LM Studio's REST server is stopped")
        obs.probed = True
        return with_engines(next((r for r in obs.runtime_ls_rows
                                  if r["selected"]), None))
    if obs.catalog_source is None:
        try:
            obs.store = client.ls()
            obs.catalog_source = "cli"
        except LmsError as e:
            obs.errors.append(str(e))
    obs.probed = True
    return with_engines(next((r for r in obs.runtime_ls_rows if r["selected"]),
                             None))


# --- views -----------------------------------------------------------------

def age_s(epoch_ms) -> float | None:
    """Seconds since an LM Studio epoch-ms timestamp, or None if absent."""
    if not isinstance(epoch_ms, (int, float)):
        return None
    return round(max(0.0, time.time() - epoch_ms / 1000.0), 1)


def models_view(cfg: Config, obs: Observation | None,
                discovery_report: dict | None = None) -> dict:
    """Merged model table across every backend kind: is this answerable now?

    This stays deliberately richer than the consumer's `GET /v1/models`:
    residency, TTL, effective metadata, catalog-only entries and *why* something
    is unrouted are control-plane questions, and the two views agreeing on the
    model ID is the only overlap they need (`public_id` here is exactly what a
    client must send).

    `discovery_report` is the per-backend provenance from
    ``discovery.report(index)`` -- which backend answered, from which endpoint,
    how recently, and what failed. The consumer response cannot carry that
    without becoming non-OpenAI, so it lands here.
    """
    loaded = obs.loaded_by_identifier() if obs else {}
    store = obs.store_by_key() if obs else {}
    routed: set[str] = set()
    models: list[dict] = []
    for b in cfg.backends:
        if b.kind != "lmstudio":
            for m in b.models:
                routed.add(m)
                models.append({"backend": b.name, "kind": b.kind, "model": m,
                               "public_id": f"{b.namespace}/{m}",
                               "resident": None, "state": None})
            continue
        rec = loaded.get(b.identifier)
        for m in b.models:
            routed.add(m)
            entry: dict[str, Any] = {"backend": b.name, "kind": b.kind, "model": m,
                                     "public_id": f"{b.namespace}/{m}",
                                     "resident": False, "state": None,
                                     "identifier": b.identifier}
            if rec and rec.get("modelKey") == m:
                entry.update(
                    resident=True, state=rec.get("status"),
                    queued=rec.get("queued"),
                    context_length=rec.get("contextLength"),
                    ttl_ms=rec.get("ttlMs"),
                    last_used_age_s=age_s(rec.get("lastUsedTime")),
                    engine=rec.get("engine"),
                    engine_config_file=rec.get("engineConfigFileEnabled"))
            elif rec:
                # Another model holds this backend; switching is phase 2's job.
                entry["held_by"] = rec.get("modelKey")
            meta = store.get(m)
            if meta:
                entry.update(architecture=meta.get("architecture"),
                             type=meta.get("type"),
                             max_context_length=meta.get("maxContextLength"),
                             size_bytes=meta.get("sizeBytes"),
                             quantization=(meta.get("quantization") or {}).get("name"),
                             vision=meta.get("vision"),
                             format=meta.get("format"),
                             params=meta.get("paramsString"))
            else:
                entry["known_to_lmstudio"] = False
            models.append(entry)
    unrouted: list[dict] = []
    if obs and obs.store and cfg.lmstudio is not None:
        # Every row says *why* it is here. "11 unrouted" on its own cannot tell a
        # model nobody declared from one this build can never serve, and those are
        # a config gap versus a fact about the engine packs -- different answers,
        # same list. Same `refusal` the proxy asks, so the readout cannot promise
        # what a request would refuse.
        cache: dict = {}
        # The public ID a client would use for a catalog-only model. One row per
        # lmstudio backend is honest: the same store is addressable under each of
        # their namespaces, and only the operator's `models` decides which are
        # also declared routes.
        lm_namespaces = [b.namespace for b in cfg.backends if b.kind == "lmstudio"]
        for key, meta in store.items():
            if key in routed:
                continue
            ref = refusal(cfg.lmstudio, key, obs, cache)
            unrouted.append({"model": key, "public_id": (
                                 f"{lm_namespaces[0]}/{key}" if len(lm_namespaces) == 1
                                 else None),
                             "public_ids": [f"{ns}/{key}" for ns in lm_namespaces],
                             "architecture": meta.get("architecture"),
                             "type": meta.get("type"),
                             "size_bytes": meta.get("sizeBytes"),
                             "max_context_length": meta.get("maxContextLength"),
                             "vision": meta.get("vision"),
                             "quantization": (meta.get("quantization") or {}).get("name"),
                             "routeable": ref is None,
                             "reason": (ref or {}).get("kind"),
                             "why": (ref or {}).get("why")})
    out: dict[str, Any] = {"models": models, "unrouted": unrouted,
                           "catalog_source": obs.catalog_source if obs else None}
    if discovery_report is not None:
        # Kept separate from `models`: this is per-backend health of the discovery
        # path itself, not a claim about any individual model.
        out["discovery"] = discovery_report
    if cfg.lmstudio is None:
        out["lmstudio"] = {"configured": False}
    elif obs is None:
        out["lmstudio"] = {"configured": True, "observed": False}
    else:
        out["lmstudio"] = {"configured": True, "observed": obs.probed,
                           "running": obs.running, "errors": obs.errors}
    return out


def runtime_view(cfg: Config, obs: Observation | None,
                 driver: LmStudioDriver | None = None) -> dict:
    """Supervisor, engine and server truth -- the control plane read-out.

    `driver` is optional because the readout must work when the wrapper is only
    observing: it then reports the ownership policy without claiming any
    process-level state.
    """
    rt = cfg.lmstudio
    if rt is None:
        return {"configured": False,
                "reason": "no [runtime.lmstudio] table in the config"}
    view: dict[str, Any] = {
        "configured": True,
        "bin": rt.bin,
        "home": rt.home,
         "policy": {"supervisor": rt.supervisor,
                    "catalog_source": rt.catalog_source,
                   "require_is_daemon": rt.require_is_daemon,
                   "jit": rt.jit, "engine": rt.engine,
                   "cuda_family": rt.cuda_family, "engine_drift": rt.engine_drift,
                   "loadable_archs": rt.loadable_archs,
                   "excluded_archs": rt.excluded_archs,
                   "server_ownership": rt.server_ownership,
                   "context_length": rt.load.context_length,
                   "gpu": rt.load.gpu, "parallel": rt.load.parallel},
        "backends": [b.name for b in cfg.backends if b.kind == "lmstudio"],
    }
    if driver is not None:
        # The distinction the operator needs when the server is behaving oddly:
        # is this wrapper the reason it is up?
        view["driver"] = {"server_started_by_us": driver.server_started_by_us}
    if obs is None:
        view["observed"] = False
        return view
    jit_flag = obs.settings.get("justInTimeModelLoading")
    ours = {b.identifier for b in cfg.backends if b.kind == "lmstudio"}
    foreign = [{"modelKey": r.get("modelKey"), "identifier": r.get("identifier"),
                "ttlMs": r.get("ttlMs"), "status": r.get("status")}
               for r in obs.loaded if r.get("identifier") not in ours]
    view.update({
        "observed": obs.probed,
        "supervisor": {**obs.supervisor,
                       "mode": _supervisor_mode(obs.supervisor),
                       "policy_ok": _supervisor_policy_ok(rt, obs),
                       "llmster_installed": rt.llmster_location.exists()},
        "server": {**obs.server, "configured_port": rt.server_port,
                   "jit_loading": jit_flag,
                   "bind": obs.settings.get("networkInterface"),
                   "auto_start_on_launch": obs.settings.get("autoStartOnLaunch")},
        "engine": obs.engines,
        "loaded_count": len(obs.loaded),
        "resident": [{"modelKey": r.get("modelKey"),
                      "identifier": r.get("identifier"),
                      "ttlMs": r.get("ttlMs"), "status": r.get("status"),
                      "contextLength": r.get("contextLength"),
                      "queued": r.get("queued"),
                      "idle_for_s": age_s(r.get("lastUsedTime"))}
                     for r in obs.loaded if r.get("identifier") in ours],
        "unmanaged_loaded": foreign,
        "lmstudio_may_reload": obs.cli_prefs.get("lastLoadedModels") or [],
        "errors": obs.errors,
    })
    return view


def _supervisor_mode(supervisor: dict) -> str:
    if supervisor.get("status") != "running":
        return "stopped"
    return "llmster" if supervisor.get("isDaemon") else "desktop_app"


def _supervisor_policy_ok(rt: LmsRuntime, obs: Observation) -> bool | None:
    """None means 'nothing to check yet' (not running / not observed)."""
    if not obs.probed or not obs.running:
        return None
    mode = _supervisor_mode(obs.supervisor)
    if rt.supervisor == "llmster" and mode != "llmster":
        return False
    if rt.supervisor == "external" and mode != "desktop_app":
        return False
    if rt.require_is_daemon and mode != "llmster":
        return False
    return True


# --- GGUF header -----------------------------------------------------------

_GGUF_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q",
               11: "q", 12: "d"}


def gguf_architecture(path: Path, max_header_bytes: int = 4 * 1024 * 1024) -> str | None:
    """Read general.architecture from a GGUF file. Returns None, never raises.

    Lets check-config confirm an architecture from disk instead of trusting the
    index alone -- the architectures this box cannot run (strata-ple, qwen4exp,
    dflash) fail at load, so catching them in config is cheaper than a 502.
    """
    import struct
    try:
        with path.open("rb") as f:
            head = f.read(8)                             # magic + version
            if head[:4] != b"GGUF" or len(head) < 8:
                return None
            version = struct.unpack("<I", head[4:8])[0]
            if version < 1:
                return None
            count_fmt = "<Q" if version >= 3 else "<I"
            size = 8 if version >= 3 else 4
            n_tensors = struct.unpack(count_fmt, f.read(size))[0]   # then tensors,
            n_kv = struct.unpack(count_fmt, f.read(size))[0]        # then the KV count
            if n_tensors > 10_000_000 or n_kv > 1_000_000:
                return None                      # corrupt or not really GGUF
            blob = f.read(max_header_bytes)
            pos = 0

            def text() -> str | None:
                nonlocal pos
                if pos + 8 > len(blob):
                    return None
                (length,) = struct.unpack("<Q", blob[pos:pos + 8])
                pos += 8
                if length > 1_000_000 or pos + length > len(blob):
                    return None
                out = blob[pos:pos + length].decode("utf-8", "replace")
                pos += length
                return out

            def skip(kind: int, depth: int = 0) -> bool:
                nonlocal pos
                if kind == 8:
                    return text() is not None
                if kind == 7:
                    pos += 1
                    return True
                fmt = _GGUF_TYPES.get(kind)
                if fmt:
                    pos += struct.calcsize("<" + fmt)
                    return pos <= len(blob)
                if kind == 9:
                    if depth > 4:
                        return False
                    if pos + 12 > len(blob):
                        return False
                    elem, (n,) = (struct.unpack("<I", blob[pos:pos + 4])[0],
                                  struct.unpack("<Q", blob[pos + 4:pos + 12]))
                    pos += 12
                    if n > 1_000_000:
                        return False
                    return all(skip(elem, depth + 1) for _ in range(n))
                return False

            for _ in range(n_kv):
                key = text()
                if key is None or pos + 4 > len(blob):
                    return None
                # the value type is a uint32, not a byte: getting this wrong is
                # invisible until a real file is parsed
                (kind,) = struct.unpack("<I", blob[pos:pos + 4])
                pos += 4
                if key == GGUF_ARCH_KEY:
                    if kind != 8:
                        return None
                    return text()
                if not skip(kind):
                    return None
    except (OSError, struct.error, IndexError, MemoryError, ValueError):
        return None
    return None


def find_model_file(rel_path: str, roots: list[Path]) -> Path | None:
    """Locate a model file the index reports by relative path."""
    if not rel_path or Path(rel_path).is_absolute():
        return None
    for root in roots:
        candidate = root / rel_path
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


# --- does this engine build even know the architecture? ---------------------

_SCAN_FILE_CAP = 64 * 1024 * 1024
_SCAN_TOTAL_CAP = 256 * 1024 * 1024
_SCAN_PREFIXES = ("llama", "ggml")          # where llama.cpp keeps arch name tables
_ARCH_TOKEN = re.compile(r"[A-Za-z0-9_.-]{2,}")


def pack_supports_architecture(pack_path: Path, arch: str) -> bool | None:
    """Look for the architecture's name in an engine pack's own binaries.

    True if found, False if the pack has scan-able binaries and does not
    mention it, None when nothing could be read -- "cannot tell" is
    deliberately distinct from "no".

    This is why the wrapper does not carry a list of unfriendly architectures:
    measured on this box, ``strata-ple`` appears in none of the 25 installed
    packs, while ``qwen4exp``, ``dflash`` and ``muse-glimmer`` appear in the
    recent ones and not in 1.65.0 or 2.14.0. Only the binary knows, and an
    unsupported architecture fails at load rather than degrading, so asking it
    is cheaper than trusting a list somebody typed.
    """
    if not arch or not _ARCH_TOKEN.fullmatch(arch):
        return None
    # The terminator is part of the match: "qwen3" must not be satisfied by the
    # "qwen3" inside "qwen35moe", which is a different architecture.
    needle = arch.encode() + b"\x00"
    try:
        if not pack_path.is_dir():
            return None
        candidates = sorted(p for pattern in ("*.dll", "*.exe")
                            for p in pack_path.glob(pattern)
                            if p.name.lower().startswith(_SCAN_PREFIXES))
    except OSError:
        return None
    if not candidates:
        return None
    total = 0
    for path in candidates:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _SCAN_FILE_CAP:
            continue                        # vendor blobs: arch names are not in them
        total += size
        if total > _SCAN_TOTAL_CAP:
            return None                     # gave up: cannot tell
        try:
            with path.open("rb") as f:
                tail = b""
                while True:
                    chunk = f.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    if needle in tail + chunk:
                        return True
                    tail = chunk[-(len(needle) - 1 or 1):]
        except OSError:
            continue
    return False


def scan_pack(rt: LmsRuntime, pack: dict | None, arch: str,
              cache: dict) -> bool | None:
    """pack_supports_architecture, memoised per (pack, architecture).

    The architecture is part of the key: without it the first architecture
    scanned for a pack answers for all the others, and a pack that has qwen3
    would also appear to have strata-ple.
    """
    if not pack or not pack.get("name") or not pack.get("version"):
        return None
    key = (str(pack["name"]), str(pack["version"]), str(arch))
    if key not in cache:
        cache[key] = pack_supports_architecture(
            rt.packs_dir / f"{pack['name']}-{pack['version']}", arch)
    return cache[key]


def scan_installed(rt: LmsRuntime, packs: list[dict], arch: str, cache: dict) -> bool | None:
    """Whether any installed engine pack mentions the architecture.

    True if one does, False if at least one pack was readable and none of them
    do, None when nothing could be read. False here means no engine on this
    machine can load the architecture, which is as close to certain as a
    binary scan gets.
    """
    answers = [scan_pack(rt, p, arch, cache) for p in packs]
    if True in answers:
        return True
    return False if False in answers else None


# --- validation ------------------------------------------------------------

def validate(cfg: Config, obs: Observation | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors mean: do not serve this config.

    Static rules run always. Rules that need LM Studio's answer run only when
    an Observation is supplied, so check-config stays usable (and CI stays
    green) on a machine with no LM Studio installed.
    """
    errors: list[str] = []
    warnings: list[str] = []
    rt = cfg.lmstudio
    lm_backends = [b for b in cfg.backends if b.kind == "lmstudio"]

    if rt is None:
        if lm_backends:
            errors.append("kind = \"lmstudio\" backends need a [runtime.lmstudio] table")
        return errors, warnings
    if not lm_backends:
        warnings.append("[runtime.lmstudio] configured but no kind = \"lmstudio\" "
                        "backend uses it")

    if set(rt.loadable_archs) & set(rt.excluded_archs):
        errors.append("runtime.lmstudio: an architecture cannot be both "
                      "loadable_archs and excluded_archs: "
                      f"{sorted(set(rt.loadable_archs) & set(rt.excluded_archs))}")

    identifiers: dict[str, str] = {}
    for b in lm_backends:
        where = f"backend {b.name!r}"
        if not b.identifier or str(b.identifier).split() != [str(b.identifier)]:
            errors.append(f"{where}: identifier must be a single non-empty token")
        elif b.identifier in identifiers:
            errors.append(f"{where}: identifier {b.identifier!r} already used by "
                          f"backend {identifiers[b.identifier]!r}; two loads under "
                          "one identifier is the double-start bug")
        else:
            identifiers[b.identifier] = b.name
        if b.resident != RESIDENT_AUTO and b.resident not in b.models:
            errors.append(f"{where}: resident = {b.resident!r} is not in models "
                          f"{b.models}; it could never be loaded")
        if b.default and rt.excluded_archs:
            errors.append(f"{where}: a default = true backend can receive any "
                          "model, so it must not be an lmstudio backend while "
                          f"excluded_archs = {rt.excluded_archs}")
        port = b.parsed.port or 80
        if port != rt.server_port:
            errors.append(f"{where}: base_url port {port} != runtime.lmstudio."
                          f"server_port {rt.server_port}; the wrapper would proxy "
                          "to a port LM Studio does not serve")
        if b.health_path == "/health":
            errors.append(f"{where}: LM Studio's REST API has no /health "
                          "(that is llama.cpp's path); use "
                          'health_path = "/api/v0/models"')
        if b.idle_timeout_s <= 0:
            warnings.append(f"{where}: idle_timeout_s = 0 means this backend's "
                            "models are never evicted by the wrapper")

    # Engine packs are on disk whether or not the supervisor is running. When it
    # is running, obs.engines also knows what `lms runtime ls` says will be used,
    # which is the answer that matters -- so validate reports on that one.
    client = LmsClient(rt)
    engines = client.installed_engines()
    state = (obs.engines if obs is not None
             else engine_state(rt, engines, client.selected_engine()))
    if not state["ok"]:
        errors.append(f"engine policy: {state['why']}"
                      + (f"; remedy: {state['remedy']}" if state["remedy"] else ""))
    elif state["drift"]:
        have = state["vendor_selected"] or state["selected"] or {}
        want = state["want"] or {}
        consequences = {"refuse": "loads will be refused until the two agree",
                        "reload": "the resident model will be unloaded and loaded "
                                  "again on the selected engine",
                        "ignore": "models will load on the operator's engine"}
        warnings.append(
            f"engine drift: LM Studio will load with {have.get('name')}@"
            f"{have.get('version')}, policy wants {want.get('name')}@"
            f"{want.get('version')}; engine_drift = {rt.engine_drift!r} means "
            f"{consequences[rt.engine_drift]} (an operator selects it with "
            f"{state['remedy']})")
    if state.get("conflict"):
        warnings.append(
            f"engine selection is ambiguous: {state['conflict']}; the table wins, "
            "because that is what LM Studio loads with")

    if obs is None:
        return errors, warnings

    for message in obs.errors:
        warnings.append(f"lmstudio probe: {message}")
    if not obs.running:
        warnings.append("LM Studio's model service is not running: nothing could "
                        "be validated against the model store")
        return errors, warnings

    if obs.probed:
        cache: dict[tuple[str, str, str], bool | None] = {}
        _validate_store(cfg, rt, obs, errors, warnings, cache)
        _validate_loaded(cfg, rt, obs, errors, warnings)
        if obs.settings:
            jit_flag = obs.settings.get("justInTimeModelLoading")
            if rt.jit == "require_off" and jit_flag is True:
                errors.append("LM Studio just-in-time model loading is enabled: "
                              "any client request would load a model the wrapper "
                              "did not ask for. Turn it off in Server Settings, "
                              'or set jit = "allow" if you mean it')
        else:
            warnings.append("cannot read http-server-config.json: the JIT "
                            "policy could not be verified")
        if obs.server and obs.server.get("running") is False:
            if rt.server_ownership == "auto":
                warnings.append(
                    "LM Studio's REST server is stopped; the wrapper will start it "
                    f"with `lms server start --port {rt.server_port}` on the first "
                    "request, which pays that start latency")
            else:
                warnings.append(
                    "LM Studio's REST server is stopped and server_ownership = "
                    '"never" leaves it to the operator; requests to an lmstudio '
                    "backend will fail with 502")
        policy_ok = _supervisor_policy_ok(rt, obs)
        if policy_ok is False:
            errors.append(
                f"supervisor mode mismatch: supervisor = {rt.supervisor!r}, "
                f"require_is_daemon = {rt.require_is_daemon!r}, but LM Studio is "
                f"reporting {_supervisor_mode(obs.supervisor)!r}")
        if rt.supervisor == "llmster" and not rt.llmster_location.exists():
            errors.append(f"supervisor = \"llmster\" but {rt.llmster_location} is "
                          "absent: llmster is a separate product (docs/LMSTUDIO.md, "
                          "Supervisor modes)")
    return errors, warnings


def _validate_store(cfg: Config, rt: LmsRuntime, obs: Observation,
                    errors: list[str], warnings: list[str],
                    cache: dict) -> None:
    import difflib
    store = obs.store_by_key()
    known_archs: dict[str, str] = {}
    for b in cfg.backends:
        if b.kind != "lmstudio":
            continue
        for m in b.models:
            meta = store.get(m)
            if meta is None:
                close = difflib.get_close_matches(m, store, n=3, cutoff=0.6)
                errors.append(f"backend {b.name!r}: model {m!r} is not in LM "
                              f"Studio's model store{': did you mean ' + str(close) if close else ''}")
                continue
            arch = str(meta.get("architecture") or "")
            known_archs[m] = arch
            on_disk = find_model_file(str(meta.get("path") or ""),
                                      rt.model_search_paths())
            if on_disk is not None:
                disk_arch = gguf_architecture(on_disk)
                if disk_arch and arch and disk_arch != arch:
                    warnings.append(f"{m}: LM Studio's index says architecture "
                                    f"{arch!r} but {on_disk.name} says {disk_arch!r}")
    # Everything that would make a request fail -- unknown kind (an embedding
    # model, a projector sidecar), a context the model cannot hold, an
    # architecture no pack implements -- comes from `refusal`, the same function
    # the proxy asks. check-config and the request path cannot then disagree.
    for m in sorted(known_archs):
        ref = refusal(rt, m, obs, cache)
        if ref:
            errors.append(f"backend routing: model {m!r} {ref['why']}")
    _warn_if_selected_engine_lacks_archs(rt, obs, known_archs, warnings, cache)


def non_consumable_reason(meta: dict) -> str | None:
    """Why this store entry is not independently consumable as a model, or None.

    The one measured case is the multimodal projector: LM Studio indexes
    `gemma-4-e2b-it-mmproj.gguf` as `type: "llm"` with a `clip` architecture and
    476M parameters, so it looks exactly like a small model to every field except
    the file name. Loading it does not fail -- it generates garbage, which is the
    outcome admission exists to prevent.

    This is the *only* exclusion discovery applies, and it is deliberately narrow.
    A wrapper heuristic that hides a model is worse than a model that fails
    honestly: the binary architecture scan missed `muse-glimmer` and `lms load`
    succeeded anyway, so nothing here may drop a row for predicted load failure.
    An embedding model, for instance, is a model -- just not a chat one -- and
    stays in the list until endpoint-specific capability filtering is its own
    feature.
    """
    name = str(meta.get("path") or meta.get("modelKey") or "").lower()
    if MMPROJ_HINT in name:
        return (f"is a multimodal projector sidecar ({MMPROJ_HINT} in the file "
                "name), which LM Studio indexes as an llm but is not a model")
    return None


def _kind_refusal_reason(meta: dict) -> str | None:
    """Why this store entry cannot answer /v1/chat/completions, whatever its architecture.

    Two measured cases, both invisible to an architecture check. `type` is the
    vendor's own word for the artifact (nomic-embed-text says "embedding"): an
    embedding model has no conversation to have, and `lms load` would happily
    spend minutes finding that out. The other is the sidecar above, which is worse
    because the vendor says the wrong thing about it -- so it is refused at the
    gate *and* left out of the consumer list, while an embedder is only refused
    here.
    """
    kind = meta.get("type")
    if kind is not None and kind not in CHAT_TYPES:
        return (f"is a {kind!r} artifact, not a chat model; this wrapper serves "
                "/v1/chat/completions, and an engine load will not change what "
                "the weights are")
    sidecar = non_consumable_reason(meta)
    if sidecar:
        return f"{sidecar} -- it is the vision encoder that accompanies one. " \
               "Route the model it sits next to instead"
    return None


def _arch_refusal_reason(rt: LmsRuntime, obs: Observation, arch: str,
                         cache: dict) -> str | None:
    """Why this architecture cannot be served here, or None.

    One source of truth for two callers: check-config reports it, and the proxy
    refuses on it, so what an operator sees before starting is what a client
    gets on the request. Declared policy is answered first: it is the
    operator's own words and does not need the binary scan.
    """
    if not arch:
        return None
    if arch in rt.excluded_archs:
        return (f"has architecture {arch!r}, which no installed llama.cpp pack "
                "implements; route it to the backend that does "
                "(docs/LMSTUDIO.md, Discovery and validation)")
    if rt.loadable_archs:
        # A declared whitelist is the operator answering "can this run here?", so
        # it settles the question and the binary scan is not consulted: a fork's
        # engine may know an architecture the stock packs' strings do not show.
        if arch in rt.loadable_archs:
            return None
        return (f"has architecture {arch!r}, not in runtime.lmstudio.loadable_archs "
                f"{rt.loadable_archs}")
    if scan_installed(rt, obs.engine_rows, arch, cache) is False:
        return (f"has architecture {arch!r}: no installed engine pack mentions it, "
                "so nothing here could load it. Route it to the backend that does, "
                "or say otherwise in loadable_archs")
    return None


def refusal(rt: LmsRuntime, model: str, obs: Observation,
            cache: dict | None = None) -> dict | None:
    """Why no lmstudio backend here can serve this model, or None.

    One source of truth for three callers -- the request path, check-config, and
    the `unrouted` list in /wrap/models -- because a readout that reasons
    separately from the admission check is how a model ends up described as
    servable and then refused. `why` is operator-facing text; `kind` is the
    machine-readable half, so "11 unrouted" can be answered with *why* rather
    than a count. The cache makes the binary pack scan once for a whole store.
    """
    meta = obs.store_by_key().get(model)
    if meta is None:
        return {"kind": "not_in_store",
                "why": (f"model {model!r} is not in LM Studio's model store; LM "
                        "Studio can only serve what it has downloaded")}
    kind = _kind_refusal_reason(meta)
    if kind:
        return {"kind": "not_a_chat_model", "why": kind}
    max_ctx = meta.get("maxContextLength")
    if isinstance(max_ctx, int) and max_ctx and rt.load.context_length > max_ctx:
        # The same rule check-config refuses at startup: a model downloaded after
        # the wrapper started must not quietly be loaded at a context the check
        # would have rejected.
        return {"kind": "context",
                "why": (f"runtime.lmstudio.load.context_length = "
                        f"{rt.load.context_length} exceeds {model!r}'s "
                        f"maxContextLength {max_ctx}; lower it or route the model "
                        "to a backend that can honour it")}
    reason = _arch_refusal_reason(rt, obs, str(meta.get("architecture") or ""),
                                  cache if cache is not None else {})
    if reason is None:
        return None
    return {"kind": "architecture", "why": reason}


def route_refusal(rt: LmsRuntime, backend: Backend, model: str,
                  obs: Observation, cache: dict | None = None) -> str | None:
    """The request-time sentence for `refusal`, phrased as a backend's refusal."""
    ref = refusal(rt, model, obs, cache)
    if ref is None:
        return None
    if ref["kind"] in ("not_a_chat_model", "architecture"):
        return (f"backend {backend.name!r} cannot serve {model!r}: it "
                f"{ref['why']} (docs/LMSTUDIO.md, Discovery and validation)")
    return ref["why"]


def _warn_if_selected_engine_lacks_archs(rt: LmsRuntime, obs: Observation,
                                         known_archs: dict[str, str],
                                         warnings: list[str], cache: dict) -> None:
    """Warn about architectures the selected engine pack never mentions.

    Only advice: another installed pack has it, so an engine change -- not a
    routing change -- is what the operator may want.
    """
    engines = obs.engines or {}
    pack = engines.get("selected") or {}
    if not (rt.packs_dir / f"{pack.get('name')}-{pack.get('version')}").is_dir():
        pack = engines.get("want") or {}
    whitelist, blacklist = set(rt.loadable_archs), set(rt.excluded_archs)
    for m, arch in sorted(known_archs.items()):
        if not arch or arch in blacklist or arch in whitelist:
            continue
        if scan_installed(rt, obs.engine_rows, arch, cache) is not True:
            continue                       # refused already, or nothing to compare
        if scan_pack(rt, pack, arch, cache) is False:
            warnings.append(
                f"model {m!r}: architecture {arch!r} does not appear in engine pack "
                f"{pack.get('name')}@{pack.get('version')}, though another installed "
                "pack has it; the selected engine would fail to load it. Apply the "
                "engine remedy in /wrap/runtime, or route the model elsewhere")


def _validate_loaded(cfg: Config, rt: LmsRuntime, obs: Observation,
                     errors: list[str], warnings: list[str]) -> None:
    ours = {b.identifier for b in cfg.backends if b.kind == "lmstudio"}
    for r in obs.loaded:
        identifier = r.get("identifier")
        if identifier not in ours:
            warnings.append(
                f"model {r.get('modelKey')!r} is loaded outside the wrapper "
                f"(identifier {identifier!r}"
                + (", no ttl: it will never be evicted"
                   if not r.get("ttlMs") else "")
                + ")")
            continue
        ttl = r.get("ttlMs")
        if not ttl:
            errors.append(f"backend {identifier!r}: resident model "
                          f"{r.get('modelKey')!r} has no ttl, so it will not sleep "
                          "when the wrapper is not running")
        elif r.get("queued"):
            warnings.append(f"backend {identifier!r}: {r['queued']} request(s) "
                            "queued; eviction is blocked by design")
