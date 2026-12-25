"""Core: config, backend lifecycle, proxy, metrics, management API.

Stdlib only. See docs/DESIGN.md for the decisions this implements.
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import threading
import time
import tomllib
import urllib.parse
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import command, discovery, lmstudio

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate",
              "proxy-authorization", "te", "trailer", "transfer-encoding",
              "upgrade", "host", "content-length"}

KIND_SERVICE = "service"
KIND_COMMAND = "command"
KIND_LMSTUDIO = "lmstudio"
KINDS = {KIND_SERVICE, KIND_COMMAND, KIND_LMSTUDIO}
# The wrapper owns the process for these; an lmstudio backend's process belongs
# to LM Studio's supervisor, so it is observed and proxied but never started,
# stopped or reaped here (docs/LMSTUDIO.md).
MANAGED_KINDS = {KIND_SERVICE, KIND_COMMAND}
LMSTUDIO_HEALTH = "/api/v0/models"


class ConfigError(ValueError):
    pass


@dataclass
class Backend:
    name: str
    base_url: str
    service_name: str | None = None
    command: list[str] | None = None
    health_path: str = "/health"
    idle_timeout_s: float = 900.0
    start_timeout_s: float = 180.0
    models: list[str] = field(default_factory=list)
    default: bool = False
    kind: str = KIND_COMMAND
    # Discovery (docs/DISCOVERY_PROXY.md): the namespace this backend's public
    # model IDs carry, and how its catalog reaches GET /v1/models. `namespace`
    # defaults to `name`; a separate key exists so a namespace may be chosen
    # without renaming the backend that lifecycle calls and /b/<name>/ uses.
    namespace: str = ""
    discovery: str = "auto"               # auto | api | configured | off
    discovery_path: str = "/v1/models"    # the backend's own model-list endpoint
    discovery_start_backend: bool = False # may discovery wake this backend?
    # lmstudio backends (docs/LMSTUDIO.md): desired state, not process control.
    resident: str = lmstudio.RESIDENT_AUTO
    identifier: str = ""
    drain_timeout_s: float = 30.0
    server_idle_timeout_s: float = 1800.0
    allow_foreign_resident: bool = False

    # runtime state
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    in_flight: int = 0
    last_activity: float = 0.0
    started_by_us: bool = False
    process: subprocess.Popen | None = field(default=None, repr=False)
    last_error: str | None = None
    requests: int = 0

    def __post_init__(self):
        # A backend always has a namespace: omitting the key means "the same word
        # the operator already uses for this backend", not "no namespace".
        if not self.namespace:
            self.namespace = self.name

    @property
    def parsed(self):
        return urllib.parse.urlparse(self.base_url)

    @property
    def managed(self) -> bool:
        """False when some other supervisor owns this backend's lifecycle."""
        return self.kind in MANAGED_KINDS


@dataclass
class Config:
    listen_host: str = "0.0.0.0"
    listen_port: int = 8090
    log_path: str = "local-ai-wrap.jsonl"
    admin_auth: bool = False
    admin_token: str | None = None
    backends: list[Backend] = field(default_factory=list)
    lmstudio: lmstudio.LmsRuntime | None = None
    discovery: discovery.DiscoverySettings = field(default_factory=discovery.DiscoverySettings)

    @property
    def admin_required(self) -> bool:
        """Management auth is opt-in (admin_auth) and needs a token to mean anything.

        Off by default: on a trusted LAN a shared secret is marginal gain, and
        distributing it is the hard part. Flip admin_auth = true to enforce.
        """
        return bool(self.admin_auth and self.admin_token)

    def warnings(self) -> list[str]:
        out = []
        if not self.admin_required and self.listen_host not in (
                "127.0.0.1", "::1", "localhost"):
            out.append(
                f"management API /wrap/* is unauthenticated on "
                f"{self.listen_host}:{self.listen_port}: anyone who can reach "
                f"it can start/stop backends. Set admin_auth = true with an "
                f"admin_token, or bind listen_host to loopback.")
        return out

    def backend_for_model(self, model: str | None) -> Backend:
        if model:
            for b in self.backends:
                if model in b.models:
                    return b
        for b in self.backends:
            if b.default:
                return b
        return self.backends[0]

    def backend_named(self, name: str) -> Backend | None:
        return next((b for b in self.backends if b.name == name), None)


_BACKEND_KEYS = {"name", "base_url", "service_name", "command", "health_path",
                 "idle_timeout_s", "start_timeout_s", "models", "default",
                 "kind", "resident", "identifier", "drain_timeout_s",
                 "server_idle_timeout_s", "allow_foreign_resident",
                 "namespace", "discovery", "discovery_path",
                 "discovery_start_backend",
                 "group", "exclusive", "estimate", "model_load"}
_TOP_KEYS = {"listen_host", "listen_port", "log_path", "admin_auth",
             "admin_token", "backends", "runtime", "discovery"}
# Only these keys may appear on an lmstudio backend in this build: a key is
# accepted only when this build actually reads it, so a config copied out of
# the design doc fails at check-config instead of silently doing nothing.
# Which keys belong to which kind, in both directions: a service backend may
# not ask to be resident, and an lmstudio backend may not ask to be a process.
# Silently ignoring the wrong key is how a config ends up meaning something
# other than what it says.
_PROCESS_KEYS = {"service_name", "command"}
_LMSTUDIO_KEYS = {"resident", "identifier", "drain_timeout_s",
                  "server_idle_timeout_s", "allow_foreign_resident"}
# Per-backend discovery syntax that describes *how* to probe a native endpoint.
# An lmstudio backend has no such endpoint to configure and may not be woken for a
# list, so both keys are refused -- each in its own voice, because the two reasons
# are unrelated: one is that a second catalog selector would give two answers to
# one question, the other that discovery must never start LM Studio's server.
# (docs/DISCOVERY_PROXY.md, "Backend discovery adapters")
_DISCOVERY_REFUSALS = {
    "discovery_path": (
        'discovery_path chooses a native model-list endpoint, and a kind = "lmstudio" '
        "backend has none to choose. Its catalog authority is "
        "runtime.lmstudio.catalog_source (auto | api | cli) and discovery reuses that "
        "observation, so a third LM Studio catalog path is never created -- in "
        "particular not LM Studio's own GET /v1/models, which lists resident models "
        "only and would hide every cold model in the store"),
    "discovery_start_backend": (
        'discovery_start_backend is refused on a kind = "lmstudio" backend: '
        "discovery may not start LM Studio's REST server, let alone its supervisor "
        "(docs/LMSTUDIO.md, Supervisor modes). The store is still listable while the "
        "server is down, through lms ls --json"),
}
# Named in the design contract but not read yet: refused, not ignored, and the
# message says which phase acts on them.
_FUTURE_BACKEND_KEYS = {"group", "exclusive", "estimate", "model_load"}


def load_config(path: str | Path) -> Config:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise ConfigError(f"unknown top-level keys: {sorted(unknown)}")
    cfg = Config(
        listen_host=raw.get("listen_host", "0.0.0.0"),
        listen_port=int(raw.get("listen_port", 8090)),
        log_path=raw.get("log_path", "local-ai-wrap.jsonl"),
        admin_auth=bool(raw.get("admin_auth", False)),
        admin_token=(raw.get("admin_token") or "").strip() or None,
    )
    if cfg.admin_auth and not cfg.admin_token:
        raise ConfigError("admin_auth = true requires a non-empty admin_token")
    if cfg.admin_token and not cfg.admin_auth:
        raise ConfigError(
            "admin_token is set but admin_auth = false: the token would be "
            "ignored and /wrap/* left open. Set admin_auth = true to enforce "
            "it, or remove admin_token.")
    table = (raw.get("runtime") or {}).get("lmstudio")
    if raw.get("runtime") is not None and not isinstance(raw["runtime"], dict):
        raise ConfigError("[runtime] must be a table containing lmstudio")
    if table is not None:
        try:
            cfg.lmstudio = lmstudio.runtime_from_config(table)
        except ValueError as e:
            raise ConfigError(str(e)) from None
    disc_table = raw.get("discovery")
    if disc_table is not None:
        try:
            cfg.discovery = discovery.settings_from_config(disc_table)
        except ValueError as e:
            raise ConfigError(str(e)) from None
    entries = raw.get("backends") or []
    if not entries:
        raise ConfigError("config must define at least one [[backends]] entry")
    seen = set()
    claimed: dict[str, str] = {}
    for e in entries:
        unknown = set(e) - _BACKEND_KEYS
        if unknown:
            raise ConfigError(f"backend {e.get('name')!r}: unknown keys {sorted(unknown)}")
        if not e.get("name") or not e.get("base_url"):
            raise ConfigError("each backend needs name and base_url")
        if e["name"] in seen:
            raise ConfigError(f"duplicate backend name {e['name']!r}")
        seen.add(e["name"])
        kind = _resolve_kind(e)
        if kind == KIND_LMSTUDIO:
            forbidden = sorted(set(e) & _PROCESS_KEYS)
            if forbidden:
                raise ConfigError(
                    f"backend {e['name']!r}: kind = \"lmstudio\" backends are not "
                    f"processes the wrapper owns, so {forbidden} are not allowed")
            for key in sorted(_DISCOVERY_REFUSALS):
                if key in e:
                    raise ConfigError(f"backend {e['name']!r}: "
                                      + _DISCOVERY_REFUSALS[key])
        else:
            if bool(e.get("service_name")) == bool(e.get("command")):
                raise ConfigError(
                    f"backend {e['name']!r}: exactly one of service_name/command "
                    "required (or kind = \"lmstudio\")")
            forbidden = sorted(set(e) & _LMSTUDIO_KEYS)
            if forbidden:
                raise ConfigError(
                    f"backend {e['name']!r}: {forbidden} describe residency, which "
                    "only kind = \"lmstudio\" backends have; a service or command "
                    "backend is started and stopped as a whole")
        deferred = sorted(set(e) & _FUTURE_BACKEND_KEYS)
        if deferred:
            raise ConfigError(
                f"backend {e['name']!r}: not implemented by this build: {deferred} "
                "(admission groups arrive with docs/LMSTUDIO.md phase 4; "
                "model_load -- backend-native per-model load overrides -- is an open "
                "config schema in docs/DISCOVERY_PROXY.md and is deliberately not "
                "invented early; remove them or wait for that phase)")
        health_path = e.get("health_path")
        if health_path is None:
            health_path = LMSTUDIO_HEALTH if kind == KIND_LMSTUDIO else "/health"
        # A missing namespace key means the backend's own name, which is the
        # least-surprising namespace and the one the operator already types into
        # /b/<name>/. An *explicit* empty is a different thing: a typo, not an
        # omission, and silently naming it after the backend is how a config ends
        # up meaning something other than what it says. Validated here rather than
        # at request time, so an unusable namespace is a config error.
        named = e["namespace"] if "namespace" in e else e["name"]
        try:
            namespace = discovery.valid_namespace(named, e["name"])
        except ValueError as bad:
            raise ConfigError(str(bad)) from None
        mode = _resolve_discovery_mode(e, kind)
        backend = Backend(
            name=e["name"], base_url=e["base_url"].rstrip("/"),
            service_name=e.get("service_name"), command=e.get("command"),
            health_path=health_path,
            idle_timeout_s=float(e.get("idle_timeout_s", 900)),
            start_timeout_s=float(e.get("start_timeout_s", 180)),
            models=list(e.get("models", [])), default=bool(e.get("default", False)),
            kind=kind,
            namespace=namespace, discovery=mode,
            discovery_path=_resolve_discovery_path(e),
            discovery_start_backend=_resolve_discovery_start(e, mode),
            resident=str(e.get("resident", lmstudio.RESIDENT_AUTO)),
            identifier=str(e.get("identifier") or f"wrap-{e['name']}"),
            drain_timeout_s=float(e.get("drain_timeout_s", 30.0)),
            server_idle_timeout_s=float(e.get("server_idle_timeout_s", 1800.0)),
            allow_foreign_resident=bool(e.get("allow_foreign_resident", False)),
        )
        if backend.drain_timeout_s < 0 or backend.server_idle_timeout_s < 0:
            raise ConfigError(
                f"backend {backend.name!r}: drain_timeout_s and "
                "server_idle_timeout_s must be >= 0 (0 means: do not wait / "
                "never stop the server)")
        for model in backend.models:
            if model in claimed:
                # Not cosmetic: two backends claiming one model is the
                # double-start bug in config form, and routing would silently
                # prefer the first.
                raise ConfigError(
                    f"model {model!r} is claimed by backends {claimed[model]!r} "
                    f"and {backend.name!r}; one model, one owner")
            claimed[model] = backend.name
        cfg.backends.append(backend)
    if len(cfg.backends) > 1 and not any(b.default for b in cfg.backends):
        raise ConfigError("multiple backends: mark one default = true")
    if sum(b.default for b in cfg.backends) > 1:
        raise ConfigError("only one backend may be default")
    _validate_namespaces(cfg)
    return cfg


def _resolve_kind(e: dict) -> str:
    """kind is inferred from the keys present, so existing configs are unchanged."""
    explicit = e.get("kind")
    if explicit is not None:
        if explicit not in KINDS:
            raise ConfigError(f"backend {e['name']!r}: kind = {explicit!r} must be "
                              f"one of {sorted(KINDS)}")
        return str(explicit)
    if e.get("service_name"):
        return KIND_SERVICE
    if e.get("command"):
        return KIND_COMMAND
    raise ConfigError(
        f"backend {e['name']!r}: exactly one of service_name/command required "
        '(or kind = "lmstudio")')


def _resolve_discovery_mode(e: dict, kind: str) -> str:
    """`discovery` as a mode this kind can honour, or a ConfigError naming the reason.

    The vocabulary is per-kind on purpose: `api` means "trust only my native
    model-list endpoint" for a service or command backend, and for LM Studio it
    would be a second selector for a catalog `runtime.lmstudio.catalog_source`
    already owns -- so it is refused rather than quietly mapped onto something.
    """
    mode = str(e.get("discovery", "auto"))
    allowed = (discovery.MODES_LMSTUDIO if kind == KIND_LMSTUDIO
               else discovery.MODES_MANAGED)
    if mode in allowed:
        return mode
    if kind == KIND_LMSTUDIO and mode == "api":
        raise ConfigError(
            f"backend {e['name']!r}: discovery = \"api\" is not a thing to choose for "
            "a kind = \"lmstudio\" backend. Its catalog authority is "
            "runtime.lmstudio.catalog_source (auto | api | cli) and discovery reuses "
            "that observation, so a third LM Studio catalog path is never created")
    raise ConfigError(f"backend {e['name']!r}: discovery = {mode!r} must be one of "
                      f"{list(allowed)}")


def _resolve_discovery_path(e: dict) -> str:
    """The backend's native model-list path, validated as a path.

    Only a path: an absolute URL here would point discovery at a different service
    than the one this backend's `base_url`, health checks and proxy all use, and
    the two would drift apart the first time the backend moved ports.
    """
    path = str(e.get("discovery_path", "/v1/models"))
    if (not path.startswith("/") or path.startswith("//")
            or "?" in path or "#" in path or "://" in path):
        raise ConfigError(
            f"backend {e['name']!r}: discovery_path {path!r} must be a single path "
            'beginning with one "/" (no query, no authority: the host comes from '
            "base_url)")
    return path


def _resolve_discovery_start(e: dict, mode: str) -> bool:
    """Whether discovery may wake this backend, refused where it would mean nothing.

    Only managed kinds reach this: the kind = "lmstudio" refusal happens with the
    key's presence in `load_config`, since the key means nothing on that kind even
    when set to false. What is left is the one combination that is *self*-defeating:
    asking to be started for a catalog this mode never probes.
    """
    value = bool(e.get("discovery_start_backend", False))
    if not value:
        return False
    if mode in ("off", "configured"):
        raise ConfigError(
            f"backend {e['name']!r}: discovery_start_backend = true with discovery = "
            f"{mode!r} starts a backend for a catalog that will not be probed; set "
            'discovery = "auto" or "api", or drop discovery_start_backend')
    return True


def _validate_namespaces(cfg: Config) -> None:
    """Namespaces must be unambiguous before a single request arrives.

    Three rules, all fatal, all cheap:
    - no two backends reachable under names differing only by case, because a
      client would have no way to tell which one it reached;
    - no static alias that looks namespaced. `models = ["lmstudio/qwen3"]` is both
      a declared route to native `lmstudio/qwen3` and the public ID of a different
      native ID (`qwen3`) on that backend, and whichever way it resolved, one of
      the two meanings would be silent. Aliases may not override a namespaced ID
      at all, so the config says so first;
    - the same alias twice is already refused above: one model, one owner.
    """
    lowercased: dict[str, str] = {}
    for b in cfg.backends:
        key = b.namespace.lower()
        owner = lowercased.get(key)
        if owner is not None and owner != b.name:
            raise ConfigError(
                f"backend {b.name!r}: namespace {b.namespace!r} collides with backend "
                f"{owner!r}; a public ID must identify exactly one backend")
        lowercased[key] = b.name
    namespaces = {b.namespace for b in cfg.backends}
    for b in cfg.backends:
        for model in b.models:
            head = discovery.namespace_of(model)
            if head is None or head not in namespaces:
                continue
            raise ConfigError(
                f"backend {b.name!r}: models entry {model!r} begins with the "
                f"namespace {head!r}, so it is both a declared route and a namespaced "
                "public ID. Declare the backend-native ID without the prefix "
                f"({model.split('/', 1)[1]!r}) and let discovery publish the "
                "namespaced form")


# --- memory pressure -------------------------------------------------------

def memory_pressure() -> dict:
    out = {"ram_available_mb": None, "ram_total_mb": None,
           "commit_used_mb": None, "vram_used_mb": None, "vram_total_mb": None}
    if os.name == "nt":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS(); ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            out["ram_total_mb"] = ms.ullTotalPhys // 1048576
            out["ram_available_mb"] = ms.ullAvailPhys // 1048576
            out["commit_used_mb"] = (ms.ullTotalPageFile - ms.ullAvailPageFile) // 1048576
        except Exception:
            pass
    else:
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, v = line.partition(":")
                info[k.strip()] = int(v.split()[0]) // 1024
            out["ram_total_mb"] = info.get("MemTotal")
            out["ram_available_mb"] = info.get("MemAvailable")
        except Exception:
            pass
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            used, total = r.stdout.strip().splitlines()[0].split(",")
            out["vram_used_mb"], out["vram_total_mb"] = int(used), int(total)
    except Exception:
        pass
    return out


# --- backend lifecycle -----------------------------------------------------

def _sc(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sc.exe", *args], capture_output=True, text=True, timeout=60)


def service_state(name: str) -> str:
    if os.name != "nt":
        return "unknown"
    r = _sc("query", name)
    for state in ("RUNNING", "STOPPED", "START_PENDING", "STOP_PENDING", "PAUSED"):
        if state in r.stdout:
            return state.lower()
    return "unknown"


def backend_healthy(b: Backend, timeout: float = 2.0) -> bool:
    p = b.parsed
    try:
        conn = http.client.HTTPConnection(p.hostname, p.port or 80, timeout=timeout)
        conn.request("GET", b.health_path)
        resp = conn.getresponse(); resp.read(); conn.close()
        return resp.status < 500
    except OSError:
        return False


def ensure_started(b: Backend) -> None:
    """Start backend if needed and wait for health. Raises RuntimeError."""
    if not b.managed:
        raise RuntimeError(
            f"backend {b.name}: kind = {b.kind!r} is owned by LM Studio's "
            "supervisor; this build observes and proxies it but never starts it "
            "(docs/LMSTUDIO.md phase 1)")
    with b.lock:
        if backend_healthy(b):
            b.last_activity = time.time()
            return
        if b.service_name:
            state = service_state(b.service_name)
            if state not in ("running", "stopped"):
                raise RuntimeError(f"backend {b.name}: cannot start service in state {state}")
            if state == "stopped":
                r = _sc("start", b.service_name)
                if r.returncode not in (0, 1056):  # 1056 = already running
                    raise RuntimeError(
                        f"sc start {b.service_name} failed rc={r.returncode}: "
                        f"{(r.stdout + r.stderr).strip()[:300]}")
                if r.returncode == 0:
                    b.started_by_us = True
        else:
            if b.process is None or b.process.poll() is not None:
                if not b.command:
                    raise RuntimeError(f"backend {b.name}: no command configured")
                b.process = command.start(b.command)
                b.started_by_us = True
        deadline = time.time() + b.start_timeout_s
        while time.time() < deadline:
            if backend_healthy(b):
                b.last_activity = time.time(); b.last_error = None
                return
            if b.process is not None and b.process.poll() is not None:
                b.last_error = f"command exited with code {b.process.returncode} before readiness"
                raise RuntimeError(f"backend {b.name}: {b.last_error}")
            time.sleep(0.5)
        b.last_error = f"health {b.health_path} not ok within {b.start_timeout_s}s"
        raise RuntimeError(f"backend {b.name}: {b.last_error}")


def ensure_available(b: Backend, driver=None) -> None:
    """Reach an answerable state, or raise RuntimeError naming the stage.

    Managed backends are started here. An lmstudio backend's REST server is
    started only when the wrapper owns it (runtime.lmstudio.server_ownership);
    with "never", or with no [runtime.lmstudio] table at all, phase 1's
    behaviour stands -- check it, name the reason, never start it.

    Residency is deliberately a separate step (Wrap.ensure_resident): admission
    has to be able to refuse a doomed model before anything expensive starts.
    """
    if b.managed:
        ensure_started(b)
        return
    if driver is None or driver.rt.server_ownership == "never":
        if not backend_healthy(b):
            who = ('runtime.lmstudio.server_ownership = "never" says the operator '
                   "starts it" if driver is not None else
                   "no [runtime.lmstudio] table means the wrapper never starts it")
            raise RuntimeError(
                f"backend {b.name}: LM Studio's REST server is not answering "
                f"{b.health_path} on {b.base_url}; {who}")
        b.last_activity = time.time()
        return
    with b.lock:
        if backend_healthy(b):
            b.last_activity = time.time()
            return
        try:
            driver.server_up()
        except lmstudio.LmsError as e:
            b.last_error = str(e)
            raise RuntimeError(f"backend {b.name}: {e}") from None
        deadline = time.time() + b.start_timeout_s
        while time.time() < deadline:
            if backend_healthy(b):
                b.last_error = None
                b.last_activity = time.time()
                return
            time.sleep(0.5)
        b.last_error = (f"LM Studio's REST server did not answer {b.health_path} "
                        f"within {b.start_timeout_s}s of `lms server start`")
        raise RuntimeError(f"backend {b.name}: {b.last_error}")


def stop_backend(b: Backend) -> None:
    if not b.managed:
        raise RuntimeError(
            f"backend {b.name}: kind = {b.kind!r} is owned by LM Studio's "
            "supervisor; the wrapper does not stop what it did not start "
            "(docs/LMSTUDIO.md)")
    with b.lock:
        if b.service_name:
            r = _sc("stop", b.service_name)
            if r.returncode not in (0, 1062):  # 1062 = not running
                raise RuntimeError(
                    f"sc stop {b.service_name} failed rc={r.returncode}: "
                    f"{(r.stdout + r.stderr).strip()[:300]}")
        elif b.process and b.process.poll() is None:
            b.process.terminate()
            try:
                b.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                b.process.kill()
            b.process = None
        b.started_by_us = False


def backend_state(b: Backend) -> dict:
    if b.managed:
        service_state_value = (service_state(b.service_name) if b.service_name else
                               ("running" if b.process and b.process.poll() is None
                                else "stopped"))
    else:
        # No process of ours: LM Studio's supervisor decides, and /wrap/runtime
        # is where that truth is reported.
        service_state_value = None
    return {
        "name": b.name, "base_url": b.base_url, "kind": b.kind,
        "managed": b.managed,
        "service_name": b.service_name,
        "service_state": service_state_value,
        "healthy": backend_healthy(b, timeout=1.0),
        "in_flight": b.in_flight, "requests": b.requests,
        "idle_timeout_s": b.idle_timeout_s,
        "idle_for_s": round(time.time() - b.last_activity, 1) if b.last_activity else None,
        "last_error": b.last_error, "models": b.models, "default": b.default,
        "resident": b.resident if b.kind == KIND_LMSTUDIO else None,
        "identifier": b.identifier if b.kind == KIND_LMSTUDIO else None,
    }


# --- metrics ---------------------------------------------------------------

class MetricsLog:
    def __init__(self, path: str):
        self.path = Path(path)
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self.lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)


def extract_metrics(payload: bytes) -> dict:
    """Pull usage/timings from a JSON body or the tail of an SSE stream."""
    out = {"prompt_tokens": None, "completion_tokens": None,
           "pp_tok_s": None, "tg_tok_s": None, "draft_acceptance": None}
    objs = []
    text = payload.decode("utf-8", "replace")
    try:
        objs.append(json.loads(text))
    except ValueError:
        for line in text.splitlines():
            if line.startswith("data:") and "[DONE]" not in line:
                try:
                    objs.append(json.loads(line[5:].strip()))
                except ValueError:
                    pass
    for o in objs:
        if not isinstance(o, dict):
            continue
        usage = o.get("usage") or {}
        if usage.get("prompt_tokens") is not None:
            out["prompt_tokens"] = usage["prompt_tokens"]
        if usage.get("completion_tokens") is not None:
            out["completion_tokens"] = usage["completion_tokens"]
        t = o.get("timings") or {}
        if t.get("prompt_per_second") is not None:
            out["pp_tok_s"] = round(t["prompt_per_second"], 2)
        if t.get("predicted_per_second") is not None:
            out["tg_tok_s"] = round(t["predicted_per_second"], 2)
        drafted, accepted = t.get("draft_n"), t.get("draft_n_accepted")
        if drafted:
            out["draft_acceptance"] = round(accepted / drafted, 4)
    return out


# --- HTTP server -----------------------------------------------------------

class Wrap:
    def __init__(self, cfg: Config, reaper_interval_s: float = 10.0,
                 lms: lmstudio.LmsClient | None = None,
                 snapshot_ttl_s: float = 2.0, policy_ttl_s: float = 20.0,
                 driver: lmstudio.LmStudioDriver | None = None,
                 discovery_service: discovery.DiscoveryService | None = None):
        self.cfg = cfg
        self.log = MetricsLog(cfg.log_path)
        self.started_at = time.time()
        self.reaper_interval_s = reaper_interval_s
        self.snapshot_ttl_s = snapshot_ttl_s
        self.policy_ttl_s = policy_ttl_s
        self._reaper_stop = threading.Event()
        self._lms = lms
        self._driver = driver
        self._discovery = discovery_service
        self._snapshot: lmstudio.Observation | None = None
        self._snapshot_at = 0.0
        self._snapshot_lock = threading.Lock()
        self._admission_lock = threading.RLock()
        self._discovery_lock = threading.Lock()
        self._seed_lock = threading.Lock()
        self._active_models: dict[str, str | None] = {}
        # backend name -> (modelKey, when the reaper first saw it). Only use is
        # honest log events: a model disappearing without an unload of ours is
        # the TTL firing, and an operator should see that in the log.
        self._resident_seen: dict[str, tuple[str, float]] = {}

    # -- consumer discovery (docs/DISCOVERY_PROXY.md)
    @property
    def discovery(self) -> discovery.DiscoveryService:
        """The live index and the resolver, in one object.

        Built on first use, and injectable, so a Wrap that only proxies (or a test
        that only checks passthrough) never probes anything. The LM Studio rows come
        from the same cached observation /wrap/models reads: one catalog path per
        backend kind, so the operator readout and the consumer list cannot disagree
        about what the store holds.
        """
        with self._discovery_lock:
            if self._discovery is None:
                self._discovery = discovery.DiscoveryService(
                    self.cfg, self.cfg.discovery, start=self.start_managed,
                    lmstudio_observe=lambda: self.lmstudio_snapshot(
                        ttl=self.cfg.discovery.ttl_s),
                    log=self.log)
            return self._discovery

    def model_index(self, refresh: bool = False) -> discovery.ModelIndex:
        return self.discovery.index(refresh)

    def _assert_exclusive(self, target: Backend, model: str | None = None) -> None:
        """Refuse a second configured engine or a switch during a request."""
        for b in self.cfg.backends:
            if b.name == target.name:
                continue
            if b.in_flight:
                raise RuntimeError(f"backend {b.name!r} has an in-flight request")
            if not b.managed:
                continue
            if b.process is not None and b.process.poll() is None:
                raise RuntimeError(f"backend {b.name!r} is running")
            if b.service_name:
                state = service_state(b.service_name)
                if state != "stopped":
                    raise RuntimeError(f"backend {b.name!r} service is {state}")
            elif backend_healthy(b, timeout=1.0):
                raise RuntimeError(f"backend {b.name!r} is running")

        if target.in_flight and target.kind == KIND_LMSTUDIO:
            current = self._active_models.get(target.name)
            if model != current:
                raise RuntimeError(
                    f"backend {target.name!r} is serving {current!r}; "
                    f"cannot switch to {model!r} until it finishes")

        lm_backends = [b for b in self.cfg.backends if b.kind == KIND_LMSTUDIO]
        if not lm_backends:
            return
        client = self.lmstudio_client()
        if client is None:
            raise RuntimeError("cannot check LM Studio residency: runtime is not configured")
        try:
            status = client.daemon_status()
            if status.get("status") == "not-running":
                return
            if status.get("status") != "running":
                raise RuntimeError("cannot determine LM Studio supervisor state")
            rows = client.ps()
        except lmstudio.LmsError as e:
            raise RuntimeError(f"cannot check LM Studio residency: {e}") from e
        allowed = target.identifier if target.kind == KIND_LMSTUDIO else None
        foreign = [r for r in rows if not allowed or r.get("identifier") != allowed]
        if foreign:
            raise RuntimeError("another LM Studio model is resident; refusing a second engine")

    def start_managed(self, b: Backend) -> None:
        with self._admission_lock:
            self._assert_exclusive(b)
            ensure_started(b)

    def discover_all(self, backend: Backend | None = None) -> dict:
        """Explicitly enumerate the selected backend or all, one at a time."""
        if not self._seed_lock.acquire(blocking=False):
            return {"backends": [], "success": False,
                    "error": "discovery is already in progress"}
        try:
            return self._discover_all([backend] if backend else self.cfg.backends)
        finally:
            self._seed_lock.release()

    def _discover_all(self, backends: list[Backend]) -> dict:
        service = self.discovery
        if not service.settings.cache_persist:
            return {"backends": [], "success": False,
                    "error": "persistent discovery cache is disabled"}
        results = []
        blocked = None
        for b in backends:
            started = False
            reserved = False
            driver = None
            error = blocked
            catalog = None
            try:
                if error:
                    raise RuntimeError(error)
                if b.discovery not in ("configured", "off"):
                    with self._admission_lock:
                        self._assert_exclusive(b)
                        if b.managed:
                            was_owned = b.started_by_us
                            try:
                                ensure_started(b)
                            finally:
                                started = b.started_by_us and not was_owned
                        else:
                            driver = self.lmstudio_driver()
                            previously_owned = bool(driver and driver.server_started_by_us)
                            try:
                                self.ensure_available(b)
                            finally:
                                started = bool(driver and driver.server_started_by_us
                                               and not previously_owned)
                            self.lmstudio_snapshot(refresh=True)
                        b.in_flight += 1
                        reserved = True
                catalog = service.catalog(b, refresh=True, allow_start=False)
                catalog = replace(catalog, started_for_discovery=started)
            except RuntimeError as e:
                error = str(e)
            finally:
                with self._admission_lock:
                    if reserved:
                        b.in_flight -= 1
                    if started and b.in_flight:
                        blocked = (f"backend {b.name!r} is in use; "
                                   "discovery left it running")
                        error = f"{error}; {blocked}" if error else blocked
                    elif started:
                        try:
                            if b.managed:
                                stop_backend(b)
                                if b.service_name:
                                    deadline = time.monotonic() + b.start_timeout_s
                                    while service_state(b.service_name) != "stopped":
                                        if time.monotonic() >= deadline:
                                            raise RuntimeError(
                                                f"backend {b.name!r} did not stop in time")
                                        time.sleep(0.5)
                            elif driver is not None:
                                client = self.lmstudio_client()
                                if client is None or client.ps():
                                    raise RuntimeError(
                                        "LM Studio residency changed; leaving server running")
                                if not driver.server_down():
                                    raise RuntimeError(
                                        "LM Studio server ownership was lost; leaving it running")
                        except RuntimeError as e:
                            blocked = f"discovery cleanup failed for {b.name!r}: {e}"
                            error = f"{error}; {blocked}" if error else blocked
            row = {"backend": b.name, "started": started,
                   "provenance": catalog.provenance if catalog else "failed",
                   "count": len(catalog.models) if catalog else 0,
                   "error": error or (catalog.error if catalog else None)}
            results.append(row)
            self.log.write({"ts": time.time(), "event": "discovery_seed", **row})
        return {"backends": results, "cache_warning": service.cache_warning,
                "cache_write_error": service.cache_write_error,
                "success": service.cache_write_error is None and all(
                    not row["error"] and row["provenance"] == discovery.LIVE
                    for b, row in zip(backends, results, strict=True)
                    if b.discovery not in ("configured", "off"))}

    # -- LM Studio observation (read-only; None when not configured)
    def lmstudio_client(self) -> lmstudio.LmsClient | None:
        if self.cfg.lmstudio is None:
            return None
        if self._lms is None:
            self._lms = lmstudio.LmsClient(self.cfg.lmstudio)
        return self._lms

    def lmstudio_driver(self) -> lmstudio.LmStudioDriver | None:
        """The write side, sharing the one client so probes stay single-sourced.

        None when there is no [runtime.lmstudio] table: then lmstudio backends
        are proxied and observed only, which is exactly phase 1's behaviour and
        what a config that never asked for the driver should keep doing.
        """
        if self._driver is not None:
            return self._driver          # injected (tests, or a caller's own driver)
        if self.cfg.lmstudio is None:
            return None
        self._driver = lmstudio.LmStudioDriver(self.cfg.lmstudio,
                                               client=self.lmstudio_client())
        return self._driver

    def lmstudio_snapshot(self, refresh: bool = False,
                          ttl: float | None = None) -> lmstudio.Observation | None:
        """One cached snapshot per snapshot_ttl_s.

        Discovery means spawning `lms`; a dashboard polling /wrap/models must
        not turn each poll into four subprocesses. A probe failure is data, not
        an exception -- the proxy keeps serving the other backends.

        The admission check asks for a longer ttl than the readout: refusing a
        request on stale facts is fine at 20 s, and re-probing every two seconds
        under load would be the wrapper's own version of a stampede.
        """
        rt = self.cfg.lmstudio
        if rt is None:
            return None
        window = self.snapshot_ttl_s if ttl is None else ttl
        now = time.time()
        with self._snapshot_lock:
            if self._snapshot is not None and not refresh and now - self._snapshot_at < window:
                return self._snapshot
            client = self.lmstudio_client()
            try:
                self._snapshot = lmstudio.observe(rt, client)
            except Exception as e:  # a probe failure is data, never a 500
                self._snapshot = lmstudio.Observation(
                    errors=[f"{type(e).__name__}: {e}"])
            self._snapshot_at = now
            return self._snapshot

    def route_refusal(self, b: Backend, model: str | None) -> str | None:
        """Why this request cannot be served, or None to let it through.

        Uses the cached observation only when it is recent enough; the point is
        to name a doomed load before the client waits for it, not to make every
        request pay for a probe.
        """
        rt = self.cfg.lmstudio
        if rt is None or b.kind != KIND_LMSTUDIO or not model:
            return None
        obs = self.lmstudio_snapshot(ttl=self.policy_ttl_s)
        if obs is None or not obs.probed:
            return None      # cannot tell is not a reason to refuse
        return lmstudio.route_refusal(rt, b, model, obs)

    def ensure_available(self, b: Backend) -> None:
        """The module helper, with the driver attached when there is one."""
        ensure_available(b, None if b.managed else self.lmstudio_driver())

    def ensure_resident(self, b: Backend, model: str | None) -> None:
        """Load what this request needs, if it is not already resident.

        Only the resident *desired state* is decided here; the rules about what
        may be loaded at all were already answered by route_refusal. Raises
        RuntimeError (LmsError is one) naming why LM Studio cannot do it.
        """
        if b.managed:
            return
        rt = self.cfg.lmstudio
        driver = self.lmstudio_driver()
        if rt is None or driver is None:
            return
        if b.resident != lmstudio.RESIDENT_AUTO:
            # A pinned resident is a promise about which model is warm. Serving
            # something else from it would be a silent load, so refuse instead.
            if model and model != b.resident:
                raise RuntimeError(
                    f"backend {b.name}: resident = {b.resident!r} pins one model, "
                    f"so {model!r} cannot be served by it; use resident = \"auto\" "
                    "to let the last requested model be the resident one")
            desired = b.resident
        else:
            desired = model
        if not desired:
            return       # nothing named to route on; serve whatever is warm
        result = driver.ensure_resident(
            b.identifier, desired,
            # Admission above also refuses foreign residents, regardless of
            # the lower-level driver's allow_foreign setting.
            ttl_s=(b.idle_timeout_s if b.idle_timeout_s > 0 else None),
            context_length=rt.load.context_length, gpu=rt.load.gpu,
            parallel=rt.load.parallel,
            allow_foreign=b.allow_foreign_resident,
            timeout_s=b.start_timeout_s)
        b.last_activity = time.time()
        if result["action"] != "kept":
            self.log.write({"ts": time.time(), "event": "resident",
                            "backend": b.name, "model": desired,
                            "action": result["action"]})

    def reaper(self):
        while not self._reaper_stop.wait(self.reaper_interval_s):
            now = time.time()
            with self._admission_lock:
                for b in self.cfg.backends:
                    if not b.managed:
                        continue   # LM Studio owns that lifecycle; see _reap_lmstudio
                    if (b.idle_timeout_s > 0 and b.in_flight == 0
                            and b.last_activity
                            and now - b.last_activity > b.idle_timeout_s
                            and backend_healthy(b, timeout=1.0)):
                        try:
                            stop_backend(b)
                        except RuntimeError as e:
                            self.log.write({"ts": now, "event": "idle_stop_failed",
                                            "backend": b.name, "error": str(e)})
                        else:
                            self.log.write({"ts": now, "event": "idle_stop",
                                            "backend": b.name})
                self._reap_lmstudio(now)

    def _reap_lmstudio(self, now: float) -> None:
        """Sleep contract, second layer (docs/LMSTUDIO.md, Sleep).

        `--ttl` is the primary: LM Studio evicts correctly and survives this
        process dying. This is the backstop for what TTL cannot cover -- a model
        we loaded with a TTL that was mis-set, or one left resident by a request
        that never finished. It only ever unloads our own identifiers: a model
        the operator loaded by hand stays LM Studio's, exactly like the REST
        server. `lms ps` is read once per tick for all lmstudio backends, and a
        probe failure is simply a tick in which nothing is known.
        """
        backends = [b for b in self.cfg.backends if not b.managed]
        driver = self.lmstudio_driver() if backends else None
        if driver is None:
            return
        try:
            rows = driver.client.ps()
        except lmstudio.LmsError:
            return
        for b in backends:
            row = next((r for r in rows if r.get("identifier") == b.identifier), None)
            seen = self._resident_seen.get(b.name)
            if row is None:
                # A model we saw is gone, and it was not our doing (our own
                # unload logs an idle_stop below). Record the fact; the cause --
                # LM Studio's TTL, or someone's GUI click -- is not visible from
                # here, so the event does not claim one.
                if seen:
                    self.log.write({"ts": now, "event": "sleep", "backend": b.name,
                                    "model": seen[0], "reason": "evicted",
                                    "resident_for_s": round(now - seen[1], 1)})
                    self._resident_seen.pop(b.name, None)
                continue
            model = str(row.get("modelKey") or "")
            if seen and seen[0] != model:
                # Replaced under us: the load was logged as `resident`, this is
                # the other half -- the moment the previous model left.
                self.log.write({"ts": now, "event": "sleep", "backend": b.name,
                                "model": seen[0], "reason": "switch",
                                "resident_for_s": round(now - seen[1], 1)})
                seen = None
            if seen is None:
                self._resident_seen[b.name] = (model, now)
            if b.in_flight:
                continue
            if b.idle_timeout_s <= 0:
                continue       # explicitly never sleep
            # Idle on *both* clocks: LM Studio's `lastUsedTime` and the
            # wrapper's own activity, whichever saw something most recently.
            # A request that is between admission and proxying has in_flight 0
            # and a fresh last_activity, and the reaper must not unload the
            # model it is about to use.
            ages = [a for a in (lmstudio.age_s(row.get("lastUsedTime")),
                                (now - b.last_activity) if b.last_activity else None)
                    if a is not None]
            if not ages:
                continue                # no clock, no evidence of idleness
            age = min(ages)
            if age <= b.idle_timeout_s:
                continue
            outcome = driver.unload_if_ours(b.identifier, b.drain_timeout_s,
                                            lambda b=b: b.in_flight)
            self.log.write({"ts": now, "event": "idle_stop", "backend": b.name,
                            "reason": "reaper", "model": row.get("modelKey"),
                            "outcome": outcome, "idle_for_s": round(age, 1)})
            # Ours: the idle_stop above is the record, and no `sleep` should
            # follow it on the next tick.
            self._resident_seen.pop(b.name, None)
        self._reap_rest_server(now, backends, driver, rows)

    def _reap_rest_server(self, now: float, backends: list[Backend],
                          driver, rows: list[dict]) -> None:
        """Stop the REST server only if we started it and nothing of ours is left.

        One resource shared with the desktop app, so every lmstudio backend has
        a veto: any server_idle_timeout_s = 0 means "keep it up", and anything
        still resident under one of our identifiers means the server is in use.
        `rows` is this tick's `lms ps`, reused rather than probed twice.
        """
        if not driver.server_started_by_us or any(b.in_flight for b in backends):
            return
        timeouts = [b.server_idle_timeout_s for b in backends]
        if any(t <= 0 for t in timeouts):
            return
        ours = {b.identifier for b in backends}
        if any(r.get("identifier") in ours for r in rows):
            return
        latest = max((b.last_activity for b in backends if b.last_activity),
                     default=0.0)
        idle_for = now - latest if latest else 0.0
        if idle_for < min(timeouts):
            return
        try:
            if driver.server_down():
                self.log.write({"ts": now, "event": "server_stop",
                                "reason": "idle", "idle_for_s": round(idle_for, 1)})
        except lmstudio.LmsError as e:
            self.log.write({"ts": now, "event": "server_stop_failed",
                            "error": str(e)})

    def stop_reaper(self):
        self._reaper_stop.set()

    def serve(self):
        threading.Thread(target=self.reaper, daemon=True).start()
        server = ThreadingHTTPServer(
            (self.cfg.listen_host, self.cfg.listen_port), make_handler(self))
        print(f"local-ai-wrap listening on {self.cfg.listen_host}:{self.cfg.listen_port} "
              f"backends={[b.name for b in self.cfg.backends]}", flush=True)
        for w in self.cfg.warnings():
            print(f"WARNING: {w}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            self.stop_reaper()


def make_handler(wrap: Wrap):
    cfg = wrap.cfg

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet; JSONL is the log
            pass

        # -- helpers
        def _send_json(self, status, obj):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _admin_ok(self) -> bool:
            if not cfg.admin_required:
                return True
            return self.headers.get("Authorization") == f"Bearer {cfg.admin_token}"

        # -- routing
        def _dispatch(self, method):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path.startswith("/wrap/"):
                return self._management(method, path, parsed.query)
            backend, upstream_path = None, path
            if path.startswith("/b/"):
                _, _, rest = path.partition("/b/")
                name, _, tail = rest.partition("/")
                backend = cfg.backend_named(name)
                if backend is None:
                    return self._send_json(404, {"error": f"unknown backend {name!r}"})
                upstream_path = "/" + tail
            body = self._read_body()
            if backend is None and method == "GET" and path == "/v1/models":
                # Consumer discovery is the wrapper's own answer: one consolidated,
                # namespaced list from every backend's adapter. Note what is *not*
                # intercepted: /b/<name>/v1/models stays passthrough, which is how
                # a client asks one backend what it itself reports.
                return self._consumer_models()
            model = None
            if body:
                try:
                    value = json.loads(body).get("model")
                except (ValueError, AttributeError):
                    value = None
                if isinstance(value, str) and value:
                    model = value
            try:
                index = wrap.model_index()
                decision = (index.resolve(model) if backend is None
                            else index.resolve_pinned(backend, model))
            except discovery.ModelRouteError as e:
                # The client contradicted its own /b/<name>/ pin: a bad request.
                return self._refuse_model(method, path, model, str(e), 400,
                                          backend.name)
            except discovery.ModelError as e:
                # A model this wrapper cannot find at all. Not a fall through: the
                # default backend answering `nope/m1` is how a typo becomes another
                # service's mysterious wrong output.
                return self._refuse_model(method, path, model, str(e))
            wanted = decision.translation
            if wanted is not None:
                translated = discovery.translate_model_id(body, wanted)
                if translated is None:
                    # Cannot translate, cannot forward: sending the public ID on
                    # would hand the backend an identity it has never heard of,
                    # and re-serialising the body would rewrite fields that belong
                    # to the client. Fail the request instead of both.
                    return self._send_json(
                        400, {"error": f"cannot map model {model!r} to its backend ID "
                                       f"{wanted!r}: the body's top-level model field "
                                       "is not a JSON string we can splice",
                              "backend": decision.backend.name})
                body = translated
            self._proxy(method, decision.backend, upstream_path, parsed.query, body,
                        model, decision, decision.matched)

        def _consumer_models(self):
            """GET /v1/models: the JIT consolidated list consumers choose from.

            Part of the inference API, so no `admin_auth` gate -- the model list is
            what a client needs before it can ask anything, and the wrapper is not
            an authn/z boundary. And no `refresh=1`: forcing a probe is a management
            affordance, because a consumer able to bypass the cache would use it on
            every poll and the TTL would stop protecting the backends.
            """
            started = time.time()
            try:
                index = wrap.model_index()
                payload = discovery.consumer_model_list(index)
                provenance = {row["backend"]: row["provenance"]
                              for row in discovery.report(index)["backends"]}
            except Exception as e:            # discovery may fail, but not silently
                wrap.log.write({"ts": started, "event": "models", "path": "/v1/models",
                                "status": 502, "error": f"{type(e).__name__}: {e}",
                                "latency_s": round(time.time() - started, 3)})
                return self._send_json(502, {"error": f"model discovery failed: {e}"})
            wrap.log.write({"ts": started, "event": "models", "path": "/v1/models",
                            "status": 200, "count": len(payload["data"]),
                            "provenance": provenance,
                            "latency_s": round(time.time() - started, 3)})
            return self._send_json(200, payload)

        def _refuse_model(self, method, path, model, why, status=404, backend=None):
            """A model this wrapper cannot address: a client error, logged and named.

            Not a 502, and above all not a fall through to the default backend:
            `nope/qwen3` answered by an unrelated service is how a typo becomes
            somebody else's mysterious wrong output.

            The two statuses are the two client mistakes. On an unpinned path the
            wrapper cannot find the model at all, which is a 404; on `/b/<name>/`
            the client has contradicted itself between the path and the body, which
            is a malformed request rather than an absent resource.
            """
            wrap.log.write({"ts": time.time(), "backend": backend, "model": model,
                            "method": method, "path": path, "status": status,
                            "latency_s": 0.0, "ttft_s": None, "error": why,
                            "route": "refused"})
            payload = {"error": why}
            if backend:
                payload["backend"] = backend       # the pin the client contradicted
            return self._send_json(status, payload)

        def _management(self, method, path, query=""):
            if not self._admin_ok():
                return self._send_json(401, {"error": "admin token required"})
            if method == "GET" and path == "/wrap/state":
                return self._send_json(200, {
                    "uptime_s": round(time.time() - wrap.started_at, 1),
                    "backends": [backend_state(b) for b in cfg.backends],
                    "memory": memory_pressure()})
            if method == "GET" and path == "/wrap/health":
                return self._send_json(200, {"status": "ok"})
            if method == "GET" and path in ("/wrap/models", "/wrap/runtime"):
                refresh = urllib.parse.parse_qs(query).get("refresh") == ["1"]
                obs = wrap.lmstudio_snapshot(refresh)
                if path == "/wrap/models":
                    # refresh=1 is honoured here and only here: it is how an
                    # operator re-reads the catalogs after downloading a model,
                    # and the same provenance the consumer response cannot carry.
                    return self._send_json(200, lmstudio.models_view(
                        cfg, obs, discovery.report(wrap.model_index(refresh))))
                return self._send_json(200, lmstudio.runtime_view(
                    cfg, obs, wrap.lmstudio_driver()))
            parts = path.strip("/").split("/")
            if method == "POST" and path == "/wrap/discover":
                params = urllib.parse.parse_qs(query, keep_blank_values=True)
                names = params.get("backend")
                if names is not None and (len(names) != 1 or not names[0]):
                    return self._send_json(400, {"error": "specify one backend name"})
                backend = cfg.backend_named(names[0]) if names else None
                if names and backend is None:
                    return self._send_json(404, {"error": f"unknown backend {names[0]!r}"})
                result = wrap.discover_all(backend)
                return self._send_json(200 if result["success"] else 503, result)
            if (method == "POST" and len(parts) == 4 and parts[:2] == ["wrap", "services"]
                    and parts[3] in ("start", "stop", "restart")):
                b = cfg.backend_named(parts[2])
                if b is None:
                    return self._send_json(404, {"error": f"unknown backend {parts[2]!r}"})
                if not b.managed:
                    # Honest refusal rather than a half-action: LM Studio owns
                    # this lifecycle, and /wrap/services cannot mean "unload".
                    return self._send_json(501, {
                        "error": f"backend {b.name!r} is kind = {b.kind!r}: its "
                                 "lifecycle belongs to LM Studio's supervisor, not "
                                 "to the wrapper (docs/LMSTUDIO.md)",
                        "backend": b.name})
                try:
                    with wrap._admission_lock:
                        if parts[3] in ("stop", "restart"):
                            if b.in_flight:
                                return self._send_json(
                                    409, {"error": f"backend {b.name!r} is in use"})
                            stop_backend(b)
                        if parts[3] in ("start", "restart"):
                            wrap.start_managed(b)
                except RuntimeError as e:
                    return self._send_json(502, {"error": str(e)})
                return self._send_json(200, backend_state(b))
            return self._send_json(404, {"error": "unknown management route"})

        def _proxy(self, method, b: Backend, path, query, body, model, decision=None,
                   route="model"):
            """Forward one request. `decision` is the discovery resolution.

            Two model names exist from here down and mixing them is the bug: the
            public ID is what the client asked for and what the log records for the
            client's sake, while the native ID is what residency, admission and the
            backend itself understand. Only the latter may reach `lms load`.
            """
            started = time.time()
            native = decision.model_for_backend if decision is not None else model
            record = {"ts": started, "backend": b.name, "model": model,
                      "native_model": native if native != model else None,
                      "route": route,
                      "method": method, "path": path, "status": None,
                      "latency_s": None, "ttft_s": None, "error": None}
            with wrap._admission_lock:
                try:
                    wrap._assert_exclusive(b, native)
                    wrap.ensure_available(b)
                except RuntimeError as e:
                    record.update(status=502, error=str(e),
                                  latency_s=round(time.time() - started, 3),
                                  memory=memory_pressure())
                    wrap.log.write(record)
                    return self._send_json(502, {"error": str(e), "backend": b.name})
                refusal = wrap.route_refusal(b, native)
                if refusal:
                    record.update(status=503, error=refusal,
                                  latency_s=round(time.time() - started, 3),
                                  memory=memory_pressure())
                    wrap.log.write(record)
                    return self._send_json(503, {"error": refusal, "backend": b.name})
                try:
                    wrap.ensure_resident(b, native)
                except RuntimeError as e:
                    record.update(status=502, error=str(e),
                                  latency_s=round(time.time() - started, 3),
                                  memory=memory_pressure())
                    wrap.log.write(record)
                    return self._send_json(502, {"error": str(e), "backend": b.name})
                b.in_flight += 1; b.requests += 1; b.last_activity = time.time()
                wrap._active_models[b.name] = native
            tail = bytearray()
            try:
                p = b.parsed
                conn = http.client.HTTPConnection(p.hostname, p.port or 80, timeout=3600)
                target = path + (f"?{query}" if query else "")
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in HOP_BY_HOP}
                if body:
                    headers["Content-Length"] = str(len(body))
                conn.request(method, target, body=body or None, headers=headers)
                resp = conn.getresponse()
                record["status"] = resp.status
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP_BY_HOP:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                    if not chunk:
                        break
                    if record["ttft_s"] is None:
                        record["ttft_s"] = round(time.time() - started, 3)
                    tail += chunk
                    if len(tail) > 262144:
                        del tail[:-262144]
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                conn.close()
            except (OSError, http.client.HTTPException) as e:
                record["error"] = f"{type(e).__name__}: {e}"
                if record["status"] is None:
                    try:
                        self._send_json(502, {"error": record["error"], "backend": b.name})
                        record["status"] = 502
                    except OSError:
                        pass
            finally:
                with wrap._admission_lock:
                    b.in_flight -= 1; b.last_activity = time.time()
                    if not b.in_flight:
                        wrap._active_models.pop(b.name, None)
                record["latency_s"] = round(time.time() - started, 3)
                record.update(extract_metrics(bytes(tail)))
                record["memory"] = memory_pressure()
                wrap.log.write(record)

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_PUT(self):
            self._dispatch("PUT")

        def do_DELETE(self):
            self._dispatch("DELETE")

        def do_PATCH(self):
            self._dispatch("PATCH")

    return Handler
