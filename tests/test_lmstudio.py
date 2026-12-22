"""Phase 1 of docs/LMSTUDIO.md: discovery, views, validation.

Everything here runs without LM Studio installed: `lms` is replaced by a stub
executable that replays the payloads verified against 0.4.32+3 (lms CLI
8099d2a), and the file-based observations use a throwaway home directory. The
two tests at the end are the exception -- they are golden against the installed
CLI when it is present and skip when it is not, because the flag contract and
the absence of a settings command are the vendor's to change, not ours.
"""
import http.client
import io
import json
import re
import struct
import sys
import threading
import time
from pathlib import Path

import pytest
import test_wrap  # noqa: I001  (harness helpers: serve, status, free_port, stubs)

from local_ai_wrap import lmstudio
from local_ai_wrap.app import (
    Backend,
    Config,
    ConfigError,
    Wrap,
    backend_healthy,
    backend_state,
    ensure_started,
    load_config,
    stop_backend,
)
from local_ai_wrap.lmstudio import (
    LmsClient,
    LmsError,
    LmsRuntime,
    Observation,
    best_engine,
    engine_state,
    gguf_architecture,
    models_view,
    observe,
    route_refusal,
    runtime_view,
    validate,
)

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "local-ai-wrap.example.toml"

PACK_CUDA12 = "llama.cpp-win-x86_64-nvidia-cuda12-avx2"
PACK_CUDA13 = "llama.cpp-win-x86_64-nvidia-cuda13-avx2"
PACK_CPU = "llama.cpp-win-x86_64-avx2"
MODEL = "qwen3-4b-instruct-2507"
FOREIGN_MODEL = "qwen4-35b-a3b"


# --- verified payloads ------------------------------------------------------

def ls_record(model_key=MODEL, arch="qwen3", max_ctx=262144,
              size=2497280448, rel_path=None, quant="Q4_K_M", vision=False):
    """One entry of `lms ls --json`, as observed on the box."""
    path = rel_path or f"lmstudio-community/{model_key}-GGUF/{model_key}.gguf"
    return {
        "type": "llm", "modelKey": model_key, "format": "gguf",
        "displayName": model_key, "publisher": "lmstudio-community",
        "path": path, "sizeBytes": size, "indexedModelIdentifier": path,
        "deviceIdentifier": None, "paramsString": "4B", "architecture": arch,
        "quantization": {"name": quant, "bits": 4}, "vision": vision,
        "trainedForToolUse": True, "maxContextLength": max_ctx,
    }


def ps_record(model_key=MODEL, identifier="wrap-lmstudio", ttl_ms=900000,
              status="idle", queued=0, context_length=4096):
    """One entry of `lms ps --json`, as observed on the box."""
    return {
        "type": "llm", "modelKey": model_key, "format": "gguf",
        "displayName": model_key, "publisher": "lmstudio-community",
        "path": f"lmstudio-community/{model_key}-GGUF/{model_key}.gguf",
        "sizeBytes": 2497280448, "paramsString": "4B", "architecture": "qwen3",
        "quantization": {"name": "Q4_K_M", "bits": 4}, "engine": "llama.cpp",
        "identifier": identifier, "ttlMs": ttl_ms,
        "lastUsedTime": int(time.time() * 1000), "vision": False,
        "trainedForToolUse": True, "maxContextLength": 262144,
        "contextLength": context_length, "status": status, "queued": queued,
        "parallel": 4, "engineConfigFileEnabled": False,
    }


DAEMON_RUNNING_DESKTOP = {"status": "running", "pid": 29236, "isDaemon": False,
                          "version": "0.4.32+3"}
DAEMON_RUNNING_LLMSTER = {"status": "running", "pid": 4242, "isDaemon": True,
                          "version": "0.4.32+3"}
DAEMON_DOWN = {"status": "not running", "pid": None, "isDaemon": None}
SERVER_DOWN = {"running": False, "port": 1234}
SERVER_UP = {"running": True, "port": 1234}


class FakeClient:
    """Duck-typed stand-in for LmsClient with canned answers."""

    def __init__(self, store=None, loaded=None, supervisor=DAEMON_RUNNING_DESKTOP,
                 server=SERVER_UP, engines=None, selected=None, settings=None,
                 prefs=None, runtime_rows=None):
        self.store = [] if store is None else store
        self.loaded = [] if loaded is None else loaded
        self.supervisor = supervisor
        self.server = server
        self.engines = engines if engines is not None else [
            {"name": PACK_CUDA12, "version": "2.89.0", "device": "cuda12", "path": "x"}]
        self.selected = selected if selected is not None else {
            "name": PACK_CUDA12, "version": "2.89.0"}
        self.settings = {"justInTimeModelLoading": False} if settings is None else settings
        self.prefs = {} if prefs is None else prefs
        # None means "agree with `selected`": the file and the table say the same
        # thing unless a test deliberately makes them disagree.
        self.runtime_rows = runtime_rows
        self.calls = []

    def daemon_status(self):
        self.calls.append("daemon status")
        return self.supervisor

    def ls(self):
        self.calls.append("ls")
        return self.store

    def api_models(self):
        self.calls.append("api models")
        return self.store

    def ps(self):
        self.calls.append("ps")
        return self.loaded

    def server_status(self):
        self.calls.append("server status")
        return self.server

    def installed_engines(self):
        return list(self.engines)

    def selected_engine(self):
        return self.selected

    def runtime_ls(self):
        """The `lms runtime ls` table, derived from `selected` unless overridden.

        Deriving it keeps the two sources of "what is selected" agreeing by
        default, so a test that does not care about engines is not accidentally
        testing drift; pass `runtime_rows` to make them disagree on purpose.
        """
        self.calls.append("runtime ls")
        if self.runtime_rows is not None:
            return list(self.runtime_rows)
        return [{"pack": f"{e['name']}-{e['version']}", "name": e["name"],
                 "version": e["version"], "format": "GGUF",
                 "selected": (e["name"], e["version"])
                             == ((self.selected or {}).get("name"),
                                 (self.selected or {}).get("version"))}
                for e in self.engines]

    def server_settings(self):
        return dict(self.settings)

    def cli_prefs(self):
        return dict(self.prefs)


# --- fixtures ---------------------------------------------------------------

def make_home(tmp_path, packs=((PACK_CUDA12, "2.89.0"),), selected=(PACK_CUDA12, "2.89.0"),
              jit=False, cli_prefs=None, llmster=False,
              arch_tokens=("qwen3", "llama", "clip")):
    """A fake ~/.lmstudio: packs on disk plus the app's own state files.

    Each pack gets a llama-server-impl.dll containing arch_tokens, so the
    engine-support heuristic can answer True/False instead of "cannot tell".
    """
    home = tmp_path / ".lmstudio"
    packs_dir = home / "extensions" / "backends"
    packs_dir.mkdir(parents=True, exist_ok=True)
    for name, version in packs:
        pack = packs_dir / f"{name}-{version}"
        pack.mkdir(exist_ok=True)
        if arch_tokens is not None:
            # NUL-separated: the scan matches a name plus its terminator.
            blob = (b"\x00" * 64 + b"\x00".join(t.encode() for t in arch_tokens)
                    + b"\x00" + b"\x00" * 64)
            (pack / "llama-server-impl.dll").write_bytes(blob)
            (pack / "llama-server.exe").write_bytes(b"MZ\x90\x00")
    internal = home / ".internal"
    internal.mkdir(exist_ok=True)
    if selected is not None:
        (internal / "backend-preferences-v2.json").write_text(json.dumps({
            "formatDefaults": {"gguf": selected[0]},
            "versions": {selected[0]: selected[1]}
        }), encoding="utf-8")
    (internal / "http-server-config.json").write_text(json.dumps({
        "autoStartOnLaunch": False, "port": 1234, "networkInterface": "127.0.0.1",
        "justInTimeModelLoading": jit,
    }), encoding="utf-8")
    if cli_prefs is not None:
        (internal / "cli-pref.json").write_text(json.dumps(cli_prefs), encoding="utf-8")
    if llmster:
        (internal / "llmster-install-location.json").write_text('{"path":"x"}',
                                                                encoding="utf-8")
    (home / "models").mkdir(exist_ok=True)
    return home


def toml_path(p) -> str:
    """Windows paths in TOML basic strings need forward slashes (``\\`` escapes)."""
    return Path(p).as_posix()


def write_config(tmp_path, body, name="c.toml"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def lm_config(tmp_path, home=None, models=(MODEL,), extra="", runtime_extra="",
              with_service=True, service_model="qwen4-35b-a3b"):
    """A Config with an lmstudio backend, loaded from real TOML."""
    home = home or make_home(tmp_path)
    service = ('[[backends]]\nname = "polystrata"\nservice_name = "PolyStrata"\n'
               'base_url = "http://127.0.0.1:8080"\n'
               f'models = ["{service_model}"]\ndefault = true\n\n') if with_service else ""
    body = (
        f'[runtime.lmstudio]\nbin = "{toml_path(home / "bin" / "lms.exe")}"\n'
        f'home = "{toml_path(home)}"\nserver_port = 1234\n{runtime_extra}\n\n'
        f'{service}'
        f'[[backends]]\nkind = "lmstudio"\nname = "lmstudio"\n'
        f'base_url = "http://127.0.0.1:1234"\nmodels = {list(models)!r}\n{extra}\n'
    )
    cfg = load_config(write_config(tmp_path, body))
    # Never let a test point at a real LM Studio: the driver would then load
    # models and open ports on the machine running the suite.
    assert not Path(cfg.lmstudio.bin).exists(), cfg.lmstudio.bin
    return cfg


def static_errors(cfg):
    return validate(cfg)[0]


def live_errors(cfg, client):
    rt = cfg.lmstudio
    return validate(cfg, observe(rt, client))[0]


# --- config contract --------------------------------------------------------

def test_lmstudio_backend_is_not_a_process_we_own(tmp_path):
    cfg = lm_config(tmp_path)
    b = cfg.backend_named("lmstudio")
    assert b.kind == "lmstudio" and b.managed is False
    assert b.health_path == "/api/v0/models"          # LM Studio has no /health
    assert b.identifier == "wrap-lmstudio"            # default wrap-<name>
    assert b.resident == "auto"
    assert cfg.backend_named("polystrata").managed is True
    state = backend_state(b)
    assert state["kind"] == "lmstudio" and state["managed"] is False
    assert state["service_state"] is None             # not ours to report


def test_lmstudio_backend_cannot_carry_process_keys(tmp_path):
    home = make_home(tmp_path)
    body = (f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\n\n[[backends]]\nkind = "lmstudio"\n'
            'name = "a"\nbase_url = "http://127.0.0.1:1234"\n'
            'service_name = "Nope"\n')
    try:
        load_config(write_config(tmp_path, body))
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "not processes the wrapper owns" in str(e)


def test_backend_needs_one_owner(tmp_path):
    try:
        load_config(write_config(tmp_path,
                                 '[[backends]]\nname="a"\nbase_url="http://x:1"\n',
                                 name="ownerless.toml"))
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert 'kind = "lmstudio"' in str(e)


def test_one_model_one_owner(tmp_path):
    """Two backends claiming a model is the double-start bug in config form."""
    home = make_home(tmp_path)
    body = (f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\n\n'
            '[[backends]]\nname = "a"\nservice_name = "A"\n'
            'base_url = "http://127.0.0.1:8080"\nmodels = ["shared"]\ndefault = true\n\n'
            '[[backends]]\nkind = "lmstudio"\nname = "b"\n'
            'base_url = "http://127.0.0.1:1234"\nmodels = ["shared"]\n')
    try:
        load_config(write_config(tmp_path, body))
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "one model, one owner" in str(e) and "shared" in str(e)


def test_keys_this_build_does_not_read_are_refused(tmp_path):
    home = make_home(tmp_path)
    base = f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\n'
    future = (("vram_budget_mib", "vram_budget_mib = 7680\n"),
              ("allow_daemon_restart", "allow_daemon_restart = true\n"),
              ("estimate", "estimate = true\n"))
    for key, fragment in future:
        try:
            load_config(write_config(tmp_path, base + fragment +
                                     '[[backends]]\nname="a"\nservice_name="A"\n'
                                     'base_url="http://x:1"\n', name=f"{key}.toml"))
            assert False, f"expected ConfigError for {key}"
        except ConfigError as e:
            assert "not implemented" in str(e) and key in str(e)
    # gpu/parallel became real in phase 2 (they are `lms load` flags); the
    # speculative family is still only designed.
    try:
        load_config(write_config(tmp_path, base + "\n[runtime.lmstudio.load]\n"
                                 'speculative = "mtp"\n'
                                 '[[backends]]\nname="a"\nservice_name="A"\n'
                                 'base_url="http://x:1"\n', name="load.toml"))
        assert False, "expected ConfigError for load.speculative"
    except ConfigError as e:
        assert "not implemented" in str(e) and "speculative" in str(e)
    for fragment in ('group = "gpu0"\n', 'exclusive = true\n'):
        try:
            load_config(write_config(tmp_path, base +
                                     '[[backends]]\nname="a"\nkind="lmstudio"\n'
                                     'base_url="http://x:1"\n' + fragment,
                                     name="group.toml"))
            assert False, f"expected ConfigError for {fragment!r}"
        except ConfigError as e:
            assert "not implemented" in str(e) and "phase 4" in str(e)
    # residency keys belong to lmstudio backends only, in both directions
    try:
        load_config(write_config(tmp_path, base +
                                 '[[backends]]\nname="a"\nservice_name="A"\n'
                                 'base_url="http://x:1"\nresident = "x"\n',
                                 name="pin.toml"))
        assert False, "expected ConfigError for resident on a service backend"
    except ConfigError as e:
        assert "residency" in str(e)
    # an unknown key is still simply unknown
    try:
        load_config(write_config(tmp_path, base + "nonsense = 1\n"
                                 '[[backends]]\nname="a"\nservice_name="A"\n'
                                 'base_url="http://x:1"\n', name="unk.toml"))
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "unknown keys" in str(e)


def test_load_flags_are_normalised_at_config_time(tmp_path):
    """gpu/parallel are validated here, so the driver never argues with `lms`."""
    home = make_home(tmp_path)
    cfg = load_config(write_config(
        tmp_path,
        f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\n'
        '[runtime.lmstudio.load]\ncontext_length = 4096\ngpu = "MAX"\nparallel = 4\n'
        '[[backends]]\nname="a"\nkind="lmstudio"\nbase_url="http://x:1"\n',
        name="loadok.toml"))
    assert (cfg.lmstudio.load.gpu, cfg.lmstudio.load.parallel) == ("max", 4)
    for bad in ('gpu = "sometimes"', "gpu = 4", "parallel = 0", "parallel = -1"):
        with pytest.raises(ConfigError):
            load_config(write_config(
                tmp_path,
                f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\n'
                f"[runtime.lmstudio.load]\n{bad}\n"
                '[[backends]]\nname="a"\nkind="lmstudio"\nbase_url="http://x:1"\n',
                name="loadbad.toml"))


def test_runtime_value_vocabulary_is_enforced(tmp_path):
    home = make_home(tmp_path)
    for key, value in (("supervisor", "gui"), ("jit", "maybe"),
                       ("cuda_family", "14"), ("engine_drift", "yolo"),
                       ("catalog_source", "memory")):
        try:
            load_config(write_config(
                tmp_path,
                f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\n{key} = "{value}"\n'
                '[[backends]]\nname="a"\nservice_name="A"\n'
                'base_url="http://x:1"\n',
                name=f"{key}.toml"))
            assert False, f"expected ConfigError for {key}={value}"
        except ConfigError as e:
            assert key in str(e)


def test_catalog_source_is_configurable_and_defaults_to_auto():
    assert lmstudio.runtime_from_config({}).catalog_source == "auto"
    assert lmstudio.runtime_from_config({"catalog_source": "api"}).catalog_source == "api"
    assert lmstudio.runtime_from_config({"catalog_source": "cli"}).catalog_source == "cli"


def test_shipped_example_still_validates_clean():
    cfg = load_config(EXAMPLE)
    assert [b.name for b in cfg.backends] == ["polystrata", "strata"]
    assert cfg.lmstudio is None
    assert validate(cfg) == ([], [])


def test_shipped_example_lmstudio_block_is_loadable(tmp_path):
    """The commented block in the example must stay valid, not decorative."""
    text = EXAMPLE.read_text(encoding="utf-8")
    begin, end = "# BEGIN LMSTUDIO EXAMPLE\n", "# END LMSTUDIO EXAMPLE\n"
    assert begin in text and end in text, "markers missing from the example"
    block = text.split(begin, 1)[1].split(end, 1)[0]
    uncommented = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#")
                            for line in block.splitlines())
    uncommented = uncommented.replace("C:/Users/you/.lmstudio",
                                      toml_path(make_home(tmp_path)))
    cfg = load_config(write_config(tmp_path, uncommented, name="uncommented.toml"))
    assert cfg.lmstudio is not None
    # Only an architecture that no installed pack implements belongs here.
    # Measured over 25 packs: strata-ple in none, while qwen4exp, dflash and
    # muse-glimmer appear in the packs at 2.65.0+ -- excluding those three
    # would deny models LM Studio's own engine runs fine.
    assert cfg.lmstudio.excluded_archs == ["strata-ple"]
    assert cfg.lmstudio.load.context_length == 8192
    b = cfg.backend_named("lmstudio")
    assert b.kind == "lmstudio" and b.health_path == "/api/v0/models"
    assert static_errors(cfg) == []


# --- the read-only client ---------------------------------------------------

STUB = '''
import json, pathlib, sys
here = pathlib.Path(sys.argv[0]).parent
args = [a for a in sys.argv[1:] if a != "--json"]
key = " ".join(args)
with (here / "calls.log").open("a", encoding="utf-8") as f:
    f.write(key + "\\n")
payload = json.loads((here / "payloads.json").read_text(encoding="utf-8"))
if key not in payload:
    sys.stderr.write("lms: unknown or unavailable command: " + key + "\\n")
    raise SystemExit(3)
out = payload[key]
sys.stdout.write(out if isinstance(out, str) else json.dumps(out))
'''


def make_stub(tmp_path, payloads):
    stub = tmp_path / "lms_stub.py"
    stub.write_text(STUB, encoding="utf-8")
    (tmp_path / "payloads.json").write_text(json.dumps(payloads), encoding="utf-8")
    return [sys.executable, str(stub)]


def test_client_replays_the_verified_payloads(tmp_path):
    argv = make_stub(tmp_path, {
        "daemon status": DAEMON_RUNNING_DESKTOP,
        "ls": [ls_record()],
        "ps": [ps_record()],
        "server status": SERVER_UP,
    })
    client = LmsClient(LmsRuntime(), argv=argv)
    assert client.daemon_status()["isDaemon"] is False
    assert client.ls()[0]["modelKey"] == MODEL
    assert client.ps()[0]["ttlMs"] == 900000
    assert client.server_status() == {"running": True, "port": 1234}


def test_client_refuses_every_mutating_command(tmp_path):
    argv = make_stub(tmp_path, {"ls": []})
    client = LmsClient(LmsRuntime(), argv=argv)
    for subcommand in (("load", "x"), ("unload", "--all"), ("server", "start"),
                       ("server", "stop"), ("runtime", "select", PACK_CUDA12),
                       ("runtime", "update", "--all"), ("daemon", "up"),
                       ("daemon", "down"), ("developer", "set", "x")):
        try:
            client._run(subcommand)
            assert False, f"expected LmsError for lms {' '.join(subcommand)}"
        except LmsError as e:
            assert "read-only" in str(e)
    # refused before spawning: the stub recorded nothing at all
    calls = tmp_path / "calls.log"
    assert not calls.exists() or calls.read_text(encoding="utf-8") == ""


def test_client_failures_are_data(tmp_path):
    missing = LmsClient(LmsRuntime(bin=str(tmp_path / "nope" / "lms.exe")))
    try:
        missing.ls()
        assert False, "expected LmsError"
    except LmsError as e:
        assert "lms binary not found" in str(e)
    argv = make_stub(tmp_path, {"ls": "LM Studio said no"})
    noisy = LmsClient(LmsRuntime(), argv=argv)
    try:
        noisy.ls()
        assert False, "expected LmsError"
    except LmsError as e:
        assert "did not print JSON" in str(e)
    argv = make_stub(tmp_path, {"ps": []})           # stub exits 3 for ls
    quiet = LmsClient(LmsRuntime(), argv=argv)
    try:
        quiet.ls()
        assert False, "expected LmsError"
    except LmsError as e:
        assert "rc=3" in str(e)


def test_observe_never_wakes_a_stopped_supervisor(tmp_path):
    """A status question must not be what starts LM Studio."""
    argv = make_stub(tmp_path, {
        "daemon status": DAEMON_DOWN,
        "ls": [ls_record()], "ps": [ps_record()], "server status": SERVER_UP,
    })
    rt = LmsRuntime(home=str(make_home(tmp_path)))
    obs = observe(rt, LmsClient(rt, argv=argv))
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    assert calls == ["daemon status"], calls
    assert obs.probed is False and obs.running is False
    assert obs.store == [] and obs.loaded == []
    # file-based truth is still read while everything is shut down
    assert obs.engines["want"]["name"] == PACK_CUDA12
    assert obs.engines["installed_count"] == 1


def test_observe_collects_probe_failures_without_raising(tmp_path):
    rt = LmsRuntime(bin=str(tmp_path / "absent" / "lms.exe"),
                    home=str(make_home(tmp_path)))
    obs = observe(rt, LmsClient(rt))
    assert obs.probed is False and obs.errors
    assert "lms binary not found" in obs.errors[0]
    assert obs.engines["installed_count"] == 1        # disk is still readable


def test_api_catalog_records_are_normalized_for_the_shared_policy(monkeypatch):
    payload = {"models": [{
        "type": "llm", "key": "model-x", "display_name": "Model X",
        "architecture": "qwen3", "size_bytes": 1234,
        "params_string": "4B", "max_context_length": 8192,
        "quantization": {"name": "Q4_K_M", "bits_per_weight": 4},
        "capabilities": {"vision": True, "trained_for_tool_use": True},
    }]}
    response = io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr(lmstudio.urllib.request, "urlopen",
                        lambda request, timeout: response)
    rows = LmsClient(LmsRuntime()).api_models()
    assert rows[0]["modelKey"] == "model-x"
    assert rows[0]["displayName"] == "Model X"
    assert rows[0]["sizeBytes"] == 1234 and rows[0]["maxContextLength"] == 8192
    assert rows[0]["quantization"] == {"name": "Q4_K_M", "bits": 4}
    assert rows[0]["vision"] is True and rows[0]["trainedForToolUse"] is True


def test_catalog_source_auto_prefers_api_without_spawning_lms_ls():
    record = ls_record()
    client = FakeClient(store=[record])
    obs = observe(LmsRuntime(catalog_source="auto"), client)
    assert obs.catalog_source == "api"
    assert obs.store == [record]
    assert "api models" in client.calls and "ls" not in client.calls


def test_catalog_source_cli_forces_cli_even_when_rest_server_is_up():
    client = FakeClient(store=[ls_record()])
    obs = observe(LmsRuntime(catalog_source="cli"), client)
    assert obs.catalog_source == "cli"
    assert "ls" in client.calls and "api models" not in client.calls


def test_catalog_source_auto_falls_back_to_cli_when_api_fails():
    client = FakeClient(store=[ls_record()])

    def unavailable():
        client.calls.append("api models")
        raise LmsError("catalog test failure")

    client.api_models = unavailable
    obs = observe(LmsRuntime(catalog_source="auto"), client)
    assert obs.catalog_source == "cli"
    assert obs.store == client.store
    assert "catalog test failure" in obs.errors[0]


def test_catalog_source_api_does_not_fall_back_or_wake_server_when_stopped():
    client = FakeClient(store=[ls_record()], server=SERVER_DOWN)
    obs = observe(LmsRuntime(catalog_source="api"), client)
    assert obs.catalog_source is None and obs.store == []
    assert any("REST server is stopped" in e for e in obs.errors)
    assert "api models" not in client.calls and "ls" not in client.calls


def test_catalog_source_api_reports_stopped_supervisor_without_spawning_lms(tmp_path):
    argv = make_stub(tmp_path, {"daemon status": DAEMON_DOWN, "ls": [ls_record()]})
    rt = LmsRuntime(home=str(make_home(tmp_path)), catalog_source="api")
    obs = observe(rt, LmsClient(rt, argv=argv))
    assert obs.catalog_source is None and obs.store == []
    assert any("supervisor is stopped" in e for e in obs.errors)
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    assert calls == ["daemon status"]


# --- engine policy (pure) ---------------------------------------------------

def test_best_engine_ranks_latest_cuda_first():
    engines = [
        {"name": PACK_CPU, "version": "2.86.1", "device": "cpu", "path": "x"},
        {"name": PACK_CUDA12, "version": "2.86.1", "device": "cuda12", "path": "x"},
        {"name": PACK_CUDA12, "version": "2.89.0", "device": "cuda12", "path": "x"},
        {"name": PACK_CUDA13, "version": "2.89.0", "device": "cuda13", "path": "x"},
    ]
    assert best_engine(engines, "auto")["device"] == "cuda13"
    assert best_engine(engines, "12")["name"] == PACK_CUDA12
    assert best_engine(engines, "cpu")["name"] == PACK_CPU
    assert best_engine(engines, "11") is None          # family not installed: no substitute
    assert best_engine([], "auto") is None
    # a cuda-only box under "auto" still gets an answer
    cuda_only = [e for e in engines if e["device"].startswith("cuda")]
    assert best_engine(cuda_only, "13")["device"] == "cuda13"


def test_engine_state_names_the_missing_pack_and_the_remedy():
    engines = [{"name": PACK_CUDA12, "version": "2.89.0", "device": "cuda12", "path": "x"}]
    rt = LmsRuntime(engine=f"{PACK_CUDA12}@9.9.9")
    state = engine_state(rt, engines, {"name": PACK_CUDA12, "version": "2.89.0"})
    assert state["ok"] is False and "engine pack missing" in state["why"]
    assert "9.9.9" in state["why"] and "lms runtime" in state["remedy"]
    # the app selected something else than the policy wants
    rt = LmsRuntime(engine="latest-cuda", cuda_family="12")
    state = engine_state(rt, engines, {"name": PACK_CUDA12, "version": "2.86.1"})
    assert state["ok"] is True and state["drift"] is True
    assert state["want"]["version"] == "2.89.0"
    # nothing installed at all
    empty = engine_state(LmsRuntime(), [], None)
    assert empty["ok"] is False and "no llama.cpp engine packs" in empty["why"]


def test_engine_drift_is_detected_against_the_apps_own_selection(tmp_path):
    home = make_home(tmp_path, packs=((PACK_CUDA12, "2.89.0"), (PACK_CUDA13, "2.89.0")),
                     selected=(PACK_CUDA13, "2.89.0"))
    cfg = lm_config(tmp_path, home=home, runtime_extra='cuda_family = "12"\n')
    errors, warnings = validate(cfg)
    assert errors == []
    assert any("engine drift" in w and PACK_CUDA13 in w for w in warnings), warnings


# --- validation: static -----------------------------------------------------

def test_validate_requires_the_runtime_table(tmp_path):
    cfg = load_config(write_config(tmp_path,
                  '[[backends]]\nkind = "lmstudio"\nname = "a"\n'
                  'base_url = "http://127.0.0.1:1234"\n'))
    assert any("[runtime.lmstudio]" in e for e in validate(cfg)[0])


def test_validate_refuses_health_and_port_mistakes(tmp_path):
    cfg = lm_config(tmp_path, extra='health_path = "/health"\n')
    assert any("no /health" in e for e in static_errors(cfg))
    home = make_home(tmp_path)
    body = (f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\nserver_port = 1234\n\n'
            '[[backends]]\nkind = "lmstudio"\nname = "a"\n'
            'base_url = "http://127.0.0.1:9999"\nmodels = ["m"]\n')
    errors = static_errors(load_config(write_config(tmp_path, body, name="port.toml")))
    assert any("9999" in e and "server_port" in e for e in errors)


def test_validate_identifier_and_resident_rules(tmp_path):
    cfg = lm_config(tmp_path, extra='identifier = "two words"\n')
    assert any("single non-empty token" in e for e in static_errors(cfg))
    cfg = lm_config(tmp_path, extra='resident = "not-in-models"\n')
    assert any("resident" in e and "not in models" in e for e in static_errors(cfg))
    home = make_home(tmp_path)
    body = (f'[runtime.lmstudio]\nhome = "{toml_path(home)}"\nexcluded_archs = ["qwen4exp"]\n\n'
            '[[backends]]\nkind = "lmstudio"\nname = "a"\n'
            'base_url = "http://127.0.0.1:1234"\nmodels = ["m1"]\ndefault = true\n'
            'identifier = "dup"\n\n'
            '[[backends]]\nkind = "lmstudio"\nname = "b"\n'
            'base_url = "http://127.0.0.1:1234"\nmodels = ["m2"]\n'
            'identifier = "dup"\n')
    errors = static_errors(load_config(write_config(tmp_path, body, name="ids.toml")))
    assert any("already used by" in e and "double-start" in e for e in errors)
    assert any("default = true" in e for e in errors)      # default + excluded_archs


def test_validate_idle_zero_is_only_a_warning(tmp_path):
    cfg = lm_config(tmp_path, extra="idle_timeout_s = 0\n")
    errors, warnings = validate(cfg)
    assert errors == []
    assert any("never evicted" in w for w in warnings)


def test_offline_validation_skips_live_rules(tmp_path):
    """CI has no LM Studio: a bogus model name must not fail an offline check."""
    cfg = lm_config(tmp_path, models=["definitely-not-installed"])
    errors, warnings = validate(cfg)
    assert errors == []
    assert not any("model store" in w for w in warnings)


# --- validation: live -------------------------------------------------------

def test_live_validate_names_unknown_models_and_near_matches(tmp_path):
    cfg = lm_config(tmp_path, models=["qwen3-4b-instruct-257"])   # typo
    client = FakeClient(store=[ls_record()])
    errors = live_errors(cfg, client)
    assert any("not in LM Studio's model store" in e for e in errors)
    assert any("did you mean" in e for e in errors)


def test_live_validate_rejects_context_length_above_the_model_max(tmp_path):
    cfg = lm_config(tmp_path,
                    runtime_extra="[runtime.lmstudio.load]\ncontext_length = 1000000\n")
    assert cfg.lmstudio.load.context_length == 1_000_000
    client = FakeClient(store=[ls_record(max_ctx=262144)])
    errors = live_errors(cfg, client)
    assert any("exceeds" in e and "maxContextLength" in e for e in errors)
    # a context length the model can actually serve is silent
    cfg_ok = lm_config(tmp_path,
                       runtime_extra="[runtime.lmstudio.load]\ncontext_length = 8192\n")
    assert live_errors(cfg_ok, client) == []


def test_architecture_policy_routes_custom_arches_away(tmp_path):
    """Detection is automatic; enforcement is declared."""
    both = FakeClient(store=[ls_record(), ls_record(FOREIGN_MODEL, arch="qwen4exp")])
    # no installed pack mentions it: refuse, rather than start a load that cannot work
    cfg = lm_config(tmp_path, models=(FOREIGN_MODEL,), service_model="other-model")
    errors = live_errors(cfg, both)
    assert any("qwen4exp" in e and "no installed engine pack mentions" in e
               for e in errors), errors
    # declared policy says the same thing in the operator's own words
    cfg = lm_config(tmp_path, models=(FOREIGN_MODEL,), service_model="other-model",
                    runtime_extra='excluded_archs = ["qwen4exp"]\n')
    errors = live_errors(cfg, both)
    assert any("qwen4exp" in e and "no installed llama.cpp pack" in e for e in errors)
    # an engine that does know it (a fork, say) is stated, not guessed
    cfg = lm_config(tmp_path, models=(FOREIGN_MODEL,), service_model="other-model",
                    runtime_extra='excluded_archs = []\nloadable_archs = ["qwen4exp"]\n')
    assert validate(cfg, observe(cfg.lmstudio, both)) == ([], [])
    # and the same model is simply not LM Studio's problem when PolyStrata owns it
    routed = lm_config(tmp_path, models=(MODEL,), service_model=FOREIGN_MODEL)
    assert validate(routed, observe(routed.lmstudio, both)) == ([], [])


def test_the_pack_scan_cache_is_per_architecture(tmp_path):
    """Regression: one pack, two architectures, memoised separately.

    The cache used to be keyed by pack alone, so whichever architecture was
    scanned first answered for every other one -- a pack with qwen3 appeared to
    have strata-ple too, and the refusal silently disappeared.
    """
    client = FakeClient(store=[ls_record("aaa-known", arch="qwen3"),
                               ls_record("zzz-foreign", arch="qwen4exp")])
    cfg = lm_config(tmp_path, models=("aaa-known", "zzz-foreign"), service_model="other")
    errors, _ = validate(cfg, observe(cfg.lmstudio, client))
    assert any("zzz-foreign" in e and "qwen4exp" in e for e in errors), errors
    assert not any("aaa-known" in e for e in errors), errors


def test_architecture_the_selected_engine_lacks_is_advice(tmp_path):
    """Another installed pack has it, so this is a warning, not a verdict."""
    home = make_home(tmp_path, packs=((PACK_CUDA12, "2.89.0"), (PACK_CUDA13, "2.89.0")),
                     selected=(PACK_CUDA12, "2.89.0"), arch_tokens=("qwen3",))
    newer = home / "extensions" / "backends" / f"{PACK_CUDA13}-2.89.0"
    (newer / "llama-server-impl.dll").write_bytes(
        b"\x00" * 32 + b"qwen3\x00qwen4exp\x00" + b"\x00" * 32)
    client = FakeClient(
        store=[ls_record(FOREIGN_MODEL, arch="qwen4exp")],
        engines=[{"name": PACK_CUDA12, "version": "2.89.0", "device": "cuda12", "path": "x"},
                 {"name": PACK_CUDA13, "version": "2.89.0", "device": "cuda13", "path": "y"}],
        selected={"name": PACK_CUDA12, "version": "2.89.0"})
    cfg = lm_config(tmp_path, home=home, models=(FOREIGN_MODEL,), service_model="other")
    errors, warnings = validate(cfg, observe(cfg.lmstudio, client))
    assert errors == []
    assert any("another installed pack" in w and "qwen4exp" in w
               for w in warnings), warnings


def test_pack_architecture_scan_is_honest_about_ignorance(tmp_path):
    home = make_home(tmp_path, arch_tokens=None)          # no binaries to read
    pack = home / "extensions" / "backends" / f"{PACK_CUDA12}-2.89.0"
    assert lmstudio.pack_supports_architecture(pack, "qwen3") is None
    assert lmstudio.pack_supports_architecture(pack / "nope", "qwen3") is None
    home = make_home(tmp_path, arch_tokens=("qwen3", "clip"))
    pack = home / "extensions" / "backends" / f"{PACK_CUDA12}-2.89.0"
    assert lmstudio.pack_supports_architecture(pack, "qwen3") is True
    assert lmstudio.pack_supports_architecture(pack, "qwen4exp") is False
    assert lmstudio.pack_supports_architecture(pack, "") is None
    assert lmstudio.pack_supports_architecture(pack, "not a token!") is None
    # a name is matched whole: "qwen3" is not satisfied by "qwen35moe"
    other = make_home(tmp_path / "prefix", arch_tokens=("qwen35moe",))
    prefix_pack = other / "extensions" / "backends" / f"{PACK_CUDA12}-2.89.0"
    assert lmstudio.pack_supports_architecture(prefix_pack, "qwen35moe") is True
    assert lmstudio.pack_supports_architecture(prefix_pack, "qwen3") is False
    # a token split across the 4 MiB read boundary is still found
    big = pack / "ggml-cpu.dll"
    needle = b"strata-ple\x00"
    big.write_bytes(b"\x00" * (4 * 1024 * 1024 - 4) + needle + b"\x00" * 4096)
    assert lmstudio.pack_supports_architecture(pack, "strata-ple") is True


def test_loadable_archs_refuses_the_ordinary_models(tmp_path):
    cfg = lm_config(tmp_path, runtime_extra='loadable_archs = ["qwen3vl"]\n'
                                            'excluded_archs = []\n')
    client = FakeClient(store=[ls_record(arch="qwen3")])
    errors = live_errors(cfg, client)
    assert any("not in runtime.lmstudio.loadable_archs" in e for e in errors)


def test_contradictory_arch_policy_is_an_error(tmp_path):
    cfg = lm_config(tmp_path, runtime_extra='excluded_archs = ["qwen3"]\n'
                                            'loadable_archs = ["qwen3"]\n')
    assert any("cannot be both" in e for e in static_errors(cfg))


def test_jit_loading_must_be_off(tmp_path):
    home = make_home(tmp_path, jit=True)
    cfg = lm_config(tmp_path, home=home)
    client = FakeClient(store=[ls_record()], settings={"justInTimeModelLoading": True})
    errors = live_errors(cfg, client)
    assert any("just-in-time model loading is enabled" in e for e in errors)
    # the operator may opt out deliberately
    cfg = lm_config(tmp_path, home=home, runtime_extra='jit = "allow"\n')
    errors = live_errors(cfg, client)
    assert not any("just-in-time" in e for e in errors)


def test_supervisor_mode_is_asserted_not_assumed(tmp_path):
    home = make_home(tmp_path, llmster=False)
    cfg = lm_config(tmp_path, home=home,
                    runtime_extra='supervisor = "llmster"\nrequire_is_daemon = true\n')
    client = FakeClient(store=[ls_record()], supervisor=DAEMON_RUNNING_DESKTOP)
    errors = live_errors(cfg, client)
    assert any("supervisor mode mismatch" in e for e in errors)
    assert any('supervisor = "llmster"' in e and "absent" in e for e in errors)
    # the same config is clean once llmster is actually installed and hosting
    home2 = make_home(tmp_path, llmster=True)
    cfg2 = lm_config(tmp_path, home=home2,
                     runtime_extra='supervisor = "llmster"\nrequire_is_daemon = true\n')
    client2 = FakeClient(store=[ls_record()], supervisor=DAEMON_RUNNING_LLMSTER)
    assert live_errors(cfg2, client2) == []
    # and "auto" never complains about who hosts it
    cfg3 = lm_config(tmp_path, home=home)
    assert live_errors(cfg3, FakeClient(store=[ls_record()],
                                        supervisor=DAEMON_RUNNING_DESKTOP)) == []


def test_hand_loaded_model_without_ttl_is_reported(tmp_path):
    """The verified trap: an lms-loaded model with no ttl never unloads."""
    cfg = lm_config(tmp_path)
    client = FakeClient(store=[ls_record()],
                        loaded=[ps_record("someone-elses-model", identifier="ui-chat",
                                          ttl_ms=None)])
    errors, warnings = validate(cfg, observe(cfg.lmstudio, client))
    assert errors == []
    assert any("outside the wrapper" in w and "never be evicted" in w for w in warnings)
    # ours with no ttl is an error: it would pin VRAM past a wrapper restart
    client = FakeClient(store=[ls_record()], loaded=[ps_record(ttl_ms=None)])
    errors = validate(cfg, observe(cfg.lmstudio, client))[0]
    assert any("has no ttl" in e for e in errors)


def test_stopped_supervisor_warns_instead_of_failing(tmp_path):
    cfg = lm_config(tmp_path)
    client = FakeClient(supervisor=DAEMON_DOWN)
    errors, warnings = validate(cfg, observe(cfg.lmstudio, client))
    assert errors == []
    assert any("not running" in w for w in warnings)


def test_stopped_rest_server_is_a_warning(tmp_path):
    cfg = lm_config(tmp_path)
    client = FakeClient(store=[ls_record()], server=SERVER_DOWN)
    errors, warnings = validate(cfg, observe(cfg.lmstudio, client))
    assert errors == []
    assert any("REST server is stopped" in w for w in warnings)
    # and it tells the operator which of the two cases they are in
    assert any("lms server start" in w for w in warnings)
    cfg.lmstudio.server_ownership = "never"
    _, warnings = validate(cfg, observe(cfg.lmstudio, client))
    assert any('server_ownership = "never"' in w for w in warnings)
    assert not any("lms server start" in w for w in warnings)


# --- GGUF header ------------------------------------------------------------

def _gguf_bytes(arch="qwen4exp", with_array=True):
    """A GGUF v3 header written to the real spec: value types are uint32."""
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    def kv(key, kind, payload):
        return s(key) + struct.pack("<I", kind) + payload

    pairs = [kv("general.name", 8, s("Some Model")),
             kv("general.file_type", 4, struct.pack("<I", 15)),
             kv("general.alignment", 0, struct.pack("<B", 32)),
             kv("general.readonly", 7, b"\x01")]
    if with_array:
        pairs.append(kv("tokenizer.ggml.tokens", 9,
                        struct.pack("<I", 8) + struct.pack("<Q", 2) + s("a") + s("b")))
        pairs.append(kv("tokenizer.ggml.scores", 9,
                        struct.pack("<I", 6) + struct.pack("<Q", 3)
                        + struct.pack("<fff", 1.0, 2.0, 3.0)))
    pairs.append(kv("general.architecture", 8, s(arch)))
    pairs.append(kv("general.quantization_version", 4, struct.pack("<I", 2)))
    return (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
            + struct.pack("<Q", len(pairs)) + b"".join(pairs))


REAL_GGUF = next(iter(sorted(Path(r"C:/Software/LMStudio").rglob("*.gguf"))), None)


def test_gguf_architecture_is_read_from_disk(tmp_path):
    for arch in ("qwen4exp", "strata-ple", "qwen3"):
        path = tmp_path / f"{arch}.gguf"
        path.write_bytes(_gguf_bytes(arch))
        assert gguf_architecture(path) == arch
    assert gguf_architecture(tmp_path / "missing.gguf") is None


@pytest.mark.skipif(REAL_GGUF is None, reason="no local GGUF to parse")
def test_gguf_architecture_against_a_real_file():
    """The header layout was learned from real bytes, so keep checking them.

    A synthetic fixture only proves the reader agrees with itself.
    """
    arch = gguf_architecture(REAL_GGUF)
    assert isinstance(arch, str) and arch, REAL_GGUF
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", arch), arch


def test_gguf_architecture_never_raises_on_garbage(tmp_path):
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"GGUF" + bytes(range(256)) * 4)
    assert gguf_architecture(junk) is None
    good = tmp_path / "good.gguf"
    good.write_bytes(_gguf_bytes("qwen4exp"))
    good.write_bytes(b"")                        # still fine
    truncated = tmp_path / "trunc.gguf"
    truncated.write_bytes(_gguf_bytes("qwen4exp")[:40])
    assert gguf_architecture(truncated) is None
    not_gguf = tmp_path / "other.gguf"
    not_gguf.write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    assert gguf_architecture(not_gguf) is None
    absurd = tmp_path / "absurd.gguf"
    absurd.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 10**9)
                       + struct.pack("<Q", 10**9))
    assert gguf_architecture(absurd) is None


def test_architecture_mismatch_between_index_and_disk_warns(tmp_path):
    home = make_home(tmp_path, arch_tokens=("qwen3", "qwen2", "clip"))
    models_dir = home / "models" / "lmstudio-community" / f"{MODEL}-GGUF"
    models_dir.mkdir(parents=True)
    (models_dir / f"{MODEL}.gguf").write_bytes(_gguf_bytes("qwen3"))
    cfg = lm_config(tmp_path, home=home)
    client = FakeClient(store=[ls_record(arch="qwen2")])   # index disagrees with disk
    errors, warnings = validate(cfg, observe(cfg.lmstudio, client))
    assert errors == []                            # index wins; disk is a cross-check
    assert any("index says" in w and "qwen2" in w for w in warnings), warnings


# --- views ------------------------------------------------------------------

def test_models_view_reports_residency_and_discovery(tmp_path):
    cfg = lm_config(tmp_path, models=(MODEL, FOREIGN_MODEL), service_model="other-model")
    obs = Observation(store=[ls_record(), ls_record(FOREIGN_MODEL, arch="qwen4exp")],
                      loaded=[ps_record(MODEL, identifier="wrap-lmstudio")],
                      supervisor=DAEMON_RUNNING_DESKTOP, probed=True)
    view = models_view(cfg, obs)
    by_model = {m["model"]: m for m in view["models"]}
    assert by_model[MODEL]["resident"] is True
    assert by_model[MODEL]["state"] == "idle" and by_model[MODEL]["queued"] == 0
    assert by_model[MODEL]["ttl_ms"] == 900000
    assert by_model[MODEL]["architecture"] == "qwen3"
    assert by_model[MODEL]["last_used_age_s"] < 60
    other = by_model[FOREIGN_MODEL]
    assert other["resident"] is False and other["held_by"] == MODEL
    assert other["architecture"] == "qwen4exp"
    service = by_model["other-model"]
    assert service["kind"] == "service" and service["resident"] is None
    unrouted = [u["model"] for u in view["unrouted"]]
    assert unrouted == [], unrouted                # every store model is claimed here


def test_models_view_surfaces_store_discovery(tmp_path):
    cfg = lm_config(tmp_path, models=(MODEL, "phantom-model"))
    obs = Observation(store=[ls_record(), ls_record("qwen3-vl-8b-instruct",
                                                    arch="qwen3vl")],
                      supervisor=DAEMON_RUNNING_DESKTOP, probed=True)
    rows = {m["model"]: m for m in models_view(cfg, obs)["models"]}
    assert "known_to_lmstudio" not in rows[MODEL]        # in the index: no flag
    assert rows["phantom-model"]["known_to_lmstudio"] is False
    unrouted = models_view(cfg, obs)["unrouted"]
    assert [u["model"] for u in unrouted] == ["qwen3-vl-8b-instruct"]
    assert unrouted[0]["architecture"] == "qwen3vl"


# Verbatim from `lms ls --json` on this box. Two artifacts that are not chat
# models, and an architecture check lets both through: the projector says
# `type: "llm"` with a `clip` architecture (and llama.cpp does mention `clip`),
# and the embedder is a perfectly loadable 84 MB GGUF.
EMBEDDING_RECORD = {
    "type": "embedding", "modelKey": "text-embedding-nomic-embed-text-v1.5",
    "format": "gguf", "displayName": "Nomic Embed Text v1.5",
    "publisher": "nomic-ai",
    "path": "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf",
    "sizeBytes": 84106624, "architecture": "nomic-bert",
    "quantization": {"name": "Q4_K_M", "bits": 4}, "maxContextLength": 2048,
}
MMPROJ_RECORD = {
    "type": "llm", "modelKey": "google/gemma-4-e2b-it-qat-q4_0-gguf/gemma-4-e2b-it-mmproj.gguf",
    "format": "gguf", "displayName": "Gemma 4 E2B Instruct Mmproj", "publisher": "google",
    "path": "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B-it-mmproj.gguf",
    "sizeBytes": 986833664, "paramsString": "476M", "architecture": "clip",
    "quantization": {"name": "Q4_0", "bits": 4}, "vision": False,
    "trainedForToolUse": False, "maxContextLength": 4096,
}
ROUTABLE_RECORD = ls_record("gemma-4-e4b-it-qat", arch="gemma4", vision=True)


def test_an_embedding_model_is_not_a_chat_model(tmp_path):
    cfg = lm_config(tmp_path)
    obs = observe(cfg.lmstudio, FakeClient(store=[EMBEDDING_RECORD]))
    why = route_refusal(cfg.lmstudio, cfg.backends[0],
                        "text-embedding-nomic-embed-text-v1.5", obs)
    assert "not a chat model" in why and "embedding" in why
    # ...and the readout says the same thing, in a field rather than prose.
    row = next(u for u in models_view(cfg, obs)["unrouted"]
               if u["reason"] == "not_a_chat_model")
    assert row["model"] == "text-embedding-nomic-embed-text-v1.5"
    assert row["routeable"] is False and row["type"] == "embedding"


def test_a_projector_sidecar_is_not_a_model(tmp_path):
    """The vendor calls this an llm. It is the vision encoder that accompanies one.

    Loading it is not an error -- a 476M CLIP weights file would load and produce
    garbage, which is the outcome admission exists to prevent. Only the file name
    admits what it is, so the name is the rule.
    """
    cfg = lm_config(tmp_path)
    obs = observe(cfg.lmstudio, FakeClient(store=[MMPROJ_RECORD]))
    why = route_refusal(cfg.lmstudio, cfg.backends[0], MMPROJ_RECORD["modelKey"], obs)
    assert "multimodal projector sidecar" in why and "clip" not in why
    row = next(u for u in models_view(cfg, obs)["unrouted"]
               if u["model"] == MMPROJ_RECORD["modelKey"])
    assert row["routeable"] is False and row["reason"] == "not_a_chat_model"


def test_check_config_refuses_a_declared_sidecar(tmp_path):
    """Declaring it in `models` is a config error, not a surprise at request time."""
    cfg = lm_config(tmp_path, models=(MMPROJ_RECORD["modelKey"],
                                      "text-embedding-nomic-embed-text-v1.5"))
    obs = observe(cfg.lmstudio,
                  FakeClient(store=[MMPROJ_RECORD, EMBEDDING_RECORD]))
    errors, _ = validate(cfg, obs)
    assert any("multimodal projector sidecar" in e for e in errors), errors
    # The same run still reports the embedder: one bad entry does not stop the audit.
    assert any("not a chat model" in e for e in errors), errors


def test_unrouted_rows_say_why_they_are_unrouted(tmp_path):
    """A count of unrouted models is worthless without the reason.

    "Not declared" (an operator gap) and "no engine here can run it" (a fact about
    the packs) have to be distinguishable, or every new model in the store looks
    like a mistake in the config.
    """
    home = make_home(tmp_path, arch_tokens=("qwen3", "llama", "clip", "gemma4"))
    cfg = lm_config(tmp_path, home=home, with_service=False,
                    runtime_extra='excluded_archs = ["strata-ple"]\n')
    store = [ls_record(), ROUTABLE_RECORD, MMPROJ_RECORD, EMBEDDING_RECORD,
             ls_record(FOREIGN_MODEL, arch="strata-ple")]
    rows = {u["model"]: u for u in
            models_view(cfg, observe(cfg.lmstudio, FakeClient(store=store)))["unrouted"]}
    assert rows["gemma-4-e4b-it-qat"] == {
        **rows["gemma-4-e4b-it-qat"], "routeable": True, "reason": None,
        "why": None}                                 # nobody declared it: that is all
    assert rows[MMPROJ_RECORD["modelKey"]]["reason"] == "not_a_chat_model"
    assert rows["text-embedding-nomic-embed-text-v1.5"]["reason"] == "not_a_chat_model"
    assert rows[FOREIGN_MODEL]["reason"] == "architecture"      # excluded_archs
    assert "strata-ple" in rows[FOREIGN_MODEL]["why"]


def test_models_view_when_lmstudio_is_absent(tmp_path):
    cfg = load_config(EXAMPLE)
    view = models_view(cfg, None)
    assert view["lmstudio"] == {"configured": False}
    assert view["models"] and all(m["kind"] == "service" for m in view["models"])


def test_runtime_view_is_the_control_plane_readout(tmp_path):
    home = make_home(tmp_path, packs=((PACK_CUDA12, "2.89.0"),),
                     selected=(PACK_CUDA12, "2.86.1"),
                     cli_prefs={"lastLoadedModels": ["qwen3-4b-instruct-2507"]})
    cfg = lm_config(tmp_path, home=home)
    client = FakeClient(
        store=[ls_record()], loaded=[ps_record("hand-loaded", identifier="ui")],
        supervisor=DAEMON_RUNNING_DESKTOP, server=SERVER_UP,
        selected={"name": PACK_CUDA12, "version": "2.86.1"},
        prefs={"lastLoadedModels": [MODEL]})
    view = runtime_view(cfg, observe(cfg.lmstudio, client))
    assert view["configured"] is True
    assert view["supervisor"]["mode"] == "desktop_app"
    assert view["supervisor"]["version"] == "0.4.32+3"
    assert view["supervisor"]["llmster_installed"] is False
    assert view["server"]["configured_port"] == 1234 and view["server"]["jit_loading"] is False
    assert view["engine"]["drift"] is True and view["engine"]["want"]["version"] == "2.89.0"
    assert view["unmanaged_loaded"][0]["modelKey"] == "hand-loaded"
    assert view["lmstudio_may_reload"] == [MODEL]
    assert view["policy"]["jit"] == "require_off"
    assert view["backends"] == ["lmstudio"]


def test_runtime_view_without_a_runtime_table(tmp_path):
    cfg = load_config(EXAMPLE)
    assert runtime_view(cfg, None) == {
        "configured": False, "reason": "no [runtime.lmstudio] table in the config"}


def test_snapshot_cache_avoids_repeated_probing(tmp_path):
    cfg = lm_config(tmp_path)
    client = FakeClient(store=[ls_record()])
    wrap = Wrap(cfg, lms=client)
    wrap.lmstudio_snapshot()
    wrap.lmstudio_snapshot()
    wrap.lmstudio_snapshot()
    assert client.calls.count("daemon status") == 1        # cached
    wrap.lmstudio_snapshot(refresh=True)
    assert client.calls.count("daemon status") == 2
    assert wrap.lmstudio_client() is client                 # injection respected


def test_snapshot_without_runtime_is_none(tmp_path):
    cfg = load_config(EXAMPLE)
    assert Wrap(cfg).lmstudio_snapshot() is None
    assert Wrap(cfg).lmstudio_client() is None


# --- the wrapper's own behaviour around an unowned backend ------------------

def test_management_endpoints_report_and_are_gated(tmp_path):
    ports = []
    fake = test_wrap.fake_backend_server(ports)
    cfg = lm_config(tmp_path, models=(MODEL,))
    cfg.backends[1].base_url = f"http://127.0.0.1:{ports[0]}"
    client = FakeClient(store=[ls_record()], loaded=[ps_record()])
    srv, port = test_wrap.serve(Wrap(cfg, lms=client))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/wrap/models")
        body = json.loads(conn.getresponse().read())
        assert any(m["model"] == MODEL and m["resident"] for m in body["models"])
        conn.request("GET", "/wrap/runtime")
        body = json.loads(conn.getresponse().read())
        assert body["supervisor"]["mode"] == "desktop_app"
        conn.request("GET", "/wrap/state")
        state = json.loads(conn.getresponse().read())
        kinds = {b["name"]: b["kind"] for b in state["backends"]}
        assert kinds == {"polystrata": "service", "lmstudio": "lmstudio"}
    finally:
        srv.shutdown(); fake.shutdown()


def test_management_endpoints_respect_admin_auth(tmp_path):
    cfg = lm_config(tmp_path)
    cfg.admin_auth, cfg.admin_token = True, "s3cr3t"
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()])))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        assert test_wrap.status(conn, "GET", "/wrap/models") == 401
        assert test_wrap.status(conn, "GET", "/wrap/runtime") == 401
        token = {"Authorization": "Bearer s3cr3t"}
        assert test_wrap.status(conn, "GET", "/wrap/models", token) == 200
        assert test_wrap.status(conn, "GET", "/wrap/runtime", token) == 200
    finally:
        srv.shutdown()


def test_unowned_backend_cannot_be_started_or_stopped(tmp_path):
    cfg = lm_config(tmp_path)
    b = cfg.backend_named("lmstudio")
    for fn in (ensure_started, stop_backend):
        try:
            fn(b)
            assert False, f"expected RuntimeError from {fn.__name__}"
        except RuntimeError as e:
            assert "supervisor" in str(e)


def test_management_refuses_to_lifecycle_an_unowned_backend(tmp_path):
    cfg = lm_config(tmp_path)
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()])))

    def post(path):
        conn.request("POST", path)
        resp = conn.getresponse()
        body = resp.read()                        # always drained: keep-alive
        return resp.status, (json.loads(body) if body else {})

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        status, body = post("/wrap/services/lmstudio/start")
        assert status == 501 and "belongs to LM Studio" in body["error"]
        # refusal is symmetric: it cannot be stopped or restarted either
        for verb in ("stop", "restart"):
            assert post(f"/wrap/services/lmstudio/{verb}")[0] == 501
        # an unknown name is still a 404, not a 501
        assert post("/wrap/services/nobody/start")[0] == 404
    finally:
        srv.shutdown()


def test_proxy_fails_fast_when_the_rest_server_is_down(tmp_path):
    """A 502 that names the stage, not a hang and not a traceback.

    With ownership left to the operator, `lms server start` is never attempted:
    that is phase 1's behaviour and it stays the default for a wrapper that was
    not told to own the server.
    """
    cfg = lm_config(tmp_path, runtime_extra='server_ownership = "never"\n')
    cfg.backends[1].base_url = f"http://127.0.0.1:{test_wrap.free_port()}"
    driver = FakeDriver(cfg.lmstudio)
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()]),
                                     driver=driver))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": MODEL, "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 502
        assert "server_ownership" in body["error"] and body["backend"] == "lmstudio"
        assert driver.calls == [], "the wrapper must not start what it does not own"
    finally:
        srv.shutdown()


def test_proxy_starts_the_rest_server_when_the_wrapper_owns_it(tmp_path):
    """The same request, with ownership granted: started, then served.

    The backend points at a closed port until the driver's `server_up()` opens
    one, which is exactly how it looks on a real box at 03:00.
    """
    ports = []
    cfg = lm_config(tmp_path)
    backend = cfg.backends[1]
    backend.base_url = "http://127.0.0.1:1"        # nothing is listening yet
    backend.start_timeout_s = 20

    driver = FakeDriver(cfg.lmstudio)

    def server_up():
        driver.calls.append(("server", "start"))
        test_wrap.fake_backend_server(ports)       # the REST server "comes up"
        backend.base_url = f"http://127.0.0.1:{ports[0]}"
        driver.server_started_by_us = True
        return "started"

    driver.server_up = server_up
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()]),
                                     driver=driver))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": MODEL, "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == 200, data
        assert ("server", "start") in driver.calls
        assert driver.server_started_by_us is True
        # residency asked for the model the client named, at the configured ctx
        assert ("load", MODEL, "wrap-lmstudio") in driver.calls
        assert driver.last_ensure["context_length"] == cfg.lmstudio.load.context_length
        assert driver.last_ensure["ttl_s"] == backend.idle_timeout_s
    finally:
        srv.shutdown()


def test_proxy_reports_why_the_server_would_not_start(tmp_path):
    """`lms server start` failing is a 502 with LM Studio's reason, not a hang."""
    cfg = lm_config(tmp_path)
    cfg.backends[1].base_url = f"http://127.0.0.1:{test_wrap.free_port()}"
    driver = FakeDriver(server_up_raises="lms server start failed rc=1: port busy")
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()]),
                                     driver=driver))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": MODEL, "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 502 and "port busy" in body["error"], body
        assert cfg.backends[1].requests == 0
    finally:
        srv.shutdown()


def test_proxy_refuses_a_model_the_engine_cannot_run(tmp_path):
    """With a policy declared, the proxy fails fast instead of starting a doomed load."""
    ports = []
    fake = test_wrap.fake_backend_server(ports)      # health answers 200: server "up"
    cfg = lm_config(tmp_path, models=(MODEL, "never-downloaded"),
                    runtime_extra='excluded_archs = ["qwen4exp"]\n')
    cfg.backends[1].base_url = f"http://127.0.0.1:{ports[0]}"
    client = FakeClient(store=[ls_record(MODEL, arch="qwen4exp")],     # not in stock packs
                        supervisor=DAEMON_RUNNING_DESKTOP, server=SERVER_UP)
    srv, port = test_wrap.serve(Wrap(cfg, lms=client))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": MODEL, "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 503 and "cannot serve" in body["error"], body
        assert "qwen4exp" in body["error"] and body["backend"] == "lmstudio"
        # a model LM Studio has never heard of is refused the same way
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": "never-downloaded", "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 503 and "not in LM Studio's model store" in body["error"]
        # and nothing was forwarded to the backend: refusal is not a proxy miss
        assert cfg.backends[1].requests == 0
    finally:
        srv.shutdown(); fake.shutdown()


def test_proxy_passes_through_to_a_backend_it_does_not_own(tmp_path):
    """The point of the exercise: serve it without ever spawning it."""
    ports = []
    fake = test_wrap.fake_backend_server(ports)
    cfg = lm_config(tmp_path)
    cfg.backends[1].base_url = f"http://127.0.0.1:{ports[0]}"
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()]),
                                     driver=FakeDriver()))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": MODEL, "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == 200 and data["choices"][0]["message"]["content"] == "hola"
        assert cfg.backends[1].requests == 1
        backend = cfg.backends[1]
        deadline = time.time() + 5          # the counter drops in the handler's finally
        while time.time() < deadline and backend.in_flight:
            time.sleep(0.05)
        assert backend.in_flight == 0
    finally:
        srv.shutdown(); fake.shutdown()


def test_reaper_ignores_backends_it_does_not_own(tmp_path):
    """The guard must be ownership, not the health check: both are 'healthy'."""
    ports = []
    live = test_wrap.fake_backend_server(ports)          # answers anything with 200
    port = test_wrap.free_port()
    owned = Backend(name="stub", base_url=f"http://127.0.0.1:{port}",
                    command=[sys.executable, "-c", test_wrap._stub_script(port),
                             str(port)], idle_timeout_s=1, start_timeout_s=20)
    unowned = Backend(name="lm", base_url=f"http://127.0.0.1:{ports[0]}",
                      kind="lmstudio", idle_timeout_s=1, models=["m"],
                      identifier="wrap-lm")
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[owned, unowned])
    wrap = Wrap(cfg, reaper_interval_s=0.05)
    try:
        ensure_started(owned)
        assert backend_healthy(unowned) is True          # would otherwise be reaped
        owned.last_activity = unowned.last_activity = time.time() - 3600
        threading.Thread(target=wrap.reaper, daemon=True).start()
        deadline = time.time() + 10
        while time.time() < deadline and owned.process is not None:
            time.sleep(0.05)
        assert owned.process is None, "reaper should still stop what it started"
        assert unowned.started_by_us is False and unowned.process is None
    finally:
        wrap.stop_reaper()
        stop_backend(owned)
        live.shutdown()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    stopped = {e["backend"] for e in events if e.get("event") == "idle_stop"}
    assert stopped == {"stub"}, events


# --- the driver (phase 2) ----------------------------------------------------

class FakeDriver:
    """Duck-typed LmStudioDriver: records what the wrapper asked for.

    The wrapper's job is deciding *when* to act; this checks that decision
    without a live LM Studio. Command construction itself is tested separately,
    against a stub process.
    """

    def __init__(self, rt=None, rows=None, server_up_raises=None):
        self.rt = rt or lmstudio.LmsRuntime()
        self.rows = list(rows or [])
        self.client = self                      # the reaper reads ps() off the driver
        self.calls = []
        self.server_started_by_us = False
        self.server_up_raises = server_up_raises
        self.last_ensure = None

    def ps(self):
        return list(self.rows)

    def server_up(self):
        self.calls.append(("server", "start"))
        if self.server_up_raises:
            raise lmstudio.LmsError(self.server_up_raises)
        self.server_started_by_us = True
        return "started"

    def server_down(self):
        self.calls.append(("server", "stop"))
        self.server_started_by_us = False
        return True

    def ensure_resident(self, identifier, model_key, **kwargs):
        self.calls.append(("load", model_key, identifier))
        self.last_ensure = kwargs
        already = next((r for r in self.rows if r.get("identifier") == identifier
                        and r.get("modelKey") == model_key), None)
        if already is None:
            self.rows = [r for r in self.rows if r.get("identifier") != identifier]
            self.rows.append({"identifier": identifier, "modelKey": model_key,
                              "status": "idle"})
        return {"action": "kept" if already else "loaded",
                "row": already or self.rows[-1]}

    def unload_if_ours(self, identifier, drain_timeout_s=30.0, in_flight=None):
        self.calls.append(("unload", identifier))
        before = len(self.rows)
        self.rows = [r for r in self.rows if r.get("identifier") != identifier]
        return "unloaded" if len(self.rows) < before else "absent"


def make_driver(tmp_path, client=None, argv=None, **runtime_kw):
    """A driver over a fake home: JIT off, and no real LM Studio within reach.

    Tests that only care about argv still need somewhere for the JIT check to
    read; leaving it at the default home would make the suite depend on what
    the machine running it happens to have installed.
    """
    rt = lmstudio.LmsRuntime(home=str(make_home(tmp_path)), **runtime_kw)
    if client is None and argv is None:
        # The load path reads `lms runtime ls` as well now, so a driver built here
        # with a real client and no argv would spawn the installed LM Studio. The
        # suite must never touch it: this argv prints nothing and exits 0, which
        # every read probe treats as "no information" rather than as an error.
        argv = [sys.executable, "-c", "raise SystemExit(0)"]
    return lmstudio.LmStudioDriver(rt, client=client, argv=argv)


def test_driver_allowlist_has_no_kill_path():
    assert lmstudio.MUTATING == {("load",), ("unload",), ("server", "start"),
                                 ("server", "stop")}
    flat = {word for sub in lmstudio.MUTATING for word in sub}
    for forbidden in ("kill", "delete", "restart", "download", "get", "import",
                      "upload", "chat"):
        assert forbidden not in flat, f"{forbidden} must not be reachable"


def test_driver_refuses_anything_outside_the_allowlist(tmp_path):
    driver = make_driver(tmp_path, argv=[sys.executable, "-c", "raise SystemExit(9)"])
    for sub in (("daemon", "down"), ("runtime", "use"), ("model", "delete"),
                ("server", "restart")):
        with pytest.raises(lmstudio.LmsError) as exc:
            driver._exec(sub)
        assert "allowlist" in str(exc.value)


def test_load_builds_the_verified_command(tmp_path):
    """`lms load` argv, recorded by a stub process before it refuses the call."""
    driver = make_driver(tmp_path, argv=make_stub(tmp_path, {}))
    with pytest.raises(lmstudio.LmsError):        # the stub knows no mutating verbs
        driver.load("model-x", "wrap-lmstudio", ttl_s=900, context_length=4096,
                    gpu="0.7", parallel=2)
    logged = [line.strip() for line in
              (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    # The exact vector `lms load --help` documents -- and no --json, which only
    # the status subcommands document (docs/LMSTUDIO.md, Driver seam). The engine
    # check runs first, so the table is the first thing this driver asked for.
    assert logged[0] == "runtime ls"
    assert logged[-1] == ("load model-x -c 4096 --gpu 0.7 --parallel 2 --ttl 900 "
                          "--identifier wrap-lmstudio -y")
    assert not any("--json" in line for line in logged)


@pytest.mark.parametrize("kwargs,fragment", [
    (dict(ttl_s=0), "never unloads"),
    (dict(ttl_s="soon"), "whole number"),
    (dict(context_length=0), ">= 1"),
    (dict(gpu="sometimes"), "between 0 and 1"),
    (dict(gpu=4), "between 0 and 1"),
    (dict(parallel=0), ">= 1"),
])
def test_load_arguments_are_refused_before_the_subprocess(tmp_path, kwargs, fragment):
    driver = make_driver(tmp_path, argv=[sys.executable, "-c", "raise SystemExit(9)"])
    with pytest.raises(lmstudio.LmsError, match=fragment):
        driver.load("model-x", "wrap-lmstudio", **kwargs)


def test_load_never_omits_the_identifier(tmp_path):
    """Without --identifier, unload becomes guesswork."""
    driver = make_driver(tmp_path, argv=[sys.executable, "-c", "raise SystemExit(9)"])
    with pytest.raises(lmstudio.LmsError, match="identifier"):
        driver.load("model-x", "   ")
    with pytest.raises(lmstudio.LmsError, match="model_key"):
        driver.load(None, "wrap-lmstudio")


def test_unload_never_evicts_everything(tmp_path):
    """`lms unload` with no argument prompts, and --all is someone else's model."""
    calls = []
    driver = make_driver(tmp_path)
    driver._exec = lambda sub, *flags, **kw: calls.append((sub, flags)) or "ok"
    assert driver.unload("wrap-lmstudio") == "ok"
    assert calls == [(("unload",), ("wrap-lmstudio",))]
    for bad in ("", "   ", None):
        with pytest.raises(lmstudio.LmsError, match="identifier"):
            driver.unload(bad)


def test_server_up_refuses_when_the_supervisor_is_down():
    driver = lmstudio.LmStudioDriver(lmstudio.LmsRuntime(),
                                     client=FakeClient(supervisor=DAEMON_DOWN),
                                     argv=[sys.executable, "-c", "raise SystemExit(9)"])
    with pytest.raises(lmstudio.LmsError, match="supervisor not running"):
        driver.server_up()
    assert driver.server_started_by_us is False


def test_server_up_is_idempotent_and_ownership_is_tracked():
    client = FakeClient(server=SERVER_UP)
    driver = lmstudio.LmStudioDriver(lmstudio.LmsRuntime(), client=client)
    driver._exec = lambda *a, **k: "ok"
    assert driver.server_up() == "running"                 # already up: hands off
    assert driver.server_started_by_us is False
    assert driver.server_down() is False                   # not ours to stop
    client.server = SERVER_DOWN
    assert driver.server_up() == "started"
    assert driver.server_started_by_us is True
    assert driver.server_down() is True
    assert driver.server_started_by_us is False


def test_driver_refuses_to_act_while_jit_is_on():
    """The JIT rule is a precondition of every load, not only of check-config."""
    driver = lmstudio.LmStudioDriver(
        lmstudio.LmsRuntime(),
        client=FakeClient(settings={"justInTimeModelLoading": True}))
    driver._exec = lambda *a, **k: "ok"
    with pytest.raises(lmstudio.LmsError, match="just-in-time"):
        driver.load("model-x", "wrap-lmstudio", ttl_s=900)


def fake_lms(driver, calls=None):
    """A subprocess stand-in that moves `ps` the way `lms` would.

    The driver waits for a load to show up in `lms ps`; if a test stubbed the
    subprocess without moving that list, the driver would correctly report that
    LM Studio never honoured the request -- so the fake has to keep residency
    state consistent.
    """
    def run(sub, *flags, **kw):
        if calls is not None:
            calls.append((" ".join(sub), *flags))
        if sub == ("load",):
            key, ident = flags[0], flags[flags.index("--identifier") + 1]
            driver.client.loaded = [r for r in driver.client.loaded
                                    if r.get("identifier") != ident]
            driver.client.loaded.append(ps_record(key, identifier=ident))
        elif sub == ("unload",):
            driver.client.loaded = [r for r in driver.client.loaded
                                    if r.get("identifier") != flags[0]]
        return "ok"
    return run


def test_ensure_resident_never_two():
    driver = lmstudio.LmStudioDriver(lmstudio.LmsRuntime(),
                                     client=FakeClient(loaded=[ps_record(MODEL)]))
    calls = []
    driver._exec = fake_lms(driver, calls)
    out = driver.ensure_resident("wrap-lmstudio", "other-model", ours=("wrap-lmstudio",))
    assert out["action"] == "loaded"
    assert calls[0] == ("unload", "wrap-lmstudio")          # unload before switch
    assert calls[1][0] == "load" and calls[1][1] == "other-model"
    assert "--identifier" in calls[1] and "wrap-lmstudio" in calls[1]


def test_ensure_resident_keeps_what_is_already_warm():
    driver = lmstudio.LmStudioDriver(lmstudio.LmsRuntime(),
                                     client=FakeClient(loaded=[ps_record(MODEL)]))
    driver._exec = lambda *a, **k: pytest.fail("must not mutate a warm model")
    assert driver.ensure_resident("wrap-lmstudio", MODEL)["action"] == "kept"


def test_ensure_resident_refuses_something_elses_model():
    """Two models on one card is an OOM crash, so the default is to refuse."""
    driver = lmstudio.LmStudioDriver(
        lmstudio.LmsRuntime(),
        client=FakeClient(loaded=[ps_record("gui-chat", identifier="chat")]))
    calls = []
    driver._exec = fake_lms(driver, calls)
    with pytest.raises(lmstudio.LmsError) as exc:
        driver.ensure_resident("wrap-lmstudio", MODEL, ours=("wrap-lmstudio",))
    assert "gui-chat" in str(exc.value) and "allow_foreign_resident" in str(exc.value)
    assert calls == []
    # the escape hatch the message names actually works
    out = driver.ensure_resident("wrap-lmstudio", MODEL, ours=("wrap-lmstudio",),
                                 allow_foreign=True, timeout_s=1)
    assert out["action"] == "loaded" and calls[0][0] == "load"


def test_ensure_resident_reports_a_load_lms_silent_about():
    """`lms load` returning success while `ps` stays empty is a failure, not luck."""
    driver = lmstudio.LmStudioDriver(lmstudio.LmsRuntime(), client=FakeClient(loaded=[]))
    driver._exec = lambda *a, **k: "ok"
    with pytest.raises(lmstudio.LmsError, match="without"):
        driver.ensure_resident("wrap-lmstudio", MODEL, timeout_s=0.2)


def test_drain_waits_for_a_generation_to_finish():
    driver = lmstudio.LmStudioDriver(
        lmstudio.LmsRuntime(),
        client=FakeClient(loaded=[ps_record(MODEL, status="generating")]))
    assert driver.drain("wrap-lmstudio", timeout_s=0.2, poll_s=0.05) is False
    driver.client.loaded = [ps_record(MODEL)]
    assert driver.drain("wrap-lmstudio", timeout_s=0.2, poll_s=0.05) is True
    # our own counter counts too: `ps` can lag the wrapper's accounting
    assert driver.drain("wrap-lmstudio", timeout_s=0.2, poll_s=0.05,
                        in_flight=lambda: 1) is False


def test_reaper_closes_the_rest_server_it_opened(tmp_path):
    """Only what we started, and only when nothing of ours is left."""
    driver = FakeDriver()
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[
        Backend(name="lm", base_url="http://127.0.0.1:1", kind="lmstudio",
                identifier="wrap-lm", models=["m"], server_idle_timeout_s=1.0)])
    wrap = Wrap(cfg, driver=driver)
    driver.server_up()
    b = cfg.backends[0]
    b.last_activity = time.time() - 3600
    wrap._reap_lmstudio(time.time())
    assert ("server", "stop") in driver.calls
    assert driver.server_started_by_us is False
    assert any(e.get("event") == "server_stop"
               for e in (json.loads(x) for x in log.read_text().splitlines()))
    # and it keeps the server up while a model of ours is still resident
    driver2 = FakeDriver(rows=[{"identifier": "wrap-lm", "modelKey": "m"}])
    wrap2 = Wrap(cfg, driver=driver2)
    driver2.server_up()
    b.last_activity = time.time() - 3600
    wrap2._reap_lmstudio(time.time())
    assert ("server", "stop") not in driver2.calls


def test_reaper_unloads_an_idle_model_we_own(tmp_path):
    """`--ttl` is the primary; this is the backstop, and it logs what it did."""
    row = ps_record("m", identifier="wrap-lm")
    row["lastUsedTime"] = int((time.time() - 3600) * 1000)
    driver = FakeDriver(rows=[row])
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[
        Backend(name="lm", base_url="http://127.0.0.1:1", kind="lmstudio",
                identifier="wrap-lm", models=["m"], idle_timeout_s=1.0)])
    Wrap(cfg, driver=driver)._reap_lmstudio(time.time())
    assert ("unload", "wrap-lm") in driver.calls
    events = [json.loads(x) for x in log.read_text().splitlines()]
    stop = [e for e in events if e.get("event") == "idle_stop"]
    assert stop and stop[0]["backend"] == "lm" and stop[0]["outcome"] == "unloaded"
    # never sleep means never sleep
    driver2 = FakeDriver(rows=[row])
    cfg.backends[0].idle_timeout_s = 0
    Wrap(cfg, driver=driver2)._reap_lmstudio(time.time())
    assert not any(c[0] == "unload" for c in driver2.calls)


def test_the_reaper_trusts_the_fresher_of_the_two_clocks(tmp_path):
    """LM Studio's `lastUsedTime` can lag a request the wrapper is serving."""
    row = ps_record("m", identifier="wrap-lm")
    row["lastUsedTime"] = int((time.time() - 3600) * 1000)
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[
        Backend(name="lm", base_url="http://127.0.0.1:1", kind="lmstudio",
                identifier="wrap-lm", models=["m"], idle_timeout_s=1.0)])
    b = cfg.backends[0]
    b.last_activity = time.time()                 # a request just arrived
    driver = FakeDriver(rows=[row])
    Wrap(cfg, driver=driver)._reap_lmstudio(time.time())
    assert not any(c[0] == "unload" for c in driver.calls)
    b.last_activity = time.time() - 3600          # now both agree it is asleep
    Wrap(cfg, driver=driver)._reap_lmstudio(time.time())
    assert ("unload", "wrap-lm") in driver.calls


def test_the_log_records_the_ttl_firing_not_only_our_own_unloads(tmp_path):
    """`--ttl` is invisible unless someone watches `lms ps`; the reaper does."""
    row = ps_record("m", identifier="wrap-lm")
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[
        Backend(name="lm", base_url="http://127.0.0.1:1", kind="lmstudio",
                identifier="wrap-lm", models=["m"], idle_timeout_s=60.0)])
    driver = FakeDriver(rows=[row])
    wrap = Wrap(cfg, driver=driver)
    wrap._reap_lmstudio(time.time())                  # sees it resident
    driver.rows = []                                  # LM Studio's evictor took it
    wrap._reap_lmstudio(time.time() + 5)
    events = [json.loads(x) for x in log.read_text().splitlines()]
    slept = [e for e in events if e.get("event") == "sleep"]
    assert slept and slept[0]["model"] == "m" and slept[0]["reason"] == "evicted"
    assert slept[0]["resident_for_s"] >= 5
    # and no second event if it stays gone
    wrap._reap_lmstudio(time.time() + 10)
    events = [json.loads(x) for x in log.read_text().splitlines()]
    assert len([e for e in events if e.get("event") == "sleep"]) == 1


def test_our_own_unload_is_logged_once_not_as_a_mysterious_sleep(tmp_path):
    """The reaper's idle_stop already explains that one; no follow-up sleep."""
    row = ps_record("m", identifier="wrap-lm")
    row["lastUsedTime"] = int((time.time() - 3600) * 1000)
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[
        Backend(name="lm", base_url="http://127.0.0.1:1", kind="lmstudio",
                identifier="wrap-lm", models=["m"], idle_timeout_s=1.0)])
    driver = FakeDriver(rows=[row])
    wrap = Wrap(cfg, driver=driver)
    wrap._reap_lmstudio(time.time())                  # unloads it
    wrap._reap_lmstudio(time.time() + 1)              # now it is gone
    events = [json.loads(x) for x in log.read_text().splitlines()]
    assert [e["event"] for e in events] == ["idle_stop"], events


def test_a_switch_is_logged_as_the_old_model_leaving(tmp_path):
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[
        Backend(name="lm", base_url="http://127.0.0.1:1", kind="lmstudio",
                identifier="wrap-lm", models=["m", "n"], idle_timeout_s=60.0)])
    driver = FakeDriver(rows=[ps_record("m", identifier="wrap-lm")])
    wrap = Wrap(cfg, driver=driver)
    wrap._reap_lmstudio(time.time())
    driver.rows = [ps_record("n", identifier="wrap-lm")]      # switched
    wrap._reap_lmstudio(time.time() + 3)
    events = [json.loads(x) for x in log.read_text().splitlines()]
    slept = [e for e in events if e.get("event") == "sleep"]
    assert len(slept) == 1 and slept[0]["model"] == "m" and slept[0]["reason"] == "switch"


def test_runtime_view_shows_what_we_loaded_ourselves(tmp_path):
    """Phase 2 loads models, so its own rows must be visible without `lms ps`."""
    cfg = lm_config(tmp_path)
    obs = observe(cfg.lmstudio, FakeClient(
        store=[ls_record()],
        loaded=[ps_record(MODEL), ps_record("gui-thing", identifier="chat")]))
    view = lmstudio.runtime_view(cfg, obs, FakeDriver(cfg.lmstudio))
    assert [r["modelKey"] for r in view["resident"]] == [MODEL]
    assert view["resident"][0]["idle_for_s"] < 60
    assert view["resident"][0]["identifier"] == "wrap-lmstudio"
    assert [r["identifier"] for r in view["unmanaged_loaded"]] == ["chat"]
    assert view["loaded_count"] == 2


def test_cli_output_is_decoded_as_utf8(tmp_path, monkeypatch):
    """`lms` writes UTF-8; the default here is the ANSI codepage (observed crash)."""
    import subprocess as sp

    calls = []

    def fake_run(cmd, **kw):
        calls.append(kw)
        return sp.CompletedProcess(cmd, 0, json.dumps([{"modelKey": "café-✓-7b"}]), "")

    monkeypatch.setattr(lmstudio.subprocess, "run", fake_run)
    home = make_home(tmp_path)
    rows = lmstudio.LmsClient(lmstudio.LmsRuntime(home=str(home))).ls()
    assert rows[0]["modelKey"] == "café-✓-7b"          # mangled, or it raised

    driver = make_driver(tmp_path)
    driver.load("m", "wrap-x", ttl_s=60)
    assert calls[-1]["encoding"] == "utf-8" and calls[-1]["errors"] == "replace"
    assert calls[0]["encoding"] == "utf-8"


def test_resident_pin_refuses_a_different_model_rather_than_loading_it(tmp_path):
    """resident = "x" is a promise about which model is warm, not a hint."""
    cfg = lm_config(tmp_path, models=(MODEL, "other-model"),
                    extra='resident = "other-model"\n')
    driver = FakeDriver()
    wrap = Wrap(cfg, lms=FakeClient(store=[ls_record(), ls_record("other-model")]),
                driver=driver)
    b = cfg.backends[1]
    with pytest.raises(RuntimeError, match="pins one model"):
        wrap.ensure_resident(b, MODEL)
    assert driver.calls == []
    wrap.ensure_resident(b, "other-model")           # the pinned one is fine
    assert ("load", "other-model", "wrap-lmstudio") in driver.calls


def test_a_second_backend_is_not_treated_as_our_own_residency(tmp_path):
    """One card, one model: another backend's model is foreign until phase 4.

    The driver refuses foreign residents unless the caller says which
    identifiers are "ours"; if the wrapper volunteered its other backends, the
    refusal would quietly disappear and two models would land on the GPU.
    """
    cfg = lm_config(tmp_path)
    cfg.backends.append(Backend(name="second", base_url="http://127.0.0.1:2",
                                kind="lmstudio", identifier="wrap-second",
                                models=["other-model"]))
    driver = FakeDriver(cfg.lmstudio,
                        rows=[{"identifier": "wrap-second", "modelKey": "other-model"}])
    Wrap(cfg, lms=FakeClient(store=[ls_record()]), driver=driver).ensure_resident(
        cfg.backends[1], MODEL)
    assert driver.last_ensure.get("ours", ()) == (), driver.last_ensure


# --- engine policy ----------------------------------------------------------

# Verbatim from `lms runtime ls` on the box (0.4.32+3, CLI 8099d2a), trimmed to
# four of the 23 packs. There is no `--json` for this command, so this table *is*
# the contract for "which engine will LM Studio load with".
RUNTIME_LS_TABLE = """
LLM ENGINE                                        SELECTED    MODEL FORMAT
llama.cpp-win-x86_64-avx2@2.86.1                                  GGUF
llama.cpp-win-x86_64-nvidia-cuda-avx2@2.89.0                      GGUF
llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.89.0                    GGUF
llama.cpp-win-x86_64-nvidia-cuda13-avx2@2.89.0       ✓            GGUF
"""


def _two_cuda_packs():
    return [{"name": PACK_CUDA12, "version": "2.89.0", "device": "cuda12", "path": "a"},
            {"name": PACK_CUDA13, "version": "2.89.0", "device": "cuda13", "path": "b"}]


def test_parse_runtime_ls_reads_the_measured_table():
    rows = lmstudio.parse_runtime_ls(RUNTIME_LS_TABLE)
    assert [r["version"] for r in rows] == ["2.86.1", "2.89.0", "2.89.0", "2.89.0"]
    assert [r["selected"] for r in rows] == [False, False, False, True]
    assert rows[0] == {"pack": f"{PACK_CPU}@2.86.1", "name": PACK_CPU,
                       "version": "2.86.1", "selected": False, "format": "GGUF"}
    assert rows[-1]["name"] == PACK_CUDA13


def test_parse_runtime_ls_ignores_everything_that_is_not_a_row():
    assert lmstudio.parse_runtime_ls("") == []
    assert lmstudio.parse_runtime_ls("LLM ENGINE   SELECTED   MODEL FORMAT") == []
    assert lmstudio.parse_runtime_ls("contact ops@example.com for the pack") == []
    # `lms version` decorates with ANSI colours; the table may one day too.
    rows = lmstudio.parse_runtime_ls("\x1b[38;5;166mllama.cpp-x@1.0\x1b[0m   ✓   GGUF")
    assert rows == [{"pack": "llama.cpp-x@1.0", "name": "llama.cpp-x",
                     "version": "1.0", "selected": True, "format": "GGUF"}]


def test_runtime_ls_is_read_only_and_never_asks_for_json(tmp_path, monkeypatch):
    """`lms runtime ls --help` has no --json: passing it would be an error exit."""
    import subprocess as sp

    calls = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return sp.CompletedProcess(cmd, 0, RUNTIME_LS_TABLE, "")

    monkeypatch.setattr(lmstudio.subprocess, "run", fake_run)
    binary = str(tmp_path / "lms.exe")
    client = lmstudio.LmsClient(lmstudio.LmsRuntime(bin=binary))
    assert client.runtime_ls()[-1]["name"] == PACK_CUDA13
    assert calls == [[binary, "runtime", "ls"]], calls
    # and the read side still cannot reach the write side of `runtime`
    for sub in (("runtime", "select"), ("runtime", "remove"), ("runtime", "get")):
        with pytest.raises(lmstudio.LmsError):
            client._spawn(*sub)


def test_a_pack_the_policy_names_is_refused_before_the_load_is_issued(tmp_path):
    """`engine pack missing` is fatal under every drift mode, and cheap.

    The alternative is discovering it three minutes into `lms load` on a 22 GiB
    model, from a message written by somebody else's engine.
    """
    driver = make_driver(tmp_path, client=FakeClient(engines=_two_cuda_packs()[:1]),
                         engine=f"{PACK_CUDA13}@9.9.9")
    calls = []
    driver._exec = fake_lms(driver, calls)
    with pytest.raises(lmstudio.LmsError) as exc:
        driver.load(MODEL, "wrap-lmstudio", ttl_s=60)
    assert "engine pack missing" in str(exc.value)
    assert "lms runtime get" in str(exc.value)      # a remedy that exists
    assert calls == []                              # nothing reached the CLI


def test_engine_drift_refuses_only_under_refuse(tmp_path):
    client = FakeClient(engines=_two_cuda_packs(),
                        selected={"name": PACK_CUDA12, "version": "2.89.0"})
    refused = make_driver(tmp_path, client=client, cuda_family="auto",
                          engine_drift="refuse")
    calls = []
    refused._exec = fake_lms(refused, calls)
    with pytest.raises(lmstudio.LmsError) as exc:
        refused.load(MODEL, "wrap-lmstudio", ttl_s=60)
    assert "engine drift" in str(exc.value) and calls == []

    accepted = make_driver(tmp_path, client=client, cuda_family="auto",
                           engine_drift="ignore")
    accepted._exec = fake_lms(accepted)
    accepted.load(MODEL, "wrap-lmstudio", ttl_s=60)
    # What we remember is what LM Studio loaded on, not what the policy wanted.
    assert accepted._loaded_engine["wrap-lmstudio"]["name"] == PACK_CUDA12


def test_an_engine_change_reloads_a_resident_model(tmp_path):
    """The pack is chosen at load time, so a resident model keeps the old one."""
    client = FakeClient(engines=_two_cuda_packs(), loaded=[ps_record(MODEL)],
                        selected={"name": PACK_CUDA13, "version": "2.89.0"})
    driver = make_driver(tmp_path, client=client, cuda_family="auto",
                         engine_drift="reload")
    calls = []
    driver._exec = fake_lms(driver, calls)
    driver._loaded_engine["wrap-lmstudio"] = {"name": PACK_CUDA12, "version": "2.89.0"}
    out = driver.ensure_resident("wrap-lmstudio", MODEL, ttl_s=60)
    assert out["action"] == "reloaded"
    assert ("unload", "wrap-lmstudio") in calls      # never two, even for a reload
    assert driver._loaded_engine["wrap-lmstudio"]["name"] == PACK_CUDA13


def test_a_resident_model_is_not_churned_without_a_reason(tmp_path):
    client = FakeClient(engines=_two_cuda_packs(), loaded=[ps_record(MODEL)],
                        selected={"name": PACK_CUDA13, "version": "2.89.0"})
    driver = make_driver(tmp_path, client=client, cuda_family="auto",
                         engine_drift="reload")
    calls = []
    driver._exec = fake_lms(driver, calls)
    driver._loaded_engine["wrap-lmstudio"] = {"name": PACK_CUDA13, "version": "2.89.0"}
    assert driver.ensure_resident("wrap-lmstudio", MODEL, ttl_s=60)["action"] == "kept"
    assert calls == []
    # `ignore` said it did not care about engines, so it must not reload either.
    driver._loaded_engine["wrap-lmstudio"] = {"name": PACK_CUDA12, "version": "2.89.0"}
    driver.rt.engine_drift = "ignore"
    assert driver.ensure_resident("wrap-lmstudio", MODEL, ttl_s=60)["action"] == "kept"
    assert calls == []


def test_a_pack_marked_for_deletion_is_not_a_candidate(tmp_path):
    """LM Studio keeps a deleted backend's 600 MB on disk until it reaps it.

    `lms runtime ls` hides those directories; a scan that counts them hands
    `best_engine` a pack the vendor will never select -- drift no operator can
    clear, which then turns into "pack missing" whenever the garbage is collected.
    Measured on this box: 25 pack directories, 23 rows in the table.
    """
    home = make_home(tmp_path, packs=((PACK_CUDA12, "2.89.0"), (PACK_CUDA13, "2.89.0")),
                     selected=(PACK_CUDA12, "2.89.0"))
    client = lmstudio.LmsClient(lmstudio.LmsRuntime(
        home=str(home), bin=str(home / "lms.exe")))
    assert [e["name"] for e in client.installed_engines()] == [PACK_CUDA12, PACK_CUDA13]

    victim = Path(client.installed_engines()[1]["path"])
    (victim / lmstudio.DELETION_MARKER).write_text(
        "This backend is marked for deletion on 12/22/2026, 11:49:39 AM.\n",
        encoding="utf-8")

    assert [e["name"] for e in client.installed_engines()] == [PACK_CUDA12]
    # Invisible, not merely drifted: the family now reads as not installed at all,
    # so a policy that wants it is refused with the list of what really exists.
    state = engine_state(LmsRuntime(cuda_family="13"), client.installed_engines(),
                         client.selected_engine())
    assert state["ok"] is False and "no installed engine matches" in state["why"]
    assert "cuda13" not in state["why"] and "cuda12" in state["why"]


def test_the_two_engine_sources_disagreeing_is_reported_not_resolved(tmp_path):
    """The preferences file and `lms runtime ls` are different claims.

    The table is what loads, so drift is measured against it -- but a hand-edited
    preferences file is the operator's, so the disagreement is surfaced rather
    than silently fixed or ignored.
    """
    table = [{"pack": f"{PACK_CUDA13}-2.89.0", "name": PACK_CUDA13,
              "version": "2.89.0", "format": "GGUF", "selected": True}]
    client = FakeClient(store=[ls_record(MODEL)], engines=_two_cuda_packs(),
                        selected={"name": PACK_CUDA12, "version": "2.89.0"},
                        runtime_rows=table)
    obs = observe(LmsRuntime(), client)
    assert obs.engines["conflict"] and PACK_CUDA13 in obs.engines["conflict"]
    assert obs.engines["drift"] is False        # policy wants cuda13, table says cuda13
    errors, warnings = validate(lm_config(tmp_path), obs)
    assert errors == []
    assert any("ambiguous" in w for w in warnings), warnings


@pytest.mark.skipif(not Path(lmstudio.LmsRuntime().bin).exists(),
                    reason="LM Studio is not installed on this machine")
def test_every_command_this_module_names_exists_in_the_installed_cli():
    """A remedy that does not exist is worse than no remedy at all.

    Operators are told to run these. `lms --help` cannot be trusted to list
    commands (`daemon`, `status` and `version` are hidden), so each one is asked
    directly instead -- which is how `lms runtime select --version` was caught:
    the flag never existed, and the message sent operators somewhere that fails.
    """
    import subprocess

    binary = lmstudio.LmStudioDriver(lmstudio.LmsRuntime()).argv[0]
    for sub in lmstudio.NAMED_COMMANDS:
        proc = subprocess.run([binary, *sub, "--help"], capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=120)
        text = (proc.stdout + proc.stderr).lstrip()
        assert text.startswith(f"Usage: lms {' '.join(sub)}"), (
            f"`lms {' '.join(sub)}` does not exist, but our messages name it")


@pytest.mark.skipif(not Path(lmstudio.LmsRuntime().bin).exists(),
                    reason="LM Studio is not installed on this machine")
def test_the_live_store_explains_every_model_it_cannot_serve():
    """Against the real index: no unrouted model may be left unexplained.

    This is the only test that sees what LM Studio's index actually claims, and
    the claims are the point -- the gemma projector arrives as `type: "llm"` with
    a `clip` architecture, so nothing but the name says it is not a model.
    """
    rt = lmstudio.LmsRuntime()
    obs = lmstudio.observe(rt, lmstudio.LmsClient(rt))
    assert obs.store, "the store came back empty; nothing was actually checked"
    cache: dict = {}
    for key, meta in obs.store_by_key().items():
        assert "type" in meta, f"{key}: the index stopped saying what it is"
        ref = lmstudio.refusal(rt, key, obs, cache)
        if ref is None:
            continue
        assert ref["kind"] in {"not_in_store", "not_a_chat_model", "context",
                               "architecture"}, ref
        assert ref["why"] and ref["why"] != str(ref["kind"])
        if "mmproj" in str(meta.get("path", "")).lower():
            assert ref["kind"] == "not_a_chat_model", (key, ref)


@pytest.mark.skipif(not Path(lmstudio.LmsRuntime().bin).exists(),
                    reason="LM Studio is not installed on this machine")
def test_our_pack_inventory_never_offers_what_the_vendor_will_not_select():
    """The directory scan and `lms runtime ls` must agree, in one direction.

    Extra directories are allowed (LM Studio's own tombstones and in-flight
    downloads are ours to ignore); a pack the vendor lists that we cannot see
    would mean an engine a policy could name but `best_engine` would never offer.
    """
    client = lmstudio.LmsClient(lmstudio.LmsRuntime())
    scanned = {(e["name"], e["version"]) for e in client.installed_engines()}
    listed = {(r["name"], r["version"]) for r in client.runtime_ls()}
    assert listed <= scanned, f"vendor lists packs our scan misses: {sorted(listed - scanned)}"
    selected = next((r for r in client.runtime_ls() if r["selected"]), None)
    assert (selected["name"], selected["version"]) in scanned       # loads with what we see


@pytest.mark.skipif(not Path(lmstudio.LmsRuntime().bin).exists(),
                    reason="LM Studio is not installed on this machine")
def test_emitted_flags_still_exist_in_the_installed_cli():
    """A flag rename breaks the suite, instead of a production load at 03:00.

    Golden against `lms <sub> --help`: every flag this module puts on a command
    line must still be a flag the installed CLI documents.
    """
    import subprocess
    binary = lmstudio.LmStudioDriver(lmstudio.LmsRuntime()).argv[0]
    for sub, flags in lmstudio.EMITTED_FLAGS.items():
        proc = subprocess.run([binary, *sub, "--help"], capture_output=True,
                              text=True, timeout=120)
        text = proc.stdout + proc.stderr
        for flag in flags:
            assert flag in text, f"`lms {' '.join(sub)} --help` has no {flag}"


# Names a settings command might plausibly have been given. Absence is a claim
# about the vendor, so it is re-probed rather than remembered: `lms --help` hides
# commands (`daemon`, `status`, `version` are not listed), so a `--help` that
# does not show something proves nothing. See docs/LMSTUDIO.md, "Proving the CLI
# cannot do something".
_ABSENT_COMMANDS = ("config", "settings", "setting", "preferences", "models",
                    "hub", "restore", "restart", "limit", "logs", "mcp", "agent")
_ABSENT_SUBCOMMANDS = (("server", "settings"), ("server", "config"))
# The CLI is a Node bundle with plaintext JavaScript: its own help strings are
# findable in the binary, so a capability it implements leaves a literal behind.
_ABSENT_STRINGS = (b"justInTime", b"just-in-time")


@pytest.mark.skipif(not Path(lmstudio.LmsRuntime().bin).exists(),
                    reason="LM Studio is not installed on this machine")
def test_the_installed_cli_still_has_no_write_path_for_the_jit_setting():
    """The wrapper reads the JIT switch; nothing may write it.

    If a future `lms` grows `server settings --jit off`, this fails and says so:
    at that point the sanctioned path is the CLI's, the config file becomes
    private state we have no business reading, and the reasoning in
    docs/LMSTUDIO.md has to be redone. Reading 115 MB here is deliberate -- it is
    the only way to ask the vendor whether it knows the word.
    """
    import subprocess

    binary = lmstudio.LmStudioDriver(lmstudio.LmsRuntime()).argv[0]

    def usage(*names):
        proc = subprocess.run([binary, *names, "--help"], capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=120)
        return (proc.stdout + proc.stderr).lstrip()

    for name in _ABSENT_COMMANDS:
        assert not usage(name).startswith(f"Usage: lms {name}"), (
            f"`lms {name}` exists now: docs/LMSTUDIO.md no longer describes the CLI")
    for names in _ABSENT_SUBCOMMANDS:
        assert not usage(*names).startswith(f"Usage: lms {' '.join(names)}"), (
            f"`lms {' '.join(names)}` exists now: docs/LMSTUDIO.md is stale")
    blob = Path(binary).read_bytes()
    for needle in _ABSENT_STRINGS:
        assert needle not in blob, (
            f"{needle!r} appears in {binary}: the CLI may set the JIT switch itself")

