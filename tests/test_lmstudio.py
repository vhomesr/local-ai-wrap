"""Phase 1 of docs/LMSTUDIO.md: discovery, views, validation.

Everything here runs without LM Studio installed: `lms` is replaced by a stub
executable that replays the payloads verified against 0.4.32+3 (lms CLI
8099d2a), and the file-based observations use a throwaway home directory.
"""
import http.client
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
              size=2497280448, rel_path=None, quant="Q4_K_M"):
    """One entry of `lms ls --json`, as observed on the box."""
    path = rel_path or f"lmstudio-community/{model_key}-GGUF/{model_key}.gguf"
    return {
        "type": "llm", "modelKey": model_key, "format": "gguf",
        "displayName": model_key, "publisher": "lmstudio-community",
        "path": path, "sizeBytes": size, "indexedModelIdentifier": path,
        "deviceIdentifier": None, "paramsString": "4B", "architecture": arch,
        "quantization": {"name": quant, "bits": 4}, "vision": False,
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
                 prefs=None):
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
        self.calls = []

    def daemon_status(self):
        self.calls.append("daemon status")
        return self.supervisor

    def ls(self):
        self.calls.append("ls")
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
    return load_config(write_config(tmp_path, body))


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
    for key, fragment in (("vram_budget_mib", "vram_budget_mib = 7680\n"),
                          ("allow_daemon_restart", "allow_daemon_restart = true\n")):
        try:
            load_config(write_config(tmp_path, base + fragment +
                                     '[[backends]]\nname="a"\nservice_name="A"\n'
                                     'base_url="http://x:1"\n', name=f"{key}.toml"))
            assert False, f"expected ConfigError for {key}"
        except ConfigError as e:
            assert "not implemented" in str(e) and key in str(e)
    try:
        load_config(write_config(tmp_path, base + "\n[runtime.lmstudio.load]\ngpu = \"max\"\n"
                                 '[[backends]]\nname="a"\nservice_name="A"\n'
                                 'base_url="http://x:1"\n', name="load.toml"))
        assert False, "expected ConfigError for load.gpu"
    except ConfigError as e:
        assert "not implemented" in str(e) and "gpu" in str(e)
    # an unknown key is still simply unknown
    try:
        load_config(write_config(tmp_path, base + "nonsense = 1\n"
                                 '[[backends]]\nname="a"\nservice_name="A"\n'
                                 'base_url="http://x:1"\n', name="unk.toml"))
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "unknown keys" in str(e)


def test_runtime_value_vocabulary_is_enforced(tmp_path):
    home = make_home(tmp_path)
    for key, value in (("supervisor", "gui"), ("jit", "maybe"),
                       ("cuda_family", "14"), ("engine_drift", "yolo")):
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
    """A 502 that names the stage, not a hang and not a traceback."""
    cfg = lm_config(tmp_path)
    cfg.backends[1].base_url = f"http://127.0.0.1:{test_wrap.free_port()}"
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()])))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": MODEL, "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 502
        assert "does not start it" in body["error"] and body["backend"] == "lmstudio"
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
    srv, port = test_wrap.serve(Wrap(cfg, lms=FakeClient(store=[ls_record()])))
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
