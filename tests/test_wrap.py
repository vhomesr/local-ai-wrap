import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from local_ai_wrap.app import (
    Backend,
    Config,
    ConfigError,
    Wrap,
    backend_healthy,
    backend_state,
    ensure_started,
    extract_metrics,
    load_config,
    make_handler,
    stop_backend,
)


def fake_backend_server(port_holder):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            body = json.dumps({
                "choices": [{"message": {"content": "hola"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "timings": {"prompt_per_second": 500.0,
                            "predicted_per_second": 50.0,
                            "draft_n": 100, "draft_n_accepted": 80},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port_holder.append(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_config_validation(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[[backends]]\nname="a"\nbase_url="http://127.0.0.1:1"\n')
    try:
        load_config(p)
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "service_name/command" in str(e)
    p.write_text('bogus=1\n[[backends]]\nname="a"\nbase_url="http://x"\nservice_name="S"\n')
    try:
        load_config(p)
        assert False
    except ConfigError as e:
        assert "unknown" in str(e)


def test_extract_metrics_sse():
    payload = (b'data: {"choices":[]}\n\n'
               b'data: {"usage":{"prompt_tokens":3,"completion_tokens":2},'
               b'"timings":{"prompt_per_second":100,"predicted_per_second":20,'
               b'"draft_n":10,"draft_n_accepted":9}}\n\ndata: [DONE]\n')
    m = extract_metrics(payload)
    assert m == {"prompt_tokens": 3, "completion_tokens": 2, "pp_tok_s": 100,
                 "tg_tok_s": 20, "draft_acceptance": 0.9}


def test_proxy_and_management(tmp_path):
    ports = []
    fake = fake_backend_server(ports)
    backend = Backend(name="fake", base_url=f"http://127.0.0.1:{ports[0]}",
                      command=[sys.executable, "-c", "pass"], default=True,
                      models=["m1"])
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[backend])
    wrap = Wrap(cfg)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(wrap))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions",
                     body=json.dumps({"model": "m1", "messages": []}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == 200
        assert data["choices"][0]["message"]["content"] == "hola"

        conn.request("GET", "/wrap/state")
        state = json.loads(conn.getresponse().read())
        assert state["backends"][0]["name"] == "fake"
        assert state["backends"][0]["requests"] == 1

        conn.request("POST", "/b/nope/v1/chat/completions", body="{}")
        assert conn.getresponse().status == 404
    finally:
        srv.shutdown(); fake.shutdown()
    lines = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    req = [l for l in lines if l.get("path") == "/v1/chat/completions"][0]
    assert req["status"] == 200 and req["pp_tok_s"] == 500.0
    assert req["tg_tok_s"] == 50.0 and req["draft_acceptance"] == 0.8
    assert req["prompt_tokens"] == 10 and "memory" in req


# --- management API authentication (opt-in) ---------------------------------

def _stub_script(port: int) -> str:
    """Source for a throwaway backend that answers GET /health with 200."""
    return "\n".join([
        "import sys",
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer",
        "class H(BaseHTTPRequestHandler):",
        "    def log_message(self, *a): pass",
        "    def do_GET(self):",
        "        b = b'{\"status\":\"ok\"}'",
        "        self.send_response(200)",
        "        self.send_header('Content-Length', str(len(b)))",
        "        self.end_headers()",
        "        self.wfile.write(b)",
        "class S(ThreadingHTTPServer):",
        "    def handle_error(self, request, client_address): pass",
        "S(('127.0.0.1', int(sys.argv[1])), H).serve_forever()",
    ])


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def serve(wrap):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(wrap))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def status(conn, method, path, headers=None):
    """Issue a request on a keep-alive connection and return its status.

    The body must be drained or the next request on this connection raises
    http.client.ResponseNotReady.
    """
    conn.request(method, path, headers=headers or {})
    resp = conn.getresponse()
    resp.read()
    return resp.status


def _backend_on(ports):
    return Backend(name="fake", base_url=f"http://127.0.0.1:{ports[0]}",
                   command=[sys.executable, "-c", "pass"], default=True,
                   models=["m1"])


def test_admin_auth_is_opt_in(tmp_path):
    p = tmp_path / "c.toml"
    base = '[[backends]]\nname="a"\nbase_url="http://127.0.0.1:1"\nservice_name="S"\n'
    # a token alone is a config error: it would be ignored and /wrap/* left
    # open while looking protected -- fail closed instead
    p.write_text('admin_token = "s3cr3t"\n' + base)
    try:
        load_config(p)
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "admin_auth" in str(e)
    p.write_text(base)
    cfg = load_config(p)
    assert cfg.admin_auth is False and cfg.admin_required is False
    assert cfg.warnings()  # open management on 0.0.0.0 warns
    p.write_text('listen_host = "127.0.0.1"\n' + base)
    assert load_config(p).warnings() == []
    # enabling without a secret fails closed instead of silently opening
    p.write_text("admin_auth = true\n" + base)
    try:
        load_config(p)
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "admin_token" in str(e)
    p.write_text('admin_auth = true\nadmin_token = "s3cr3t"\n' + base)
    assert load_config(p).admin_required is True
    # blank secret counts as missing
    p.write_text('admin_auth = true\nadmin_token = "   "\n' + base)
    try:
        load_config(p)
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "admin_token" in str(e)


def test_management_open_when_admin_auth_off(tmp_path):
    ports = []
    fake = fake_backend_server(ports)
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[_backend_on(ports)])
    srv, port = serve(Wrap(cfg))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        assert status(conn, "GET", "/wrap/state") == 200
        assert status(conn, "POST", "/wrap/services/fake/stop") == 200
    finally:
        srv.shutdown(); fake.shutdown()


def test_management_auth_enforced(tmp_path):
    ports = []
    fake = fake_backend_server(ports)
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[_backend_on(ports)], admin_auth=True,
                 admin_token="s3cr3t")
    srv, port = serve(Wrap(cfg))
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        assert status(conn, "GET", "/wrap/state") == 401
        assert status(conn, "GET", "/wrap/state",
                      {"Authorization": "Bearer wrong"}) == 401
        assert status(conn, "GET", "/wrap/state",
                      {"Authorization": "Bearer s3cr3t"}) == 200
        # the guard runs before the action: an unauthenticated stop is refused
        assert status(conn, "POST", "/wrap/services/fake/stop") == 401
        assert status(conn, "POST", "/wrap/services/fake/stop",
                      {"Authorization": "Bearer s3cr3t"}) == 200
        # every /wrap/* route is gated, including health
        assert status(conn, "GET", "/wrap/health") == 401
    finally:
        srv.shutdown(); fake.shutdown()


# --- demand-driven lifecycle --------------------------------------------------

def test_demand_start_and_stop_command_backend(tmp_path):
    port = free_port()
    b = Backend(name="stub", base_url=f"http://127.0.0.1:{port}",
                command=[sys.executable, "-c", _stub_script(port), str(port)],
                idle_timeout_s=0, start_timeout_s=20)
    try:
        assert backend_healthy(b) is False
        ensure_started(b)
        assert b.started_by_us is True and b.process is not None
        assert backend_healthy(b) is True
        assert ensure_started(b) is None          # already up: no second spawn
        proc = b.process
        stop_backend(b)
        assert b.process is None and b.started_by_us is False
        assert proc.poll() is not None             # child actually reaped
        assert backend_healthy(b) is False
    finally:
        stop_backend(b)


def test_ensure_started_timeout_names_the_reason(tmp_path):
    port = free_port()
    b = Backend(name="slow", base_url=f"http://127.0.0.1:{port}",
                command=[sys.executable, "-c", "import time; time.sleep(60)"],
                start_timeout_s=0.5)
    try:
        try:
            ensure_started(b)
            assert False, "expected RuntimeError"
        except RuntimeError as e:
            assert "not ok within" in str(e) and "slow" in str(e)
        assert b.last_error and "health" in b.last_error
    finally:
        stop_backend(b)


def test_command_exit_is_reported_before_readiness_timeout():
    backend = Backend(name="failed", base_url=f"http://127.0.0.1:{free_port()}",
                      command=[sys.executable, "-c", "raise SystemExit(7)"],
                      start_timeout_s=20)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="failed.*exited with code 7"):
            ensure_started(backend)
        assert time.monotonic() - started < 10
        assert backend.last_error and "code 7" in backend.last_error
    finally:
        stop_backend(backend)


def test_backend_state_reports_command_backend(tmp_path):
    port = free_port()
    b = Backend(name="stub", base_url=f"http://127.0.0.1:{port}",
                command=[sys.executable, "-c", _stub_script(port), str(port)],
                idle_timeout_s=0, start_timeout_s=20)
    try:
        ensure_started(b)
        st = backend_state(b)
        assert st["name"] == "stub" and st["service_name"] is None
        assert st["service_state"] == "running" and st["healthy"] is True
        assert st["idle_timeout_s"] == 0 and st["models"] == []
    finally:
        stop_backend(b)
        assert backend_state(b)["service_state"] == "stopped"


def test_reaper_stops_idle_backend_and_logs(tmp_path):
    port = free_port()
    b = Backend(name="stub", base_url=f"http://127.0.0.1:{port}",
                command=[sys.executable, "-c", _stub_script(port), str(port)],
                idle_timeout_s=1, start_timeout_s=20)
    log = tmp_path / "log.jsonl"
    cfg = Config(listen_port=0, log_path=str(log), backends=[b])
    wrap = Wrap(cfg, reaper_interval_s=0.05)
    try:
        ensure_started(b)
        b.last_activity = time.time() - 3600       # idle for an hour
        threading.Thread(target=wrap.reaper, daemon=True).start()
        deadline = time.time() + 10
        while time.time() < deadline and b.process is not None:
            time.sleep(0.05)
        assert b.process is None, "reaper did not stop the idle backend"
    finally:
        wrap.stop_reaper()
        stop_backend(b)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert any(e.get("event") == "idle_stop" and e.get("backend") == "stub"
               for e in events), events


@pytest.mark.skipif(os.name != "nt", reason="Windows command process ownership")
@pytest.mark.parametrize("owner_exit", [False, True])
def test_command_descendants_stop_with_backend_or_owner(tmp_path, owner_exit):
    port = free_port()
    pids = tmp_path / "pids.json"
    child_command = [sys.executable, "-c", _stub_script(port), str(port)]
    command = [
        sys.executable, "-c",
        "import json, os, subprocess, time\n"
        "from pathlib import Path\n"
        f"child = subprocess.Popen({child_command!r})\n"
        f"Path({str(pids)!r}).write_text(json.dumps([os.getpid(), child.pid]))\n"
        "time.sleep(60)\n",
    ]
    backend = Backend(name="tree", base_url=f"http://127.0.0.1:{port}",
                      command=command, start_timeout_s=20)
    owner = None
    try:
        if owner_exit:
            owner = subprocess.Popen([
                sys.executable, "-c",
                "from local_ai_wrap.app import Backend, ensure_started\n"
                f"b = Backend(name='tree', base_url={backend.base_url!r}, "
                f"command={command!r}, start_timeout_s=20)\n"
                "ensure_started(b)\n",
            ])
            assert owner.wait(timeout=25) == 0
            assert pids.exists(), "the descendant was never started"
        else:
            ensure_started(backend)
            assert backend_healthy(backend)
            stop_backend(backend)
        deadline = time.monotonic() + 10
        while backend_healthy(backend) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not backend_healthy(backend), "the descendant survived its owner"
    finally:
        stop_backend(backend)
        if owner is not None and owner.poll() is None:
            owner.terminate()
            owner.wait(timeout=10)
        if pids.exists():
            for pid in json.loads(pids.read_text()):
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     f"Stop-Process -Id {pid} -ErrorAction SilentlyContinue"],
                    capture_output=True, timeout=10)
