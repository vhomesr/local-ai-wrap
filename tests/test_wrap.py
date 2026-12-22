import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from local_ai_wrap.app import (Backend, Config, ConfigError, Wrap,
                               extract_metrics, load_config, make_handler)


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
