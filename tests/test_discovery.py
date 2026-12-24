"""Consumer discovery: docs/DISCOVERY_PROXY.md, one acceptance criterion per test.

The fakes answer on real sockets rather than monkeypatching a client, because most
of what is asserted here is a claim about bytes on a wire: which endpoint the
wrapper probed, what it forwarded upstream, and what it refused to expose. Where a
criterion is about LM Studio, the read-only `FakeClient` from test_lmstudio replays
verified `lms` payloads and a `FakeDriver` proves discovery never loaded or started
anything.
"""
import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import test_lmstudio as tl   # noqa: I001  (FakeClient, FakeDriver, lm_config, ...)
import test_wrap             # noqa: I001  (serve, status)

import local_ai_wrap.app as app_module
from local_ai_wrap import discovery, lmstudio
from local_ai_wrap.app import Backend, Config, ConfigError, Wrap, load_config
from local_ai_wrap.discovery import (
    BackendCatalog,
    DiscoveredModel,
    ModelError,
    consumer_model_list,
    lmstudio_native_id,
    openai_native_id,
    public_id,
    settings_from_config,
    split_public_id,
    translate_model_id,
)

MODEL = tl.MODEL
SLASHY = "qwen/qwen3.6-35b-a3b"
EMBEDDING = tl.EMBEDDING_RECORD["modelKey"]


# --- fake inference services -------------------------------------------------

class FakeBackend:
    """A stand-in backend: answers its own model list, echoes chat bodies.

    `chat_bodies` holds the raw bytes as received, which is what lets a test
    assert that the *only* thing the wrapper edited was the routing model ID. The
    list records carry a `path` on purpose: a consumer response that leaks it has
    failed the security rule, and only the fake can tell us that.
    """

    def __init__(self, name, models=(), *, list_path="/v1/models", fail_list=False,
                 default=False, namespace=None, declared=None, **backend_kw):
        self.name = name
        self.namespace = namespace or name
        # What the backend *reports* and what the operator *declared* are different
        # questions, and `declared` exists to make them differ on purpose: an
        # undeclared model is what the live-catalog routing rules are made of.
        self.models = list(models)
        self.declared = list(models) if declared is None else list(declared)
        self.list_path = list_path
        self.fail_list = fail_list
        self.list_requests = 0
        self.chat_requests = 0
        self.chat_bodies: list[bytes] = []
        self.gate: threading.Event | None = None       # delays model-list probes
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.split("?")[0] != outer.list_path:
                    return _send(self, 200, {"status": "ok"})    # /health and friends
                outer.list_requests += 1
                if outer.gate is not None:
                    outer.gate.wait(5)
                if outer.fail_list:
                    return _send(self, 503, {"error": "catalog unavailable"})
                data = [{"id": m, "object": "model", "created": 1700000000,
                         "path": f"C:/Users/operator/models/{m}.gguf"}
                        for m in outer.models]
                return _send(self, 200, {"object": "list", "data": data})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                outer.chat_requests += 1
                outer.chat_bodies.append(body)
                return _send(self, 200, {
                    "backend": outer.name,
                    "echo": body.decode("utf-8", "replace"),
                    "choices": [{"message": {"content": "hola"}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._default = default
        self._backend_kw = backend_kw

    def backend(self) -> Backend:
        """A Backend entry pointing at this server: command kind, so it is "managed",
        but healthy already -- the proxy never spawns anything for it.
        """
        return Backend(name=self.name, base_url=f"http://127.0.0.1:{self.port}",
                       command=[sys.executable, "-c", "pass"], default=self._default,
                       namespace=self.namespace, models=list(self.declared),
                       **self._backend_kw)

    def shutdown(self):
        self.server.shutdown()
        self.server.server_close()


def _send(handler, status, obj):
    body = json.dumps(obj).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def serve_all(*fakes, tmp_path, config=None, **wrap_kw):
    """Isolate routing tests from lifecycle admission with multiple live fake servers."""
    cfg = config or Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                           backends=[f.backend() for f in fakes])
    wrap = Wrap(cfg, **wrap_kw)
    wrap._assert_exclusive = lambda *_: None
    srv, port = test_wrap.serve(wrap)

    def teardown():
        srv.shutdown()
        for f in fakes:
            f.shutdown()
    return wrap, port, teardown


def lm_wrap(tmp_path, client, driver=None, **cfg_kw):
    """A Wrap over an lmstudio backend with a fake `lms`, driven by real TOML.

    The log is redirected into tmp_path: a test that asserts on what discovery
    recorded must not append to the repo's own metrics file.
    """
    cfg = tl.lm_config(tmp_path, **cfg_kw)
    cfg.log_path = str(tmp_path / "log.jsonl")
    return cfg, Wrap(cfg, lms=client,
                     driver=driver if driver is not None else tl.FakeDriver(rows=[]))


def call(port, method, path, body=None):
    """One request on one fresh connection: (status, raw body)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request(method, path, body=body,
                     headers={"Content-Type": "application/json"} if body else {})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def get_json(port, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def models_at(port, query=""):
    """GET /v1/models the way a consumer would: status and the parsed payload."""
    status, raw = call(port, "GET", f"/v1/models{query}")
    return status, json.loads(raw)


def post_json(port, path, payload):
    return call(port, "POST", path, json.dumps(payload).encode())


def chat(port, model, path="/v1/chat/completions"):
    status, raw = post_json(port, path, {"model": model,
                                         "messages": [{"role": "user",
                                                       "content": "x"}]})
    return status, json.loads(raw)


def log_events(wrap) -> list[dict]:
    path = Path(wrap.log.path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line]


def discovery_rows(wrap, port):
    """The per-backend provenance /wrap/models carries, keyed by backend name."""
    return {r["backend"]: r for r in get_json(port, "/wrap/models")[1]["discovery"]
            ["backends"]}


# --- the consumer contract ---------------------------------------------------

def test_two_healthy_backends_produce_one_list_with_distinct_namespaced_ids(tmp_path):
    """Acceptance: one list, stable and distinct, across healthy backends."""
    a = FakeBackend("alpha", ["m1", "m2"], default=True)
    b = FakeBackend("beta", ["m3"], namespace="betans")
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, payload = models_at(port)
        assert status == 200 and payload["object"] == "list"
        assert [m["id"] for m in payload["data"]] == ["alpha/m1", "alpha/m2",
                                                     "betans/m3"]
        assert all(m["object"] == "model" for m in payload["data"])
        # owned_by is the backend namespace, not a claim about who published the
        # weights: the wrapper observed the first and knows nothing of the second.
        assert [m["owned_by"] for m in payload["data"]] == ["alpha", "alpha", "betans"]
        assert models_at(port)[1] == payload              # ordered: polls are stable
    finally:
        teardown()


def test_native_id_containing_a_slash_round_trips_unchanged(tmp_path):
    """Acceptance: slashes inside a native ID survive namespacing and translation."""
    a = FakeBackend("alpha", [SLASHY], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert payload["data"][0]["id"] == f"alpha/{SLASHY}"
        status, echoed = chat(port, f"alpha/{SLASHY}")
        assert status == 200
        assert json.loads(echoed["echo"])["model"] == SLASHY      # verbatim, both halves
    finally:
        teardown()


def test_the_same_native_id_on_two_backends_does_not_collide(tmp_path):
    """Acceptance: duplicate native IDs across backends stay two addressable models."""
    a = FakeBackend("alpha", ["shared"], default=True)
    b = FakeBackend("beta", ["shared"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert [m["id"] for m in payload["data"]] == ["alpha/shared", "beta/shared"]
        for public, name in (("alpha/shared", "alpha"), ("beta/shared", "beta")):
            status, echoed = chat(port, public)
            assert status == 200 and echoed["backend"] == name, (public, echoed)
            assert json.loads(echoed["echo"])["model"] == "shared"
    finally:
        teardown()


def test_every_discovered_id_routes_back_to_the_pair_that_produced_it(tmp_path):
    """The required invariant, checked on every entry: listing and routing agree."""
    a = FakeBackend("alpha", ["m1", "m2", SLASHY], default=True)
    b = FakeBackend("beta", ["m3", "shared"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert len(payload["data"]) == 5
        index = wrap.model_index()
        for entry in payload["data"]:
            decision = index.resolve(entry["id"])
            assert decision.backend.name == entry["owned_by"]
            assert decision.model_for_backend == entry["id"].split("/", 1)[1]
            status, echoed = chat(port, entry["id"])
            assert status == 200 and echoed["backend"] == entry["owned_by"]
            assert json.loads(echoed["echo"])["model"] == decision.model_for_backend
    finally:
        teardown()


def test_only_the_model_field_is_edited_and_the_rest_is_byte_identical(tmp_path):
    """Acceptance: every other inference field is unchanged.

    Asserted on bytes, not parsed dicts: a re-serialising proxy would pass a dict
    comparison while quietly normalising spacing, escapes and key order in somebody
    else's request. The nested `model` key inside `tools` is the trap for a naive
    string replacement.
    """
    a = FakeBackend("alpha", ["m1"], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    raw = (b'{"model":"alpha/m1","messages":[{"role":"user",'
           b'"content":"caf\xc3\xa9 caf\\u00e9"}],'
           b'"stream":true,   "temperature":0.5,'
           b'"tools":[{"model":"not-me","type":"function"}]}')
    try:
        status, raw_resp = call(port, "POST", "/v1/chat/completions", raw)
        assert status == 200
        forwarded = json.loads(raw_resp)["echo"].encode("utf-8")
        assert forwarded == raw.replace(b'"model":"alpha/m1"', b'"model":"m1"', 1)
        assert b'"model":"not-me"' in forwarded                   # nested key untouched
        assert b"caf\xc3\xa9" in forwarded and b"caf\\u00e9" in forwarded
        assert b'"stream":true,   "temperature"' in forwarded      # spacing untouched
    finally:
        teardown()


def test_a_byte_order_marked_body_is_still_routed_and_still_verbatim(tmp_path):
    """A strict client's BOM is not a reason to refuse a valid request.

    The mark stays where it was and every other byte stays too: this is the case
    where a wrapper that re-serialised the body would quietly rewrite it.
    """
    a = FakeBackend("alpha", ["m1"], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    raw = b'\xef\xbb\xbf{"model":"alpha/m1","messages":[{"role":"user","content":"x"}]}'
    try:
        status, raw_resp = call(port, "POST", "/v1/chat/completions", raw)
        assert status == 200
        forwarded = json.loads(raw_resp)["echo"].encode("utf-8")
        assert forwarded == raw.replace(b'"alpha/m1"', b'"m1"', 1)
        assert forwarded.startswith(b"\xef\xbb\xbf")
    finally:
        teardown()


def test_no_consumer_response_exposes_paths_or_backend_configuration(tmp_path):
    """Acceptance: a model list, not a filesystem inventory."""
    a = FakeBackend("alpha", ["m1"], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    try:
        status, raw = call(port, "GET", "/v1/models")
        text = raw.decode()
        assert status == 200
        assert "C:/Users/operator" not in text and "gguf" not in text.lower()
        assert "created" not in text          # backend-sourced extras stay inside
        assert all(set(m) == {"id", "object", "owned_by"}
                   for m in json.loads(raw)["data"])
    finally:
        teardown()


def test_consumer_discovery_is_not_admin_gated_but_the_readout_is(tmp_path):
    """The model list is what a client needs before it can ask anything."""
    a = FakeBackend("alpha", ["m1"], default=True)
    cfg = Config(listen_port=0, admin_auth=True, admin_token="s3cret",
                 log_path=str(tmp_path / "log.jsonl"), backends=[a.backend()])
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path, config=cfg)
    try:
        assert models_at(port)[0] == 200
        assert get_json(port, "/wrap/models")[0] == 401
        assert get_json(port, "/wrap/models",
                        {"Authorization": "Bearer s3cret"})[0] == 200
    finally:
        teardown()


def test_pinned_path_strips_its_own_namespace_and_refuses_a_rival(tmp_path):
    """/b/<name>/ pins the backend: a redundant namespace is stripped, a rival refused.

    Forwarding `beta/m3` to alpha would make alpha report a model it has never
    heard of, which reads as an alpha bug and is a client mistake -- hence 400.
    """
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, body = chat(port, "alpha/m1", path="/b/alpha/v1/chat/completions")
        assert status == 200 and body["backend"] == "alpha"
        assert json.loads(body["echo"])["model"] == "m1"
        status, raw = post_json(port, "/b/alpha/v1/chat/completions",
                               {"model": "beta/m3"})
        assert status == 400 and "pins backend" in json.loads(raw)["error"]
        assert (a.chat_requests, b.chat_requests) == (1, 0)
        # The pin is still passthrough for a model nobody has namespace-registered.
        status, body = chat(port, "whatever", path="/b/alpha/v1/chat/completions")
        assert json.loads(body["echo"])["model"] == "whatever"
    finally:
        teardown()


def test_pinned_models_endpoint_is_passthrough_not_aggregation(tmp_path):
    """`/b/<name>/v1/models` is how a client asks one backend what *it* reports."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, pinned = get_json(port, "/b/alpha/v1/models")
        assert status == 200
        assert [m["id"] for m in pinned["data"]] == ["m1"]   # the backend's own list
        assert "C:/Users/operator" in json.dumps(pinned)     # unmodified, path and all
        assert [m["id"] for m in models_at(port)[1]["data"]] == ["alpha/m1", "beta/m3"]
    finally:
        teardown()


# --- resolution rules --------------------------------------------------------

def test_unknown_namespace_does_not_fall_through_to_the_default(tmp_path):
    """Acceptance: a namespace nobody owns is a client error, not a coin flip."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, raw = post_json(port, "/v1/chat/completions", {"model": "nope/m1"})
        assert status == 404
        error = json.loads(raw)["error"]
        assert "unknown namespace" in error and "nope" in error
        assert "/v1/models" in error              # and how to find the right name
        assert (a.chat_requests, b.chat_requests) == (0, 0)
        refused = [e for e in log_events(wrap) if e.get("route") == "refused"]
        assert refused and refused[0]["model"] == "nope/m1"
        assert refused[0]["status"] == 404 and refused[0]["backend"] is None
    finally:
        teardown()


def test_absent_from_a_live_catalog_does_not_fall_through_either(tmp_path):
    """A model a live catalog positively does not have is refused, upstream untouched."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, raw = post_json(port, "/v1/chat/completions",
                               {"model": "beta/deleted-yesterday"})
        assert status == 404
        assert "not in backend 'beta'" in json.loads(raw)["error"]
        assert (a.chat_requests, b.chat_requests) == (0, 0)
    finally:
        teardown()


def test_absent_or_unqualified_model_still_uses_the_configured_default(tmp_path):
    """The documented fall throughs: no model at all, or a plain name nobody claims."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, raw = post_json(port, "/v1/embeddings", {"input": "hi"})
        assert status == 200 and json.loads(raw)["backend"] == "alpha"
        assert chat(port, "unheard-of")[1]["backend"] == "alpha"
        # Declared aliases are explicit routes, and win over any of that.
        assert chat(port, "m3")[1]["backend"] == "beta"
    finally:
        teardown()


def test_static_alias_wins_and_a_namespace_like_alias_is_a_config_error(tmp_path):
    """`models = ["beta/m3"]` would mean two things at once, so load_config refuses it.

    It is a native ID of `beta/m3`, *and* the public ID of `m3` on beta. Whichever
    way it resolved, the other meaning would be silent -- and an alias silently
    overriding a namespaced ID is exactly what the contract forbids.
    """
    base = ('[[backends]]\nname = "alpha"\nservice_name = "A"\n'
            'base_url = "http://127.0.0.1:8080"\nmodels = ["m1"]\ndefault = true\n\n')
    good = base + ('[[backends]]\nname = "beta"\nservice_name = "B"\n'
                   'base_url = "http://127.0.0.1:8081"\nmodels = ["m3"]\n')
    cfg = load_config(tl.write_config(tmp_path, good))
    assert cfg.backend_for_model("m3").name == "beta"            # alias still routes
    assert [b.namespace for b in cfg.backends] == ["alpha", "beta"]
    bad = base + ('[[backends]]\nname = "beta"\nservice_name = "B"\n'
                  'base_url = "http://127.0.0.1:8081"\nmodels = ["beta/m3"]\n')
    try:
        load_config(tl.write_config(tmp_path, bad, "bad.toml"))
        assert False, "expected ConfigError"
    except ConfigError as e:
        assert "both a declared route and a namespaced" in str(e)


def test_an_exact_native_match_resolves_and_ambiguity_names_both_public_ids(tmp_path):
    """A slash-name that is nobody's namespace may still be a backend's own ID.

    Evidence, not a guess: it is in that backend's live catalog. Two backends
    having it is genuinely ambiguous, and the error says which two and what to ask
    for instead.
    """
    a = FakeBackend("alpha", ["qwen/qwen3"], declared=[], default=True)
    b = FakeBackend("beta", ["other"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        decision = wrap.model_index().resolve("qwen/qwen3")
        assert decision.backend.name == "alpha" and decision.matched == "native"
        assert chat(port, "qwen/qwen3")[1]["backend"] == "alpha"
    finally:
        teardown()
    a2 = FakeBackend("alpha", ["qwen/qwen3"], declared=[], default=True)
    b2 = FakeBackend("beta", ["qwen/qwen3"], declared=[])
    second_path = tmp_path / "second"
    second_path.mkdir()
    wrap, port, teardown = serve_all(a2, b2, tmp_path=second_path)
    try:
        status, raw = post_json(port, "/v1/chat/completions", {"model": "qwen/qwen3"})
        error = json.loads(raw)["error"]
        assert status == 404 and "ambiguous" in error
        assert "alpha/qwen/qwen3" in error and "beta/qwen/qwen3" in error
        assert (a2.chat_requests, b2.chat_requests) == (0, 0)
    finally:
        teardown()


# --- adapters, freshness, failure -------------------------------------------

def test_repeated_discovery_within_the_ttl_does_not_reprobe(tmp_path):
    """Acceptance: the cache is what keeps a polling client off the backends."""
    a = FakeBackend("alpha", ["m1"], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    try:
        for _ in range(5):
            assert models_at(port)[0] == 200
        assert a.list_requests == 1, "each poll probed the backend again"
        events = [e for e in log_events(wrap) if e.get("event") == "discovery"]
        assert len(events) == 1, events               # the log is not a flood either
        assert [e for e in log_events(wrap) if e.get("event") == "models"]
    finally:
        teardown()


def test_concurrent_cache_misses_share_one_refresh_per_backend(tmp_path):
    """Acceptance: eight clients discovering at once is one probe each, not eight."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    gate = threading.Event()
    a.gate = b.gate = gate
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    results = []
    try:
        threads = [threading.Thread(target=lambda: results.append(models_at(port)))
                   for _ in range(8)]
        for t in threads:
            t.start()
        time.sleep(0.3)                       # all of them are now waiting on the gate
        gate.set()
        for t in threads:
            t.join(10)
        assert len(results) == 8 and all(status == 200 for status, _ in results)
        assert a.list_requests == 1 and b.list_requests == 1
    finally:
        teardown()


def test_refresh_is_a_management_affordance_not_a_consumer_contract(tmp_path):
    """refresh=1 re-reads on /wrap/models and is ignored by a consumer.

    A consumer able to bypass the cache would use it on every poll, and the TTL
    would stop protecting the backends -- which is the storm the cache exists to
    prevent.
    """
    a = FakeBackend("alpha", ["m1"], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        models_at(port)
        assert a.list_requests == 1
        assert test_wrap.status(conn, "GET", "/v1/models?refresh=1") == 200
        assert a.list_requests == 1, "a consumer bypassed the cache"
        assert test_wrap.status(conn, "GET", "/wrap/models?refresh=1") == 200
        assert a.list_requests == 2, "the operator's refresh did not re-read"
    finally:
        conn.close()
        teardown()


def test_a_backend_failure_leaves_the_healthy_ones_and_records_the_failure(tmp_path):
    """Acceptance: one failure erases nothing and is invented away nowhere."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"], fail_list=True)
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, payload = models_at(port)
        assert status == 200
        assert [m["id"] for m in payload["data"]] == ["alpha/m1", "beta/m3"]
        rows = discovery_rows(wrap, port)
        assert rows["alpha"]["provenance"] in ("live", "cached")
        # Declared routes stand in for the failed backend's catalog -- labelled as
        # what they are, with the failure attached, rather than an empty success.
        assert rows["beta"]["provenance"] == "configured"
        assert rows["beta"]["source"] == "configured"
        assert "503" in rows["beta"]["error"]
        assert rows["beta"]["endpoint"] == f"http://127.0.0.1:{b.port}/v1/models"
        failed = [e for e in log_events(wrap)
                  if e.get("event") == "discovery" and e["backend"] == "beta"]
        assert failed and failed[0]["error"] and failed[0]["endpoint"]
        assert failed[0]["latency_s"] is not None
    finally:
        teardown()


def test_discovery_api_mode_refuses_to_invent_a_catalog(tmp_path):
    """`discovery = "api"` demands live truth: no last good and no declared fallback.

    An operator who chose api mode said "only the backend's own word", so a failed
    probe is a named failure rather than a list of config rows dressed as live.
    """
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3", "m4"], discovery="api", fail_list=True)
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert [m["id"] for m in payload["data"]] == ["alpha/m1"]
        row = discovery_rows(wrap, port)["beta"]
        assert row["provenance"] == "failed" and row["count"] == 0
        assert "503" in row["error"]
        # "cannot tell" is not a reason to refuse: the request still goes through.
        assert wrap.model_index().resolve("beta/m3").backend.name == "beta"
    finally:
        teardown()


def test_a_failed_backend_keeps_its_last_good_catalog_marked_stale(tmp_path):
    """Never present stale as live -- and never silently drop what we did learn."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"])
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        models_at(port)                                        # beta answers live
        b.fail_list = True
        catalog = wrap.model_index(refresh=True).catalogs["beta"]
        assert catalog.provenance == "stale" and catalog.error
        assert [m.provenance for m in catalog.models] == ["stale"]
        assert [m.public_id for m in catalog.models] == ["beta/m3"]
        assert discovery_rows(wrap, port)["beta"]["provenance"] == "stale"
        # Stale is not evidence, so the model still resolves rather than being
        # refused for a probe failure the client did not cause.
        status, echoed = chat(port, "beta/m3")
        assert status == 200 and echoed["backend"] == "beta"
    finally:
        teardown()


def test_discovery_start_backend_is_the_only_way_a_list_wakes_a_service(tmp_path):
    """Starting a process for discovery is manager work, and only on the operator's word."""
    a = FakeBackend("alpha", ["m1"], default=True, discovery_start_backend=True)
    b = FakeBackend("beta", ["m3"])                            # default: never start
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    woken = []
    real = wrap.discovery._start
    wrap.discovery._start = lambda backend: woken.append(backend.name)
    try:
        wrap.model_index(refresh=True)
        assert woken == ["alpha"], "discovery woke a backend that did not offer itself"
        rows = discovery_rows(wrap, port)
        assert rows["alpha"]["started_for_discovery"] is True
        assert rows["beta"]["started_for_discovery"] is False
    finally:
        wrap.discovery._start = real
        teardown()


def test_seed_starts_and_stops_managed_backends_sequentially(tmp_path, monkeypatch):
    states = {"alpha": "stopped", "beta": "stopped"}
    actions = []
    backends = [Backend(name=name, base_url="http://127.0.0.1:1",
                        service_name=name, models=[], default=name == "alpha")
                for name in states]
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), backends=backends)
    wrap = Wrap(cfg)

    def start(b):
        assert all(state == "stopped" for state in states.values())
        states[b.name] = "running"
        b.started_by_us = True
        actions.append(("start", b.name))

    def stop(b):
        states[b.name] = "stopped"
        b.started_by_us = False
        actions.append(("stop", b.name))

    def probe(b, path, timeout):
        assert states[b.name] == "running"
        actions.append(("probe", b.name))
        return [{"id": f"{b.name}-model", "secret": "not for disk"}]

    monkeypatch.setattr(app_module, "service_state", lambda name: states[name])
    monkeypatch.setattr(app_module, "ensure_started", start)
    monkeypatch.setattr(app_module, "stop_backend", stop)
    wrap._discovery = discovery.DiscoveryService(cfg, cfg.discovery, http_probe=probe,
                                                  log=wrap.log)
    srv, port = test_wrap.serve(wrap)
    try:
        status, response = call(port, "POST", "/wrap/discover")
        result = json.loads(response)
        assert status == 200 and result["success"]
        assert actions == [("start", "alpha"), ("probe", "alpha"), ("stop", "alpha"),
                           ("start", "beta"), ("probe", "beta"), ("stop", "beta")]
        snapshot = (tmp_path / "log.discovery.json").read_text(encoding="utf-8")
        assert set(json.loads(snapshot)["backends"]) == {"alpha", "beta"}
        assert "not for disk" not in snapshot
        assert "127.0.0.1" not in snapshot
    finally:
        srv.shutdown()
        srv.server_close()


def test_seed_refuses_conflict_without_stopping_a_running_backend(tmp_path, monkeypatch):
    a = Backend(name="alpha", base_url="http://127.0.0.1:1",
                service_name="alpha", default=True)
    b = Backend(name="beta", base_url="http://127.0.0.1:2", service_name="beta")
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), backends=[a, b])
    states = {"alpha": "running", "beta": "stopped"}
    actions = []
    monkeypatch.setattr(app_module, "service_state", lambda name: states[name])
    monkeypatch.setattr(app_module, "ensure_started", lambda backend: actions.append(
        ("start", backend.name)))
    monkeypatch.setattr(app_module, "stop_backend", lambda backend: actions.append(
        ("stop", backend.name)))
    wrap = Wrap(cfg)
    wrap._discovery = discovery.DiscoveryService(
        cfg, cfg.discovery, http_probe=lambda *_: [{"id": "m"}], log=wrap.log)
    result = wrap.discover_all()
    assert not result["success"]
    assert result["backends"][0]["provenance"] == "live"
    assert "alpha" in result["backends"][1]["error"]
    assert ("start", "beta") not in actions
    assert not any(action == "stop" for action, _ in actions)


def test_seed_selects_one_backend_and_rejects_bad_names(tmp_path, monkeypatch):
    states = {"alpha": "stopped", "beta": "stopped"}
    backends = [Backend(name=name, base_url="http://127.0.0.1:1",
                        service_name=name, default=name == "alpha") for name in states]
    actions = []

    def start(b):
        states[b.name] = "running"
        b.started_by_us = True
        actions.append(("start", b.name))

    def stop(b):
        states[b.name] = "stopped"
        b.started_by_us = False
        actions.append(("stop", b.name))

    monkeypatch.setattr(app_module, "service_state", lambda name: states[name])
    monkeypatch.setattr(app_module, "ensure_started", start)
    monkeypatch.setattr(app_module, "stop_backend", stop)
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), backends=backends)
    wrap = Wrap(cfg)
    wrap._discovery = discovery.DiscoveryService(
        cfg, cfg.discovery, http_probe=lambda *_: [{"id": "m"}], log=wrap.log)
    srv, port = test_wrap.serve(wrap)
    try:
        status, response = call(port, "POST", "/wrap/discover?backend=beta")
        result = json.loads(response)
        assert status == 200 and result["success"]
        assert [row["backend"] for row in result["backends"]] == ["beta"]
        assert actions == [("start", "beta"), ("stop", "beta")]
        assert set(json.loads((tmp_path / "log.discovery.json").read_text(
            encoding="utf-8"))["backends"]) == {"beta"}
        assert call(port, "POST", "/wrap/discover?backend=missing")[0] == 404
        assert call(port, "POST", "/wrap/discover?backend=")[0] == 400
        assert call(port, "POST", "/wrap/discover?backend=alpha&backend=beta")[0] == 400
        assert actions == [("start", "beta"), ("stop", "beta")]
        restarted = Wrap(cfg)
        restarted._discovery = discovery.DiscoveryService(
            cfg, cfg.discovery, http_probe=lambda *_: [{"id": "m"}], log=restarted.log)
        assert restarted.discover_all(backends[0])["success"]
        assert set(json.loads((tmp_path / "log.discovery.json").read_text(
            encoding="utf-8"))["backends"]) == {"alpha", "beta"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_seed_stops_after_cleanup_failure(tmp_path, monkeypatch):
    states = {"alpha": "stopped", "beta": "stopped"}
    backends = [Backend(name=name, base_url="http://127.0.0.1:1",
                        service_name=name, default=name == "alpha") for name in states]
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), backends=backends)
    starts = []

    def start(b):
        starts.append(b.name)
        states[b.name] = "running"
        b.started_by_us = True

    def fail_stop(b):
        raise RuntimeError(f"cannot stop {b.name}")

    monkeypatch.setattr(app_module, "service_state", lambda name: states[name])
    monkeypatch.setattr(app_module, "ensure_started", start)
    monkeypatch.setattr(app_module, "stop_backend", fail_stop)
    wrap = Wrap(cfg)
    wrap._discovery = discovery.DiscoveryService(
        cfg, cfg.discovery, http_probe=lambda *_: [{"id": "m"}], log=wrap.log)
    result = wrap.discover_all()
    assert not result["success"]
    assert starts == ["alpha"]
    assert all("cleanup failed" in row["error"] for row in result["backends"])


def test_seed_requires_persistence_and_admin_auth(tmp_path):
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), admin_auth=True,
                 admin_token="secret", backends=[Backend(
                     name="alpha", base_url="http://127.0.0.1:1",
                     service_name="alpha", default=True)])
    cfg.discovery.cache_persist = False
    wrap = Wrap(cfg)
    srv, port = test_wrap.serve(wrap)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            assert test_wrap.status(conn, "POST", "/wrap/discover") == 401
            conn.request("POST", "/wrap/discover",
                         headers={"Authorization": "Bearer secret"})
            response = conn.getresponse()
            payload = json.loads(response.read())
            assert response.status == 503
            assert "disabled" in payload["error"]
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_seed_reports_and_recovers_from_cache_write_failure(tmp_path, monkeypatch):
    b = Backend(name="alpha", base_url="http://127.0.0.1:1",
                service_name="alpha", default=True)
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), backends=[b])
    (tmp_path / "log.discovery.json").write_text("{broken", encoding="utf-8")
    state = {"value": "stopped"}

    def start(backend):
        state["value"] = "running"
        backend.started_by_us = True

    def stop(backend):
        state["value"] = "stopped"
        backend.started_by_us = False

    def fail_replace(*_):
        raise OSError("disk unavailable")

    monkeypatch.setattr(app_module, "service_state", lambda _: state["value"])
    monkeypatch.setattr(app_module, "ensure_started", start)
    monkeypatch.setattr(app_module, "stop_backend", stop)
    wrap = Wrap(cfg)
    wrap._discovery = discovery.DiscoveryService(
        cfg, cfg.discovery, http_probe=lambda *_: [{"id": "m"}], log=wrap.log)
    with monkeypatch.context() as patch:
        patch.setattr(discovery.os, "replace", fail_replace)
        failed = wrap.discover_all()
    assert not failed["success"]
    assert "disk unavailable" in failed["cache_write_error"]
    repaired = wrap.discover_all()
    assert repaired["success"]
    assert repaired["cache_write_error"] is None
    assert repaired["cache_warning"] is None
    assert json.loads((tmp_path / "log.discovery.json").read_text(
        encoding="utf-8"))["backends"]["alpha"]["models"] == ["m"]


def test_seed_refuses_a_second_concurrent_seed(tmp_path):
    wrap = Wrap(Config(log_path=str(tmp_path / "log.jsonl"), backends=[Backend(
        name="alpha", base_url="http://127.0.0.1:1", service_name="alpha",
        default=True)]))
    with wrap._seed_lock:
        result = wrap.discover_all()
    assert not result["success"]
    assert "already in progress" in result["error"]


def test_seed_includes_lmstudio_and_restores_its_server(tmp_path, monkeypatch):
    client = tl.FakeClient(store=[tl.ls_record()], loaded=[])
    driver = tl.FakeDriver()
    cfg, wrap = lm_wrap(tmp_path, client, driver=driver, with_service=False)
    monkeypatch.setattr(wrap, "ensure_available", lambda b: driver.server_up())
    result = wrap.discover_all()
    assert result["success"], result
    assert result["backends"][0]["provenance"] == "live"
    assert driver.calls == [("server", "start"), ("server", "stop")]
    assert (tmp_path / "log.discovery.json").exists()


def test_cross_backend_admission_refuses_running_and_unknown_engines(tmp_path, monkeypatch):
    a = Backend(name="alpha", base_url="http://127.0.0.1:1",
                service_name="alpha", default=True)
    b = Backend(name="beta", base_url="http://127.0.0.1:2", service_name="beta")
    wrap = Wrap(Config(log_path=str(tmp_path / "log.jsonl"), backends=[a, b]))
    for state in ("running", "start_pending", "unknown"):
        monkeypatch.setattr(app_module, "service_state", lambda name, state=state: state)
        with pytest.raises(RuntimeError, match="beta"):
            wrap._assert_exclusive(a)


def test_concurrent_starts_cannot_start_two_backends(tmp_path, monkeypatch):
    states = {"alpha": "stopped", "beta": "stopped"}
    backends = [Backend(name=name, base_url="http://127.0.0.1:1", service_name=name)
                for name in states]
    wrap = Wrap(Config(log_path=str(tmp_path / "log.jsonl"), backends=backends))
    entered, release = threading.Event(), threading.Event()
    errors = []

    def start(b):
        states[b.name] = "running"
        entered.set()
        assert release.wait(5)

    def run(b):
        try:
            wrap.start_managed(b)
        except RuntimeError as e:
            errors.append(str(e))

    monkeypatch.setattr(app_module, "service_state", lambda name: states[name])
    monkeypatch.setattr(app_module, "ensure_started", start)
    first = threading.Thread(target=run, args=(backends[0],))
    second = threading.Thread(target=run, args=(backends[1],))
    first.start()
    try:
        assert entered.wait(5)
        second.start()
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert states == {"alpha": "running", "beta": "stopped"}
    assert len(errors) == 1 and "alpha" in errors[0]


def test_proxy_refuses_a_second_running_backend(tmp_path):
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m2"])
    cfg = Config(log_path=str(tmp_path / "log.jsonl"),
                 backends=[a.backend(), b.backend()])
    srv, port = test_wrap.serve(Wrap(cfg))
    try:
        status, response = chat(port, "alpha/m1")
        assert status == 502 and "beta" in response["error"]
        assert a.chat_requests == b.chat_requests == 0
    finally:
        srv.shutdown()
        srv.server_close()
        a.shutdown()
        b.shutdown()


def test_cross_backend_admission_refuses_foreign_lmstudio_models(tmp_path, monkeypatch):
    client = tl.FakeClient(store=[tl.ls_record()],
                           loaded=[tl.ps_record(identifier="gui")])
    cfg, wrap = lm_wrap(tmp_path, client)
    monkeypatch.setattr(app_module, "service_state", lambda name: "stopped")
    with pytest.raises(RuntimeError, match="LM Studio model"):
        wrap._assert_exclusive(cfg.backends[0])


def test_model_switch_waits_for_inflight_generation(tmp_path):
    cfg, wrap = lm_wrap(tmp_path, tl.FakeClient(store=[tl.ls_record()]),
                        with_service=False)
    b = cfg.backends[0]
    b.in_flight = 1
    wrap._active_models[b.name] = MODEL
    with pytest.raises(RuntimeError, match="cannot switch"):
        wrap._assert_exclusive(b, "different")


def test_persisted_live_catalog_survives_a_cold_restart(tmp_path):
    """A successful enumeration is restored stale and is answerable without a start."""
    cache_path = tmp_path / "discovery.json"
    a = FakeBackend("alpha", ["m1"], default=True)
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[a.backend()])
    cfg.discovery = settings_from_config({
        "ttl_s": 5.0,
        "timeout_s": 0.5,
        "cache_path": str(cache_path),
    })
    wrap = Wrap(cfg)
    srv, port = test_wrap.serve(wrap)
    try:
        assert models_at(port)[1]["data"][0]["id"] == "alpha/m1"
        assert cache_path.exists()
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        assert saved["version"] == 1
        assert saved["backends"]["alpha"]["models"] == ["m1"]
        assert "metadata" not in cache_path.read_text(encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()
        a.shutdown()
        wrap._reaper_stop.set()

    restarted = Config(listen_port=0, log_path=str(tmp_path / "restart.jsonl"),
                       backends=[a.backend()])
    restarted.discovery = settings_from_config({
        "ttl_s": 5.0,
        "timeout_s": 0.5,
        "cache_path": str(cache_path),
    })
    restart_wrap = Wrap(restarted)
    catalog = restart_wrap.model_index().catalogs["alpha"]
    assert catalog.provenance == "stale"
    assert catalog.cache == "restored"
    assert [m.public_id for m in catalog.models] == ["alpha/m1"]
    assert catalog.age_s() is not None
    assert catalog.started_for_discovery is False


def test_restored_catalog_serves_without_probe_or_start_until_refresh(tmp_path):
    cache_path = tmp_path / "discovery.json"
    cache_path.write_text(json.dumps({
        "version": 1,
        "backends": {"alpha": {"namespace": "alpha", "source": "api",
                               "fetched_at": time.time() - 100, "models": ["old"]}},
    }), encoding="utf-8")
    b = Backend(name="alpha", base_url="http://127.0.0.1:1",
                service_name="alpha", default=True, discovery_start_backend=True)
    cfg = Config(log_path=str(tmp_path / "log.jsonl"), backends=[b])
    cfg.discovery.cache_path = str(cache_path)
    calls = []

    def probe(*args):
        calls.append("probe")
        raise discovery.DiscoveryError("offline")

    service = discovery.DiscoveryService(
        cfg, cfg.discovery, http_probe=probe, start=lambda _: calls.append("start"))
    index = service.index()
    assert index.catalogs["alpha"].provenance == "stale"
    assert index.resolve("alpha/new").backend.name == "alpha"
    assert calls == []
    assert service.catalog(b, refresh=True, allow_start=False).provenance == "stale"
    assert calls == ["probe"]


def test_persisted_catalog_does_not_outlive_a_live_answer(tmp_path):
    """A live catalog replaces restored rows rather than merging with them."""
    cache_path = tmp_path / "discovery.json"
    a = FakeBackend("alpha", ["old"], default=True)
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[a.backend()])
    cfg.discovery = settings_from_config({"cache_path": str(cache_path)})
    wrap = Wrap(cfg)
    _ = wrap.model_index(refresh=True)
    a.models = ["new"]
    live = wrap.model_index(refresh=True).catalogs["alpha"]
    assert live.provenance == "live"
    assert [m.native_id for m in live.models] == ["new"]

    restarted = Config(listen_port=0, log_path=str(tmp_path / "restart.jsonl"),
                       backends=[a.backend()])
    restarted.discovery = settings_from_config({"cache_path": str(cache_path)})
    restart_wrap = Wrap(restarted)
    catalog = restart_wrap.model_index(refresh=True).catalogs["alpha"]
    assert catalog.provenance == "live"
    assert [m.native_id for m in catalog.models] == ["new"]
    try:
        restart_wrap.model_index().resolve("alpha/old")
        assert False, "a live catalog that no longer contains old must refuse it"
    except ModelError:
        pass


def test_corrupt_persisted_catalog_degrades_to_config(tmp_path):
    """A truncated state file is absent, warned, and never trusted."""
    cache_path = tmp_path / "discovery.json"
    cache_path.write_text("{truncated", encoding="utf-8")
    a = FakeBackend("alpha", [], declared=["configured-m1"], default=True,
                    fail_list=True)
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[a.backend()])
    cfg.discovery = settings_from_config({"cache_path": str(cache_path)})
    wrap = Wrap(cfg)
    index = wrap.model_index(refresh=True)
    catalog = index.catalogs["alpha"]
    assert catalog.provenance == "configured"
    assert [m.native_id for m in catalog.models] == ["configured-m1"]
    assert "could not read" in index.cache_warning
    management = discovery.report(index)
    assert management["cache_warning"] == index.cache_warning


def test_failed_and_configured_catalogs_are_never_persisted(tmp_path):
    """Only an adapter that answered can contribute rows to disk."""
    cache_path = tmp_path / "discovery.json"
    failed = FakeBackend("failed", ["m1"], discovery="api", fail_list=True)
    configured = FakeBackend("configured", [], declared=["m2"],
                             discovery="configured")
    off = FakeBackend("off", [], discovery="off")
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[failed.backend(), configured.backend(), off.backend()])
    cfg.discovery = settings_from_config({"cache_path": str(cache_path)})
    wrap = Wrap(cfg)
    wrap.model_index(refresh=True)
    assert not cache_path.exists()


def test_persistence_can_be_disabled(tmp_path):
    """cache_persist=false neither loads nor creates a snapshot."""
    cache_path = tmp_path / "discovery.json"
    cache_path.write_text(json.dumps({
        "version": 1,
        "backends": {
            "alpha": {
                "namespace": "alpha",
                "source": "api",
                "endpoint": "http://example/v1/models",
                "fetched_at": time.time(),
                "models": ["restored-m1"],
            }
        }
    }), encoding="utf-8")
    a = FakeBackend("alpha", [], declared=["configured-m1"], default=True,
                    fail_list=True)
    cfg = Config(listen_port=0, log_path=str(tmp_path / "log.jsonl"),
                 backends=[a.backend()])
    cfg.discovery = settings_from_config({
        "cache_persist": False,
        "cache_path": str(cache_path),
    })
    wrap = Wrap(cfg)
    catalog = wrap.model_index().catalogs["alpha"]
    assert catalog.provenance == "configured"
    assert [m.native_id for m in catalog.models] == ["configured-m1"]


def test_discovery_never_loads_a_model_to_prove_it_exists(tmp_path):
    """Acceptance: cold models are listed, and nothing is loaded or started to do it."""
    client = tl.FakeClient(store=[tl.ls_record(), tl.ls_record(SLASHY, arch="qwen3")],
                           loaded=[])                          # nothing resident
    cfg, wrap = lm_wrap(tmp_path, client, with_service=False)
    data = consumer_model_list(wrap.model_index())["data"]
    assert [m["id"] for m in data] == sorted([f"lmstudio/{MODEL}",
                                              f"lmstudio/{SLASHY}"])
    srv, port = test_wrap.serve(wrap)
    try:
        assert models_at(port)[0] == 200                        # via the real endpoint
    finally:
        srv.shutdown()
    assert wrap._driver.calls == [], f"discovery touched the driver: {wrap._driver.calls}"


def test_lmstudio_uses_the_vendor_catalog_and_never_its_resident_list(tmp_path):
    """Acceptance: /api/v1/models or the CLI fallback, never resident-only /v1/models.

    Nothing is resident here, so an adapter that asked LM Studio's own /v1/models
    (resident models only; measured answering [] with 14+ models in the store) would
    have listed nothing. It lists the store instead, and says where it read it from.
    """
    client = tl.FakeClient(store=[tl.ls_record(), tl.ls_record(SLASHY)],
                           loaded=[], server=tl.SERVER_UP)
    cfg, wrap = lm_wrap(tmp_path, client, with_service=False)
    catalog = wrap.model_index(refresh=True).catalogs["lmstudio"]
    assert catalog.source == "api" and catalog.provenance == "live"
    assert [m.public_id for m in catalog.models] == [f"lmstudio/{MODEL}",
                                                     f"lmstudio/{SLASHY}"]
    assert "api models" in client.calls
    assert catalog.models[0].metadata["modelKey"] == MODEL      # record kept verbatim


def test_lmstudio_falls_back_to_cli_without_starting_the_rest_server(tmp_path):
    """`auto` prefers the API but does not wake the server merely to observe."""
    client = tl.FakeClient(store=[tl.ls_record()], loaded=[], server=tl.SERVER_DOWN)
    cfg, wrap = lm_wrap(tmp_path, client, with_service=False)
    catalog = wrap.model_index(refresh=True).catalogs["lmstudio"]
    assert catalog.source == "cli" and catalog.provenance == "live"
    assert any(c == "ls" for c in client.calls)
    assert ("server", "start") not in wrap._driver.calls


def test_lmstudio_reports_a_failing_probe_rather_than_an_empty_catalog(tmp_path):
    """A catalog it was told to trust and cannot read is a named failure, never []."""
    client = tl.FakeClient(store=[tl.ls_record()], loaded=[], server=tl.SERVER_DOWN)
    cfg, wrap = lm_wrap(tmp_path, client, models=(MODEL, "another"),
                        with_service=False, runtime_extra='catalog_source = "api"\n')
    catalog = wrap.model_index(refresh=True).catalogs["lmstudio"]
    assert "REST server is stopped" in catalog.error
    # Nothing live and nothing cached: the declared routes stand in, labelled as
    # declared, and the failure stays visible next to them.
    assert catalog.provenance == "configured"
    assert [m.public_id for m in catalog.models] == [f"lmstudio/{MODEL}",
                                                    "lmstudio/another"]


def test_a_sidecar_is_excluded_and_an_embedding_model_is_not(tmp_path):
    """The one exclusion, on a reliable semantic reason -- and no wrapper heuristics.

    The projector is not consumable even though LM Studio labels it `type: "llm"`;
    an embedder *is* a model, just not a chat one, so it stays discoverable and
    capability filtering stays a separate feature.
    """
    client = tl.FakeClient(store=[tl.ls_record(), tl.MMPROJ_RECORD,
                                  tl.EMBEDDING_RECORD], loaded=[])
    cfg, wrap = lm_wrap(tmp_path, client, with_service=False)
    index = wrap.model_index(refresh=True)
    ids = sorted(index.entries)
    assert ids == [f"lmstudio/{MODEL}", f"lmstudio/{EMBEDDING}"]   # sorted, both alive
    assert index.catalogs["lmstudio"].excluded == 1
    assert "mmproj" not in json.dumps(ids)


def test_configured_provenance_when_a_backend_has_no_live_answer(tmp_path):
    """Declared routes may stand in for a catalog, but never pretend to be one."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"], discovery="configured")
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert [m["id"] for m in payload["data"]] == ["alpha/m1", "beta/m3"]
        row = discovery_rows(wrap, port)["beta"]
        assert row["provenance"] == "configured" and row["source"] == "configured"
        assert b.list_requests == 0, "probed a backend that said not to"
    finally:
        teardown()


def test_configured_rows_do_not_claim_a_model_is_absent(tmp_path):
    """The other half of provenance: a declared route never refuses on absence."""
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"], discovery="configured")
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        status, echoed = chat(port, "beta/somebody-just-downloaded-this")
        assert status == 200 and echoed["backend"] == "beta"    # the backend decides
    finally:
        teardown()


def test_discovery_off_excludes_a_backend_without_making_it_unreachable(tmp_path):
    a = FakeBackend("alpha", ["m1"], default=True)
    b = FakeBackend("beta", ["m3"], discovery="off")
    wrap, port, teardown = serve_all(a, b, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert [m["id"] for m in payload["data"]] == ["alpha/m1"]
        assert b.list_requests == 0
        status, echoed = chat(port, "beta/m3")            # still routable
        assert status == 200 and echoed["backend"] == "beta"
    finally:
        teardown()


def test_discovery_endpoint_is_configured_per_backend(tmp_path):
    """A server that calls its list something else is a line of config, not a fork."""
    a = FakeBackend("alpha", ["m1"], default=True, list_path="/models/native",
                    discovery_path="/models/native")
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    try:
        _, payload = models_at(port)
        assert [m["id"] for m in payload["data"]] == ["alpha/m1"]
        assert (discovery_rows(wrap, port)["alpha"]["endpoint"]
                == f"http://127.0.0.1:{a.port}/models/native")
    finally:
        teardown()


# --- /wrap/models stays the richer control plane -----------------------------

def test_wrap_models_is_richer_and_separate_from_the_consumer_list(tmp_path):
    """Acceptance: two views, two jobs, one shared public ID."""
    rows = [tl.ps_record(MODEL, identifier="wrap-lmstudio")]
    client = tl.FakeClient(store=[tl.ls_record()], loaded=rows)
    cfg, wrap = lm_wrap(tmp_path, client, driver=tl.FakeDriver(rows=rows),
                        with_service=False)
    srv, port = test_wrap.serve(wrap)
    try:
        _, consumer = models_at(port)
        management = get_json(port, "/wrap/models")[1]
    finally:
        srv.shutdown()
    assert all(set(m) == {"id", "object", "owned_by"} for m in consumer["data"])
    row = {m["model"]: m for m in management["models"]}[MODEL]
    assert row["public_id"] == f"lmstudio/{MODEL}"          # the ID a client sends
    assert row["resident"] is True and row["state"] == "idle"
    assert row["ttl_ms"] == 900000 and row["identifier"] == "wrap-lmstudio"
    assert row["max_context_length"] == 262144              # backend fact, kept
    assert management["discovery"]["ttl_s"] == cfg.discovery.ttl_s
    assert management["discovery"]["backends"][0]["provenance"] in ("live", "cached")
    assert "ttl_ms" not in json.dumps(consumer)


def test_wrap_models_names_the_public_id_for_catalog_only_models(tmp_path):
    """The operator's readout must give the exact string a client has to send."""
    client = tl.FakeClient(store=[tl.ls_record(), tl.ls_record(SLASHY, arch="qwen3")],
                           loaded=[])
    cfg, wrap = lm_wrap(tmp_path, client, with_service=False)
    index = wrap.model_index(refresh=True)
    view = lmstudio.models_view(cfg, wrap.lmstudio_snapshot(), discovery.report(index))
    unrouted = {u["model"]: u for u in view["unrouted"]}
    assert unrouted[SLASHY]["public_ids"] == [f"lmstudio/{SLASHY}"]
    assert unrouted[SLASHY]["public_id"] == f"lmstudio/{SLASHY}"
    # And that public ID is exactly what the resolver accepts for the same model.
    assert index.resolve(unrouted[SLASHY]["public_id"]).native_id == SLASHY
    assert unrouted[SLASHY]["reason"] is None               # nobody declared it: that's all
    assert view["discovery"]["backends"][0]["backend"] == "lmstudio"


def test_wrap_models_reports_provenance_for_every_backend(tmp_path):
    a = FakeBackend("alpha", ["m1"], default=True)
    wrap, port, teardown = serve_all(a, tmp_path=tmp_path)
    try:
        report = get_json(port, "/wrap/models")[1]["discovery"]
        row = report["backends"][0]
        assert row["backend"] == "alpha" and row["namespace"] == "alpha"
        assert row["mode"] == "auto" and row["provenance"] == "live"
        assert row["source"] == "api" and row["count"] == 1 and row["probes"] == 1
        assert row["endpoint"] == f"http://127.0.0.1:{a.port}/v1/models"
        assert report["models"] == 1 and report["ttl_s"] == 5.0
    finally:
        teardown()


# --- unit level: the primitives the invariants rest on -----------------------

def test_public_id_and_split_are_exact_inverses():
    for namespace, native in (("lmstudio", SLASHY), ("a", "m"),
                              ("ns", "org/model/variant-Q4_K_M")):
        assert split_public_id(public_id(namespace, native), {namespace}) == \
            (namespace, native)
    assert split_public_id("nope/x", {"lmstudio"}) is None
    assert split_public_id("no-slash", {"lmstudio"}) is None
    assert split_public_id("a/b", {"a", "a/b"}) == ("a", "b")       # first separator only


def test_translate_splices_only_the_top_level_model_value():
    body = b'{"a":1,"model":"lmstudio/m","tools":[{"model":"inner"}]}'
    assert translate_model_id(body, "m") == \
        b'{"a":1,"model":"m","tools":[{"model":"inner"}]}'
    assert translate_model_id(b'{"model":"x"}', "y") == b'{"model":"y"}'
    assert translate_model_id(b'{"a":1}', "y") is None              # nothing to translate
    assert translate_model_id(b"not json", "y") is None
    assert translate_model_id(b"", "y") is None
    assert translate_model_id(b'{"model":1}', "y") is None           # not a string
    assert translate_model_id(b'{"tools":[{"model":"i"}]}', "y") is None
    assert translate_model_id(b'  { "model" : "x" }  ', "y") == b'  { "model" : "y" }  '
    # The replacement is JSON-encoded, so a quote or backslash in a native ID cannot
    # break out of its string.
    assert translate_model_id(b'{"model":"x"}', 'a"b\\c') == b'{"model":"a\\"b\\\\c"}'
    # A repeated key resolves the way every JSON parser resolves it: the last one
    # is the routing field, and the one we splice has to be the one the backend reads.
    assert translate_model_id(b'{"model":"first","model":"second"}', "m") == \
        b'{"model":"first","model":"m"}'
    assert translate_model_id(b'{"model":"x","model":1}', "m") is None
    assert translate_model_id(b'{"model":"x"', "m") is None       # truncated
    assert translate_model_id("\ufeff{}".encode("utf-8"), "m") is None


def test_adapters_are_a_conceptual_interface_not_a_class_per_backend():
    """`discover(backend) -> records or a named failure`, for every kind.

    A new backend kind is config plus an adapter choice, not a subclass to find:
    the dispatch is one branch on `kind`, and both branches yield the same
    normalized record shape.
    """
    assert openai_native_id({"id": "m"}) == "m"
    assert openai_native_id({"modelKey": "m2"}) == "m2"
    assert openai_native_id({"display_name": "no id"}) is None      # never invented
    assert openai_native_id({"id": "  "}) is None
    assert lmstudio_native_id({"modelKey": SLASHY}) == SLASHY
    assert lmstudio_native_id({"displayName": SLASHY}) is None      # not an identifier
    plain = DiscoveredModel(backend="a", namespace="a", native_id="m",
                            provenance="live", source="api")
    assert plain.public_id == "a/m"


def test_discovered_model_carries_the_backend_record_untouched():
    """Normalized outward, verbatim inward: the adapter does not launder metadata."""
    raw = {"id": "m", "max_context_length": 262144, "path": "C:/secret/m.gguf"}
    record = DiscoveredModel(backend="a", namespace="a", native_id="m",
                             provenance="live", source="api", metadata=raw)
    assert record.public_id == "a/m" and record.metadata == raw
    assert "C:/secret" not in json.dumps(consumer_model_list(_index_of({"a/m": record})))


def test_resolver_refuses_only_what_it_cannot_know():
    """Positive absence refuses; "cannot tell" never does."""
    records = {"a/m": DiscoveredModel(backend="a", namespace="a", native_id="m",
                                      provenance="live", source="api"),
               "b/m": DiscoveredModel(backend="b", namespace="b", native_id="m",
                                      provenance="live", source="api"),
               "a/q/wen": DiscoveredModel(backend="a", namespace="a",
                                          native_id="q/wen", provenance="live",
                                          source="api"),
               "b/q/wen": DiscoveredModel(backend="b", namespace="b",
                                          native_id="q/wen", provenance="live",
                                          source="api")}
    index = _index_of(records)
    assert index.resolve("a/m").native_id == "m"
    assert index.resolve("b/m").backend.name == "b"     # same native ID, two owners
    for wanted, fragment in (("nope/m", "unknown namespace"),
                             ("a/gone", "not in backend"),
                             ("q/wen", "ambiguous")):
        try:
            index.resolve(wanted)
            assert False, f"expected ModelError for {wanted}"
        except ModelError as e:
            assert fragment in str(e), f"{fragment!r} not in {e}"
            if fragment == "ambiguous":       # and the error says what to send instead
                assert "a/q/wen" in str(e) and "b/q/wen" in str(e)
    index.catalogs["a"] = BackendCatalog(backend="a", namespace="a", mode="auto",
                                         provenance=discovery.CONFIGURED)
    assert index.resolve("a/gone").backend.name == "a"  # absence proves nothing now
    assert index.resolve(None).matched == "absent"      # and an absent model waits
    # A pin that disagrees with the body is a different client error altogether.
    try:
        index.resolve_pinned(index.backends["a"], "b/m")
        assert False, "expected ModelRouteError"
    except discovery.ModelRouteError as e:
        assert "pins backend" in str(e)
    assert index.resolve_pinned(index.backends["a"], "a/m").native_id == "m"
    assert index.resolve_pinned(index.backends["a"], None).matched == "pinned"


def _index_of(entries):
    """A ModelIndex over fixed entries: resolver unit tests without sockets."""
    backends = {}
    for record in entries.values():
        backends.setdefault(record.backend, Backend(
            name=record.backend, base_url="http://127.0.0.1:1",
            command=[sys.executable, "-c", "pass"], namespace=record.namespace,
            default=True))
    catalogs = {name: BackendCatalog(backend=name, namespace=b.namespace, mode="auto",
                                     provenance=discovery.LIVE)
                for name, b in backends.items()}
    return discovery.ModelIndex(entries=entries, catalogs=catalogs, aliases={},
                                namespaces={b.namespace: n for n, b in backends.items()},
                                backends=backends, ttl_s=5.0,
                                default_backend=backends["a"])


def test_namespace_and_discovery_config_fail_closed(tmp_path):
    """Every new knob refuses the meaningless value instead of quietly ignoring it."""
    base = ('[[backends]]\nname = "alpha"\nservice_name = "A"\n'
            'base_url = "http://127.0.0.1:8080"\ndefault = true\n')
    lm = ('[runtime.lmstudio]\nbin = "x"\nhome = "y"\n\n'
          '[[backends]]\nkind = "lmstudio"\nname = "lms"\n'
          'base_url = "http://127.0.0.1:1234"\n')

    def check(body, fragment, name):
        try:
            load_config(tl.write_config(tmp_path, body, name))
        except ConfigError as e:
            assert fragment in str(e), f"{fragment!r} not in {e}"
            return
        assert False, f"{fragment!r}: expected ConfigError for\n{body}"

    check(base.replace("base_url", 'namespace = "a/b"\nbase_url'), "must not contain",
          "ns1.toml")
    check(base.replace("base_url", 'namespace = "a b"\nbase_url'), "single token",
          "ns2.toml")
    check(base.replace("base_url", 'namespace = ""\nbase_url'), "must not be empty",
          "ns4.toml")
    check(base + '\n[[backends]]\nname = "ALPHA"\nservice_name = "B"\n'
                 'base_url = "http://127.0.0.1:8081"\n', "collides with backend",
          "ns3.toml")
    check(base + 'discovery = "sometimes"\n', "must be one of", "mode.toml")
    check(base + 'discovery_start_backend = true\ndiscovery = "off"\n',
          "starts a backend for a catalog", "start.toml")
    check(base + 'discovery_path = "v1/models"\n', 'beginning with one "/"', "p1.toml")
    check(base + 'discovery_path = "/v1/models?x=1"\n', 'beginning with one "/"',
          "p2.toml")
    check(base + 'discovery_path = "http://elsewhere/v1/models"\n',
          'beginning with one "/"', "p3.toml")
    check(base + 'model_load = "x"\n', "not implemented by this build", "ml.toml")
    check('[discovery]\nttl_s = 0\n\n' + base, "must be > 0", "ttl.toml")
    check('[discovery]\nprobe_every_request = true\n\n' + base, "unknown keys", "dk.toml")
    # An lmstudio backend gets the sharpest refusals: it has no endpoint to choose.
    check(lm + 'discovery = "api"\n', "catalog_source", "lm1.toml")
    check(lm + 'discovery_path = "/v1/models"\n', "model-list endpoint", "lm2.toml")
    check(lm + 'discovery_start_backend = true\n', "may not start", "lm3.toml")


def test_shipped_example_documents_the_new_keys():
    """The example config is the documentation: an undocumented key is one nobody
    finds, and a documented key that stopped parsing is a broken promise.
    """
    text = tl.EXAMPLE.read_text(encoding="utf-8")
    for key in ("namespace", "discovery", "discovery_path", "discovery_start_backend",
                "[discovery]", "ttl_s", "timeout_s"):
        assert key in text, f"example config does not document {key}"
    cfg = load_config(tl.EXAMPLE)
    assert [b.namespace for b in cfg.backends] == ["polystrata", "strata"]
    assert all(b.discovery == "auto" for b in cfg.backends)
    assert discovery.validate(cfg) == []


def test_check_config_advises_on_the_quiet_traps(tmp_path):
    """Consequences an operator only discovers when a client cannot find a model."""
    base = ('[[backends]]\nname = "alpha"\nservice_name = "A"\n'
            'base_url = "http://127.0.0.1:8080"\ndefault = true\n')
    cfg = load_config(tl.write_config(tmp_path, base + 'discovery = "off"\n', "off.toml"))
    assert any("never appears in GET /v1/models" in w for w in discovery.validate(cfg))
    cfg = load_config(tl.write_config(tmp_path, base.replace('models = ["m1"]\n', "")
                                      + 'discovery = "api"\n', "api.toml"))
    assert any('discovery = "api"' in w for w in discovery.validate(cfg))
    cfg = load_config(tl.write_config(tmp_path, '[discovery]\nttl_s = 0.01\n\n' + base,
                                      "fast.toml"))
    assert any("storm" in w for w in discovery.validate(cfg))
    cfg = load_config(tl.write_config(tmp_path, base, "plain.toml"))
    assert discovery.validate(cfg) == []


def test_settings_from_config_is_strict_about_numbers():
    assert settings_from_config({"ttl_s": 2, "timeout_s": 3}) == \
        discovery.DiscoverySettings(ttl_s=2.0, timeout_s=3.0)
    for table, fragment in (({"ttl_s": "x"}, "number of seconds"),
                            ({"timeout_s": 0}, "must be > 0"),
                            ({"nope": 1}, "unknown keys"),
                            ("nonsense", "must be a table")):
        try:
            settings_from_config(table)
            assert False, f"expected ValueError for {table!r}"
        except ValueError as e:
            assert fragment in str(e)
