# local-ai-wrap

Thin front-end/passthrough for local inference services. Clients talk to
the wrapper; the wrapper starts managed inference services on demand, forwards
requests transparently (streaming included), stops or unloads after an idle
timeout, and JSONL-logs every request with pp/tg/acceptance/memory pressure
when the backend reports them.

Python 3.11+ stdlib only. Design decisions: [docs/DESIGN.md](docs/DESIGN.md).
Consumer discovery contract: [docs/DISCOVERY_PROXY.md](docs/DISCOVERY_PROXY.md).

## Quick start (Windows)

```powershell
git clone https://github.com/vhomesr/local-ai-wrap.git
cd local-ai-wrap
copy local-ai-wrap.example.toml local-ai-wrap.toml   # edit ports/services
python -m local_ai_wrap check-config
python -m local_ai_wrap serve
```

Point clients at `http://<host>:8090/v1/...` instead of the backend port.
`GET /v1/models` returns one consolidated, namespaced list from every backend's
own catalog, so a client learns what it can ask for without knowing the
topology. Model field routes to a backend (`models` in config, or the
`<namespace>/<native ID>` form the list returns); `/b/<name>/v1/...` forces one.

`check-config` runs static rules always, and rules that need LM Studio when
`lms` is present; `--offline` forces static-only, which is what CI runs.

Install the wrapper itself as a service (needs `pip install pywin32`,
otherwise install prints the NSSM equivalent):

```powershell
python -m local_ai_wrap install
python -m local_ai_wrap uninstall
```

## Management API

```text
GET  /wrap/health
GET  /wrap/state                          backends, in-flight, idle, memory
GET  /wrap/models                         every model, whichever backend owns it
GET  /wrap/runtime                        LM Studio supervisor, engine, server
POST /wrap/services/<name>/start|stop|restart
```

`/wrap/models` merges the wrapper's routing table with LM Studio's catalog
(`catalog_source = "api" | "cli" | "auto"`), so a model that is downloaded but
not configured for a backend, or refused by its current policy, is visible
instead of silently unreachable.
This is an operator/management readout, separate from consumer model discovery.
The consumer `GET /v1/models` is the wrapper's own answer: it queries each
backend's catalog adapter, namespaces the results as
`<namespace>/<backend-native ID>`, and returns a standard OpenAI list -- three
fields per model (`id`, `object`, `owned_by`), no backend paths, no wrapper
inventions. The same index answers routing, so every ID a client discovers
resolves back to the backend and native ID that produced it; a namespace nobody
owns is a 404 rather than a fall through to the default backend, and a request
whose model ID must be translated has only that one string edited, byte for
byte. Discovery never loads a model, and never starts a backend to answer a
list unless that backend's `discovery_start_backend = true` says so -- starting
an engine for a *listing* is the failure mode this whole layer exists to avoid,
since these engines are tens of GB resident and OpenAI clients list models on
startup and on an interval. Answers are cached per backend for
`[discovery].ttl_s`; `refresh=1` re-reads on `/wrap/models` only, because a
consumer able to bypass the cache would use it on every poll. Provenance --
which backend answered, from which endpoint, how recently, what failed -- is on
this readout, not the consumer response. `catalog_source` selects the LM Studio
source for both, so the readout and the consumer list cannot disagree about what
the store holds. Inference requests remain transparent passthrough apart from
that one model-ID translation.

**Known limit, and the next iteration.** That cache lives in the process, so a
wrapper restart forgets what the backends last said: the first `GET /v1/models`
after boot probes every backend again, and one that is stopped contributes only
its declared `models` rows (labelled `configured`) rather than the catalog it
really had. The fix is to write each successful enumeration to disk and reload it
at startup marked `stale` -- a cache, explicitly not a registry: its rows yield
to any backend that answers and never satisfy `refresh=1`. Specified in
[docs/DISCOVERY_PROXY.md](docs/DISCOVERY_PROXY.md#persistent-last-good-catalog),
not implemented yet.
`/wrap/runtime` reports what LM Studio says about itself -- supervisor mode and
version, the selected engine pack versus the policy, the REST server's port,
whether this process started it, which model is resident and for how long, and
anything loaded outside the wrapper. Both are read-only, both are gated by the
same `admin_auth` switch as the rest of `/wrap/`, and neither can change
anything: discovery is cached per `snapshot_ttl_s`, not repeated per request.
An `lmstudio` backend is served on demand: JIT stays off, and the first matching
request asks `lms` to load the configured model with a TTL. LM Studio unloads it
after inactivity; the wrapper's reaper is a backstop. A different request unloads
the old model before loading the new one, but that switch does not yet drain an
in-flight generation. There is no manual unload management endpoint; operators
can use `lms unload <identifier>`. The wrapper stops the REST server only if it
started it. Details and caveats are in [docs/LMSTUDIO.md](docs/LMSTUDIO.md).

Asking to start or stop a backend the wrapper does not own is a 501 with a
reason, not a 404 and not a silent success.

Management routes are **unauthenticated by default** (`admin_auth = false`).
On a trusted LAN a shared secret buys little, and handing it out is the
annoying part. To enforce it, set both keys:

```toml
admin_auth = true
admin_token = "..."        # /wrap/* then requires Authorization: Bearer <token>
```

`check-config` refuses either half alone (`admin_auth = true` without a
non-empty `admin_token`, or a token with `admin_auth = false`), so the API
can never be left nominally protected but actually open. Serving with auth
off on a non-loopback address prints a startup warning. When on,
every `/wrap/` route including health requires the header; inference routes
stay open either way (the backends themselves are unauthenticated).

## Metrics log

One JSON object per line in `log_path`: ts, backend, model (the ID the client
sent), native_model (when the wrapper translated it), route (how the backend was
chosen), path, status, latency_s, ttft_s, prompt/completion tokens, pp_tok_s,
tg_tok_s, draft_acceptance (null when backend doesn't report), memory pressure
(RAM available/commit, VRAM used/total), plus `idle_stop`, `discovery` (one per
backend probe: source, provenance, endpoint, latency, error) and `models`
(one per consumer `GET /v1/models`) events.

## Tests

pytest is a dev extra, never a runtime dependency (the wrapper itself is
stdlib only):

```powershell
pip install -e ".[dev]"
python -m pytest tests -q

# or with uv, no install step at all
uv run --with pytest python -m pytest tests -q
uv run --with ruff ruff check .
```
