# local-ai-wrap

Thin front-end/passthrough for local inference services. Clients talk to
the wrapper; the wrapper starts managed inference services on demand, forwards
requests transparently (streaming included), stops or unloads after an idle
timeout, and JSONL-logs every request with pp/tg/acceptance/memory pressure
when the backend reports them.

Python 3.11+ stdlib only. Design decisions: [docs/DESIGN.md](docs/DESIGN.md).
Discovery-proxy handover: [docs/DISCOVERY_PROXY.md](docs/DISCOVERY_PROXY.md).

## Quick start (Windows)

```powershell
git clone https://github.com/vhomesr/local-ai-wrap.git
cd local-ai-wrap
copy local-ai-wrap.example.toml local-ai-wrap.toml   # edit ports/services
python -m local_ai_wrap check-config
python -m local_ai_wrap serve
```

Point clients at `http://<host>:8090/v1/...` instead of the backend port.
Model field routes to a backend (`models` in config); `/b/<name>/v1/...`
forces one.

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
The intended consumer `GET /v1/models` is a live aggregation: query backend
catalogs, apply the configured namespaces, and return the consolidated list of
models addressable through this proxy. That discovery adapter is not implemented
yet; this build still forwards `/v1/models` unchanged. Inference requests remain
transparent passthrough. `catalog_source` selects the LM Studio source for the
wrapper's control-plane observation, not the consumer discovery response.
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

One JSON object per line in `log_path`: ts, backend, model, path, status,
latency_s, ttft_s, prompt/completion tokens, pp_tok_s, tg_tok_s,
draft_acceptance (null when backend doesn't report), memory pressure
(RAM available/commit, VRAM used/total), plus `idle_stop` events.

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
