# local-ai-wrap

Thin front-end/passthrough for local inference services. Clients talk to
the wrapper; the wrapper starts the inference service on demand, forwards
requests transparently (streaming included), stops the service after an
idle timeout, and JSONL-logs every request with pp/tg/acceptance/memory
pressure when the backend reports them.

Python 3.11+ stdlib only. Design decisions: [docs/DESIGN.md](docs/DESIGN.md).

## Quick start (Windows)

```powershell
cd C:\Software\repos\local-ai-wrap
copy local-ai-wrap.example.toml local-ai-wrap.toml   # edit ports/services
python -m local_ai_wrap check-config
python -m local_ai_wrap serve
```

Point clients at `http://<host>:8090/v1/...` instead of the backend port.
Model field routes to a backend (`models` in config); `/b/<name>/v1/...`
forces one.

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
POST /wrap/services/<name>/start|stop|restart
```

Set `admin_token` in config to require `Authorization: Bearer <token>`
on `/wrap/*`.

## Metrics log

One JSON object per line in `log_path`: ts, backend, model, path, status,
latency_s, ttft_s, prompt/completion tokens, pp_tok_s, tg_tok_s,
draft_acceptance (null when backend doesn't report), memory pressure
(RAM available/commit, VRAM used/total), plus `idle_stop` events.

## Tests

```powershell
python -m pytest tests -q
```
