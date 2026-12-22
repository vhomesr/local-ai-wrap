# local-ai-wrap

Thin front-end/passthrough for local inference services. Clients talk to
the wrapper; the wrapper starts the inference service on demand, forwards
requests transparently (streaming included), stops the service after an
idle timeout, and JSONL-logs every request with pp/tg/acceptance/memory
pressure when the backend reports them.

Python 3.11+ stdlib only. Design decisions: [docs/DESIGN.md](docs/DESIGN.md);
managed LM Studio backends: [docs/LMSTUDIO.md](docs/LMSTUDIO.md).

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

Install the wrapper itself as a service (needs `pip install pywin32`,
otherwise install prints the NSSM equivalent):

```powershell
python -m local_ai_wrap install
python -m local_ai_wrap uninstall
```

## Backends

Two kinds, both pure config: `service_name` (a Windows service, started and
stopped with `sc.exe`) or `command` (an argv list the wrapper spawns and
terminates). The example config fronts the two engines on this machine --
services `PolyStrata` and `Strata` on `:8080`/`:8081`.

Route custom-architecture GGUFs (`strata-ple`, `qwen4exp`, `dflash`) by model
name to the engine that knows them. Stock llama.cpp builds have no idea those
architectures exist -- an LM Studio engine pack fails at load on them rather
than degrading -- so `default = true` must not be able to reach them.

A llama.cpp build that ships a standalone server makes a good `command`
backend; LM Studio's engine packs each contain one:

```toml
[[backends]]
name = "lmstudio-llamacpp"
command = [
  "C:\\Users\\me\\.lmstudio\\extensions\\backends\\llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.89.0\\llama-server.exe",
  "--model", "C:\\Software\\LMStudio\\...\\model.gguf",
  "--port", "8082",
]
base_url = "http://127.0.0.1:8082"
health_path = "/health"
idle_timeout_s = 900
models = ["qwen3-vl-8b-instruct"]
```

Spell out the version directory. LM Studio installs, updates and deletes
those packs by itself and re-picks its selected engine, so a "latest" or
globbed path is drift the wrapper cannot observe. `llama-server.exe` in a
pack is a thin launcher sitting next to `llama-server-impl.dll` and the ggml
DLLs: keep the directory whole and never edit files inside a pack.

That recipe makes llama.cpp the wrapper's process. The alternative -- letting
LM Studio keep its own daemon, engine and models while the wrapper still owns
which model is resident and when it sleeps -- needs a driver that reconciles
desired state over `lms` instead of spawning anything. It is designed but not
implemented: [docs/LMSTUDIO.md](docs/LMSTUDIO.md).

## Management API

```text
GET  /wrap/health
GET  /wrap/state                          backends, in-flight, idle, memory
POST /wrap/services/<name>/start|stop|restart
```

Management routes are **unauthenticated by default** (`admin_auth = false`).
On a trusted LAN a shared secret buys little, and handing it out is the
annoying part. To enforce it, set both keys:

```toml
admin_auth = true
admin_token = "..."        # /wrap/* then requires Authorization: Bearer <token>
```

`check-config` refuses `admin_auth = true` without a non-empty `admin_token`,
so the API can never be left nominally protected but actually open. When on,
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
