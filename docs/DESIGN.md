# local-ai-wrap design

Thin front-end/passthrough in front of local inference services
(PolyStrata, Strata, llama.cpp, ...). One always-on lightweight service;
heavy inference services run only while in demand. Process-owning backends
are described here; backends whose lifecycle belongs to another supervisor
(LM Studio) get their own model in [LMSTUDIO.md](LMSTUDIO.md).

## Decisions (decided, not settings)

- **Python 3.11+ stdlib only.** No pip dependencies on the inference box.
  Config is TOML (`tomllib`). HTTP via `http.server` threading server;
  upstream via `http.client`. Streaming SSE passthrough chunk-by-chunk.
- **Demand = a proxied request.** Any request to a backend route starts
  that backend if stopped, waits for its health endpoint, then forwards.
  Concurrent requests during start share one start (per-backend lock).
- **Idle stop is active.** A reaper thread stops a backend after
  `idle_timeout_s` with zero in-flight requests. Stop = Windows service
  stop (`sc.exe stop`) or process terminate for command backends.
  `idle_timeout_s = 0` means never auto-stop.
- **Backends are config, not code.** Each `[[backends]]` entry: name,
  `base_url`, health path, and either `service_name` (Windows service,
  controlled via `sc.exe`) or `command` (argv list, spawned/terminated).
  `models` lists model names routed to it; `default = true` catches
  unknown/absent model fields. Route prefix `/b/<name>/...` forces a
  backend regardless of model.
- **The backend owns its own binaries, so `command` paths are pinned.**
  Inference engines increasingly manage themselves: LM Studio downloads,
  updates and deletes llama.cpp engine packs and re-selects its engine
  without asking anyone. The wrapper therefore never resolves a backend
  executable at run time -- a `command` entry names one exact path, version
  directory included, so the thing being started is always the thing that
  was reviewed. Nothing is symlinked, globbed or "latest"-ed.
- **Architecture support is a routing constraint, not a fallback.** A GGUF
  whose architecture a given build doesn't implement (custom MoE/expert
  layouts, draft-sidecar archs) fails to load there outright; there is no
  partial success to recover from. Such models are listed explicitly under
  `models` on the backend that implements them, and a `default = true`
  backend must not be able to receive them.
- **Passthrough is transparent.** Method, path, query, headers (minus
  hop-by-hop), body forwarded as-is; status/headers/body streamed back.
  The wrapper never rewrites inference payloads. It only *reads* the
  response tail for metrics when it is JSON/SSE.
- **Metrics JSONL, append-only.** One line per proxied request:
  timestamps, backend, model, path, status, latency, ttft (first byte),
  prompt/completion tokens, pp/tg tok/s and draft acceptance when the
  backend reports them (llama.cpp `timings`, OpenAI `usage`), and memory
  pressure sampled at request end (system RAM available/commit via
  Win32 `GlobalMemoryStatusEx`, VRAM via `nvidia-smi` when present).
  Fields that a backend does not report are null, never invented.
- **Management API under `/wrap/`.** `GET /wrap/state`,
  `GET /wrap/health`, `POST /wrap/services/<name>/start|stop|restart`.
  Authentication is a global switch (`admin_auth`, default false) kept
  separate from the secret (`admin_token`). Rationale: this fronts LAN
  services that are themselves unauthenticated, so a shared bearer token
  buys marginal protection while forcing secret distribution on every
  client and operator -- the cost is real, the gain is not. So the default
  is no auth at all. Enforcement is active only when both keys are set, and
  config fails closed on `admin_auth = true` with a missing or blank token
  rather than leaving `/wrap/*` silently open. When on, every `/wrap/`
  route (health included) requires `Authorization: Bearer`; inference
  routes are never authenticated -- the wrapper is not an authn/z boundary.
  The neighbouring tools split their planes the same way: LM Studio's REST
  server is unauthenticated on `127.0.0.1`, while its control plane is a
  separate localhost port carrying a token that lives in a state file.
  Protection is attached to control, never to inference.
- **Wrapper as a Windows service.** `python -m local_ai_wrap install`
  registers it via `sc.exe` running the same interpreter; the service
  entry uses pywin32 if installed, otherwise install prints the exact
  NSSM/sc fallback. Console mode (`serve`) is identical code path.
- **Fail closed on config.** Unknown keys, duplicate backend names,
  missing base_url, both/neither of service_name/command, or no default
  backend with multiple backends = startup error naming the problem.
- **Start failure is a 502 with the reason**, not a hang: health wait is
  bounded by `start_timeout_s`; the error body names backend, service
  state, and last health error.

## Non-goals

No request rewriting, no queueing/fairness beyond start-sharing, no
model loading logic (the backend service owns its model), no TLS
(terminate elsewhere if needed), no multi-host orchestration.
