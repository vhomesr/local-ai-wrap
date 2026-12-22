# local-ai-wrap design

The detailed consumer discovery contract and implementation handover is in
[DISCOVERY_PROXY.md](DISCOVERY_PROXY.md).

Thin front-end/passthrough in front of local inference services
(PolyStrata, Strata, llama.cpp, ...). One always-on lightweight service;
heavy inference services run only while in demand.

## Decisions (decided, not settings)

- **Python 3.11+ stdlib only.** No pip dependencies on the inference box.
  Config is TOML (`tomllib`). HTTP via `http.server` threading server;
  upstream via `http.client`. Streaming SSE passthrough chunk-by-chunk.
- **Demand = a proxied request.** Any request to a backend route starts
  that backend if stopped, waits for its health endpoint, then forwards.
  Concurrent requests during start share one start (per-backend lock).
  LM Studio is the exception: its supervisor is not started by the wrapper;
  with vendor JIT disabled, the router explicitly loads the configured model
  through `lms` before forwarding.
- **Idle stop is active.** A reaper thread stops a backend after
  `idle_timeout_s` with zero in-flight requests. Stop = Windows service
  stop (`sc.exe stop`) or process terminate for command backends.
  `idle_timeout_s = 0` means never auto-stop.
  An `lmstudio` backend has no process to stop: idle means `lms unload` of
  its own identifier, with `--ttl` at load as the primary and the reaper as
  the backstop. A model switch unloads before loading, but currently does not
  drain an in-flight generation first; see [LMSTUDIO.md](LMSTUDIO.md).
- **Backends are config, not code.** Each `[[backends]]` entry: name,
  `base_url`, health path, and either `service_name` (Windows service,
  controlled via `sc.exe`) or `command` (argv list, spawned/terminated).
  `models` lists model names routed to it; `default = true` catches
  unknown/absent model fields. Route prefix `/b/<name>/...` forces a
  backend regardless of model.
  A third kind, `kind = "lmstudio"`, owns no process at all: the supervisor
  belongs to LM Studio, which the wrapper never starts, stops or kills. What
  it does own, when asked to, is the REST server and which model is resident
  ([LMSTUDIO.md](LMSTUDIO.md)).
- **Passthrough is transparent.** Method, path, query, headers (minus
  hop-by-hop), body forwarded as-is; status/headers/body streamed back.
  The wrapper never rewrites inference payloads. It only *reads* the
  response tail for metrics when it is JSON/SSE. Model discovery is the
  exception: consumer `GET /v1/models` should query backend catalogs live,
  apply backend namespaces, and return a consolidated list of models reachable
  through the proxy. This JIT discovery adapter is not implemented yet; today
  `/v1/models` is forwarded unchanged. `/wrap/models` remains a separate
  management readout.
- **Metrics JSONL, append-only.** One line per proxied request:
  timestamps, backend, model, path, status, latency, ttft (first byte),
  prompt/completion tokens, pp/tg tok/s and draft acceptance when the
  backend reports them (llama.cpp `timings`, OpenAI `usage`), and memory
  pressure sampled at request end (system RAM available/commit via
  Win32 `GlobalMemoryStatusEx`, VRAM via `nvidia-smi` when present).
  Fields that a backend does not report are null, never invented.
- **Management API under `/wrap/`.** `GET /wrap/state`,
  `GET /wrap/health`, `GET /wrap/models` (every model, whichever backend
  owns it), `GET /wrap/runtime` (what the runtime reports about itself),
  `POST /wrap/services/<name>/start|stop|restart`.
  Authentication is a global switch (`admin_auth`, default false) kept
  separate from the secret (`admin_token`). Rationale: this fronts LAN
  services that are themselves unauthenticated, so a shared bearer token
  buys marginal protection while forcing secret distribution on every
  client and operator -- the cost is real, the gain is not. So the default
  is no auth at all. Enforcement is active only when both keys are set, and
  config fails closed on either half alone -- `admin_auth = true` with a
  missing/blank token, or a token with `admin_auth = false` (which would
  be ignored while looking protected) -- rather than leaving `/wrap/*`
  silently open. Serving with auth off on a non-loopback bind prints a
  startup warning, and `check-config` reports it too. When on, every `/wrap/`
  route (health included) requires `Authorization: Bearer`; inference
  routes are never authenticated -- the wrapper is not an authn/z boundary.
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

No request rewriting, no queueing/fairness beyond start-sharing, no model
loading logic for process/service backends (those services own their models),
no TLS (terminate elsewhere if needed), no multi-host orchestration. LM
Studio's model residency is explicitly orchestrated through its `lms` CLI.
