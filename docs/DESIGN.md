# local-ai-wrap design

The consumer discovery contract, its config schema and its acceptance tests are
in [DISCOVERY_PROXY.md](DISCOVERY_PROXY.md); LM Studio's owned-versus-observed
boundary is in [LMSTUDIO.md](LMSTUDIO.md).
The standalone engine deployment policy and verification gates are in
[LLAMACPP.md](LLAMACPP.md). Its binaries and app-local CUDA runtime are installed;
settings import is partial. Managed inference is verified, including Gemma E4B
QAT MTP at 128K context, streaming and vision.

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
- **Exclusive admission.** One wrapper process serializes starts and model
  switches across configured backends. It refuses to start a second configured
  managed backend while another is running, and checks LM Studio's resident
  models before admitting another engine. It refuses LM Studio model switches
  while requests are in flight. Independently started or unconfigured services
  are outside this process's coordination.
- **Idle stop is active.** A reaper thread stops a backend after
  `idle_timeout_s` with zero in-flight requests. Stop = Windows service
  stop (`sc.exe stop`) or process termination for command backends.
  On Windows, a stdlib supervisor owns the command and descendants in a
  kill-on-close Job: backend stop or wrapper exit cleans up the whole tree.
  `idle_timeout_s = 0` means never auto-stop.
  An `lmstudio` backend has no process to stop: idle means `lms unload` of
  its own identifier, with `--ttl` at load as the primary and the reaper as
  the backstop. A model switch is refused while a generation is in flight;
  otherwise it unloads before loading; see [LMSTUDIO.md](LMSTUDIO.md).
- **Standalone llama.cpp router.** `--models-max 1` limits residency to one
  target model; requests for another model queue until the old worker exits.
  Its MTP drafter belongs to that worker, not a second served target.
  Presets disable startup loading. The local 600-second idle timeout stops the
  router and its model; clients use the wrapper for activity accounting.
  A command exiting before readiness reports its exit code immediately.
  E2B's local preset supports four simultaneous requests to that same target,
  with 524288 total context retaining 131072 per slot; E4B remains one slot.
- **Drafting acceptance is not answer quality.** The current evaluation scope
  is Gemma E4B, comparing Spanish and English with MTP on and off while keeping
  target weights, KV precision and other settings fixed. Quantized draft weights
  and target/KV quantization are separate variables. Existing speed and capacity
  tests do not establish Spanish quality parity. The initial 96-response bilingual
  battery found no quality loss on six matched task pairs, not general parity;
  see [LLAMACPP.md](LLAMACPP.md#gemma-e4b-spanish-versus-english-quality-evaluation).
- **Canonical benchmark artifacts.** Use the checked-in
  [performance script](../testing/benchmark_llamacpp.py) for decode and
  context/concurrency runs, and the separate
  [E4B bilingual quality battery](../tests/test_llamacpp_quality.py) for scoring.
  Generated reports, logs and presets belong under gitignored `testing/output/`.
  Performance reports preserve effective native settings and raw timings;
  client concurrency does not change configured slots. Two-token capacity
  answers are not sustained decode or draft-acceptance evidence.
- **Backends are config, not code.** Each `[[backends]]` entry: name,
  `base_url`, health path, and either `service_name` (Windows service,
  controlled via `sc.exe`) or `command` (argv list, spawned/terminated).
  `models` lists the backend-native names routed to it -- now compatibility
  aliases, since the live catalogs are what make a model addressable -- and
  `namespace` is the prefix those names carry in consumer discovery (defaults to
  `name`). `default = true` catches only an absent model field or a plain name
  no backend claims: a namespaced ID is never quietly sent to the default
  backend. Route prefix `/b/<name>/...` forces a backend regardless of model,
  and strips its own namespace from the ID it forwards.
  A third kind, `kind = "lmstudio"`, owns no process at all: the supervisor
  belongs to LM Studio, which the wrapper never starts, stops or kills. What
  it does own, when asked to, is the REST server and which model is resident
  ([LMSTUDIO.md](LMSTUDIO.md)).
- **Passthrough is transparent.** Method, path, query, headers (minus
  hop-by-hop), body forwarded as-is; status/headers/body streamed back.
  The wrapper never rewrites inference payloads, with one exception that
  namespacing forces: it may replace the *value* of the top-level `model`
  string with that model's backend-native ID (see
  [DISCOVERY_PROXY.md](DISCOVERY_PROXY.md)). That edit is a byte splice of the
  one value, so every other byte -- spacing, escapes, key order, nested `model`
  keys -- is the client's own. It only *reads* the response tail for metrics
  when it is JSON/SSE.
- **Consumer model discovery is the wrapper's own answer.** `GET /v1/models`
  asks every backend's own catalog adapter (OpenAI-compatible model list, or
  LM Studio's `/api/v1/models` with `lms ls --json` as fallback), namespaces the
  results as `<namespace>/<backend-native ID>`, and returns one consolidated
  OpenAI-shaped list. Listing and routing share one implementation, so any ID a
  client discovers resolves back to the same `(backend, native ID)` pair; the
  wrapper never loads a model to list it, and never exposes backend paths or
  metadata in that response. Answers are cached per backend for
  `[discovery].ttl_s`, and `refresh=1` is honoured only on `/wrap/models`, the
  richer management readout that carries residency, TTL and provenance.
- **Listing normally does not wake an engine, and remembering keeps that cheap.**
  Starting a backend is what an inference request earns, not what a model list
  costs: these engines are tens of GB resident and minutes to cold start, and
  OpenAI clients list models on startup and on an interval. So the answer must
  be available without touching the backends, which means the last successful
  enumeration has to be written to disk and reloaded as `stale` -- otherwise a
  wrapper restart erases the only thing that made the rule cheap to keep, and the
  first request after boot would probe every engine on the box. The persisted
  snapshot is a cache and never a registry: restored rows are stale, yield to
  live answers, and never satisfy `refresh=1`. An operator can explicitly seed
  it with `POST /wrap/discover`. Ordinary listing starts a managed backend only
  when its operator has explicitly enabled `discovery_start_backend`.
- **Metrics JSONL, append-only.** One line per proxied request:
  timestamps, backend, model (the ID the client asked for), `native_model` (the
  backend's own ID, only when it differs), `route` (how it was chosen:
  `alias`/`namespaced`/`native`/`default`/`pinned`/`refused`), path, status,
  latency, ttft (first byte), prompt/completion tokens, pp/tg tok/s and draft
  acceptance when the backend reports them (llama.cpp `timings`, OpenAI
  `usage`), and memory pressure sampled at request end (system RAM
  available/commit via Win32 `GlobalMemoryStatusEx`, VRAM via `nvidia-smi` when
  present). Fields that a backend does not report are null, never invented.
  Discovery adds two event kinds: `discovery` (one per backend probe: source,
  provenance, endpoint, count, latency, error) and `models` (one per consumer
  `GET /v1/models`, with the per-backend provenance it served).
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
