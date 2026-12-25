# local-ai-wrap

Thin front-end/passthrough for local inference services. Clients talk to
the wrapper; the wrapper starts managed inference services on demand, forwards
requests transparently (streaming included), stops or unloads after an idle
timeout, and JSONL-logs every request with pp/tg/acceptance/memory pressure
when the backend reports them.

Python 3.11+ stdlib only. Design decisions: [docs/DESIGN.md](docs/DESIGN.md).
Consumer discovery contract: [docs/DISCOVERY_PROXY.md](docs/DISCOVERY_PROXY.md).
Standalone llama.cpp installation status, settings-import limits and acceptance gates:
[docs/LLAMACPP.md](docs/LLAMACPP.md).

The CUDA 13.5 runtime and llama.cpp b13688 binaries are installed and verified.
Local presets are in `C:\Software\llama.cpp\models.ini`, outside this repository.
Only three models' saved runtime overrides were imported; complete settings
parity is not established. Wrapper-managed inference is verified for Qwen3-4B,
Qwen2.5-Coder-3B and Gemma 4 E4B (including streaming and vision). Gemma E4B
now uses QAT MTP drafting and 128K context, verified with a 130,940-token prompt.
The router loads at most one target model, and the wrapper stops the router
and model after ten idle minutes.

Gemma E2B uses an F16 MTP head and unquantized F16 KV caches with Flash Attention
on. Four concurrent serving slots retain **128K context each** (512K total
allocation), verified with four simultaneous 130,941-token requests.

The bilingual quality evaluation remains **Gemma E4B only**: whether QAT MTP drafting adds a
Spanish quality penalty relative to drafting off and the equivalent English
baseline. The initial 96-response battery found no quality loss on its six matched
task pairs; this small corpus does not establish general Spanish quality parity.
Acceptance and speed are not quality scores.
See [the evaluation protocol](docs/LLAMACPP.md#gemma-e4b-spanish-versus-english-quality-evaluation).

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
POST /wrap/discover                       seed live catalogs sequentially
POST /wrap/discover?backend=lmstudio      seed one backend
POST /wrap/services/<name>/start|stop|restart
```

`POST /wrap/discover` deliberately starts each configured backend as needed,
reads its catalog, and stops only the service, server or process it started. It never
explicitly loads a model for discovery, but a command backend can load its model
on process startup. Do not cold-seed a single-model llama.cpp server; enumerate it
while it is already running. A conflict, failed probe, disabled persistence, or
failed cleanup is reported with HTTP 503 and per-backend results; it does not
silently continue after failed cleanup. LM Studio's supervisor must already be
running, and its configured server ownership is respected.
The optional `backend` query parameter seeds only that configured backend;
existing catalog entries for other backends are retained.

The wrapper refuses to start a configured backend while another configured
engine is running, or an LM Studio model is resident. It also refuses to
switch LM Studio models while a request is in flight. This coordination applies
within one wrapper process; it cannot prevent independent processes or
unconfigured backends from starting.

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

Successful live enumerations are persisted in a last-good discovery cache and
reloaded at startup marked `stale`. Stale entries remain until replaced by a live
answer and never satisfy `refresh=1`. Configure
it with `[discovery].cache_persist` and `[discovery].cache_path`; persistence is
on by default and the default path is beside `log_path`. Details and invariants
are in [docs/DISCOVERY_PROXY.md](docs/DISCOVERY_PROXY.md#persistent-last-good-catalog).
`/wrap/runtime` reports what LM Studio says about itself -- supervisor mode and
version, the selected engine pack versus the policy, the REST server's port,
whether this process started it, which model is resident and for how long, and
anything loaded outside the wrapper. Both are read-only, both are gated by the
same `admin_auth` switch as the rest of `/wrap/`, and neither can change
anything: discovery is cached per `snapshot_ttl_s`, not repeated per request.
An `lmstudio` backend is served on demand: JIT stays off, and the first matching
request asks `lms` to load the configured model with a TTL. LM Studio unloads it
after inactivity; the wrapper's reaper is a backstop. A different request is
refused while a generation is in flight; otherwise it unloads the old model
before loading the new one. There is no manual unload management endpoint; operators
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

The Gemma E4B bilingual drafting battery is opt-in and loads real GPU models.
Run only with production engines stopped; it uses isolated presets and a
temporary wrapper without editing the production configuration:

```powershell
$env:LLAMA_GEMMA_QUALITY = "1"
uv run --locked --group dev python -m pytest tests\test_llamacpp_quality.py -q -s
Remove-Item Env:\LLAMA_GEMMA_QUALITY
```

Reports, native logs and generated presets are retained in per-run directories
under `testing/output/`, which is gitignored.

### Canonical performance scripts

Use the checked-in [benchmark script](testing/benchmark_llamacpp.py) for decode comparisons and
context/concurrency stress runs, not inline shell/Python snippets:

```powershell
# Same English prompt and 384-token output limit, three repetitions per model.
uv run --locked python testing\benchmark_llamacpp.py --model gemma-4-e2b-it --workload decode --language en --concurrency 1 --repeats 3 --expect-draft-depth 2
uv run --locked python testing\benchmark_llamacpp.py --model gemma-4-e4b-it --workload decode --language en --concurrency 1 --repeats 3 --expect-draft-depth 2

# Spanish decode: use the same command with --language es.
# Four independent near-full contexts; E2B must already have four native slots.
uv run --locked python testing\benchmark_llamacpp.py --model gemma-4-e2b-it --workload context --concurrency 4 --filler-repeats 130900 --repeats 1 --expect-draft-depth 2

# Read previous measurements only: no HTTP requests, GPU activity or new tests.
uv run --locked python testing\benchmark_llamacpp.py --summarize testing\output\gemma-e2b-tuning\depth-2.json
uv run --locked python testing\benchmark_llamacpp.py --summarize testing\output\gemma-e2b-tuning\four-slot-full-context.json
```

Commands with `--model` are explicit live runs; execute only with no competing
engine or request.
They use the running wrapper and never edit presets, stop processes or install
anything. `--concurrency` controls clients, not native slot configuration.
The script refuses more clients than available slots and checks the requested
draft depth rather than silently changing it. Change a preset explicitly before
comparing another depth; recorded native arguments are the source of truth.
The current E2B preset still allocates four native slots when client concurrency
is one; E4B allocates one. These commands do not recreate the historical
single-slot E2B configuration or silently alter the production preset.

Each run writes a unique gitignored `testing/output/<model>-<workload>-*/report.json`
with the script hash, inputs, seed/sampling, warmup, actual native arguments and
slots, raw responses/timings, per-request PP/TG/acceptance, GPU snapshots and
median summary. Short context-test completions are explicitly excluded from
sustained TG summaries. Keep native context, slots, cache types, FA and batching
matched when isolating a variable; comparing our two deployment presets is an
operating-configuration comparison, not a model-size-only benchmark.

[The quality battery](tests/test_llamacpp_quality.py) remains the canonical bilingual **quality**
battery. Performance scripts do not substitute for its reference-answer scoring.
