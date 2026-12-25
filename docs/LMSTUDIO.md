# LM Studio under the wrapper

Status: proposed. Design record for running LM Studio as a managed backend
without the desktop GUI in the loop.

All behaviour below was verified against LM Studio 0.4.32+3 on the
development box; `lms.exe` CLI commit `8099d2a`.

## Separate llama.cpp deployment

[LLAMACPP.md](LLAMACPP.md) records the installed standalone binaries and verified
wrapper integration. `C:\Software\llama.cpp\models.ini` references
the existing GGUF cache rooted at `C:\Software\LMStudio`, including nested
`models` directories, without copying, moving or modifying model files.
Settings import is partial: only three models have imported saved runtime
overrides; enumerated model metadata is not a complete runtime configuration.
Gemma E4B now has separate, explicitly tuned 128K QAT MTP settings and newly
downloaded F16/MTP companions; these are not imported LM Studio settings.
This does not replace LM Studio's supervisor, engine packs or settings.
The wrapper manages the standalone process tree through its command
backend lifecycle and admission checks; explicit llama.cpp requests must fail
on that backend's errors, not be redirected to LM Studio.

## Who owns what

The existing struct treats a backend as a process: the wrapper spawns it and
kills it. LM Studio does not fit that shape -- the unit of load is a *model*
inside a daemon the wrapper must never kill. So ownership is split:

| Concern | Owner | Mechanism |
| --- | --- | --- |
| The daemon (supervisor) | LM Studio | desktop app or `llmster`; wrapper observes only |
| LM Studio catalog observation | LM Studio | `/api/v1/models` or configured CLI fallback; feeds `/wrap/models` and consumer `GET /v1/models` |
| Engine packs (install/update/delete) | LM Studio | its own provisioning; wrapper never writes packs |
| Engine *selection* | LM Studio | read from `lms runtime ls`; the wrapper refuses or reloads, never selects |
| Which model is resident | **wrapper** | `lms load` / `lms unload` |
| When a model sleeps | LM Studio, verified by wrapper | `--ttl` at load + the existing reaper |
| HTTP server up/down | **wrapper** | `lms server start` / `stop` |
| Routing, admission, exclusivity | **wrapper** | `models`, `group`, VRAM budget |
| LM Studio's own settings | LM Studio | wrapper verifies, never edits |

Two verified properties make this safe:

- Lifecycle is daemon-side. `lms load` succeeded **while the REST server was
  stopped**, so the wrapper can manage models and treat the server as a
  separately owned resource.
- LM Studio enforces a single supervisor itself: `lms daemon up` prints
  `LM Studio is already running (PID: N); not starting a second daemon.`, and
  `lms daemon down` refuses with `Please exit LM Studio to stop it.` The
  wrapper inherits that guarantee and adds no kill path of its own.

## Driver seam

```
ensure_up()    bounded by start_timeout_s, idempotent
ensure_down()  drain then stop, idempotent
state()        re-read cheaply, authoritative
```

The service lifecycle still uses `sc.exe`. Windows command backends now use a
stdlib kill-on-close Job supervisor to own and terminate descendants, including
llama.cpp router workers. `LmStudioDriver` shells out to `lms.exe`; `LmsClient` stays read-only
and is *injected* into it, so observation cannot mutate anything even from
inside the driver. Everything above the driver -- in-flight accounting, the
reaper, metrics tails, `/b/<name>/` routing, `default = true`, `check-config` --
is untouched. `kind` is inferred (`service_name` -> service, `command` ->
command), so existing configs behave identically, and no `[runtime.lmstudio]`
section means the feature is off.

What ships is four subcommands, enforced by an allowlist rather than a
convention (`MUTATING` in `local_ai_wrap/lmstudio.py`):

| Call | Command | Notes |
| --- | --- | --- |
| `server_up()` | `lms server start --port <server_port>` | refuses if the supervisor is down; returns `running` when it was already up |
| `server_down()` | `lms server stop` | only when this process started it |
| `load()` | `lms load <key> -c <ctx> --gpu <g> --parallel <n> --ttl <s> --identifier <id> -y` | unset gpu/parallel omit the flag; `--ttl` >= 1 or the call is refused |
| `unload()` | `lms unload <identifier>` | never `--all`, never an unnamed unload |

Three verified details shape it. `lms` has no global `--json` -- only
`ls`/`ps`/`daemon status`/`server status` take it -- so the driver judges a
mutating call by its exit code and keeps the text only for the error message.
And `-y` is not courtesy: without it a model key matching two variants makes the
CLI prompt, and a prompt inside a service is a hang. And the CLI writes UTF-8
while Python's default on this platform is the ANSI codepage, so both call sites
decode UTF-8 explicitly -- observed the hard way, when a box-drawing byte in
`lms load`'s output killed a reader thread inside a live load.

`LmStudioDriver` has **no kill path**. A wedged daemon is reported, not
killed; restarting it is an operator action unless `allow_daemon_restart =
true` and the supervisor is `llmster` (a key this build still refuses).

### Proving the CLI cannot do something

`lms --help` is not an inventory. `daemon`, `status` and `version` all exist and
none of the three is listed, so "I ran `--help` and did not see it" establishes
nothing -- an earlier draft of this document made exactly that mistake about the
just-in-time switch. Absence is probed two ways instead:

1. **Does the command exist?** `lms <name> --help` echoes `Usage: lms <name>`
   when it does, and falls back to the top-level usage when it does not. Asked of
   the plausible names -- `config`, `settings`, `setting`, `preferences`,
   `server settings`, `server config`, `models`, `hub`, `restore`, `restart`,
   `limit`, `logs`, `mcp`, `agent` -- all are absent on 0.4.32+3; the hidden ones
   that really exist are `daemon`, `status`, `version`.
2. **Does the CLI know the concept at all?** `lms.exe` is a Node single-file
   bundle with its JavaScript in plaintext -- strings from its own `--help` are
   findable in the file -- so any capability the CLI implements leaves a literal
   behind. Searching all 115 MB for `justInTime` and `just-in-time` finds neither.

So just-in-time loading has no CLI write path, and on this build no REST one
either: `GET /api/v0/settings`, `GET /api/v0/settings/just_in_time_model_loading`
and `GET /api/v0` all answer `Unexpected endpoint or method`, and the REST surface
is `/api/v0/models` plus `/v1/*`. The switch lives in
`.internal/http-server-config.json`, a file the desktop app owns -- which is why
the wrapper reads it and never writes it. Turning it off is Server Settings (or
an operator editing that file; the app picks it up without a restart, verified by
the wrapper's own server answering an unasked-for request with `No models loaded`
instead of loading a model). A test runs both probes, so if a future `lms` grows
`server settings --jit off`, the suite says so rather than this paragraph going
quietly stale.

## Config contract

`default` column is the proposed starting point; every row is configurable. A
key is accepted only when this build reads it: the ones marked *not yet* are
refused at `check-config` with a message naming the phase, so a config copied
from this page cannot silently do nothing.

```toml
[runtime.lmstudio]
bin                 = "C:/Users/<user>/.lmstudio/bin/lms.exe"
home                = "C:/Users/<user>/.lmstudio"
supervisor          = "auto"        # auto | external | llmster
require_is_daemon   = false         # true => refuse a GUI-hosted supervisor
server_port         = 1234
server_ownership    = "auto"        # auto | never: does the wrapper start the REST server?
catalog_source      = "auto"        # auto | api | cli: source for /wrap/models catalog
jit                 = "require_off" # require_off | allow
engine              = "latest-cuda" # or exact "llama.cpp-win-x86_64-nvidia-cuda13-avx2@2.89.0"
cuda_family         = "auto"        # auto | 13 | 12 | 11 | cpu | vulkan
engine_drift        = "reload"      # reload | refuse | ignore
vram_budget_mib     = 7680          # not yet: phase 4
allow_daemon_restart = false        # not yet: no restart path exists

[[backends]]
kind           = "lmstudio"
name           = "lmstudio"
base_url       = "http://127.0.0.1:1234"
health_path    = "/api/v0/models"   # llama.cpp's /health does not exist here
models         = ["qwen3-vl-8b-instruct", "qwen3-4b-instruct-2507"]
resident       = "auto"             # auto = last requested, LRU of one
idle_timeout_s = 900                # becomes --ttl
start_timeout_s = 180               # measured 3.27 s for 2.33 GiB; a 35B needs minutes
drain_timeout_s = 30                # how long ensure_down waits for a generation
group          = "gpu0"             # not yet: phase 4 (admission across backends)
exclusive      = true               # not yet: phase 4
identifier     = "wrap-lmstudio"    # default wrap-<name>
server_idle_timeout_s = 1800        # 0 = keep the server up
allow_foreign_resident = false      # accepted, but wrapper admission still refuses foreign models

[runtime.lmstudio.load]              # 1:1 with verified `lms load` flags
context_length = 8192
gpu            = "max"               # off | max | 0..1; unset = LM Studio decides
parallel       = 1                   # unset = LM Studio decides
speculative    = "off"               # not yet: off | mtp | simple (+ draft model)
```

`server_ownership = "never"` is phase 1's behaviour: the wrapper checks the
server and fails with a named reason instead of starting it. It is the right
setting whenever the desktop app or a colleague's session may be using the same
server, since what the wrapper did not start it will not stop either.

`catalog_source` chooses the LM Studio catalog source for the wrapper's
control-plane snapshot (`/wrap/models` and admission checks), without changing
who owns residency or engine selection:

| Value | Catalog used by the wrapper | If unavailable |
| --- | --- | --- |
| `api` | LM Studio `GET /api/v1/models` | catalog unavailable; no CLI fallback |
| `cli` | `lms ls --json` | catalog unavailable |
| `auto` (default) | API when the REST server is already running; otherwise CLI | API failure falls back to CLI and is reported |

This is the wrapper's **one** LM Studio catalog path: both `/wrap/models` and
consumer model discovery read it, so the operator readout and the list clients
choose from cannot disagree about what the store holds.

Consumer discovery (`GET /v1/models`, [DISCOVERY_PROXY.md](DISCOVERY_PROXY.md))
queries each backend's native catalog, namespaces the results as
`<namespace>/<backend-native ID>` and returns one consolidated OpenAI-style
list. It namespaces and aggregates; it never loads a model to prove one exists,
and it never starts LM Studio's REST server or supervisor to answer a list -- the
store is listable while everything is stopped, through `lms ls --json`. Notably
it does **not** ask LM Studio's own `GET /v1/models`: with JIT off that endpoint
lists resident models only, and was measured returning an empty list while the
store held 14+ models.

What it keeps across restarts is a **cache**, not a registry: the last
successful enumeration, written out so a restarted wrapper can answer from it
marked `stale` instead of probing (or, failing that, falling back to declared
routes). The distinction is the point -- backend-native rows are a snapshot of
LM Studio's words with an age attached, they yield the moment it answers, and
they carry no identity or capability authority of their own. See
[Persistent last-good catalog](DISCOVERY_PROXY.md#persistent-last-good-catalog).

The `/wrap/models` readout is operator-facing and separate from that consumer
list: it may show catalog-only entries, residency and admission diagnostics, and
the per-backend discovery provenance (which backend answered, from which
endpoint, how recently, what failed) that the strict OpenAI response shape has
no room for. It does not replace or filter a backend's native discovery
response.

Observation never starts the REST server just to populate `/wrap/models`. With
`auto`, a
stopped server therefore means CLI discovery; once it is up, the API list is
authoritative. The readout includes `catalog_source` so callers can tell which
source supplied it.

`allow_foreign_resident` is accepted for compatibility with the driver's
lower-level policy, but wrapper-wide admission currently refuses a foreign
resident model even when it is true. It does not opt out of exclusive admission.

## Reconcile loop

What a request runs through, in this order -- cheapest check first, because a
load is the expensive thing at the end of it:

```
route:    admission from the cached snapshot      # 503 in ms if this engine cannot run it
ensure_up():
    observe  = lms daemon status --json          # {status, pid, isDaemon, version}
    assert supervisor mode against observe       # fail closed, name the mismatch
    if lms server status != running: lms server start --port <server_port>   # only if we own it
    wait for health_path, bounded by start_timeout_s
ensure_resident():
    assert jit off                               # re-read: the app can flip it at any time
    actual = lms ps --json                       # the only truth about residency
    if ours and correct: done                    # a warm model is never touched
    if someone else's model is resident: refuse  # wrapper-wide admission
    if ours and wrong key: lms unload <identifier>       # always unload before switching
    lms load <key> -c.. --gpu.. --parallel.. --ttl.. --identifier.. -y
    wait for identifier in lms ps --json, bounded by start_timeout_s
```

Admission comes first on purpose: refusing a model this engine cannot run costs
milliseconds, while discovering it during a 22 GiB load costs minutes and a
crash. `lms load` returning success without the identifier appearing in
`lms ps` is treated as a failure, not as luck.

On a request for a *different* model under the same backend identifier, the
driver unloads the resident model before loading the new one. This enforces one
resident model per identifier; the switch path refuses a different model while a
wrapper request is in flight. The idle
reaper also drains before unloading. Requests outside the wrapper are not
tracked by its in-flight counter.

There is no manual LM Studio unload endpoint under `/wrap/`. The driver has an
internal unload operation for switching and the reaper, but
`POST /wrap/services/<name>/stop` refuses for `kind = "lmstudio"` (501). An
operator can use `lms unload <identifier>` directly; the router observes the
model gone and reloads it on the next matching request.

Now in the loop: the engine check (`assert_engine`, between the JIT assertion and
the load) and, under `engine_drift = "reload"`, the unload-and-load again when the
selected pack changed since this identifier was loaded. Still outside it: the
`--estimate-only` pre-flight against `vram_budget_mib` (phase 4).

`ensure_down()`: wait until `queued == 0 && status == "idle"` and the wrapper
has no in-flight request (bounded by `drain_timeout_s`), then
`lms unload <identifier>`. If the drain window expires, refuse and log --
never kill. Then, if `server_idle_timeout_s` elapsed with nothing resident and
the wrapper started the server, `lms server stop`.

## Never two models/engines

Three distinct sources, three rules:

| Source | Rule |
| --- | --- |
| LM Studio JIT loading (any client request loads a model) | `jit = "require_off"`, asserted again inside the driver on every load. LM Studio's native `/v1/models` lists only resident models with JIT off; the wrapper's consumer `GET /v1/models` therefore queries the store through `catalog_source`, so unloaded, proxyable models stay discoverable and a request -- never a listing -- is what loads one |
| Switching models while another is resident | one `identifier` per lmstudio backend; a different request is refused while a wrapper request is in flight, then `lms unload <identifier>` precedes a new load. `lms unload --all` is refused rather than used |
| Multiple configured backends | the wrapper serializes admission and refuses a second managed engine or a foreign LM Studio resident model. This applies within one wrapper process, not to independent starts or unconfigured backends. Configurable admission groups and VRAM budgets remain phase 4 |

Supporting guarantees: per-backend single-flight load (existing lock), a fixed
`--identifier` so identifier-level duplicates cannot exist, concurrency via
`--parallel` rather than a second instance, and -- once phase 4 adds it -- an
`--estimate-only` pre-flight (verified: `Estimated GPU Memory: 3.34 GiB`)
against `vram_budget_mib`.

`exclusive = false` is the opt-out for cards with room to spare or CPU/Vulkan
packs, at which point residency is bounded by the VRAM budget instead of
count.

## Sleep contract

Deliberately two-layer, one primary:

1. **Primary -- LM Studio's evictor.** `--ttl <idle_timeout_s>` at load,
   echoed back as `ttlMs`. It drains correctly and survives a wrapper crash:
   if this process dies, models still sleep. A load with no TTL is refused
   rather than emitted, because `lms load` without `--ttl` never unloads and
   pins VRAM until LM Studio itself restarts; `idle_timeout_s = 0` is the
   explicit opt-out, and it drops the flag.
2. **Backstop -- the existing reaper.** Each `reaper_interval_s` read
   `lms ps --json`; unload when `lastUsedTime` *and* the wrapper's own activity
   are both older than `idle_timeout_s`, with nothing in flight. Requiring both
   clocks is what stops it unloading a model a request is between admission and
   proxying, when `in_flight` is still 0. This layer is not decorative: a TTL
   can be mis-set, and a request that died mid-generation leaves a row that LM
   Studio's clock may not evict the way the operator expects. It unloads only
   the wrapper's own identifiers -- a model the operator loaded by hand stays
   LM Studio's, exactly like the REST server.
  Every stop is logged, and the two kinds are told apart: one this process
  caused is an `idle_stop` (`reason`: `reaper`, `outcome`:
  `unloaded`/`busy`/`absent`), and one that simply happened -- LM Studio's TTL
  firing, or a model replaced -- is a `sleep` event with its reason (`evicted`,
  `switch`) and how long the model was resident. Without the second kind a TTL
  eviction leaves no trace in the wrapper's log, and "why was it cold at 9 a.m."
  becomes guesswork.

The record the reconciler consumes, from a real load:

```json
{"modelKey":"qwen3-4b-instruct-2507","identifier":"wraptest","engine":"llama.cpp",
 "ttlMs":120000,"lastUsedTime":1797937661545,"status":"idle","queued":0,
 "parallel":4,"contextLength":4096,"architecture":"qwen3","engineConfigFileEnabled":false}
```

## Engine policy

`engine = "latest-cuda"` resolves at load time from the packs on disk:
`<home>/extensions/backends/llama.cpp-win-x86_64-*`, ranked by `cuda_family`.
What LM Studio will actually load with is read from two places, because they are
two different kinds of claim: `backend-preferences-v2.json` (what the app means
to use) and the `SELECTED` check mark in `lms runtime ls` (what the daemon
reports it will use). That command has no `--json` and no quiet mode -- measured,
not assumed -- so its table is parsed rather than decoded. Drift is measured
against the table when present, against the file otherwise; when the two
disagree the readout says `conflict` and the wrapper does not pick a winner. A
hand-edited preferences file is the operator's, not ours to overrule.

`lms runtime select` is never run here, and could not do the job anyway: it takes
`[alias]` or `--latest` and has **no** `--version` (`lms runtime select --help`),
so the CLI cannot pin the exact pack a policy names. `lms runtime get` is not run
either -- it reaches the network. Both are named in messages as things an operator
does.

Deleted backends stay on disk. When the operator removes an engine, LM Studio
writes `MARKED_FOR_DELETION` (a sentence with a timestamp) inside the directory,
keeps the ~600 MB, and reaps it later; `lms runtime ls` hides such directories
immediately. The scan skips them for the same reason the vendor does: a pack that
exists but can never be selected is drift nobody can clear, and one that becomes
"pack missing" whenever the garbage runs. On this box that was the difference
between 25 directories and 23 selectable packs -- and the reason
`installed_count` disagreed with the table until it was fixed. A golden test
asserts the one direction that must always hold: every pack the vendor lists is
one our scan can see.

`engine_drift` is what the wrapper does with the gap, checked inside the driver
before `lms load` is ever reached:

| Mode | Behaviour |
| --- | --- |
| `refuse` | the load is refused: `engine drift: LM Studio will load with X@v, policy wants Y@v` |
| `reload` | if the selected pack changed since this identifier was loaded, unload and load it again -- `resident` with `action: reloaded`. The pack is chosen when a model loads, so a resident model otherwise keeps running on an engine that no longer exists in the policy |
| `ignore` | load on the operator's engine, and remember that we did |

A pack the policy names that is not installed is fatal under every mode --
`engine pack missing: <name>@<ver>; remedy: lms runtime get <name>@<ver>` --
because an unimplemented architecture fails rather than degrades, so quietly
substituting another engine is the one outcome that must never happen.

Pin-by-default is not paranoia here: during this design the app self-updated
0.4.31 -> 0.4.32+3, installed `nvidia-cuda-avx2@2.89.0` and
`nvidia-cuda13-avx2@2.89.0`, and flipped its selected engine to CUDA 13
without being asked.

## Discovery and fail-closed validation

The catalog comes from `/api/v1/models` when `catalog_source = "api"` or when
`"auto"` finds the REST server already running; otherwise it comes from
`lms ls --json`. The API provides the vendor's catalog `key`, `type`,
`architecture`, `capabilities`, size, context, quantization, variants and loaded
instances. The CLI fallback provides `modelKey`, `path` and the corresponding
metadata. Both are normalized to the same internal record before policy checks.
`check-config` refuses, naming each problem:

- a model claimed by two backends -- that is the double-start bug in config form;
- a `modelKey` LM Studio does not know (typo, or deleted from disk), with the
  three closest names suggested;
- `context_length > maxContextLength` (measured: `qwen4-35b-a3b` reports 4096,
  so a wrapper-wide 8192 is refused rather than silently clipped);
- an artifact that is not a chat model. `type` is the index's own word for what an
  entry is (measured vocabulary: `llm`, `embedding`), and anything else is refused
  -- an embedding model has no conversation to have, and `lms load` would spend
  minutes discovering that. The worse case is the one the vendor mislabels:
  `gemma-4-e2b-it-mmproj.gguf` is indexed as `type: "llm"` with architecture
  `clip` and 476M parameters, and is not a model but the vision projector that
  accompanies one (see The model store, measured). Both checks run before the
  architecture scan, because an architecture check cannot see them: `clip` is a
  legitimate architecture, and the projector would load.
- an `architecture` the wrapper believes it cannot run. The wrapper scans
  installed engine binaries for architecture-name strings (including the NUL
  terminator, so `qwen3` is not satisfied by `qwen35moe`). This is a heuristic,
  not a capability API: a miss currently refuses the model, but a missing string
  does **not** prove the engine cannot load it. `loadable_archs` overrides the
  scan; `excluded_archs` is an explicit operator refusal and takes precedence.
  The GGUF header parser also cross-checks the index against a file path when
  one is available.

  **Live counterexample: Muse Glimmer 1.5.** The binary scan reported no
  `muse-glimmer` support, but on 2026-12-22 LM Studio's installed CLI loaded
  `muse-glimmer-1.5-30b` successfully in 33.75 s using `lms load` with
  `context_length = 4096` and a 120 s TTL. A direct
  `POST /v1/chat/completions` then returned HTTP 200 and generated
  `reasoning_content`; the 12- and 64-token test limits were exhausted before
  it returned final `content`. Before the explicit load, the same endpoint
  returned `400 No models loaded`, as expected with JIT off. The test model was
  explicitly unloaded afterward.
  This proves the scanner can falsely refuse a model the selected LM Studio
  engine can load. It does **not** yet prove a normal user-facing completion.
  The live wrapper config still explicitly lists `muse-glimmer` in
  `excluded_archs`, so the wrapper continues to refuse it until that operator
  policy is changed. The 23-pack scan remains useful evidence, not the verdict.

The same rules answer a request: the proxy refuses an unroutable model with
503 and the reason, using the cached observation only (fresh within
`policy_ttl_s`, default 20 s), so no client request ever spawns `lms` to decide
admission. Health comes first: with the REST server down, 502 naming the stage
is the honest answer.

`GET /wrap/models` returns the merged view across all backend kinds --
resident?, state, arch, ctx, size, ttl, lastUsedTime, engine. `GET
/wrap/runtime` reports supervisor mode (`isDaemon`), version, selected engine
pack, and policy drift. Auth is the existing `admin_auth` switch; no new secret.

The `unrouted` field means **catalog-only**: store entries no backend declares.
Each row carries `routeable`, `reason` and `why`, from the same `refusal()` the
proxy consults on a request. `routeable = true` means only that the current
admission checks found no refusal; it does not mean the model was load-tested or
fits in VRAM. A false result can come from explicit config (`excluded_archs`), a
non-chat artifact, context limits, or the binary-string heuristic. Muse Glimmer's
successful direct load demonstrates that a heuristic refusal can be wrong.
Three callers share one function, so the readout and request path agree on the
same policy—even when later evidence shows that policy needs correcting.

## The model store, measured

Read-only inputs, and what each one is actually good for (all of this read
from a live install, nothing written). Only the first row and
`http-server-config.json`, `backend-preferences-v2.json`, `cli-pref.json` and
`llmster-install-location.json` are read by this build; the rest were read by
hand to answer "what is actually on this machine", and are phase 2's source
for last-used and for conflicts:

| source | holds | good for | not good for |
| --- | --- | --- | --- |
| `lms ls --json` | `modelKey, publisher, path, sizeBytes, architecture, quantization, vision, trainedForToolUse, maxContextLength, variants, selectedVariant, displayName, format, type, deviceIdentifier, paramsString` | the routing table: what LM Studio will serve and under which key | time -- there is **no timestamp field** |
| `.internal/model-index-cache.json` | `models[]` with `containingDirAbsolutePath/Mtime`, `metadata.gguf.{arch,name,parameters}`, `contextLength`, `quant`, `allFiles[].absPath`, plus `conflicts`, `unclassifiedFiles`, `unresolvedVirtualModels`, `badModels`, `errors` | where a model's bytes are, and LM Studio's own verdict on ambiguity | serving: it is a cache, not the CLI's answer |
| `.internal/model-data.json` | `[[identifier, {lastLoadedTimestamp, lastAttemptedToLoadTimestamp}]]` | last-used, which is what an idle/eviction policy needs | models never loaded (they are absent, not zero) |
| `.internal/gguf-metadata-cache.json` | abs path -> `{mtimeMs, fileSizeBytes, metadata}` | cheap file truth without opening GGUFs | freshness (it is a cache keyed by mtime) |
| `settings.json` | `downloadsFolder`, `modelLoadingGuardrails` | the models root (`C:\Software\LMStudio` here) and the app's own load guardrail (`{mode: "high", customThresholdBytes: 4 GiB, alwaysAllowLoadAnyway: false}`) | model inventory |
| `.internal/download-jobs-info.json` | `jobs[]` with `jobIdentifier`, `jobState.completedTimestamp`, task URLs | engine pack provenance | download times for models: 40 of 41 jobs here are `backendDownload:*`, only one is `modelDownload:*` |

So: when did a model arrive is answered by `containingDirMtime` and file
mtimes, cross-checked against `sizeBytes` -- never by the download ledger.
This box: 23 GGUF files, 114.5 GiB, 14 `lms ls` rows over 16 index-cache
entries, newest first `voxtral-mini-4b-realtime-2602` (2.6 GiB, today),
`gemma-4-e4b-it-qat`, two rows for the `gemma-4-e2b` repo, `muse-glimmer-1.5-30b`
(15.8 GiB), `qwen4-ud` (22.8 GiB, sharded), the `qwen4-35b-a3b` family
(strata-ple GGUF + compact, PolyStrata's derived artifacts beside them), then
the 2025 models.

Two index shapes that are not chat models and must not be routable, both learned
from real rows rather than imagined:

- a **vision projector indexed as a model**. In the `gemma-4-e2b` repo two rows
  sit side by side: `gemma-4-e2b_q4_0-gguf/gemma-4-e2b_q4_0-it.gguf` (3.3 GB,
  architecture `gemma4`) is the model, and
  `gemma-4-e2b-it-qat-q4_0-gguf/gemma-4-e2b-it-mmproj.gguf` (987 MB, architecture
  `clip`, `type: "llm"`, `paramsString: 476M`) is the vision projector that goes
  with it. Both end in `.gguf`; both are indexed as loadable LLMs. So the file
  extension identifies nothing -- an earlier draft of this line claimed a
  `modelKey` ending in `.gguf` was a fragment, and the real model sitting next to
  the projector disproves it. The measured discriminator is `mmproj` in the file
  name; loading the projector would not fail, it would generate garbage, which is
  the case an architecture check cannot see and admission must.
- a **non-chat artifact**, where the vendor does say:
  `text-embedding-nomic-embed-text-v1.5` is `type: "embedding"`, 84 MB,
  `maxContextLength 2048`. `type` is believed when present (its measured
  vocabulary so far is `llm` and `embedding`) and never inferred from the name.
- a **hub alias**: `qwen/qwen3.6-35b-a3b` has `path = "qwen/qwen3.6-35b-a3b"`,
  which resolves under `~\.lmstudio\hub\models\...` where there are no bytes;
  the real 20.6 GiB lives in `lmstudio-community\Qwen3.6-35B-A3B-GGUF`. A
  virtual entry is *unverifiable*, which is different from *missing*, and the
  disk cross-check has to say so instead of warning about a deleted file.

Neither rule is enforced by this build yet; both are phase-2 validation rules.

Duplication is LM Studio's own finding, not the wrapper's guess:
`model-index-cache.json` carries a `conflicts` list, and here it names
`models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf` and the `Compact.gguf` under
`main/compact/`, each present under both `models\models\...` and
`models\strata\models\...`. A full SHA-1 over each of the four files says the
two `conflicts` are not the same problem:

- `Qwen4-35B-A3B-PLE-Q4.gguf`: identical hashes, 10.73 GiB each -- genuinely
  one model stored twice, ~10.7 GiB redundant.
- `Compact.gguf`: same size to the byte (3 586 473 984), **different hashes**.
  So `conflicts` means "two directories claim this identifier", not "the bytes
  match". The disk cost is nothing; the real risk is that which file answers
  the identifier `main/compact/Compact.gguf` depends on index resolution order,
  and here the two copies were last written 11 h apart.

Nothing in the wrapper deletes a model: the operator decides which copy is
canonical, because the two trees belong to different products.

That last clause matters more than it sounds: the model directory is shared.
`models\models\qwen4-35b-a3b` holds the two GGUFs above next to PolyStrata's
own derived artifacts -- `Qwen4-35B-A3B-Compact.strata` (14.2 GiB),
`Qwen4-35B-A3B-Vision.strata`, `main/compact/pack/dense.bin` (1.7 GiB),
`profile.bin`, `.done` and `.prepared.json` markers -- about 16.7 GiB of a
different product's state, written by a different program, inside LM Studio's
tree. This is why the wrapper's scans match `.gguf` only, why a file is looked
for by joining the index's own relative path onto each model root
(`find_model_file`) rather than by walking the tree, and why no wrapper path
writes inside a model directory at all: a "clean the model folder" feature
would destroy PolyStrata's weights while looking like tidy-up.

The scan's first real catch was the newest download: `voxtral_realtime`
(`voxtral-mini-4b-realtime-2602`) is mentioned by none of the 25 installed
packs, so it is refused before any load attempt -- the automatic tier earning
its keep on the day the model arrived.

## What phase 1 implements

Read-only: this build asks LM Studio questions and never changes anything.

Keys it reads, and refuses anything else with "not implemented by this build"
(a key is accepted only if this build reads it, so a config cannot quietly
promise behaviour that does not exist):

- `[runtime.lmstudio]`: `bin`, `home`, `supervisor`, `require_is_daemon`,
  `server_port`, `server_ownership`, `catalog_source`, `jit`, `engine`,
  `cuda_family`, `engine_drift`, `timeout_s`,
  `loadable_archs`, `excluded_archs`, `model_roots`, and
  `[runtime.lmstudio.load] context_length`.
- `[[backends]]` with `kind = "lmstudio"`: `models`, `default`, `health_path`,
  `idle_timeout_s`, `start_timeout_s`, `resident`, `identifier`,
  `drain_timeout_s`, `server_idle_timeout_s`, `allow_foreign_resident`, and the
  consumer-discovery `namespace` and `discovery` (`auto | configured | off`).
  Process keys (`service_name`, `command`) are refused -- the wrapper does not
  own it. `discovery_path` and `discovery_start_backend` are refused too: this
  kind has no native model-list endpoint to choose (its catalog authority is
  `catalog_source` above), and discovery may not start its REST server, let
  alone its supervisor.
- Deferred by design: `vram_budget_mib`, `allow_daemon_restart`, `estimate`,
  `load.gpu/parallel/speculative`, `model_load` (backend-native per-model load
  overrides: naming them was easier than choosing their schema), and the
  admission keys (`group`, `exclusive`), which arrive with the phase that acts
  on them.

Probe ordering matters: `lms daemon status --json` is asked first and, if the
supervisor is not running, `ls`/`ps`/`server status` are skipped, because those
commands would wake it. `lms server status --json` answers
`{"running":bool,"port":N}` and does not start the server. File-based
observations -- pack directories, `http-server-config.json`,
`backend-preferences-v2.json`, `cli-pref.json` -- are read regardless, so
`check-config` still reports engine policy with everything shut down.

`check-config` runs static rules always and live rules when `lms` exists;
`--offline` forces static-only (CI has no LM Studio). `serve` refuses to start
on static errors but never blocks on LM Studio being down.

## Supervisor modes -- the headless question

Verified: `lms daemon status --json` returns `{"status":"running","pid":N,
"isDaemon":bool,"version":...}`, and `isDaemon` distinguishes the two hosting
modes.

- **`external` (works today, nothing to install).** The desktop app hosts the
  service; the wrapper only ever manages models and the HTTP server, and never
  starts or stops the supervisor. All lifecycle commands were exercised
  against this mode successfully. No window interaction is required, but an
  Electron process is present and its updater self-updates the product.
- **`llmster` (true headless, requires an install).** llmster is a separate
  product located via `.internal/llmster-install-location.json`, which is
  absent on this box. Without it, `lms daemon up` cannot host a GUI-free
  daemon, and with the app running it explicitly declines to start a second
  daemon. Installing it is what buys "no GUI process at all" plus
  `lms daemon up/down` control.
- **`auto` (proposed default).** Use whichever supervisor is running; if none
  is, start one only when llmster is installed; `require_is_daemon = true`
  tightens this to llmster-only.

Recommendation: ship `auto` + `require_is_daemon = false` so the wrapper is
usable today, and let an operator flip to llmster later. Do not install
llmster as part of this feature -- it is a second vendor runtime with its own
updater, and everything the wrapper needs already works against `external`.

## Failure semantics

Today (phases 1 and 2): 502 naming the stage when the REST server cannot be
made to answer `health_path`, 503 with the routing reason when a model cannot
run on this engine, 501 when asked to start or stop a backend whose lifecycle
belongs to LM Studio. Never a hang, matching the existing backends.

The reasons the driver can produce, each bounded by `start_timeout_s`:
`supervisor not running`, `supervisor mode mismatch (expected llmster, desktop
app is hosting)`, `just-in-time model loading is enabled`, `lms <cmd> failed
rc=N: <stderr>`, `lms <cmd> timed out after Ns`, `lms load ... returned without
<identifier> appearing in lms ps`, and the foreign-resident refusal naming the
model and identifier it found. `unload drain timeout` is not an error: it is
the `busy` outcome of a refused unload, logged rather than raised, because
cutting a generation short would be worse than waiting for the next tick.

Still to arrive: `guardrail refused load` and `vram budget exceeded (need X,
budget Y)` (phase 4). `engine pack missing: <name>@<ver>; remedy: lms runtime get
<name>@<ver>` arrived with the engine check, and is fatal under every drift mode.

Every action the driver takes is written to the metrics log so an operator can
reconstruct a night from the file alone: `resident` (`action`: `loaded`, or
`reloaded` when the selected engine changed under a resident model),
`idle_stop` (`reason`: `reaper`, `outcome`: `unloaded`/`busy`/`absent`,
`idle_for_s`), `sleep` (`reason`: `evicted`/`switch`, `resident_for_s` -- the
model left without an unload of ours), `server_stop` (`reason`: `idle`),
`server_stop_failed` (`error`). `/wrap/runtime` echoes
`driver.server_started_by_us`, which is the question to ask first when the
server is behaving oddly, and `resident`, which is what is warm right now.

## Phasing

1. **Discovery, read-only. Done.** `lms ls/ps/daemon status/server status
   --json` parsing, configurable `/api/v1/models` versus `lms ls --json` catalog,
   `/wrap/models`, `/wrap/runtime`, `check-config` validation (static always,
   live when LM Studio is available), request-time admission. The API catalog
   source is GET-only; discovery never starts LM Studio just to list models.
   The CLI client refuses commands outside its read allowlist. Consumer
   `GET /v1/models` aggregation across backend catalogs and namespaces landed
   separately, on top of this same catalog path: see
   [DISCOVERY_PROXY.md](DISCOVERY_PROXY.md).
2. **LmStudioDriver. Done.** `server_up`/`server_down` with ownership tracked,
   `load`/`unload` on the verified vectors, the JIT assertion inside the driver,
   exclusivity over its own identifiers (a foreign resident is refused, not
   evicted), TTL as primary with the reaper as backstop, and `lms server stop`
   only for a server this process started. Request order is admission ->
   server -> residency, so a doomed model is refused before anything expensive
   starts. Model switches are refused while wrapper requests are in flight and
   unload the previous key before loading the new one; no manual unload
   management endpoint exists. See the lifecycle caveats above.
3. **Engine policy, read side. Done.** `lms runtime ls` is parsed for the
   `SELECTED` check mark (no `--json` exists for it), drift is measured against
   that rather than against the app's preferences file alone, a disagreement
   between the two is reported as `conflict`, `engine pack missing` refuses before
   `lms load`, and `engine_drift` is acted on: `refuse`, `reload` (unload and load
   again when the selected pack changed since this identifier loaded), `ignore`.
   The binary architecture scan is a heuristic, not proof: direct `lms load`
   succeeded for Muse Glimmer although the scan missed its architecture.
   Deliberately not done: running `select` or `get`. `select` takes `[alias]` or
   `--latest` with no way to pin a version, and `get` reaches the network -- both
   are operator actions, named in our messages, never invoked here.
4. **Cross-backend admission groups** (LM Studio vs PolyStrata vs Strata on one
   GPU) plus `--estimate-only` pre-flight against `vram_budget_mib`.
5. **Hardening.** Mostly landed with phase 2: a golden test parses
   `lms load --help`, `lms unload --help` and `lms server start --help` and
   checks every flag this module emits against the installed CLI, so a rename
   breaks CI instead of production (the CLI moved `f2451dc` -> `8099d2a` during
   this work). The fake `lms` stub the driver needs already exists: every test
   here runs without LM Studio installed.

## Non-goals

No engine pack install/update/delete. No writing LM Studio's settings or state
files -- verify and instruct, never fight a running app. (`cli-pref.json` was
checked: it holds `autoLaunchMinimizedWarned`, `importWillMoveWarned` and
`lastLoadedModels`, and there is no `autoStartServer` key -- the wrapper starts
and stops the REST server itself in phase 2, it does not set a vendor flag.)
No killing of processes the wrapper did not spawn. No GUI automation. No TLS.

## Open questions

- Does `resident = "auto"` need a per-backend pin (`resident = "<key>"`) warm at
  startup, or is cold-start-on-first-request always acceptable given load times?
- `group` admission today is VRAM-count based; should it later consume
  `lms runtime survey --json` for device-level truth on multi-GPU boxes?
