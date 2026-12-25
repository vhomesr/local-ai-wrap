# Standalone llama.cpp deployment

Status: binaries and CUDA runtime installed and verified on 2026-12-24.
Driver 621.47 reports CUDA 13.5 support; llama.cpp b13688 (commit 29bf7a1b2)
detects the RTX 3060 Ti through CUDA. Both release archive hashes were verified.
No new development toolkit was installed. Settings import is partial, not
complete per-model parity. Wrapper-managed CUDA inference and concurrent
requests for two different models were verified on 2026-12-25. The router keeps
at most one model loaded and the wrapper unloads its entire process tree on idle.

## Objective and policy

Install an independent CUDA-accelerated llama.cpp engine under
`C:\Software\llama.cpp`, reuse the common GGUF cache in place, and manage the
engine through the existing wrapper.

- Use the latest compatible NVIDIA driver and matching app-local CUDA runtime,
  then pin their exact versions and package hashes. Prebuilt llama.cpp does not
  require a CUDA development toolkit, Visual Studio, CMake or Nsight.
- Resolve today's latest official llama.cpp release at deployment commencement,
  then freeze its tag, source commit, archives and hashes.
- No downgrade, silent CPU fallback, alternate-engine routing after failure,
  or ignored installation/runtime errors.
- Preserve LM Studio, PolyStrata, Strata, their configuration and model files.
- Use explicit executable and runtime paths, not moving "latest" references
  or whichever toolkit happens to resolve on the global PATH.
- Do not automatically reboot or stop other users' applications.

This is a deployment policy, not a claim that the wrapper's existing generic
`discovery = "auto"` or plain-model default routing has been removed.
The new backend will use explicit namespaced routing and API discovery.

## Initial inventory and research history

| Item | Verified observation |
| --- | --- |
| OS | Windows 11 Pro, x64 |
| CPU | Ryzen 5 5600X, 6 cores / 12 threads |
| RAM | 32 GiB DDR4-3600; about 15.6 GiB available during inventory |
| GPU | RTX 3060 Ti, 8 GiB VRAM, compute capability 8.6 |
| Free VRAM | About 5.9 GiB during inventory; shared with desktop applications |
| NVIDIA driver | 610.88, reporting CUDA 13.3 |
| Installed toolkit | CUDA 12.9, nvcc 12.9.86 |
| Free C: storage | About 2.43 TiB |
| Shared model root | `C:\Software\LMStudio`, including nested `models` directories |
| Initial acceptance model | Qwen3-4B-Instruct-2507-Q4_K_M, 2.33 GiB |
| Proposed engine endpoint | `127.0.0.1:8082`, free during inventory |

Research identified **CUDA 13.5 Update 1** (nvcc 13.5.79, cudart 13.5.76).
The corresponding driver branch is R620; the subsequently installed driver
is 621.47. CUDA and the display driver are separate packages. The prebuilt
engine uses app-local runtime DLLs; no new toolkit/compiler was installed.

Initial research observed llama.cpp **b13685**, source commit
`5f85959287ca8e7e9bdeff2b03508be33e384010`. Its CUDA 13.5 runtime archive was
published, but its Windows x64 CUDA engine archive was not yet available then.
The later b13688 release supplied the matching Windows CUDA 13.5 engine package
and was installed instead. This was a newer release, not an older-version fallback.

These historical candidate pins were superseded by the verified b13688
installation reported above; they are not an installed-version manifest.

## Deployment sequence

### Imported model presets

**Configuration location:** `C:\Software\llama.cpp\models.ini`. This is a local
deployment file outside the Git repository, referenced by the active local
wrapper configuration.

**Import result: partial.** Three models' saved load overrides were translated.
The other enabled language-model presets initially inherited the global LM Studio
context of 8192 but have no imported model-specific runtime settings. Gemma E4B
now has explicit deployment tuning described below, not imported overrides. Nomic's explicit
2048 context is derived from its reported model limit, not a saved override.
Paths, projectors, architecture, quantization and capabilities are catalog
metadata and must not be counted as runtime-settings imports.

`C:\Software\llama.cpp\models.ini` accounts for all 15 model/artifact entries
returned by both `lms ls --json` and `GET /api/v1/models` at the initial import,
reconciled with 25 GGUF files in the common cache (9 projectors and 16 other files,
including duplicates and shards). Subsequent Gemma E4B tuning downloaded two
additional verified files. It contains eleven enabled presets: ten language models
and the existing bundled Nomic embedding model, which is outside the common
cache. No model files are copied. It imports LM Studio's
global custom context of 8192 and the saved per-model overrides:

| Model | Saved context | Other imported values |
| --- | --- | --- |
| Qwen2.5-Coder-3B | 32768 | No other saved load override |
| Qwen3.6-35B-A3B | 65535 | One slot; zero GPU weight layers |
| Muse Glimmer 1.5-30B | 65530 | One slot; speculative decoding disabled; draft max/min 3/0 |

Not imported: Qwen3.6's extension-specific thinking controls and Muse Glimmer's
draft continuation probability. GPU selection/full offload, one-slot defaults,
disabled fitting and disabled startup loading were added as deployment policy,
not copied from LM Studio. Complete per-model settings parity is not established.

Sources include both REST and CLI catalogs, `lms ps --json`, `settings.json`,
all `.internal\user-concrete-model-default-config` files, the model index, and
a recursive model-folder configuration scan. Only three model files contain
saved load overrides; there are no saved batch, flash-attention, KV type/offload,
thread, RoPE or mmap overrides in those sources. The inspected model-folder JSON
files describe architecture/preparation, not additional LM Studio load settings.
There are no saved config presets referenced by the override files.

Every catalog entry's architecture, quantization, context limit and capabilities
is documented in the INI. These are model properties, not invented runtime keys.
Duplicate Qwen3.6 aliases share one real-file preset. Qwen4-UD is included because
`qwen4exp` is registered in b13688's upstream architecture table.

Three entries are explicitly disabled and documented: Voxtral's
`voxtral_realtime` architecture and PLE's `strata-ple` architecture are absent
from that table, and Compact has two conflicting file paths with no selected
canonical copy. PLE also has conflicting paths. The standalone Gemma E2B `clip`
projector is an artifact, not a generative preset. Gemma E2B remains text-only
because LM Studio reports no attached projector; the companion file is noted
but not silently enabled.

The REST server was initially stopped, started only to read catalogs, and
restored to stopped without loading models. All API `loaded_instances` lists
and `lms ps` were empty, so effective runtime configurations were unavailable.
Unloaded model metadata cannot establish batch/flash/KV settings. No GUI is used.

No explicit per-model sampling overrides were saved in the inspected files.
Extension-specific thinking fields (both saved as false for Qwen3.6) and draft
continuation probability (saved as zero for Muse Glimmer) are not translated
without a verified equivalent. All saved speculative decoder switches and
the empty draft-model setting are identified in INI comments.

Separate deployment policy pins one slot, `device = CUDA0`, full GPU weight
offload, `fit = off`, and `load-on-startup = false`; these are not claimed as
LM Studio imports. Qwen3.6's saved zero-layer override is intentional CPU weight
placement, not fallback. Large all-GPU presets may fail to fit and must not
silently change placement or context. llama.cpp can pad a requested context to
its native alignment (the two imported near-64K contexts report 65536).

The preset catalog was checked with the installed router: all eleven entries were
listed as unloaded, and all referenced files exist. This does not establish
load support for every preset. Qwen3-4B and Qwen2.5-Coder-3B both generated through
the wrapper. Native logs confirmed that a concurrent request for the other model
queued until the first worker exited, before the next worker started.

Gemma 4 E4B was also verified through `llamacpp/gemma-4-e4b-it`: arithmetic
returned `4`, streaming returned `Paris` followed by `[DONE]`, and vision with
the configured projector identified a generated solid-red test image as `Red`.
It was the sole resident model. Reasoning is enabled: a 64-token vision request
exhausted its budget before final content; a 512-token request completed normally
using 110 completion tokens. These tests did not change the preset settings.

### Gemma E4B QAT MTP tuning

Applied and live-tested on 2026-12-25, using the existing main
`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` without changing it. Downloaded the following
files into its existing common-cache directory from Hugging Face revision
`8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265`; lengths and SHA-256 were verified
before use. The original F32 projector remains untouched.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `mtp-gemma-4-E4B-it.gguf` | 59678016 | `423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605` |
| `mmproj-F16.gguf` | 990372672 | `6a255159ee4b01b304f633a57f017dd7d5a69d30fff52abb2614bf0813cef034` |

The Gemma preset uses:

- Context 131072; one slot; `fit = off`; main and draft GPU layers `all`.
- The dedicated smart-Q4_0 E4B QAT head with `spec-type = draft-mtp`,
  `spec-draft-n-max = 2` and `spec-draft-device = CUDA0`.
- `flash-attn = off`, as required by the E4B MTP card. K cache `q8_0`, V cache
  `f16`: b13688 rejects quantized V with Flash Attention disabled. K-cache
  quantization is a separate accuracy trade-off, not QAT weight quantization.
  FA-on drafting has not been tested on this exact build; FA-off is the verified
  configuration, following the publisher's CUDA-kernel crash warning.
- F16 projector; logical batch 512, physical batch 64, draft physical batch 64.
- Publisher sampling defaults: temperature 1.0, top-p 0.95, top-k 64.
  Thinking behavior is unchanged.
- Native diagnostic log: `C:\Software\llama.cpp\logs\gemma-4-e4b-it.log`.

Verification:

- Identical 384-token greedy generation, three runs per depth: median decode
  **155.68 tok/s at depth 2**, versus **152.13 at depth 4**. Depth 2 accepted
  193 of 377 drafted tokens; depth 4 accepted 215 of 664. This is a short-prompt
  benchmark, not a guarantee for other workloads or default stochastic sampling.
- A real **130940-token prompt** completed with the correct answer `4`;
  native and router metadata confirmed context 131072, without fitting or
  layer-placement adjustments. Synthetic repeated filler tested capacity,
  not long-context reasoning quality.
- F16-projector vision returned `Red`, with 66 of 86 draft tokens accepted.
  Streaming returned `Paris` and `[DONE]`. Only Gemma was resident.
- Observed total GPU memory after these tests: **7501 MiB used, 524 MiB free**,
  including the desktop. Native logs showed 43/43 target layers and 5/5 draft
  layers offloaded, and approximately 1606 MiB of target GPU KV buffers.
  Some embedding/model buffers remain CPU-mapped as part of the architecture's
  normal placement; this is not a claim that every tensor resides in VRAM.

The 128K configuration fits the tested workload, but headroom is modest on this
shared 8 GiB GPU. Large images and other GPU applications can exhaust it; errors
must be surfaced rather than silently changing context or offload. The wrapper's
one-target limit and 600-second idle cleanup remain unchanged. The MTP head
belongs to that target's worker, not a second independently served model.

Sources: [E4B QAT model card](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF),
[E4B MTP guidance](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF/blob/main/MTP/README.md),
[QAT settings](https://unsloth.ai/docs/models/gemma-4/qat),
and [b13688 KV constraints](https://github.com/ggml-org/llama.cpp/blob/b13688/src/llama-context.cpp).

### 1. Freeze and verify packages

Resolve official driver, CUDA installer, llama.cpp engine archive and matching
CUDA runtime archive. Record exact filenames, URLs, versions, tag, commit,
signatures where applicable and SHA-256 hashes in a non-secret deployment
manifest under the engine directory. Verify downloads before extraction.
Missing assets or mismatched identities block installation.

### 2. Upgrade CUDA

Establish elevation and reboot requirements, and schedule the driver change
for this shared desktop. Install the selected official driver and matching
app-local CUDA runtime. Leave the existing toolkit intact for other applications;
it is not an eligible runtime fallback for this deployment.

Verify installer results, exact driver and runtime versions, GPU identity and
compute capability, then run a CUDA compute smoke test. A failed test or
pending required reboot blocks engine deployment.

### 3. Install the isolated engine

Keep version-specific binaries, matching runtime DLLs, logs and staging under
`C:\Software\llama.cpp`. Do not install DLLs into Windows system directories
or LM Studio's folders. Verify the pinned executable's version, hash, CUDA
device enumeration, supported flags and actual runtime DLL resolution.

### 4. Verify a cached model directly

Use the existing file without copying or downloading it:

```text
C:\Software\LMStudio\models\lmstudio-community\Qwen3-4B-Instruct-2507-GGUF\Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

Confirm GGUF architecture support. Begin with one directly launched model,
an explicit API alias, full GPU offload, one inference slot and an explicit
conservative context size. Disable automatic fit adjustments for this
acceptance configuration. Insufficient VRAM or CUDA initialization failure
must be reported, not recovered through silent placement changes.

Cached files require no Hugging Face authentication. The restricted
`C:\Software\llama.cpp\.env` is prepared for an optional `HF_TOKEN` used for
private/gated downloads. Fill it locally with read-only or fine-grained
permissions and obtain any required model-access approval.
Neither llama.cpp nor the wrapper currently auto-loads this file. If downloads
are needed, load it explicitly into the downloader's environment, never a
command-line argument, committed configuration or log.

### 5. Integrate with the wrapper

Add a `llamacpp` command backend to the local configuration using pinned absolute
paths, loopback port 8082, `/health` readiness, and `/v1/models` discovery.
Use `discovery = "api"` and `discovery_start_backend = false`.
Expose the stable native alias as `llamacpp/<native-alias>` without changing
existing default routing.

Use existing wrapper start, stop, restart, in-flight protection, idle shutdown
and exclusive admission. Do not add an independent supervisor.
The configured router uses `--models-max 1` and presets with
`load-on-startup = false`. It enumerates presets without loading models.
Single-model servers instead load on startup and must only be seeded while
already running.
Persisted stale catalogs retain their provenance; they do not prove a backend
is healthy or turn a failed inference request into success.

Windows command backends now run in a kill-on-close Job owned by a small stdlib
supervisor. Stop, restart and wrapper exit terminate the owned descendants.
No independent engine service or development environment is required.

Use `http://127.0.0.1:8090/v1` and namespaced model IDs such as
`llamacpp/qwen3-4b-instruct-2507`. Port 8082 is the engine's loopback endpoint,
not the consumer endpoint: requests must pass through the wrapper for its
activity accounting. Production `idle_timeout_s = 600` stops the router and
model after ten minutes without demand, provided no request is in flight.
The next request starts the engine again. Live testing used a temporary
ten-second timeout, verified the explicit `idle_stop` event, both native
processes exiting, port release and GPU memory release; production remains 600.
The wrapper is currently a long-lived console process, not an installed Windows
service or an automatically configured boot task. No reboot persistence is claimed.

### 6. Acceptance and persistence

- Validate the real configuration and run existing tests covering changed code.
- Confirm direct CUDA inference, full GPU layer placement, actual engine
  identity, VRAM use and absence of fallback behavior.
- Verify namespaced wrapper routing, non-streaming and streaming completions,
  and metrics/error logs.
- Verify cold start, readiness, stop, restart and idle shutdown, including port
  release and release of the model's GPU allocation.
- Verify live discovery and restored stale provenance after wrapper restart,
  without implicit engine starts on consumer listing.
- Verify that conflicting resident engines are refused without being killed.
- Exercise missing-model, occupied-port, CUDA, insufficient-VRAM and process-exit
  failures; none may route to another engine or silently change execution mode.
- If using the wrapper's Windows service, repeat validation under its actual
  account with explicit paths and appropriate model/log permissions.
- Record final pins and measurements; remove only this deployment's named
  staging files.

Completion means a persistent, verified deployment through the wrapper, not
merely successful archive extraction or a healthy HTTP endpoint.

## Authoritative guidance

- [llama.cpp build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
- [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [CUDA downloads](https://developer.nvidia.com/cuda-downloads)
- [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
- [CUDA Windows installation](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html)
- [Hugging Face tokens](https://huggingface.co/docs/hub/security-tokens)
