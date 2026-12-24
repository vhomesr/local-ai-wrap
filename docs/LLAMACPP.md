# Standalone llama.cpp deployment

Status: planned. Research and hardware inventory completed on 2026-12-24;
the engine and CUDA upgrade have not been installed.

## Objective and policy

Install an independent CUDA-accelerated llama.cpp engine under
`C:\Software\llama.cpp`, reuse the common GGUF cache in place, and manage the
engine through the existing wrapper.

- Upgrade to the latest official CUDA release available at deployment time,
  then pin its exact package and component versions.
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

## Inventory and candidate pins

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
The corresponding driver branch is R620; resolve the actual latest Windows
driver supporting the RTX 3060 Ti before installation. CUDA and the display
driver are separate packages; the CUDA 13.5 Windows installer does not bundle
the driver. Installer identity and compatibility remain verification gates.

The latest llama.cpp release observed was **b13685**, source commit
`5f85959287ca8e7e9bdeff2b03508be33e384010`. Its CUDA 13.5 runtime archive was
published, but its Windows x64 CUDA engine archive was not yet available.
Wait for the matching package or make an explicit same-commit source-build
decision; do not substitute an older release. Recheck at deployment start
because release publication is still moving.

These are candidate pins, not an installed-version manifest.

## Deployment sequence

### 1. Freeze and verify packages

Resolve official driver, CUDA installer, llama.cpp engine archive and matching
CUDA runtime archive. Record exact filenames, URLs, versions, tag, commit,
signatures where applicable and SHA-256 hashes in a non-secret deployment
manifest under the engine directory. Verify downloads before extraction.
Missing assets or mismatched identities block installation.

### 2. Upgrade CUDA

Establish elevation and reboot requirements, and schedule the driver change
for this shared desktop. Install the selected official driver and latest
toolkit. Leave the existing CUDA installation intact for other applications;
it is not an eligible runtime fallback for this deployment.

Verify installer results, exact driver and nvcc versions, GPU identity and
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
Seed the live catalog only while the engine is already running: a single-model
server loads its model on startup, so discovery-only cold starts would violate
the intended no-model-loading enumeration boundary.
Persisted stale catalogs retain their provenance; they do not prove a backend
is healthy or turn a failed inference request into success.

Initially use a single-model process. Router mode spawns children and needs
verified process-tree ownership and cleanup before it can be managed safely
by the existing command driver, which stops only its direct process.
Update the example configuration with actual verified paths only after install.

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
