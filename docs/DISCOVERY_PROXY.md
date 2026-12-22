# Discovery proxy: consumer model discovery

## Purpose

`local-ai-wrap` is a **multi-backend manager and thin inference proxy**.

It has two deliberate responsibilities:

1. manage backend lifecycle and backend-specific residency; and
2. present one consumer model-discovery endpoint across those backends.

The second responsibility is an aggregation layer, not a new model registry.
The wrapper discovers models from the backends just in time, applies the public
namespace mapping, and returns one consolidated list of models addressable
through the proxy.

Inference remains transparent: after resolving the public model ID to a backend
and its native model ID, the request and response are forwarded without the
wrapper redefining model behavior. The one edit is the routing identity itself
-- the value of the top-level `model` string is replaced with the backend-native
ID, as a byte splice that leaves every other byte of the client's payload
untouched.

## Status

Implemented in `local_ai_wrap/discovery.py`, wired through `app.py`; the
acceptance tests below are `tests/test_discovery.py` (one test per criterion,
asserted over real sockets rather than monkeypatched clients).

What this replaced:

- routing was only the static `models = [...]` list on each backend; it is now a
  compatibility alias layer over a live index (still authoritative for the names
  it declares, and still the answer for an unqualified unknown name);
- consumer `GET /v1/models` was forwarded to one selected backend; it is now the
  wrapper's own consolidated list, while `/b/<name>/v1/models` stays
  passthrough;
- `/wrap/models` merged static routing with the observed LM Studio catalog; it
  now also carries the per-backend discovery provenance, and every routed and
  unrouted row states the `public_id` a client must send.

`catalog_source = "api" | "cli" | "auto"` remains the single LM Studio catalog
authority: discovery reuses the same cached observation rather than adding a
third path. The config syntax the open items below asked for is recorded in
[Config schema as implemented](#config-schema-as-implemented).

## Settled boundaries

### The wrapper owns

- backend configuration and public namespaces;
- public model ID to `(backend, native model ID)` resolution;
- backend lifecycle:
  - start/stop service and command backends;
  - for LM Studio, start/stop only the REST server it owns;
  - for LM Studio, load/unload only the wrapper's model identifier;
- inactivity policy, TTL and reaper behavior;
- collision handling across backend catalogs;
- the shape of the consolidated OpenAI-compatible discovery response;
- wrapper management views under `/wrap/*`;
- reporting backend discovery or lifecycle failures honestly.

### Each backend owns

- its native model catalog and native model identifiers;
- model metadata and capabilities;
- model files, variants, prompt templates and persistent settings;
- whether a model can actually load;
- inference semantics and response payloads;
- native load settings unless the operator explicitly supplies backend-native
  per-model overrides through wrapper configuration.

The wrapper can observe, namespace and forward backend facts. It must not become
the identity or authority for those facts.

## Consumer discovery contract

### Endpoint

`GET /v1/models` on the wrapper is the consumer discovery endpoint.

It returns a JIT consolidated OpenAI-style list:

```json
{
  "object": "list",
  "data": [
    {
      "id": "lmstudio/qwen3-4b-instruct-2507",
      "object": "model",
      "owned_by": "lmstudio"
    }
  ]
}
```

The public `id` is the namespaced model ID. `owned_by` identifies the backend
namespace; it is not a claim about the model's upstream publisher.

### Namespace mapping

The canonical public identity is:

```text
<backend namespace>/<backend-native model ID>
```

The backend `name` is the namespace unless configuration supplies `namespace`
(see [Config schema as implemented](#config-schema-as-implemented)). The native
ID is preserved verbatim after the namespace separator, including any slashes it
already contains:

```text
lmstudio/qwen/qwen3.6-35b-a3b
```

Resolution strips exactly the known namespace prefix and forwards the remaining
native ID to that backend. It must not derive identity from display names,
publishers, paths, architecture names or filenames.

Existing unqualified `models = [...]` entries are compatibility aliases and
explicit route declarations. They must not silently override a namespaced ID
owned by another backend. Duplicate aliases remain a configuration error.

Before implementation, add an explicit backend `namespace` config key rather
than overloading display names if namespaces must differ from backend names.
Unknown namespace configuration must continue to fail closed.

### What is included

Include models returned by a backend's authoritative native discovery adapter
that the wrapper can address through that backend namespace.

Do not require a model to be resident. Discovery exists specifically so a
consumer can find a cold model that the backend manager will load or start on
first use.

Do not use the static `models = [...]` arrays as the complete discovery list.
They are current routing declarations/compatibility aliases, not a second copy
of every backend catalog.

Do not exclude a catalog entry merely because wrapper heuristics predict a load
failure. LM Studio's Muse Glimmer model proved that the binary architecture
string scan can be wrong: direct `lms load` succeeded even though the scan
missed the architecture.

Backend-native non-inference artifacts may be excluded only when the adapter has
a reliable semantic reason. Examples already measured in LM Studio:

- `type = "embedding"` is a model, but not a chat-completion model. It may still
  belong in the general model list; endpoint-specific capability filtering is a
  separate feature.
- an `mmproj` sidecar is not independently consumable as a model even though LM
  Studio currently labels one as `type = "llm"`.

The first implementation should prefer inclusion plus backend-sourced metadata
over speculative capability filtering. Do not advertise wrapper heuristics as
vendor facts.

### Metadata

Preserve backend facts where the OpenAI response shape supports them. At
minimum:

- public namespaced `id`;
- `object = "model"`;
- backend namespace in `owned_by`.

The consumer response carries those three fields and nothing else. The optional
extension of carrying the backend-native record is deliberately *not* taken:
LM Studio's rows include relative model paths and engine details, and a client
choosing a model ID has no business seeing them -- so the native record is kept
untouched in the wrapper (`DiscoveredModel.metadata`) and surfaced only through
`/wrap/models`, which is admin-gated and answers control-plane questions.

In particular:

- backend `max_context_length` remains the backend's reported maximum;
- wrapper load context is a load instruction, not model metadata;
- residency, TTL, health and admission diagnostics belong in `/wrap/models` or
  `/wrap/runtime`, not in the consumer's model identity;
- unknown values remain absent or null; never infer them from model names.

## Backend discovery adapters

Every backend kind needs an adapter with the same conceptual result:

```text
discover(backend) -> native model records or a named discovery failure
```

### LM Studio

Authority for the full catalog:

- `GET /api/v1/models` when selected and available;
- `lms ls --json` as the configured fallback or explicit CLI source.

`GET /v1/models` on LM Studio is **not** its full catalog with JIT disabled; it
lists resident models only and was observed returning an empty list while 14+
models existed in the store.

`catalog_source` is the LM Studio catalog authority for both `/wrap/models` and
consumer discovery: discovery reuses the same cached observation, so LM Studio
has one catalog path and the two views cannot disagree about what the store
holds.

Catalog discovery must not load a model. Starting or observing the REST server
is lifecycle policy, not model residency. In `auto`, the existing behavior
avoids starting the server solely for observation and falls back to CLI.

### Service and command backends

Use each backend's native model-list endpoint when it has one. The endpoint and
response adapter must be configurable per backend rather than assumed globally.

If a managed backend must be started to answer discovery, use the normal
single-flight lifecycle path and health timeout. Starting a backend process is
within the manager role; loading an arbitrary model merely to discover it is not.

Backends without a discovery endpoint may expose only explicitly configured
models until an adapter exists. Mark their provenance as configured, not live.

## Request routing after discovery

For a request containing a namespaced model ID:

1. resolve the namespace to exactly one backend;
2. strip the namespace and recover the exact native model ID;
3. apply backend lifecycle/residency policy;
4. replace only the routing identity needed by the backend if the public and
   native IDs differ;
5. forward all other request fields unchanged;
6. stream the backend response unchanged.

Model-ID translation is the minimal exception required by namespacing. It must
not grow into prompt, token-limit, sampling, tool or response rewriting.

The live discovery index and request resolver must use one implementation. A
model returned by wrapper discovery must resolve back to the same backend and
native ID. This round trip is a required invariant.

Unqualified compatibility aliases use the explicit config map. Unknown,
ambiguous or stale namespaced IDs fail with a clear client error; they must not
fall through to the default backend.

Requests without a model can continue to use an explicitly configured default
backend where the API permits an absent model.

## Freshness and failure behavior

“Live” means discovered from backend authorities at request time, with a short
bounded cache to prevent polling storms. It does not mean spawning one probe per
model or retaining a durable registry.

Recommended first implementation:

- one discovery cache per backend;
- concurrent discovery requests share one refresh;
- configurable short TTL;
- `refresh=1` only on the management endpoint, not as a consumer contract;
- preserve the last successful backend snapshot only if the response marks it
  stale and reports the current failure;
- never silently present stale data as live.

Partial failure policy must be explicit in the response/telemetry:

- one backend failing discovery must not erase healthy backends;
- do not invent an empty successful catalog for the failed backend;
- log backend, endpoint, latency and error;
- consumer `/v1/models` exposes no partial-error field: standard OpenAI clients
  may reject nonstandard top-level fields, so partial-failure detail is reported
  through `/wrap/models` and the metrics log instead. The consumer still gets an
  honest list -- a failed backend's declared routes appear labelled `configured`,
  never as a live catalog, and never as an empty success.

## Separation from `/wrap/models`

`GET /wrap/models` is an operator control-plane view. It can include:

- configured routes and compatibility aliases;
- catalog-only/native entries;
- backend and namespace;
- health and residency;
- effective load settings;
- TTL and last-use state;
- diagnostics and policy warnings;
- catalog provenance (`api`, `cli`, configured, cached/stale).

Consumer `GET /v1/models` is not a renamed `/wrap/models`. It is the concise,
namespaced list clients use to choose a public model ID.

## LM Studio lifecycle interaction

Discovery and lifecycle are related but not the same:

- discovery does not make a model resident;
- JIT remains disabled;
- the first inference request for a cold, namespaced LM Studio model asks the
  driver to load its native ID;
- the wrapper passes its identifier and TTL because residency and sleep policy
  are wrapper responsibilities;
- backend-native load options may be supplied explicitly per model in future;
  absence means let LM Studio use its own load mode/settings;
- inactivity unload is LM Studio TTL first, wrapper reaper second;
- switching unloads the wrapper's current identifier before loading the new
  model;
- the current switch path does not drain an active generation first;
- foreign identifiers are not unloaded;
- there is currently no manual LM Studio unload management endpoint.

Whether a catalog model loads is ultimately LM Studio's decision. The wrapper
reports the native load error; it must not claim that a heuristic is backend
authority.

## Security and side effects

- Consumer discovery is part of the inference API, not `/wrap/*` management
  authentication.
- Do not expose filesystem paths, private settings files, tokens or command
  lines in the consumer model list.
- Management views remain under the existing `admin_auth` policy.
- Discovery may start a managed backend only according to declared lifecycle
  policy; it must never load a model, edit backend settings or start the LM
  Studio supervisor.

## Implementation plan

As shipped; each step names where it landed.

1. Backend discovery configuration and a namespace field with fail-closed
   validation -- `app.py` `Backend`/`load_config` (`_resolve_discovery_mode`,
   `_resolve_discovery_path`, `_resolve_discovery_start`, `_validate_namespaces`)
   and `discovery.valid_namespace`/`settings_from_config`.
2. A normalized internal `DiscoveredModel` carrying backend, namespace, native
   ID, public ID, provenance and untouched native metadata --
   `discovery.DiscoveredModel`, with `public_id`/`split_public_id` as the only
   places the composition and its inverse live.
3. Adapters -- `discovery.http_model_list` (OpenAI-compatible),
   `discovery._lmstudio_rows` (reusing `lmstudio.observe`, so the LM Studio
   catalog has one path), and `_configured_catalog` for declared routes.
4. Per-backend cached, single-flight live discovery -- `discovery._Cache` and
   `DiscoveryService.catalog`, whose TTL check is re-read inside the per-backend
   lock so concurrent misses queue behind one probe.
5. Intercept only wrapper `GET /v1/models` and return the consolidated list --
   `app.py` `_dispatch`/`_consumer_models`; `/b/<name>/v1/models` untouched.
6. Resolve namespaced IDs for inference and translate only the model ID sent
   upstream -- `ModelIndex.resolve`/`resolve_pinned`, and `translate_model_id`,
   which splices the one string value rather than re-serialising the body.
7. Static aliases and dynamic namespaced routes coexisting without ambiguity --
   alias-first resolution order, plus the load-time refusal of a `models` entry
   that begins with a known namespace.
8. Management provenance/staleness on `/wrap/models` -- `discovery.report`
   passed into `lmstudio.models_view`, which also gained `public_id` on routed
   rows and `public_ids` on unrouted ones.
9. Metrics with discovery source, latency, cache status and failures --
   `event: "discovery"` per probe, `event: "models"` per consumer list, and
   `native_model`/`route` on each request record.

## Acceptance tests

- Two healthy backends produce one list with stable, distinct namespaced IDs.
- A native ID containing `/` round-trips unchanged after the namespace prefix.
- Duplicate native IDs on different backends do not collide.
- Every discovered public ID routes back to the backend/native pair that
  produced it.
- Discovery includes cold models and does not load them.
- LM Studio discovery uses `/api/v1/models` or configured CLI fallback, never
  its resident-only `/v1/models`.
- A backend failure leaves healthy backend results available and records the
  failure.
- Repeated discovery within the TTL does not repeat backend probes.
- Concurrent cache misses perform one refresh per backend.
- Unknown namespace and stale/unknown namespaced model IDs do not fall through
  to the default backend.
- Inference fields other than the required public-to-native model translation
  are byte-for-byte unchanged.
- `/wrap/models` remains richer and separate from consumer `/v1/models`.
- No discovery response exposes local paths or backend private configuration.

## Explicit non-goals

- a durable wrapper-owned model registry;
- copying all backend metadata into static config;
- model capability invention;
- model-file management;
- backend settings management;
- prompt/template rewriting;
- automatic model download;
- loading every discovered model to prove it works;
- making one backend's catalog schema the identity model for all backends.

## Config schema as implemented

The syntax for those open items, chosen and shipped (see
`local-ai-wrap.example.toml`, which is the documentation for all of it):

- **`namespace`** per backend, defaulting to `name`. A separate key exists so a
  namespace may be chosen without renaming the backend that lifecycle calls and
  `/b/<name>/` uses. Validation is a load-time `ConfigError`: non-empty, no
  separator, no whitespace, no `.`, and unique case-insensitively across
  backends -- `A` and `a` as two backends would make `a/model` mean two things.
- **`discovery`** per backend: `auto | api | configured | off`. `api` means
  "the backend's own word only", so a failed probe yields a named `failed`
  catalog rather than config rows dressed as live; `configured` publishes
  `models` alone, labelled `configured`; `off` excludes the backend from the
  list while leaving it routable. On `kind = "lmstudio"` backends `api` is
  refused: their catalog authority is `runtime.lmstudio.catalog_source`, and a
  second selector there would be a second answer to one question.
- **`discovery_path`** per backend (managed kinds only, default `/v1/models`):
  the endpoint that adapter reads. A path, not a URL -- the host comes from
  `base_url`, or the two drift apart the first time the backend moves ports.
  Refused on an lmstudio backend, which has no such endpoint to choose.
- **`discovery_start_backend`** per backend (managed kinds only, default false):
  whether a model list may start a process the wrapper owns. Refused with
  `discovery = "off" | "configured"` (starting a backend for a catalog that will
  never be probed), and refused outright on an lmstudio backend, because
  discovery may not start LM Studio's REST server, let alone its supervisor.
- **`[discovery]`** table: `ttl_s` (per-backend cache window, default 5.0) and
  `timeout_s` (per-probe timeout, default 5.0). Both must be `> 0`; a cache that
  never holds is the storm they exist to prevent.
- **Partial-failure exposure**: not in the consumer response. Strict OpenAI
  clients reject unknown top-level fields, so `/v1/models` stays exactly
  `{"object": "list", "data": [{"id", "object", "owned_by"}]}` and the failure
  detail -- endpoint, latency, error, provenance per backend -- goes to
  `/wrap/models` and the metrics log (`event: "discovery"`, plus
  `event: "models"` for the list itself). `refresh=1` follows the same split:
  management-only.
- **Configured aliases** stay what they were: `models = [...]`, unqualified
  compatibility routes. An entry that begins with a known namespace is a
  `ConfigError`, because it would be both a native ID and someone's public ID.
- **Backend-native per-model load overrides** (`model_load`) are *not* in this
  build: naming them was easier than choosing their semantics, so the key is
  refused with a message pointing at the open question rather than accepted and
  ignored. Routes/aliases, load overrides and discovered facts remain three
  separate concepts, as required above.

