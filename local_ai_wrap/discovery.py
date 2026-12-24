"""Consumer discovery: adapters, one cache per backend, one resolver.

docs/DISCOVERY_PROXY.md is the contract this module implements. Three rules hold
it together:

- **Namespacing, not identity.** A public model ID is
  ``<namespace>/<backend-native ID>``, and the native half is preserved verbatim,
  slashes included. The wrapper never derives identity from display names,
  publishers, paths, architecture names or filenames -- those are the backend's
  facts, observed and forwarded, never re-declared.
- **One implementation for listing and routing.** ``ModelIndex`` is built by the
  adapters and consulted by the request path, so a public ID a client can
  discover resolves back to the same ``(backend, native ID)`` pair that produced
  it. Two implementations of "which model is where" is how a discoverable model
  becomes unroutable, which is why this invariant is a required acceptance test.
- **Discovery never loads.** An adapter asks a backend what it *has*. Starting a
  managed process is allowed only where the operator declared it
  (``discovery_start_backend``); loading a model to prove it exists is not, and
  no adapter here can do it (the driver's mutating allowlist lives elsewhere).

Backend failures are data: a backend that cannot answer its own model list is
reported with its endpoint, latency and error, and the healthy backends still
produce the list. A cache miss is shared by concurrent callers rather than
probed once per client.
"""
from __future__ import annotations

import http.client
import json
import math
import os
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from . import lmstudio

if TYPE_CHECKING:  # annotations only: app.py imports this module, not the reverse
    from .app import Backend, Config

# --- the public identity ----------------------------------------------------

SEPARATOR = "/"

# Provenance: where a row came from, as reported by /wrap/models and the metrics
# log. Consumer /v1/models carries none of this (see consumer_model_list).
LIVE = "live"              # this backend answered its own model list
CACHED = "cached"          # served from the per-backend cache, inside the TTL
STALE = "stale"            # the last good snapshot, after a failed refresh
CONFIGURED = "configured"  # the operator's `models = [...]`, no live answer
FAILED = "failed"          # nothing known, and .error says why
OFF = "off"                # the backend opted out of consumer discovery

# Positive knowledge. Absence from one of these is a fact *about the backend*, so
# a namespaced ID missing from it is a client error. `stale`, `configured` and
# `failed` mean "cannot tell", which is never a reason to refuse a request --
# the same split route_refusal() makes in docs/LMSTUDIO.md.
EVIDENCE = frozenset({LIVE, CACHED})

# `api` is deliberately absent for lmstudio backends: their catalog authority is
# runtime.lmstudio.catalog_source (api|cli|auto), and a second knob selecting a
# second LM Studio catalog path would give two answers to one question.
MODES_MANAGED = ("auto", "api", "configured", "off")
MODES_LMSTUDIO = ("auto", "configured", "off")
LMSTUDIO_KIND = "lmstudio"      # app.KIND_LMSTUDIO, spelled out to avoid a cycle

_RESOLVED_BY = ("alias", "namespaced", "native", "default", "absent", "pinned")


class DiscoveryError(RuntimeError):
    """A backend could not answer its own model list."""


class ModelError(ValueError):
    """The client named a model this wrapper cannot address. A client error."""


class ModelRouteError(ModelError):
    """The request disagrees with itself, so no model could be chosen from it.

    A distinct type because the answer differs: `nope/m1` is a model that cannot
    be found (404), while `POST /b/alpha/` with `model = "beta/m3"` is a request
    that contradicts its own path (400) -- and neither is a server fault.
    """


# --- configuration ----------------------------------------------------------

@dataclass
class DiscoverySettings:
    """The [discovery] table: anti-storm knobs, not per-model policy."""
    ttl_s: float = 5.0
    timeout_s: float = 5.0
    cache_persist: bool = True
    cache_path: str | None = None


_DISCOVERY_KEYS = {"ttl_s", "timeout_s", "cache_persist", "cache_path"}
_PERSIST_VERSION = 1


def settings_from_config(table) -> DiscoverySettings:
    """Build DiscoverySettings from the [discovery] table. Raises ValueError."""
    if not isinstance(table, dict):
        raise ValueError("[discovery] must be a table")
    unknown = set(table) - _DISCOVERY_KEYS
    if unknown:
        raise ValueError(f"discovery: unknown keys {sorted(unknown)}")

    def positive(key: str, default: float) -> float:
        try:
            value = float(table.get(key, default))
        except (TypeError, ValueError):
            raise ValueError(f"discovery.{key} must be a number of seconds") from None
        if value <= 0:
            raise ValueError(
                f"discovery.{key} must be > 0: a cache that never holds is the "
                "polling storm this setting exists to prevent")
        return value

    cache_persist = table.get("cache_persist", True)
    if not isinstance(cache_persist, bool):
        raise ValueError("discovery.cache_persist must be true or false")
    cache_path = table.get("cache_path")
    if cache_path is not None:
        if not isinstance(cache_path, str) or not cache_path.strip():
            raise ValueError("discovery.cache_path must be a non-empty string")
        cache_path = cache_path.strip()

    return DiscoverySettings(ttl_s=positive("ttl_s", 5.0),
                             timeout_s=positive("timeout_s", 5.0),
                             cache_persist=cache_persist,
                             cache_path=cache_path)


def valid_namespace(value, backend_name: str) -> str:
    """The namespace a backend may claim, or ValueError. Unknown claims fail closed.

    A namespace is a routing token, so it must survive one split on the separator
    and a case-insensitive comparison: `A` and `a` as two backends would make
    `a/model` mean two things on the box that routes it case-insensitively.
    """
    text = str(value).strip()
    if not text:
        raise ValueError(f"backend {backend_name!r}: namespace must not be empty")
    if SEPARATOR in text:
        raise ValueError(
            f"backend {backend_name!r}: namespace {value!r} must not contain "
            f"{SEPARATOR!r}; it separates a namespace from a native model ID")
    if any(c.isspace() for c in text) or text in (".", ".."):
        raise ValueError(f"backend {backend_name!r}: namespace {value!r} must be a "
                         "single token with no whitespace")
    return text


def public_id(namespace: str, native_id: str) -> str:
    """The one place a public ID is composed."""
    return f"{namespace}{SEPARATOR}{native_id}"


def namespace_of(model: str) -> str | None:
    """The client's leading segment, when it sent one."""
    head, sep, _ = model.partition(SEPARATOR)
    return head if sep else None


def split_public_id(model: str, namespaces) -> tuple[str, str] | None:
    """Strip exactly one known namespace prefix; the remainder is verbatim.

    Splitting at the *first* separator is what makes the round trip exact: a
    native ID that already contains slashes -- `qwen/qwen3.6-35b-a3b` -- keeps
    every one of them. A prefix nobody owns is not a namespace, so None here
    means "this is not a namespaced ID *we can route*", never "this model does
    not exist".
    """
    head, sep, tail = model.partition(SEPARATOR)
    if not sep or head not in namespaces:
        return None
    return head, tail


# --- normalized records -----------------------------------------------------

@dataclass(frozen=True)
class DiscoveredModel:
    """One model as one backend reported it, with the wrapper's name plate on it.

    `metadata` is the backend's own record, kept untouched for the management
    readout. It is never serialized into the consumer response: LM Studio's rows
    carry relative paths and engine details that a client choosing a model ID has
    no business seeing.
    """
    backend: str
    namespace: str
    native_id: str
    provenance: str
    source: str
    metadata: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def public_id(self) -> str:
        return public_id(self.namespace, self.native_id)


@dataclass(frozen=True)
class BackendCatalog:
    """One backend's answer to `discover(backend)`, or a named discovery failure."""
    backend: str
    namespace: str
    mode: str
    provenance: str
    models: tuple[DiscoveredModel, ...] = ()
    source: str | None = None
    endpoint: str | None = None
    error: str | None = None
    latency_s: float | None = None
    fetched_at: float = 0.0
    probes: int = 0
    probed: bool = False
    excluded: int = 0
    cache: str = "miss"
    started_for_discovery: bool = False

    @property
    def knows(self) -> bool:
        """True when this catalog is positive knowledge of what the backend has."""
        return self.provenance in EVIDENCE

    def age_s(self, now: float | None = None) -> float | None:
        if not self.fetched_at:
            return None
        return round((time.time() if now is None else now) - self.fetched_at, 1)


# --- adapters ---------------------------------------------------------------

def openai_native_id(record: dict) -> str | None:
    """The native ID of an OpenAI-shaped model record.

    `id` is the standard field; the rest are what non-OpenAI servers that answer
    a model list anyway tend to call it. Nothing is invented from `object`,
    `display_name` or a filename: a record whose ID cannot be read is skipped
    rather than guessed at, because a guessed ID routes to a backend that will
    not recognise it.
    """
    for key in ("id", "modelKey", "model", "name"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def lmstudio_native_id(record: dict) -> str | None:
    """LM Studio's own key: the exact string `lms load` takes."""
    for key in ("modelKey", "indexedModelIdentifier"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def http_model_list(backend: Backend, path: str, timeout_s: float) -> list[dict]:
    """GET ``backend.base_url + path`` and return its model records.

    No request headers are forwarded: a consumer's ``Authorization`` belongs to
    the wrapper, and handing it to a backend that never asked for it is how a
    management secret leaks into a LAN service.
    """
    parsed = urllib.parse.urlparse(backend.base_url)
    endpoint = f"{backend.base_url}{path}"
    try:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80,
                                          timeout=timeout_s)
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        status, raw = resp.status, resp.read()
        conn.close()
    except (OSError, http.client.HTTPException) as e:
        raise DiscoveryError(f"GET {endpoint} failed: {type(e).__name__}: {e}") from None
    if status >= 400:
        raise DiscoveryError(f"GET {endpoint} -> HTTP {status}")
    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        raise DiscoveryError(f"GET {endpoint} did not answer JSON") from None
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise DiscoveryError(f"GET {endpoint} answered with no model array")
    return [r for r in rows if isinstance(r, dict)]


# --- the cache and the adapters ---------------------------------------------

@dataclass
class _Cache:
    """Per-backend state. The lock is what makes a miss one refresh, not N."""
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    catalog: BackendCatalog | None = None
    last_good: BackendCatalog | None = None
    generation: int = 0
    probes: int = 0
    retry_at: float = 0.0


class DiscoveryService:
    """`discover(backend) -> records or a named failure`, cached and single-flighted.

    Everything injectable is injected because the whole point is to test this
    against fake backends: `http_probe` is the network, `lmstudio_observe` is the
    LM Studio catalog (the *same* adapter /wrap/models uses, so there is one LM
    Studio catalog path, not three), `start` is the lifecycle path, `log` is the
    metrics log.
    """

    def __init__(self, cfg: Config, settings: DiscoverySettings | None = None, *,
                 http_probe: Callable[[Backend, str, float], list[dict]] = http_model_list,
                 start: Callable[[Backend], None] | None = None,
                 lmstudio_observe: Callable[[], lmstudio.Observation | None] | None = None,
                 log=None):
        self.cfg = cfg
        self.settings = settings or DiscoverySettings()
        self._http_probe = http_probe
        self._start = start
        self._lmstudio_observe = lmstudio_observe
        self._log = log
        self._caches: dict[str, _Cache] = {}
        self._caches_lock = threading.Lock()
        self._cache_persist = bool(self.settings.cache_persist)
        self._cache_path = self._resolve_cache_path()
        self.cache_warning: str | None = None
        self.cache_write_error: str | None = None
        self._cache_lock = threading.Lock()
        self._persisted: dict[str, dict] = {}
        if self._cache_persist:
            self._load_persisted()

    def _resolve_cache_path(self) -> Path:
        if self.settings.cache_path:
            return Path(self.settings.cache_path)
        log_path = Path(self.cfg.log_path)
        return log_path.with_name(
            f"{log_path.stem}.discovery.json")

    def _warning(self, message: str) -> None:
        self.cache_warning = message
        if self._log is not None:
            self._log.write({
                "ts": time.time(),
                "event": "discovery_cache",
                "warning": message,
                "cache_path": str(self._cache_path),
            })

    def _load_persisted(self) -> None:
        try:
            if not self._cache_path.exists():
                return
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if (not isinstance(raw, dict) or type(raw.get("version")) is not int
                    or raw.get("version") != _PERSIST_VERSION):
                self._warning("persistent discovery catalog is absent: "
                              "unsupported or missing state-file version")
                return
            backends = raw.get("backends")
            if not isinstance(backends, dict):
                raise ValueError("backends must be an object")

            configured = {b.name: b for b in self.cfg.backends}
            restored: list[tuple[Backend, BackendCatalog]] = []
            persisted: dict[str, dict] = {}
            for name, record in backends.items():
                backend = configured.get(name)
                if backend is None:
                    continue
                if backend.discovery in ("configured", "off"):
                    continue
                if not isinstance(record, dict):
                    raise ValueError(f"backend {name!r} record must be an object")
                namespace = record.get("namespace")
                fetched_at = record.get("fetched_at")
                source = record.get("source")
                models = record.get("models")
                if namespace != backend.namespace:
                    continue
                if (isinstance(fetched_at, bool) or not isinstance(fetched_at, (int, float))
                        or not math.isfinite(fetched_at) or fetched_at <= 0):
                    raise ValueError(f"backend {name!r} has no valid fetched_at")
                if not isinstance(source, str) or not source:
                    raise ValueError(f"backend {name!r} has no valid source")
                if not isinstance(models, list):
                    raise ValueError(f"backend {name!r} has an invalid models list")

                native_ids: list[str] = []
                seen: set[str] = set()
                for native_id in models:
                    if not isinstance(native_id, str) or not native_id:
                        raise ValueError(f"backend {name!r} contains an invalid model ID")
                    if native_id not in seen:
                        seen.add(native_id)
                        native_ids.append(native_id)

                catalog = BackendCatalog(
                    backend=name,
                    namespace=namespace,
                    mode=backend.discovery,
                    provenance=STALE,
                    models=tuple(
                        DiscoveredModel(
                            backend=name,
                            namespace=namespace,
                            native_id=native_id,
                            provenance=STALE,
                            source=source,
                        )
                        for native_id in native_ids
                    ),
                    source=source,
                    error="restored from persistent last-good catalog; backend not yet probed",
                    fetched_at=float(fetched_at),
                    cache="restored",
                )
                restored.append((backend, catalog))
                persisted[name] = {"namespace": namespace, "source": source,
                                   "fetched_at": float(fetched_at), "models": native_ids}
            for backend, catalog in restored:
                cache = self._cache(backend)
                cache.last_good = catalog
                cache.catalog = catalog
                cache.retry_at = time.monotonic() + self.settings.ttl_s
            self._persisted = persisted
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
            self._warning(
                f"persistent discovery catalog is absent: could not read "
                f"{str(self._cache_path)!r}: {type(e).__name__}: {e}")

    def _save_persisted(self, catalog: BackendCatalog) -> None:
        if not self._cache_persist:
            return
        if catalog.provenance not in EVIDENCE or catalog.source is None:
            return
        with self._cache_lock:
            self._persisted[catalog.backend] = {
                "namespace": catalog.namespace,
                "source": catalog.source,
                "fetched_at": catalog.fetched_at,
                "models": list(dict.fromkeys(
                    model.native_id for model in catalog.models)),
            }
            payload = {"version": _PERSIST_VERSION, "backends": self._persisted}
            temp_path = None
            try:
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=self._cache_path.parent,
                        prefix=f".{self._cache_path.name}.", suffix=".tmp",
                        delete=False) as handle:
                    temp_path = Path(handle.name)
                    json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, self._cache_path)
                self.cache_write_error = None
                self.cache_warning = None
            except OSError as e:
                self.cache_write_error = (
                    f"could not write persistent discovery catalog "
                    f"{str(self._cache_path)!r}: {type(e).__name__}: {e}")
                self._warning(self.cache_write_error)
            finally:
                if temp_path is not None:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError as e:
                        self.cache_write_error = (
                            f"could not remove discovery cache temporary file: {e}")
                        self._warning(self.cache_write_error)

    # -- the static routing table (config only, never a catalog)
    def namespaces(self) -> dict[str, str]:
        return {b.namespace: b.name for b in self.cfg.backends}

    def aliases(self) -> dict[str, str]:
        """Unqualified `models = [...]` entries: compatibility aliases, not discovery."""
        return {m: b.name for b in self.cfg.backends for m in b.models}

    def _cache(self, backend: Backend) -> _Cache:
        with self._caches_lock:
            return self._caches.setdefault(backend.name, _Cache())

    # -- public API
    def catalog(self, backend: Backend, refresh: bool = False,
                allow_start: bool = True) -> BackendCatalog:
        """This backend's catalog, from cache when the cache is inside the TTL.

        The TTL check is re-read *inside* the lock, so concurrent misses queue
        behind one probe and the followers find a fresh catalog instead of
        probing again -- the wrapper's own version of not stampeding a backend
        that is already waking up.
        """
        cache = self._cache(backend)
        seen = cache.generation
        with cache.lock:
            current = cache.catalog
            if (not refresh and current is not None and current.knows
                    and (current.age_s() or 0.0) < self.settings.ttl_s):
                return replace(current, provenance=CACHED,
                               cache="shared" if cache.generation != seen else "hit")
            if (not refresh and current is not None and current.provenance == STALE
                    and time.monotonic() < cache.retry_at):
                return current
            fresh = self._probe(backend, allow_start=allow_start)
            if fresh.probed:
                cache.probes += 1
                fresh = replace(fresh, probes=cache.probes)
                self._record(fresh, refresh)
            if fresh.provenance == OFF:
                cache.catalog = fresh
                return fresh
            if fresh.source is not None:                  # the adapter answered
                cache.catalog = cache.last_good = fresh
                self._save_persisted(fresh)
                return replace(fresh, cache="refresh" if refresh else "miss")
            # The probe failed. Keep what we last knew -- marked, with the current
            # error attached -- because a backend failing must not erase models a
            # client was using a second ago. Never present it as live.
            if cache.last_good is not None and backend.discovery in ("auto", "api"):
                stale = replace(cache.last_good, provenance=STALE, error=fresh.error,
                                endpoint=fresh.endpoint, latency_s=fresh.latency_s,
                                cache="restored" if cache.catalog.cache == "restored" else "stale",
                                models=tuple(replace(m, provenance=STALE)
                                             for m in cache.last_good.models))
                cache.catalog = stale
                cache.retry_at = time.monotonic() + self.settings.ttl_s
                return stale
            if backend.discovery == "auto":
                # Nothing live yet and nothing cached: the operator's declared
                # routes are the honest fallback, labelled as what they are.
                fallback = self._configured_catalog(backend, error=fresh.error,
                                                    endpoint=fresh.endpoint,
                                                    latency_s=fresh.latency_s)
                cache.catalog = fallback
                return fallback
            cache.catalog = replace(fresh, provenance=FAILED, cache="error")
            return cache.catalog

    def index(self, refresh: bool = False) -> ModelIndex:
        """The consolidated live index every consumer list and route comes from."""
        catalogs: dict[str, BackendCatalog] = {}
        entries: dict[str, DiscoveredModel] = {}
        for b in self.cfg.backends:
            catalog = self.catalog(b, refresh)
            catalogs[b.name] = catalog
            for record in catalog.models:
                # Namespaces are unique (load_config enforces it), so a collision
                # here can only be one backend listing the same model twice.
                entries.setdefault(record.public_id, record)
        return ModelIndex(entries=entries, catalogs=catalogs,
                          aliases=self.aliases(), namespaces=self.namespaces(),
                          backends={b.name: b for b in self.cfg.backends},
                          ttl_s=self.settings.ttl_s,
                          default_backend=self.cfg.backend_for_model(None),
                          cache_warning=self.cache_warning,
                          cache_path=str(self._cache_path),
                          cache_persist=self._cache_persist)

    # -- the adapters
    def _probe(self, backend: Backend, allow_start: bool = True) -> BackendCatalog:
        """One adapter call, timed. Failures become .error, never an exception."""
        if backend.discovery == "off":
            return BackendCatalog(backend=backend.name, namespace=backend.namespace,
                                  mode=backend.discovery, provenance=OFF,
                                  latency_s=0.0)
        if backend.discovery == "configured":
            return self._configured_catalog(backend)
        started = time.monotonic()
        if backend.kind == LMSTUDIO_KIND:
            rows, source, error, excluded, endpoint, woke = self._lmstudio_rows(backend)
            native_of = lmstudio_native_id
        else:
            rows, source, error, excluded, endpoint, woke = self._http_rows(
                backend, allow_start=allow_start)
            native_of = openai_native_id
        models: list[DiscoveredModel] = []
        if source is not None:
            for record in rows:
                native = native_of(record)
                if native is None:
                    continue      # a record with no readable ID is not addressable
                models.append(DiscoveredModel(backend=backend.name,
                                              namespace=backend.namespace,
                                              native_id=native, provenance=LIVE,
                                              source=source, metadata=record))
        return BackendCatalog(
            backend=backend.name, namespace=backend.namespace, mode=backend.discovery,
            provenance=LIVE if source is not None else FAILED,
            models=tuple(models), source=source, endpoint=endpoint, error=error,
            latency_s=round(time.monotonic() - started, 3),
            fetched_at=time.time() if source is not None else 0.0,
            probed=True, excluded=excluded, started_for_discovery=woke)

    def _http_rows(self, backend: Backend,
                   allow_start: bool = True) -> tuple[list[dict], str | None, str | None,
                                                     int, str, bool]:
        """The OpenAI-compatible model-list adapter, per-backend endpoint.

        The endpoint comes from the backend's own config (`discovery_path`), so a
        server that names its list something else is a line of config rather than
        a fork of this module.
        """
        endpoint = f"{backend.base_url}{backend.discovery_path}"
        error: str | None = None
        woke = False
        if (allow_start and backend.discovery_start_backend
                and self._start is not None):
            # Starting a process the wrapper owns is manager work, and the normal
            # lifecycle path owns the single-flight and the health timeout. It is
            # still only on the operator's word: a model list must not wake a
            # 30 GB service that is asleep on purpose.
            try:
                self._start(backend)
                woke = True
            except Exception as e:          # the list may answer anyway
                error = f"start for discovery failed: {e}"
        try:
            rows = list(self._http_probe(backend, backend.discovery_path,
                                         self.settings.timeout_s))
            return rows, "api", None, 0, endpoint, woke
        except DiscoveryError as e:
            error = str(e)
        except Exception as e:              # an adapter failure is data
            error = f"GET {endpoint}: {type(e).__name__}: {e}"
        return [], None, error, 0, endpoint, woke

    def _lmstudio_rows(self, backend: Backend) -> tuple[list[dict], str | None,
                                                         str | None, int, None, bool]:
        """LM Studio's catalog, from the adapter the operator already configured.

        Deliberately *not* LM Studio's ``GET /v1/models``: with JIT off that
        endpoint lists resident models only and was measured answering an empty
        list while the store held 14+ models. Using it would make exactly the
        cold models discovery exists to find invisible.
        """
        if self._lmstudio_observe is None:
            return ([], None, ("no [runtime.lmstudio] table: this backend has no "
                               "catalog adapter (docs/LMSTUDIO.md)"), 0, None, False)
        try:
            obs = self._lmstudio_observe()
        except Exception as e:
            return [], None, f"LM Studio catalog observation failed: {e}", 0, None, False
        if obs is None:
            return [], None, "LM Studio is not configured on this wrapper", 0, None, False
        if obs.store:
            keep = [r for r in obs.store if lmstudio.non_consumable_reason(r) is None]
            return keep, obs.catalog_source or "cli", None, len(obs.store) - len(keep), \
                None, False
        if obs.errors:
            return [], None, "; ".join(obs.errors), 0, None, False
        if not obs.probed:
            return ([], None, ("LM Studio was not probed: its supervisor is not "
                               "running, and discovery does not start it"),
                    0, None, False)
        return [], "cli", None, 0, None, False        # an empty store is a real answer

    def _configured_catalog(self, backend: Backend, error: str | None = None,
                            endpoint: str | None = None,
                            latency_s: float | None = None) -> BackendCatalog:
        """Declared routes for a backend with no live answer: provenance, not fact."""
        models = tuple(DiscoveredModel(backend=backend.name, namespace=backend.namespace,
                                       native_id=m, provenance=CONFIGURED,
                                       source="configured")
                       for m in backend.models)
        return BackendCatalog(backend=backend.name, namespace=backend.namespace,
                              mode=backend.discovery, provenance=CONFIGURED,
                              models=models, source="configured", error=error,
                              endpoint=endpoint, latency_s=latency_s)

    def _record(self, catalog: BackendCatalog, refresh: bool) -> None:
        """Backend, endpoint, latency and error: the failure log discovery owes."""
        if self._log is None:
            return
        self._log.write({"ts": time.time(), "event": "discovery",
                         "backend": catalog.backend, "mode": catalog.mode,
                         "source": catalog.source, "provenance": catalog.provenance,
                         "endpoint": catalog.endpoint, "count": len(catalog.models),
                         "excluded": catalog.excluded, "latency_s": catalog.latency_s,
                         "error": catalog.error, "requested_refresh": refresh})


# --- the resolver -----------------------------------------------------------

@dataclass(frozen=True)
class Resolution:
    """Where one requested model goes. Produced by ModelIndex, consumed by the proxy."""
    backend: Backend
    requested: str | None
    native_id: str | None
    matched: str

    @property
    def model_for_backend(self) -> str | None:
        """The ID to reason about locally (residency, admission): the native one."""
        return self.native_id if self.native_id is not None else self.requested

    @property
    def translation(self) -> str | None:
        """The ID to put on the wire when it differs from what was asked, else None.

        This is the whole of the wrapper's payload editing: namespacing forces it,
        and nothing else may grow here.
        """
        if self.native_id and self.native_id != self.requested:
            return self.native_id
        return None


class ModelIndex:
    """The live index and the resolver, in one object.

    The consumer list and the request path read the same entries, which is what
    makes "a model returned by wrapper discovery must resolve back to the same
    backend and native ID" a property of the code rather than a hope.
    """

    def __init__(self, entries: dict[str, DiscoveredModel],
                 catalogs: dict[str, BackendCatalog], aliases: dict[str, str],
                 namespaces: dict[str, str], backends: dict[str, Backend],
                 ttl_s: float, default_backend: Backend,
                 cache_warning: str | None = None,
                 cache_path: str | None = None,
                 cache_persist: bool = True):
        self.entries = entries
        self.catalogs = catalogs
        self.aliases = aliases
        self.namespaces = namespaces
        self.backends = backends
        self.ttl_s = ttl_s
        self.default_backend = default_backend
        self.cache_warning = cache_warning
        self.cache_path = cache_path
        self.cache_persist = cache_persist

    # -- helpers
    def _hint(self) -> str:
        return (f"; this wrapper's namespaces are {sorted(self.namespaces)} and "
                "GET /v1/models lists what is addressable right now")

    def _native_matches(self, model: str) -> list[str]:
        """Backends whose own catalog lists this exact native ID."""
        return sorted({m.backend for m in self.entries.values() if m.native_id == model})

    def _require_known(self, backend: Backend, wanted: str) -> None:
        """Refuse a namespaced ID a live catalog positively does not contain.

        Only positive evidence refuses: when the last probe failed, or the rows
        are declared config, absence means "we do not know" and the request goes
        through for the backend to answer. That keeps a five-second-old cache from
        refusing a model somebody downloaded a second ago.
        """
        if wanted in self.entries:
            return
        catalog = self.catalogs.get(backend.name)
        if catalog is None or not catalog.knows:
            return
        detail = f"{len(catalog.models)} models"
        if catalog.source:
            detail += f" from {catalog.source}"
        raise ModelError(f"model {wanted!r} is not in backend {backend.name!r}'s "
                         f"{catalog.provenance} catalog ({detail})"
                         "; it may have been deleted, renamed, or excluded as a "
                         f"non-model artifact{self._hint()}")

    # -- resolution
    def resolve(self, model: str | None) -> Resolution:
        """Public ID -> (backend, native ID). Raises ModelError, never falls through.

        Order matters and is total: an explicit alias is the operator's declared
        route, a known namespace is the client's own words, an exact native ID from
        a backend's catalog is evidence. Anything else that *looks* namespaced is
        an error rather than a coin flip onto the default backend.
        """
        if not model:
            return Resolution(self.default_backend, None, None, "absent")
        owner = self.aliases.get(model)
        if owner is not None:
            return Resolution(self.backends[owner], model, model, "alias")
        split = split_public_id(model, self.namespaces)
        if split is not None:
            namespace, native = split
            backend = self.backends[self.namespaces[namespace]]
            self._require_known(backend, model)
            return Resolution(backend, model, native, "namespaced")
        if namespace_of(model) is not None:
            return self._resolve_native(model)
        return Resolution(self.default_backend, model, model, "default")

    def _resolve_native(self, model: str) -> Resolution:
        """A slash-bearing name that is not one of our namespaces.

        It may be a backend's own native ID sent without its prefix -- which is
        evidence, not a guess -- or a namespace that does not exist, which must
        fail rather than land on the default backend and blame the wrong service.
        """
        matches = self._native_matches(model)
        if not matches:
            raise ModelError(f"model {model!r} names an unknown namespace "
                             f"{namespace_of(model)!r}{self._hint()}")
        if len(matches) > 1:
            wanted = ", ".join(public_id(self.backends[n].namespace, model)
                               for n in matches)
            raise ModelError(f"model {model!r} is a native ID on {len(matches)} "
                             f"backends {matches}, so it is ambiguous; ask for it by "
                             f"public ID ({wanted}) or declare it in one backend's "
                             "models")
        backend = self.backends[matches[0]]
        return Resolution(backend, model, model, "native")

    def resolve_pinned(self, backend: Backend, model: str | None) -> Resolution:
        """The `/b/<name>/` path: the pin decides the backend, not the model field.

        A namespace that agrees with the pin is redundant and stripped; one that
        names a *different* backend is refused instead of forwarding an ID this
        backend cannot know, which would turn a client mistake into a backend 404.
        """
        if not model:
            return Resolution(backend, None, None, "pinned")
        split = split_public_id(model, self.namespaces)
        if split is None:
            return Resolution(backend, model, model, "pinned")
        namespace, native = split
        if namespace != backend.namespace:
            raise ModelRouteError(f"the path pins backend {backend.name!r} but model "
                                  f"{model!r} names namespace {namespace!r}, which "
                                  f"belongs to backend {self.namespaces[namespace]!r}; "
                                  "pick one")
        self._require_known(backend, model)
        return Resolution(backend, model, native, "pinned")


# --- the consumer response --------------------------------------------------

def consumer_model_list(index: ModelIndex) -> dict:
    """The consolidated OpenAI-style list consumers choose from.

    Three fields, because that is what the shape has room for: `id` is the public
    namespaced ID, `owned_by` is the backend namespace -- a statement about which
    backend owns the ID, not about who published the weights. The backend's own
    record stays in the wrapper: it holds paths and engine details, and copying
    it in would make the wrapper the authority on facts it only observed. Richer
    truth, including residency and provenance, is on /wrap/models.
    """
    data, seen = [], set()
    for record in sorted(index.entries.values(), key=lambda m: m.public_id):
        if record.public_id in seen:
            continue
        seen.add(record.public_id)
        data.append({"id": record.public_id, "object": "model",
                     "owned_by": record.namespace})
    return {"object": "list", "data": data}


def report(index: ModelIndex) -> dict:
    """Per-backend discovery provenance for /wrap/models (the management half).

    Consumer /v1/models stays standard OpenAI: strict clients reject unknown
    top-level fields, so partial-failure reporting lives here and in the metrics
    log instead. `refresh=1` is a management affordance for the same reason.
    """
    now = time.time()
    rows = []
    for name in sorted(index.catalogs):
        c = index.catalogs[name]
        rows.append({"backend": name, "namespace": c.namespace, "mode": c.mode,
                     "provenance": c.provenance, "source": c.source,
                     "endpoint": c.endpoint, "count": len(c.models),
                     "excluded": c.excluded, "cache": c.cache,
                     "age_s": c.age_s(now), "latency_s": c.latency_s,
                     "probes": c.probes, "error": c.error,
                     "started_for_discovery": c.started_for_discovery})
    return {"ttl_s": index.ttl_s, "models": len(index.entries), "backends": rows,
            "cache_persist": index.cache_persist,
            "cache_path": index.cache_path,
            "cache_warning": index.cache_warning}


# --- the one allowed payload edit -------------------------------------------

_DECODER = json.JSONDecoder()
_WHITESPACE = " \t\n\r"


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WHITESPACE:
        i += 1
    return i


def _top_level_model_span(text: str) -> tuple[int, int] | None:
    """Offsets of the top-level ``"model"`` string value in a JSON body, or None.

    Splicing the one value is why "every other inference field is unchanged" can
    be asserted byte-for-byte instead of "we re-serialised it, trust us": parsing
    and dumping a body rewrites whitespace, escapes and key order in a payload
    this wrapper has no business touching. Values are skipped with the stdlib
    decoder, so a nested ``model`` key inside ``tools`` cannot be mistaken for
    the routing field.

    The *last* top-level occurrence wins, because that is what `json.loads` -- and
    therefore the backend's own parser -- uses when a body repeats a key. Splicing
    the first would rewrite a field the router ignores while leaving the one that
    decides the route untouched, which routes the request by a value nobody reads.
    """
    i = _skip_ws(text, 0)
    if i >= len(text) or text[i] != "{":
        return None
    i += 1
    found: tuple[int, int] | None = None
    while True:
        i = _skip_ws(text, i)
        if i >= len(text):
            return None                       # truncated: refuse to guess
        if text[i] == "}":
            return found
        if text[i] != '"':
            return None                       # unquoted key: not JSON we understand
        try:
            key, i = _DECODER.raw_decode(text, i)
            i = _skip_ws(text, i)
            if i >= len(text) or text[i] != ":":
                return None
            start = _skip_ws(text, i + 1)
            value, end = _DECODER.raw_decode(text, start)
        except ValueError:
            return None
        if key == "model":
            # A non-string routing field is not ours to name, and a later `model`
            # key supersedes this one.
            found = (start, end) if isinstance(value, str) else None
        i = _skip_ws(text, end)
        if i >= len(text):
            return None
        if text[i] == "}":
            return found
        if text[i] != ",":
            return None
        i += 1


def translate_model_id(body: bytes, native_id: str) -> bytes | None:
    """Rewrite only the top-level `model` field. None when the body cannot be spliced.

    None is a hard stop for the caller: forwarding a namespaced ID to a backend
    that only knows the native one would fail somewhere worse-explained, and
    re-serialising the whole body would rewrite fields the wrapper does not own.
    """
    if not body:
        return None
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return None
    prefix = ""
    if text.startswith("\ufeff"):
        # json.loads tolerates a byte-order mark, so refusing to route for it
        # would fail an ordinary request over a byte no parser cares about. Keep
        # the byte where it is; scan past it.
        prefix, text = text[0], text[1:]
    span = _top_level_model_span(text)
    if span is None:
        return None
    return (prefix + text[:span[0]] + json.dumps(native_id)
            + text[span[1]:]).encode("utf-8")


# --- advisories -------------------------------------------------------------

def validate(cfg: Config) -> list[str]:
    """Discovery advisories for check-config. Hard rules live in load_config.

    These are consequences an operator can only see at request time: what an
    excluded or demanded-live backend means for the clients pointing at it.
    """
    out: list[str] = []
    for b in cfg.backends:
        if b.discovery == "off" and b.default:
            out.append(f"backend {b.name!r} is default = true with discovery = "
                       '"off": it answers requests but never appears in GET '
                       "/v1/models, so clients must already know its model names")
        if b.discovery == "api" and not b.models:
            out.append(f"backend {b.name!r} uses discovery = \"api\" and declares no "
                       "models: while its model-list endpoint is down, no model of "
                       "this backend is discoverable at all (that is the honest "
                       'answer, but discovery = "auto" also keeps the declared '
                       "routes visible)")
    if cfg.discovery.ttl_s < 0.5:
        out.append(f"discovery.ttl_s = {cfg.discovery.ttl_s} is below half a "
                   "second: every consumer poll probes every backend again, which "
                   "is the storm the cache exists to prevent")
    return out
