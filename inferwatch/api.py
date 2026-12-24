"""HTTP API + dashboard host.

The dashboard fetches ONE composite endpoint (/api/dashboard) per refresh
rather than one call per panel.  That is deliberate: every tile, chart and
table then describes the same time slice, so the numbers on screen always
agree with each other even while traffic is arriving.

/api/stream is a server-sent-event feed for the live row: per-request
completions, mid-generation token rates, and GPU samples.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.request

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from . import (basalt_metrics, exllama_metrics, image_metrics, maya_metrics,
               metrics, ninfer_metrics, strata_metrics, vllm_metrics)
from .config import (SOURCE_KINDS, ConfigError, merge_secrets, redact_sources,
                     resolve_secret, validate_source)

log = logging.getLogger("inferwatch.api")

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_SSE_QUEUE = 500


class LiveHub:
    """Fan-out for SSE subscribers.  Slow clients get dropped events, not backpressure."""

    def __init__(self):
        self.subscribers: set[asyncio.Queue] = set()
        self.recent: list[dict] = []

    def publish(self, event: dict) -> None:
        if event.get("type") in ("request", "gen"):
            self.recent.append(event)
            del self.recent[:-200]
        for q in list(self.subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    async def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=MAX_SSE_QUEUE)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subscribers.discard(q)


class AppState:
    """Shared handles the routes read from."""

    def __init__(self, store, hub: LiveHub, config=None, supervisor=None,
                 debug_enabled_getter=None, should_exit=None):
        self.store = store
        self.hub = hub
        self.config = config
        self.supervisor = supervisor
        self._debug_enabled_getter = debug_enabled_getter or (lambda: None)
        self._debug_cached = None
        self._debug_checked = 0.0
        # Long-lived SSE responses would otherwise hold uvicorn's graceful
        # shutdown open until systemd loses patience and SIGKILLs us, which
        # drops the un-committed journal cursor.  The stream loop polls this so
        # it can close itself the moment shutdown begins.
        self.should_exit = should_exit or (lambda: False)
        self.started = time.time()

    @property
    def debug_enabled(self):
        """Cached: shelling out to systemctl on every request would be silly."""
        now = time.time()
        if now - self._debug_checked > 60:
            self._debug_checked = now
            self._debug_cached = self._debug_enabled_getter()
        return self._debug_cached

    def ollama_corr(self):
        rt = self.supervisor.ollama_runtime() if self.supervisor else None
        return rt.corr if rt else None

    def ollama_gpus(self) -> dict:
        """Which GPUs the Ollama source holds, and how that was resolved.

        `indices` is None for "could not attribute" and [] for "attributed, and
        it holds none" -- the dashboard renders those differently, so they are
        never collapsed into one another.
        """
        rt = self.supervisor.ollama_runtime() if self.supervisor else None
        ps = getattr(rt, "ps", None) if rt else None
        if ps is None:
            return {"indices": None, "source": "unavailable", "ts": None}
        return {"indices": ps.gpu_indices, "source": ps.gpu_source,
                "ts": ps.gpu_ts}


def _window(window: str) -> tuple[float, float]:
    try:
        return metrics.bounds(window)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


MUTATING_METHODS = {"POST", "PUT", "DELETE", "PATCH"}
CSRF_HEADER = "x-inferwatch-request"


def create_app(state: AppState) -> FastAPI:
    app = FastAPI(title="inferwatch", docs_url="/api/docs", redoc_url=None)
    app.state.inferwatch = state

    @app.middleware("http")
    async def require_csrf_header(request: Request, call_next):
        """Block drive-by CSRF against the mutating endpoints.

        There is no authentication here by design -- this is a LAN tool, and
        anything reachable on the port can already call these routes
        directly. What this closes is a *different* attacker: a page loaded
        from the open internet by someone whose browser also has this LAN
        service reachable, which fires a blind cross-origin form submission
        or a `fetch(..., {mode: "no-cors"})` at it. Neither of those can set
        a custom header, so requiring one on every state-changing request is
        enough to stop that class of attack without adding real auth.
        """
        if (request.method in MUTATING_METHODS
                and request.url.path.startswith("/api/")
                and CSRF_HEADER not in request.headers):
            return JSONResponse(status_code=403,
                                content={"detail": "missing required header"})
        return await call_next(request)

    # ---------------------------------------------------------------- static

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(os.path.join(WEB_DIR, "index.html"))

    # ---------------------------------------------------------------- health

    @app.get("/api/health")
    async def health():
        st = state.store
        row = st.query("SELECT COUNT(*) n, MAX(ts) last FROM requests")[0]
        ev = st.query("SELECT MAX(ts) last FROM events")[0]
        sup = state.supervisor.status() if state.supervisor else {}
        corr = state.ollama_corr()
        db_bytes = 0
        for suffix in ("", "-wal", "-shm"):
            path = st.path + suffix
            if os.path.exists(path):
                db_bytes += os.path.getsize(path)
        return {
            "ok": True,
            "uptime_s": time.time() - state.started,
            "rows": row["n"],
            "last_request_ts": row["last"],
            "last_event_ts": ev["last"],
            "inflight": getattr(corr, "inflight", None),
            "correlator_stats": dict(getattr(corr, "stats", {}) or {}),
            # If OLLAMA_DEBUG is off, llama.cpp stops printing timing lines and
            # every token metric goes silently null.  Surface it loudly.
            "debug_logging": state.debug_enabled,
            "db_path": st.path,
            "db_bytes": db_bytes,
            "supervisor": sup,
            "lines_read": sum(s.get("lines_read") or 0 for s in sup.get("sources", [])),
        }

    @app.get("/api/status")
    async def status():
        return state.supervisor.status() if state.supervisor else {}

    # ------------------------------------------------------------- settings

    @app.get("/api/config")
    async def get_config():
        if not state.config:
            raise HTTPException(status_code=503, detail="configuration unavailable")
        return state.config.describe()

    @app.put("/api/config")
    async def put_config(values: dict = Body(...)):
        """Save a batch of settings.  All-or-nothing, so a typo in one field
        cannot leave a half-applied configuration behind."""
        if not state.config:
            raise HTTPException(status_code=503, detail="configuration unavailable")
        try:
            return state.config.set_many(values or {})
        except ConfigError as e:
            raise HTTPException(status_code=400, detail={"errors": e.errors}) from None

    @app.post("/api/config/reset")
    async def reset_config(body: dict = Body(...)):
        key = (body or {}).get("key")
        if not state.config:
            raise HTTPException(status_code=503, detail="configuration unavailable")
        try:
            state.config.reset(key)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown setting {key!r}") from None
        return {"reset": key, "value": state.config.get(key)}

    # -------------------------------------------------------------- sources

    @app.get("/api/sources")
    async def list_sources():
        # Redacted: there is no authentication on this API, so a secret served
        # here is readable by anything that can reach the port.
        return {"sources": redact_sources(state.store.list_sources()),
                "kinds": SOURCE_KINDS,
                "running": (state.supervisor.status() if state.supervisor else {})}

    @app.post("/api/sources")
    async def add_source(body: dict = Body(...)):
        kind = (body or {}).get("kind")
        name = (body or {}).get("name")
        cfg = (body or {}).get("config") or {}
        # A new source has nothing stored, so a mask sent here is a mistake
        # rather than "unchanged"; merge_secrets drops it.
        cfg = merge_secrets(kind, cfg, None)
        try:
            clean = validate_source(kind, name, cfg)
        except (ValueError, KeyError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        if any(s["name"] == name for s in state.store.list_sources()):
            raise HTTPException(status_code=409, detail=f"a source named {name!r} exists")
        sid = state.store.add_source(kind, name, clean,
                                    enabled=bool((body or {}).get("enabled", True)))
        _reload()
        return {"id": sid}

    @app.put("/api/sources/{source_id}")
    async def edit_source(source_id: int, body: dict = Body(...)):
        existing = next((s for s in state.store.list_sources() if s["id"] == source_id),
                        None)
        if existing is None:
            raise HTTPException(status_code=404, detail="no such source")
        cfg = body.get("config")
        if cfg is not None:
            # The client only ever saw the mask, so a round-trip must not
            # overwrite the real key with it.
            cfg = merge_secrets(existing["kind"], cfg, existing.get("config"))
            try:
                cfg = validate_source(existing["kind"], body.get("name")
                                      or existing["name"], cfg)
            except (ValueError, KeyError) as e:
                raise HTTPException(status_code=400, detail=str(e)) from None
        state.store.update_source(source_id, name=body.get("name"), config=cfg,
                                  enabled=body.get("enabled"))
        _reload()
        return {"ok": True}

    @app.get("/api/sources/{source_id}/data")
    async def source_data(source_id: int):
        """What a source has collected, so a purge can be confirmed against
        real numbers rather than asked in the abstract."""
        src = state.store.get_source(source_id)
        if src is None:
            raise HTTPException(status_code=404, detail="no such source")
        stats = state.store.source_data_stats(src["kind"], src["name"])
        return {"source": src["name"], "kind": src["kind"], **stats}

    @app.delete("/api/sources/{source_id}")
    async def remove_source(source_id: int, purge: bool = False):
        """Remove a source.  Its derived registry rows always go with it; its
        collected history only when `purge` is set, which the UI confirms
        first.  See Store.delete_source for why those differ."""
        removed = state.store.delete_source(source_id, purge=purge)
        _reload()
        return {"ok": True, "removed": removed}

    @app.post("/api/sources/probe")
    async def probe_source(body: dict = Body(...)):
        """Check a source definition before it is saved, so a typo shows up
        here rather than as silence in the charts."""
        kind = (body or {}).get("kind")
        cfg = (body or {}).get("config") or {}
        loop = asyncio.get_running_loop()
        # A probe describes UNSAVED config, so there is no stored secret to
        # merge; this drops a mask rather than dialling out with "***redacted***"
        # as the bearer token, which would fail in a confusing way.
        cfg = merge_secrets(kind, cfg, None)
        try:
            validate_source(kind, (body or {}).get("name") or "probe", cfg)
        except (ValueError, KeyError) as e:
            return {"ok": False, "detail": str(e)}
        return await loop.run_in_executor(None, _probe, kind, cfg)

    def _reload():
        if state.supervisor:
            state.supervisor.request_reload()

    # ----------------------------------------------------------------- vllm

    @app.get("/api/vllm/instances")
    async def vllm_instances():
        return {"instances": vllm_metrics.instances(state.store)}

    @app.get("/api/vllm/dashboard")
    async def vllm_dashboard(source: str | None = None, window: str = Query("1h"),
                             step: int | None = None):
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        inst = vllm_metrics.instances(st)
        if source is None:
            source = inst[0]["source"] if inst else None
        if source is None:
            return {"window": window, "start": start, "end": end, "instances": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No vLLM source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "instances": inst,
                "summary": vllm_metrics.summary(st, source, start, end),
                "timeseries": vllm_metrics.timeseries(st, source, start, end, step),
                "gpu": metrics.gpu_series(st, start, end, step),
                # From the proxy in front of vLLM, not from /metrics -- the
                # pane labels them as such.  `configured` separates "no proxy
                # set up" from "a proxy is set up and nobody called it".
                "clients": vllm_metrics.clients(st, source, start, end),
                "clients_configured": vllm_metrics.clients_available(st, source),
            }

        return await loop.run_in_executor(None, build)

    @app.get("/api/vllm/clients")
    async def vllm_clients(source: str, window: str = "1h"):
        """Per-client activity for one vLLM instance, read from its proxy."""
        start, end = _window(window)
        return {"clients": vllm_metrics.clients(state.store, source, start, end),
                "configured": vllm_metrics.clients_available(state.store, source)}

    @app.get("/api/vllm/summary")
    async def vllm_summary(source: str, window: str = "1h"):
        start, end = _window(window)
        return vllm_metrics.summary(state.store, source, start, end)

    @app.get("/api/vllm/timeseries")
    async def vllm_timeseries(source: str, window: str = "1h", step: int | None = None):
        start, end = _window(window)
        return vllm_metrics.timeseries(state.store, source, start, end, step)

    # --------------------------------------------------------------- images

    def _image_source(source: str | None) -> str | None:
        if source:
            return source
        known = image_metrics.sources(state.store)
        return known[0]["source"] if known else None

    # ------------------------------------------------------------- ninfer

    @app.get("/api/ninfer/instances")
    async def ninfer_instances():
        return {"instances": ninfer_metrics.instances(state.store)}

    @app.get("/api/ninfer/dashboard")
    async def ninfer_dashboard(source: str | None = None, window: str = Query("1h"),
                               step: int | None = None):
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        inst = ninfer_metrics.instances(st)
        if source is None:
            source = inst[0]["source"] if inst else None
        if source is None:
            return {"window": window, "start": start, "end": end, "instances": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No NInfer source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "instances": inst,
                "summary": ninfer_metrics.summary(st, source, start, end),
                "timeseries": ninfer_metrics.timeseries(st, source, start, end, step),
                "finish": ninfer_metrics.finish_reasons(st, source, start, end),
                "models": ninfer_metrics.by_model(st, source, start, end),
                "requests": ninfer_metrics.recent_requests(st, source, start, end, 100),
                "slowest": ninfer_metrics.slowest(st, source, start, end, "ttft_ms", 10),
                "gpu": metrics.gpu_series(st, start, end, step),
                # Sampled from the socket table, not from the log: NInfer
                # records no client address.  See ninfer_metrics.clients.
                "clients": ninfer_metrics.clients(st, source, start, end),
                "raw_complete": metrics.coverage(st, start)["complete"],
                "raw_from": metrics.coverage(st, start)["covers_from"],
            }

        return await loop.run_in_executor(None, build)

    @app.get("/api/ninfer/summary")
    async def ninfer_summary(source: str, window: str = "1h"):
        start, end = _window(window)
        return ninfer_metrics.summary(state.store, source, start, end)

    @app.get("/api/ninfer/timeseries")
    async def ninfer_timeseries(source: str, window: str = "1h",
                                step: int | None = None):
        start, end = _window(window)
        return ninfer_metrics.timeseries(state.store, source, start, end, step)

    @app.get("/api/ninfer/clients")
    async def ninfer_clients(source: str, window: str = "1h"):
        start, end = _window(window)
        return ninfer_metrics.clients(state.store, source, start, end)

    @app.get("/api/ninfer/requests")
    async def ninfer_requests(source: str, window: str = "1h", limit: int = 100):
        start, end = _window(window)
        return {"requests": ninfer_metrics.recent_requests(
            state.store, source, start, end, limit)}

    # ------------------------------------------------------------- exllama

    @app.get("/api/exllama/instances")
    async def exllama_instances():
        return {"instances": exllama_metrics.instances(state.store)}

    @app.get("/api/exllama/dashboard")
    async def exllama_dashboard(source: str | None = None, window: str = Query("1h"),
                                step: int | None = None):
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        inst = exllama_metrics.instances(st)
        if source is None:
            source = inst[0]["source"] if inst else None
        if source is None:
            return {"window": window, "start": start, "end": end, "instances": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No exllama source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "instances": inst,
                "summary": exllama_metrics.summary(st, source, start, end),
                "timeseries": exllama_metrics.timeseries(st, source, start, end, step),
                "cache": exllama_metrics.cache_usage(st, source, start, end),
                "cache_ts": exllama_metrics.cache_timeseries(
                    st, source, start, end, step),
                "finish": exllama_metrics.finish_reasons(st, source, start, end),
                "models": exllama_metrics.by_model(st, source, start, end),
                "requests": exllama_metrics.recent_requests(st, source, start, end, 100),
                "slowest": exllama_metrics.slowest(st, source, start, end, "ttft_ms", 10),
                "gpu": metrics.gpu_series(st, start, end, step),
                "clients": exllama_metrics.clients(st, source, start, end),
                "clients_configured": exllama_metrics.clients_available(st, source),
                "raw_complete": metrics.coverage(st, start)["complete"],
                "raw_from": metrics.coverage(st, start)["covers_from"],
            }

        return await loop.run_in_executor(None, build)

    @app.get("/api/exllama/summary")
    async def exllama_summary(source: str, window: str = "1h"):
        start, end = _window(window)
        return exllama_metrics.summary(state.store, source, start, end)

    @app.get("/api/exllama/timeseries")
    async def exllama_timeseries(source: str, window: str = "1h",
                                 step: int | None = None):
        start, end = _window(window)
        return exllama_metrics.timeseries(state.store, source, start, end, step)

    @app.get("/api/exllama/clients")
    async def exllama_clients(source: str, window: str = "1h"):
        start, end = _window(window)
        return {"clients": exllama_metrics.clients(state.store, source, start, end),
                "configured": exllama_metrics.clients_available(state.store, source)}

    @app.get("/api/exllama/requests")
    async def exllama_requests(source: str, window: str = "1h", limit: int = 100):
        start, end = _window(window)
        return {"requests": exllama_metrics.recent_requests(
            state.store, source, start, end, limit)}

    # -------------------------------------------------------------- strata

    @app.get("/api/strata/instances")
    async def strata_instances():
        return {"instances": strata_metrics.instances(state.store)}

    @app.get("/api/strata/dashboard")
    async def strata_dashboard(source: str | None = None, window: str = Query("1h"),
                               step: int | None = None):
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        inst = strata_metrics.instances(st)
        if source is None:
            source = inst[0]["source"] if inst else None
        if source is None:
            return {"window": window, "start": start, "end": end, "instances": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No Strata source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "instances": inst,
                "summary": strata_metrics.summary(st, source, start, end),
                "timeseries": strata_metrics.timeseries(st, source, start, end, step),
                "samples": strata_metrics.sample_timeseries(st, source, start, end, step),
                "live": strata_metrics.live(st, source, start, end),
                "finish": strata_metrics.finish_reasons(st, source, start, end),
                "models": strata_metrics.by_model(st, source, start, end),
                "requests": strata_metrics.recent_requests(st, source, start, end, 100),
                "slowest": strata_metrics.slowest(st, source, start, end, "ttft_ms", 10),
                "gpu": metrics.gpu_series(st, start, end, step),
                "raw_complete": metrics.coverage(st, start)["complete"],
                "raw_from": metrics.coverage(st, start)["covers_from"],
            }

        return await loop.run_in_executor(None, build)

    @app.get("/api/strata/summary")
    async def strata_summary(source: str, window: str = "1h"):
        start, end = _window(window)
        return strata_metrics.summary(state.store, source, start, end)

    @app.get("/api/strata/timeseries")
    async def strata_timeseries(source: str, window: str = "1h",
                                step: int | None = None):
        start, end = _window(window)
        return {"requests": strata_metrics.timeseries(state.store, source, start, end, step),
                "samples": strata_metrics.sample_timeseries(
                    state.store, source, start, end, step)}

    @app.get("/api/strata/requests")
    async def strata_requests(source: str, window: str = "1h", limit: int = 100):
        start, end = _window(window)
        return {"requests": strata_metrics.recent_requests(
            state.store, source, start, end, limit)}

    # ---------------------------------------------------------------- maya

    @app.get("/api/maya/dashboard")
    async def maya_dashboard(source: str | None = None, window: str = Query("1h"),
                             step: int | None = None):
        # Maya's rows are in the Strata tables, so this is the Strata
        # dashboard over Maya's sources, plus its tiers and concurrency split.
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        inst = strata_metrics.instances(st, "maya")
        if source is None:
            source = inst[0]["source"] if inst else None
        if source is None:
            return {"window": window, "start": start, "end": end, "instances": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No Maya source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "instances": inst,
                "summary": strata_metrics.summary(st, source, start, end),
                "timeseries": strata_metrics.timeseries(st, source, start, end, step),
                "samples": strata_metrics.sample_timeseries(st, source, start, end, step),
                "tiers": maya_metrics.tier_timeseries(st, source, start, end, step),
                "concurrency": maya_metrics.by_concurrency(st, source, start, end),
                "live": strata_metrics.live(st, source, start, end),
                "finish": strata_metrics.finish_reasons(st, source, start, end),
                "requests": strata_metrics.recent_requests(st, source, start, end, 100),
                "gpu": metrics.gpu_series(st, start, end, step),
                "raw_complete": metrics.coverage(st, start)["complete"],
                "raw_from": metrics.coverage(st, start)["covers_from"],
            }

        return await loop.run_in_executor(None, build)

    # -------------------------------------------------------------- basalt

    @app.get("/api/basalt/dashboard")
    async def basalt_dashboard(source: str | None = None, window: str = Query("1h"),
                               step: int | None = None):
        # Basalt's rows are in the Strata tables: the Strata dashboard over
        # Basalt's sources, Maya's concurrency split (the live rate is summed
        # over slots on both), and where the experts came from.
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        inst = strata_metrics.instances(st, "basalt")
        if source is None and inst:
            # Several sources can share the cards, one up at a time.
            source = next((i for i in inst if i["reachable"]), inst[0])["source"]
        if source is None:
            return {"window": window, "start": start, "end": end, "instances": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No Basalt source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "instances": inst,
                "summary": strata_metrics.summary(st, source, start, end),
                "timeseries": strata_metrics.timeseries(st, source, start, end, step),
                "samples": strata_metrics.sample_timeseries(st, source, start, end, step),
                "experts": basalt_metrics.expert_timeseries(st, source, start, end, step),
                "cluster": basalt_metrics.cluster(st, source, start, end, step),
                "concurrency": maya_metrics.by_concurrency(st, source, start, end),
                "live": strata_metrics.live(st, source, start, end),
                "finish": strata_metrics.finish_reasons(st, source, start, end),
                "requests": basalt_metrics.recent_requests(st, source, start, end, 100),
                "gpu": metrics.gpu_series(st, start, end, step),
                "raw_complete": metrics.coverage(st, start)["complete"],
                "raw_from": metrics.coverage(st, start)["covers_from"],
            }

        return await loop.run_in_executor(None, build)

    @app.get("/api/images/sources")
    async def image_sources():
        return {"sources": image_metrics.sources(state.store),
                "backends": image_metrics.backends(state.store),
                "running": (state.supervisor.status() if state.supervisor else {})}

    @app.get("/api/images/dashboard")
    async def images_dashboard(source: str | None = None, window: str = Query("24h"),
                               step: int | None = None):
        """Everything the Images tab needs, in one time slice."""
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        known = image_metrics.sources(st)
        source = _image_source(source)
        if source is None:
            return {"window": window, "start": start, "end": end, "sources": [],
                    "source": None, "summary": None, "timeseries": None,
                    "hint": "No SwarmUI/ComfyUI source configured. Add one in Settings."}

        def build():
            return {
                "window": window, "start": start, "end": end, "now": time.time(),
                "source": source, "sources": known,
                "summary": image_metrics.summary(st, source, start, end),
                "timeseries": image_metrics.timeseries(st, source, start, end, step),
                "models": image_metrics.by_model(st, source, start, end),
                "backends": image_metrics.backends(st, source),
                "generations": image_metrics.recent_generations(st, source, start, end, 60),
                "slowest": image_metrics.slowest(st, source, start, end, 10),
                "failures": image_metrics.failures(st, source, start, end, 30),
                "events": image_metrics.events(st, source, start, end, None, 40),
                "gpu": metrics.gpu_series(st, start, end, step),
                **image_metrics.coverage(st, start),
            }

        return await loop.run_in_executor(None, build)

    @app.get("/api/images/summary")
    async def images_summary(source: str | None = None, window: str = "24h"):
        start, end = _window(window)
        return image_metrics.summary(state.store, _image_source(source), start, end)

    @app.get("/api/images/timeseries")
    async def images_timeseries(source: str | None = None, window: str = "24h",
                                step: int | None = None):
        start, end = _window(window)
        return image_metrics.timeseries(state.store, _image_source(source),
                                        start, end, step)

    @app.get("/api/images/models")
    async def images_models(source: str | None = None, window: str = "24h"):
        start, end = _window(window)
        return {"models": image_metrics.by_model(state.store, _image_source(source),
                                                 start, end)}

    @app.get("/api/images/failures")
    async def images_failures(source: str | None = None, window: str = "24h",
                              limit: int = 50):
        start, end = _window(window)
        return image_metrics.failures(state.store, _image_source(source),
                                      start, end, limit)

    @app.get("/api/images/generations")
    async def images_generations(source: str | None = None, window: str = "24h",
                                 limit: int = 100):
        start, end = _window(window)
        return {"generations": image_metrics.recent_generations(
            state.store, _image_source(source), start, end, limit),
            **image_metrics.coverage(state.store, start)}

    # ------------------------------------------------------------- composite

    @app.get("/api/prefs")
    async def prefs():
        """Dashboard defaults, so the client honours the settings screen."""
        cfg = state.config
        if not cfg:
            return {"default_window": "1h", "refresh_s": 10.0, "include_health": False}
        return {"default_window": cfg.get("dashboard.default_window"),
                "refresh_s": cfg.get("dashboard.refresh_s"),
                "include_health": cfg.get("dashboard.include_health")}

    @app.get("/api/dashboard")
    async def dashboard(window: str = Query("1h"), model: str | None = None,
                        step: int | None = None, include_health: bool | None = None):
        start, end = _window(window)
        st = state.store
        loop = asyncio.get_running_loop()
        if include_health is None:
            include_health = bool(state.config.get("dashboard.include_health")) \
                if state.config else False

        raw_cov = metrics.coverage(st, start)
        # Read outside build(): it touches the live supervisor, not SQLite.
        gpu_owned = state.ollama_gpus()

        def build():
            return {
                "window": window,
                "start": start,
                "end": end,
                "now": time.time(),
                "summary": metrics.summary(st, start, end, model),
                "timeseries": metrics.timeseries(st, start, end, step, model),
                "concurrency": metrics.concurrency(st, start, end, model),
                "concurrency_series": metrics.concurrency_series(st, start, end,
                                                                 step, model),
                "models": metrics.by_model(st, start, end),
                "endpoints": metrics.by_endpoint(st, start, end),
                "clients": metrics.by_client(st, start, end),
                # Several tables below can only answer back to the oldest raw
                # row; the dashboard names the cutoff rather than implying a
                # full history.  One flag, because they share the one limit.
                "raw_complete": raw_cov["complete"],
                "raw_from": raw_cov["covers_from"],
                "statuses": metrics.status_breakdown(st, start, end),
                "errors": metrics.recent_errors(st, start, end, 25),
                "slowest": metrics.slowest(st, start, end, "ttft_ms", 10),
                "slowest_queue": metrics.slowest(st, start, end, "queue_ms", 10),
                "requests": metrics.recent_requests(st, start, end, 100, include_health),
                "include_health": include_health,
                "events": metrics.events(st, start, end, None, 40),
                "gpu": metrics.gpu_series(st, start, end, step),
                # Live attribution drives the tiles ("what does it hold NOW");
                # the window union drives the charts, which span time that the
                # instant cannot describe.  See metrics.gpu_window.
                "gpu_owned": gpu_owned,
                "gpu_owned_window": metrics.gpu_window(st, start, end),
                "cache": metrics.cache_summary(st, start, end),
                "cache_series": metrics.cache_series(st, start, end, step),
                "live": metrics.loaded_models(st),
                "model_names": metrics.model_names(st),
            }

        # SQLite reads are blocking; keep the event loop free for SSE.
        return await loop.run_in_executor(None, build)

    # -------------------------------------------------------------- granular

    @app.get("/api/summary")
    async def summary(window: str = "1h", model: str | None = None):
        start, end = _window(window)
        return metrics.summary(state.store, start, end, model)

    @app.get("/api/timeseries")
    async def timeseries(window: str = "1h", step: int | None = None,
                         model: str | None = None):
        start, end = _window(window)
        return metrics.timeseries(state.store, start, end, step, model)

    @app.get("/api/models")
    async def models(window: str = "1h"):
        start, end = _window(window)
        return metrics.by_model(state.store, start, end)

    @app.get("/api/errors")
    async def errors(window: str = "24h", limit: int = 100):
        start, end = _window(window)
        return metrics.recent_errors(state.store, start, end, limit)

    @app.get("/api/slowest")
    async def slowest(window: str = "1h", by: str = "ttft_ms", limit: int = 20):
        start, end = _window(window)
        try:
            return metrics.slowest(state.store, start, end, by, limit)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/api/requests")
    async def requests_(window: str = "1h", limit: int = 200,
                        include_health: bool = False):
        start, end = _window(window)
        return metrics.recent_requests(state.store, start, end, limit, include_health)

    @app.get("/api/events")
    async def events(window: str = "24h", kind: str | None = None, limit: int = 100):
        start, end = _window(window)
        return metrics.events(state.store, start, end, kind, limit)

    @app.get("/api/gpu")
    async def gpu(window: str = "1h", step: int | None = None):
        start, end = _window(window)
        return metrics.gpu_series(state.store, start, end, step)

    @app.get("/api/endpoints")
    async def endpoints(window: str = "1h"):
        """Traffic by endpoint and class.  Raw-only, like the other breakdowns."""
        start, end = _window(window)
        return {"window": window, "endpoints": metrics.by_endpoint(state.store, start, end),
                **metrics.coverage(state.store, start)}

    @app.get("/api/clients")
    async def clients(window: str = "1h", limit: int = 25):
        """Per-client detail: models requested, context sizes, tokens, TTFT."""
        start, end = _window(window)
        rows = metrics.by_client(state.store, start, end, limit)
        # Client identity lives only on raw rows, so the answer is complete only
        # back to the oldest surviving one.  Stated outright so a short list is
        # not read as "few clients called".
        return {"window": window, "start": start, "end": end, "clients": rows,
                **metrics.coverage(state.store, start)}

    @app.get("/api/concurrency")
    async def concurrency(window: str = "1h", step: int | None = None,
                          model: str | None = None):
        """How many requests were in flight at once, and how close to capacity."""
        start, end = _window(window)
        return {"summary": metrics.concurrency(state.store, start, end, model),
                "series": metrics.concurrency_series(state.store, start, end,
                                                     step, model)}

    @app.get("/api/cache")
    async def cache(window: str = "1h", step: int | None = None):
        """Ollama's prompt-cache occupancy: the one KV gauge it publishes."""
        start, end = _window(window)
        return {"summary": metrics.cache_summary(state.store, start, end),
                "series": metrics.cache_series(state.store, start, end, step),
                # Reported for context, not as the explanation: it reflects
                # whether OLLAMA_DEBUG is set on the unit, and ollama 0.32.x
                # logs these lines even when it is not.  Zero samples usually
                # means no cache updates ran, which `summary.note` says.
                "debug_logging": state.debug_enabled}

    @app.get("/api/ps")
    async def ps():
        return {**metrics.loaded_models(state.store),
                "gpu_owned": state.ollama_gpus()}

    # ------------------------------------------------------------------- SSE

    @app.get("/api/stream")
    async def stream(request: Request):
        q = await state.hub.subscribe()

        async def gen():
            try:
                # Prime the connection so the client renders immediately.
                yield _sse({"type": "hello", "ts": time.time(),
                            "recent": state.hub.recent[-40:],
                            "live": metrics.loaded_models(state.store)})
                idle = 0.0
                while True:
                    if state.should_exit() or await request.is_disconnected():
                        break
                    try:
                        # Short poll so shutdown is noticed promptly; the
                        # keepalive still only goes out every ~15s.
                        ev = await asyncio.wait_for(q.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        idle += 1.0
                        if idle >= 15.0:
                            idle = 0.0
                            yield ": keepalive\n\n"  # stops proxies idling us out
                        continue
                    idle = 0.0
                    yield _sse(ev)
            finally:
                state.hub.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        })

    @app.exception_handler(ValueError)
    async def _value_error(_request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


def _probe(kind: str, cfg: dict) -> dict:
    """Synchronously check that a source is actually reachable."""
    if kind == "vllm":
        from .vllm import ScrapeError, Snapshot, fetch, parse_prometheus
        url = (cfg.get("url") or "").rstrip("/")
        try:
            text = fetch(f"{url}/metrics", resolve_secret(cfg.get("api_key")),
                         timeout=6.0)
        except ScrapeError as e:
            return {"ok": False, "detail": f"could not read {url}/metrics: {e}"}
        snap = Snapshot(time.time(), parse_prometheus(text))
        if not snap.hist and not snap.counters:
            return {"ok": False, "detail": f"{url}/metrics responded but exposed no "
                                           "vllm: metrics -- is this a vLLM server?"}
        return {"ok": True, "detail": f"reachable; model {snap.model or 'unknown'}, "
                                      f"{len(snap.hist)} histograms, "
                                      f"{len(snap.counters)} counters"}
    if kind == "swarmui":
        from .images import FetchError, SwarmClient
        url = (cfg.get("url") or "").rstrip("/")
        notes = []
        try:
            sw = SwarmClient(url)
            st = sw.status()
            notes.append(f"SwarmUI reachable at {url}; "
                         f"backend status {(st.get('backend_status') or {}).get('status')}")
        except FetchError as e:
            return {"ok": False, "detail": f"could not reach {url}: {e}"}
        explicit = [u.strip() for u in (cfg.get("backends") or "").split(",") if u.strip()]
        if explicit:
            from .images import ComfyClient
            for u in explicit:
                try:
                    v = (ComfyClient(u).system_stats().get("system") or {})
                    notes.append(f"{u}: ComfyUI {v.get('comfyui_version')}")
                except FetchError as e:
                    return {"ok": False, "detail": f"backend {u} unreachable: {e}"}
        elif (cfg.get("reader") or "journald") == "none":
            return {"ok": False,
                    "detail": "reader 'none' needs explicit backend URLs, or no "
                              "generations will be collected"}
        else:
            notes.append("backend ports will be discovered from the log")
        return {"ok": True, "detail": "; ".join(notes)}
    if kind == "ollama":
        reader = cfg.get("reader") or "journald"
        notes = []
        if reader == "journald":
            try:
                out = subprocess.run(
                    ["journalctl", "-u", cfg.get("unit") or "ollama", "-n", "1",
                     "--no-pager", "-o", "cat"],
                    capture_output=True, text=True, timeout=8)
            except (subprocess.SubprocessError, OSError) as e:
                return {"ok": False, "detail": f"journalctl failed: {e}"}
            if out.returncode != 0:
                return {"ok": False, "detail": (out.stderr or "journalctl failed").strip()[:200]}
            if not out.stdout.strip():
                notes.append("unit found but its journal is empty")
        elif reader == "file":
            path = os.path.expanduser(cfg.get("path") or "")
            if not os.path.isfile(path):
                return {"ok": False, "detail": f"no such file: {path}"}
            if not os.access(path, os.R_OK):
                return {"ok": False, "detail": f"not readable: {path}"}
        elif reader == "docker":
            exe = shutil.which("docker") or shutil.which("podman")
            if not exe:
                return {"ok": False, "detail": "docker/podman not found on PATH"}
            try:
                out = subprocess.run([exe, "logs", "--tail", "1",
                                      cfg.get("container") or ""],
                                     capture_output=True, text=True, timeout=10)
            except (subprocess.SubprocessError, OSError) as e:
                return {"ok": False, "detail": f"{exe} logs failed: {e}"}
            if out.returncode != 0:
                return {"ok": False, "detail": (out.stderr or "container not found").strip()[:200]}

        url = (cfg.get("url") or "").rstrip("/")
        if url:
            try:
                with urllib.request.urlopen(url + "/api/version", timeout=5) as r:
                    ver = json.loads(r.read()).get("version")
                notes.append(f"ollama {ver} reachable at {url}")
            except Exception:
                notes.append(f"log source OK, but {url} did not answer /api/version")
        return {"ok": True, "detail": "; ".join(notes) or f"{reader} source looks readable"}
    if kind == "exllama":
        from .exllama import fetch_json
        url = (cfg.get("url") or "").rstrip("/")
        api_key = resolve_secret(cfg.get("api_key"))
        notes = []
        try:
            fetch_json(f"{url}/health", api_key)
            notes.append(f"reachable at {url}")
        except Exception as e:
            return {"ok": False, "detail": f"could not reach {url}/health: {e}"}
        try:
            got = fetch_json(f"{url}/v1/model", api_key)
            if isinstance(got, dict):
                notes.append(f"model {got.get('id') or got.get('model')}")
        except Exception:
            pass
        log_dir = cfg.get("log_dir") or ""
        if log_dir and not os.path.isdir(log_dir):
            return {"ok": False, "detail": f"log_dir does not exist: {log_dir}"}
        return {"ok": True, "detail": "; ".join(notes)}
    if kind == "basalt":
        from .strata import fetch_json
        url = (cfg.get("url") or "").rstrip("/")
        try:
            health = fetch_json(f"{url}/health", resolve_secret(cfg.get("api_key")))
        except Exception as e:
            return {"ok": False, "detail": f"could not reach {url}/health: {e} "
                                           "(Basalt may not be running; the source still polls)"}
        service = (health or {}).get("service")
        if service != "basalt":
            return {"ok": False,
                    "detail": f"{url} answers, but as {service!r} rather than Basalt "
                              "(a switcher may have another engine on this port)"}
        try:
            fetch_json(f"{url}/metrics", resolve_secret(cfg.get("api_key")))
        except Exception as e:
            return {"ok": False, "detail": f"Basalt at {url} answers /health, but /metrics "
                                           f"failed: {e} (an API key is needed when it was "
                                           "started with one)"}
        return {"ok": True, "detail": f"Basalt at {url}, model {health.get('model')}"}
    if kind == "maya":
        from .strata import fetch_json
        url = (cfg.get("url") or "").rstrip("/")
        api_key = resolve_secret(cfg.get("api_key"))
        try:
            status = fetch_json(f"{url}/v1/status", api_key)
        except Exception as e:
            return {"ok": False, "detail": f"could not reach {url}/v1/status: {e} "
                                           "(Maya may not be running; the source still polls)"}
        service = (status or {}).get("service")
        if service != "maya":
            return {"ok": False,
                    "detail": f"{url} answers, but as {service!r} rather than Maya "
                              "(a switcher may have another engine on this port)"}
        return {"ok": True, "detail": f"Maya at {url}, model {status.get('model')}"}
    if kind == "strata":
        from .strata import fetch_json
        url = (cfg.get("url") or "").rstrip("/")
        api_key = resolve_secret(cfg.get("api_key"))
        try:
            health = fetch_json(f"{url}/health", api_key)
        except Exception as e:
            return {"ok": False, "detail": f"could not reach {url}/health: {e}"}
        service = (health or {}).get("service")
        if service != "strata":
            return {"ok": False,
                    "detail": f"{url} answers, but as {service!r} rather than Strata "
                              "(a switcher may have another engine on this port)"}
        try:
            m = fetch_json(f"{url}/metrics", api_key)
        except Exception as e:
            return {"ok": False, "detail": f"Strata at {url}, but /metrics failed: {e}"}
        eng = (m or {}).get("engine") or {}
        return {"ok": True, "detail": f"Strata {eng.get('version') or '?'} at {url}, "
                                      f"model {eng.get('model') or health.get('model')}"}
    return {"ok": False, "detail": f"unknown source kind {kind!r}"}


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, default=_json_default)}\n\n"


def _json_default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)
