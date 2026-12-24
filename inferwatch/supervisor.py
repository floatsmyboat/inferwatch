"""Builds and rebuilds the collector set from the `sources` table.

Editing sources or intervals in the settings screen calls `request_reload()`,
which tears the collector tasks down and rebuilds them without restarting the
process, so the dashboard and its open SSE streams stay up.  Settings marked
`restart=True` in the config spec (the bind address and port) genuinely need a
new process, and the API reports that back to the UI rather than pretending.

SCOPE NOTE -- one Ollama source, many vLLM sources
--------------------------------------------------
vLLM rows are keyed by source throughout (`vllm_samples.source` and friends),
so any number of vLLM instances can be monitored side by side.

The Ollama tables (`requests`, `events`, `ps_samples`) are NOT source-
partitioned, so exactly one Ollama source may be enabled at a time.  Enabling a
second is rejected with an explanation instead of silently blending two
instances' requests into one set of numbers.  Partitioning those tables is a
schema change worth doing deliberately, not as a side effect.
"""

from __future__ import annotations

import asyncio
import logging

from . import parse_proxy
from .collect import Correlator, GpuPoller, Maintainer, PsPoller
from .exllama import ExllamaCorrelator, ExllamaPoller
from .basalt import BasaltPoller
from .maya import MayaPoller
from .strata import StrataPoller
from .images import ImagesPoller, SwarmLogCollector
from .ninfer import NinferCorrelator, NinferPoller
from .models import ModelIndex
from .readers import build_reader
from .vllm import VllmCollector

log = logging.getLogger("inferwatch.supervisor")


class SourceRuntime:
    """A running source: its collectors and whatever state the UI wants to see."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.tasks: list[asyncio.Task] = []
        self.reader = None
        self.corr: Correlator | None = None
        self.vllm: VllmCollector | None = None
        self.ps: PsPoller | None = None
        self.images: ImagesPoller | None = None
        self.swarm_log: SwarmLogCollector | None = None
        # A vLLM source can have a second reader on the proxy in front of it.
        self.proxy_reader = None
        self.ninfer: NinferPoller | None = None
        self.ninfer_corr: NinferCorrelator | None = None
        self.exllama: ExllamaPoller | None = None
        self.exllama_corr: ExllamaCorrelator | None = None
        self.strata: StrataPoller | None = None

    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def kind(self) -> str:
        return self.spec["kind"]

    def status(self) -> dict:
        d = {"name": self.name, "kind": self.kind, "enabled": self.spec.get("enabled", True)}
        if self.reader is not None:
            d["reader"] = self.reader.describe()
            d["lines_read"] = self.reader.lines
        if self.proxy_reader is not None:
            d["proxy_reader"] = self.proxy_reader.describe()
            d["proxy_lines_read"] = self.proxy_reader.lines
        if self.ninfer_corr is not None:
            d["inflight"] = self.ninfer_corr.inflight
            d["stats"] = dict(self.ninfer_corr.stats)
            d["model"] = self.ninfer_corr.model
        if self.ninfer is not None:
            d["reachable"] = self.ninfer.reachable
            d["gpu_indices"] = self.ninfer.gpu_indices
        if self.exllama_corr is not None:
            d["inflight"] = self.exllama_corr.inflight
            d["stats"] = dict(self.exllama_corr.stats)
            d["model"] = self.exllama_corr.model
        if self.exllama is not None:
            d["reachable"] = self.exllama.reachable
            d["gpu_indices"] = self.exllama.gpu_indices
        if self.strata is not None:
            d["reachable"] = self.strata.reachable
            d["is_strata"] = self.strata.is_strata
            d["error"] = self.strata.error
            d["model"] = self.strata.model
            d["stats"] = dict(self.strata.stats)
            d["gpu_indices"] = self.strata.gpu_indices
        if self.corr is not None:
            d["inflight"] = self.corr.inflight
            d["stats"] = dict(self.corr.stats)
            # The most recent prompt-cache reading, so /api/status can say
            # whether the gauge is arriving at all.
            d["cache"] = self.corr.last_cache
        if self.ps is not None:
            # Held on the runtime rather than left a local, so /api/status can
            # say when /api/ps was last read and whether it is answering --
            # otherwise this was the one collector with no visibility.
            last = self.ps.last or {}
            d["ps"] = {"ts": last.get("ts"), "url": self.ps.base_url,
                       "loaded_count": len(last.get("models") or []),
                       "models": [m.get("name") for m in (last.get("models") or [])]}
            d["gpu_indices"] = self.ps.gpu_indices
            d["gpu_source"] = self.ps.gpu_source
            d["gpu_ts"] = self.ps.gpu_ts
        if self.images is not None:
            d["url"] = self.images.url
            d["polls"] = self.images.polls
            d["consecutive_errors"] = self.images.errors
            d["backends"] = [
                {k: b.get(k) for k in ("backend", "url", "status", "queue_pending",
                                       "gpu_indices", "gpu_source", "version")}
                for b in (self.images.last or {}).get("backends", [])]
        if self.swarm_log is not None:
            d["backend_ports"] = dict(self.swarm_log.backend_ports)
            d["swarm_version"] = self.swarm_log.version
            d["stats"] = dict(self.swarm_log.stats)
        if self.vllm is not None:
            d["url"] = self.vllm.url
            d["scrapes"] = self.vllm.scrapes
            d["consecutive_errors"] = self.vllm.errors
            d["last"] = {k: v for k, v in (self.vllm.last or {}).items()
                         if k in ("ts", "model")}
        return d


class Supervisor:
    def __init__(self, store, config, hub):
        self.store = store
        self.config = config
        self.hub = hub
        self.runtimes: dict[str, SourceRuntime] = {}
        self.gpu: GpuPoller | None = None
        self.maintainer: Maintainer | None = None
        self._shared: list[asyncio.Task] = []
        self._reload = asyncio.Event()
        self._stopping = False

    # -- lifecycle -------------------------------------------------------

    def request_reload(self) -> None:
        """Ask the loop to rebuild collectors (safe from any thread/context)."""
        self._reload.set()

    async def run(self) -> None:
        await self._start_shared()
        await self._reconcile()
        try:
            while not self._stopping:
                await self._reload.wait()
                self._reload.clear()
                if self._stopping:
                    break
                log.info("configuration changed; rebuilding collectors")
                await self._reconcile()
        except asyncio.CancelledError:
            await self.stop()
            raise

    async def stop(self) -> None:
        self._stopping = True
        for rt in list(self.runtimes.values()):
            await self._stop_runtime(rt)
        for t in self._shared:
            t.cancel()
        if self._shared:
            await asyncio.gather(*self._shared, return_exceptions=True)
        self._shared.clear()

    # -- shared collectors ----------------------------------------------

    async def _start_shared(self) -> None:
        # nvidia-smi is host-wide, not per-source, so it runs once.
        self.gpu = GpuPoller(self.store,
                             interval_getter=lambda: self.config.get(
                                 "collection.poll_interval_s"),
                             on_live=self.hub.publish)
        self.maintainer = Maintainer(
            self.store,
            raw_retention_getter=lambda: self.config.get("retention.raw_days"),
            sample_retention_getter=lambda: self.config.get("retention.sample_days"),
            interval_getter=lambda: self.config.get("collection.rollup_interval_s"),
            rollup_1m_retention_getter=lambda: self.config.get("retention.rollup_1m_days"),
            rollup_1h_retention_getter=lambda: self.config.get("retention.rollup_1h_days"))
        self._shared = [
            asyncio.create_task(self.gpu.run(), name="gpu-poller"),
            asyncio.create_task(self.maintainer.run(), name="maintainer"),
        ]

    # -- reconciliation --------------------------------------------------

    def desired(self) -> list[dict]:
        """Enabled sources, with the one-Ollama rule applied."""
        out, seen_ollama = [], False
        for s in self.store.list_sources():
            if not s.get("enabled"):
                continue
            if s["kind"] == "ollama":
                if seen_ollama:
                    log.warning("source %r ignored: only one Ollama source may be "
                                "enabled at a time (its tables are not "
                                "source-partitioned)", s["name"])
                    continue
                seen_ollama = True
            out.append(s)
        return out

    async def _reconcile(self) -> None:
        desired = {s["name"]: s for s in self.desired()}

        for name in list(self.runtimes):
            rt = self.runtimes[name]
            want = desired.get(name)
            # Restart on any definition change; comparing the whole spec is
            # cheaper than reasoning about which fields matter.
            if want is None or want.get("config") != rt.spec.get("config") \
                    or want.get("kind") != rt.kind:
                await self._stop_runtime(rt)
                self.runtimes.pop(name, None)

        for name, spec in desired.items():
            if name not in self.runtimes:
                try:
                    self.runtimes[name] = await self._start_runtime(spec)
                except Exception:
                    log.exception("failed to start source %r", name)

    async def _start_runtime(self, spec: dict) -> SourceRuntime:
        rt = SourceRuntime(spec)
        cfg = spec.get("config") or {}
        if spec["kind"] == "ollama":
            models_dir = cfg.get("models_dir") or None
            index = ModelIndex(models_dir)
            rt.corr = Correlator(on_request=self.store.insert_request,
                                 on_event=self.store.insert_event,
                                 on_live=self.hub.publish,
                                 on_cache=self.store.insert_cache_sample,
                                 model_index=index)
            rt.reader = build_reader(self.store, spec["name"], cfg,
                                     backfill=self.config.get("collection.backfill"))
            corr, store = rt.corr, self.store

            def on_line(ts, msg, corr=corr):
                corr.feed(ts, msg)

            def on_flush(now, corr=corr, store=store):
                corr.tick(now)
                store.commit()

            rt.ps = PsPoller(self.store, rt.corr,
                             cfg.get("url") or "http://127.0.0.1:11434",
                             interval_getter=lambda: self.config.get(
                                 "collection.poll_interval_s"),
                             on_live=self.hub.publish,
                             # Only meaningful for a journald source; the file
                             # and docker readers have no unit to attribute by,
                             # and resolve() falls through to the other methods.
                             unit=cfg.get("unit") or "")
            rt.tasks = [
                asyncio.create_task(rt.reader.run(on_line, on_flush),
                                    name=f"reader:{spec['name']}"),
                asyncio.create_task(rt.ps.run(), name=f"ps:{spec['name']}"),
            ]
            log.info("source %r started (%s)", spec["name"], rt.reader.describe())
        elif spec["kind"] == "swarmui":
            store = self.store
            name = spec["name"]
            if (cfg.get("reader") or "journald") != "none":
                rt.swarm_log = SwarmLogCollector(
                    name, on_event=self.store.insert_image_event)

                def on_line(ts, msg, lc=rt.swarm_log):
                    lc.feed(ts, msg)

                def on_flush(now, store=store):
                    store.commit()
            else:
                def on_line(ts, msg):
                    return None

                def on_flush(now):
                    return None

            def resume_ts(store=store, name=name):
                """Where this source's own timeline left off.

                Its own events, not the ollama request table: resuming a
                SwarmUI source from another engine's newest row would skip
                whatever happened in between.
                """
                row = store.query(
                    "SELECT MAX(ts) t FROM image_events WHERE source = ?", (name,))
                return row[0]["t"] if row and row[0]["t"] else None

            rt.reader = build_reader(self.store, name, cfg,
                                     backfill=self.config.get("collection.backfill"),
                                     resume_ts=resume_ts)
            rt.images = ImagesPoller(
                self.store, name, cfg,
                interval_getter=lambda: self.config.get("collection.poll_interval_s"),
                on_live=self.hub.publish, log_collector=rt.swarm_log)
            rt.tasks = [
                asyncio.create_task(rt.reader.run(on_line, on_flush),
                                    name=f"reader:{name}"),
                asyncio.create_task(rt.images.run(), name=f"images:{name}"),
            ]
            log.info("source %r started (swarmui %s, %s)", name, rt.images.url,
                     rt.reader.describe())
        elif spec["kind"] == "vllm":
            rt.vllm = VllmCollector(
                self.store, spec["name"], cfg,
                interval_getter=lambda: self.config.get("collection.scrape_interval_s"),
                on_live=self.hub.publish)
            rt.tasks = [asyncio.create_task(rt.vllm.run(), name=f"vllm:{spec['name']}")]
            proxy_unit = (cfg.get("proxy_unit") or "").strip()
            if proxy_unit:
                # A second reader on the same source: the proxy's journal is the
                # only place a client address exists.  It resumes from its own
                # newest row rather than the vLLM tables, which are sampled on a
                # different clock entirely.
                name, store = spec["name"], self.store

                def resume_ts(store=store, name=name):
                    row = store.query("SELECT MAX(ts) t FROM vllm_client_requests"
                                      " WHERE source = ?", (name,))
                    return row[0]["t"] if row and row[0]["t"] else None

                rt.proxy_reader = build_reader(
                    self.store, f"{name}:proxy", {"reader": "journald", "unit": proxy_unit},
                    backfill=self.config.get("collection.backfill"),
                    resume_ts=resume_ts)

                def on_line(ts, msg, store=store, name=name):
                    got = parse_proxy.parse_req(msg)
                    if got:
                        store.insert_client_request({"ts": ts, "source": name, **got})

                def on_flush(now, store=store):
                    store.commit()

                rt.tasks.append(asyncio.create_task(
                    rt.proxy_reader.run(on_line, on_flush), name=f"proxy:{name}"))
            log.info("source %r started (vllm %s%s)", spec["name"], rt.vllm.url,
                     f", proxy journal {proxy_unit}" if proxy_unit else "")
        elif spec["kind"] == "ninfer":
            name, store = spec["name"], self.store
            rt.ninfer_corr = NinferCorrelator(
                name,
                on_request=self.store.insert_ninfer_request,
                on_sample=self.store.insert_ninfer_sample,
                on_event=self.store.insert_event,
                on_live=self.hub.publish)
            corr = rt.ninfer_corr

            def resume_ts(store=store, name=name):
                """Its own newest row: resuming from another engine's table
                would skip whatever NInfer did in between."""
                row = store.query("SELECT MAX(ts) t FROM ninfer_requests"
                                  " WHERE source = ?", (name,))
                return row[0]["t"] if row and row[0]["t"] else None

            rt.reader = build_reader(
                self.store, name,
                {"reader": "journald", "unit": cfg.get("unit") or "ninfer"},
                backfill=self.config.get("collection.backfill"),
                resume_ts=resume_ts)

            def on_line(ts, msg, corr=corr):
                corr.feed(ts, msg)

            def on_flush(now, corr=corr, store=store):
                corr.tick(now)
                store.commit()

            rt.ninfer = NinferPoller(
                self.store, name, cfg, corr,
                interval_getter=lambda: self.config.get("collection.poll_interval_s"),
                on_live=self.hub.publish)
            rt.tasks = [
                asyncio.create_task(rt.reader.run(on_line, on_flush),
                                    name=f"reader:{name}"),
                asyncio.create_task(rt.ninfer.run(), name=f"ninfer:{name}"),
            ]
            log.info("source %r started (ninfer %s, %s)", name, rt.ninfer.url,
                      rt.reader.describe())
        elif spec["kind"] == "exllama":
            name, store = spec["name"], self.store
            rt.exllama_corr = ExllamaCorrelator(
                name,
                on_request=self.store.insert_exllama_request,
                on_event=self.store.insert_event,
                on_live=self.hub.publish)
            corr = rt.exllama_corr

            def resume_ts(store=store, name=name):
                row = store.query("SELECT MAX(ts) t FROM exllama_requests"
                                  " WHERE source = ?", (name,))
                return row[0]["t"] if row and row[0]["t"] else None

            cfg = {**cfg, "reader": "file_dir"}
            rt.reader = build_reader(
                self.store, name, cfg,
                backfill=self.config.get("collection.backfill"),
                resume_ts=resume_ts)

            def on_line(ts, msg, corr=corr):
                corr.feed(ts, msg)

            def on_flush(now, corr=corr, store=store):
                corr.tick(now)
                store.commit()

            rt.exllama = ExllamaPoller(
                self.store, name, cfg, corr,
                interval_getter=lambda: self.config.get(
                    "collection.poll_interval_s"),
                on_live=self.hub.publish)
            rt.tasks = [
                asyncio.create_task(rt.reader.run(on_line, on_flush),
                                    name=f"reader:{name}"),
                asyncio.create_task(rt.exllama.run(), name=f"exllama:{name}"),
            ]
            proxy_unit = (cfg.get("proxy_unit") or "").strip()
            if proxy_unit:
                # tabbyAPI sees the proxy (loopback), not the caller, so its own
                # log carries no client address. The proxy's journal does: it
                # logs the caller on every request. Read it exactly the way the
                # vLLM source reads its proxy -- one row per REQ line into the
                # shared, source-keyed table.
                def proxy_resume_ts(store=store, name=name):
                    row = store.query("SELECT MAX(ts) t FROM vllm_client_requests"
                                      " WHERE source = ?", (name,))
                    return row[0]["t"] if row and row[0]["t"] else None

                rt.proxy_reader = build_reader(
                    self.store, f"{name}:proxy", {"reader": "journald", "unit": proxy_unit},
                    backfill=self.config.get("collection.backfill"),
                    resume_ts=proxy_resume_ts)

                def proxy_on_line(ts, msg, store=store, name=name):
                    got = parse_proxy.parse_req(msg)
                    if got:
                        store.insert_client_request({"ts": ts, "source": name, **got})

                def proxy_on_flush(now, store=store):
                    store.commit()

                rt.tasks.append(asyncio.create_task(
                    rt.proxy_reader.run(proxy_on_line, proxy_on_flush),
                    name=f"proxy:{name}"))
            log.info("source %r started (exllama %s, %s%s)", name, rt.exllama.url,
                     rt.reader.describe(),
                     f", proxy journal {proxy_unit}" if proxy_unit else "")
        elif spec["kind"] == "strata":
            # Nothing to read from a log: /metrics carries the finished requests
            # as well as the gauges, so one poller is the whole collector.
            name = spec["name"]
            rt.strata = StrataPoller(
                self.store, name, cfg,
                interval_getter=lambda: self.config.get("collection.poll_interval_s"),
                on_live=self.hub.publish, on_event=self.store.insert_event)
            rt.tasks = [asyncio.create_task(rt.strata.run(), name=f"strata:{name}")]
            log.info("source %r started (strata %s)", name, rt.strata.url)
        elif spec["kind"] == "maya":
            # Strata's poller with Maya's identity check and mappers; kept on
            # rt.strata so status reporting needs no second branch.
            name = spec["name"]
            rt.strata = MayaPoller(
                self.store, name, cfg,
                interval_getter=lambda: self.config.get("collection.poll_interval_s"),
                on_live=self.hub.publish, on_event=self.store.insert_event)
            rt.tasks = [asyncio.create_task(rt.strata.run(), name=f"maya:{name}")]
            log.info("source %r started (maya %s)", name, rt.strata.url)
        elif spec["kind"] == "basalt":
            # Strata's poller with Basalt's identity check and mappers; kept on
            # rt.strata like Maya's.
            name = spec["name"]
            rt.strata = BasaltPoller(
                self.store, name, cfg,
                interval_getter=lambda: self.config.get("collection.poll_interval_s"),
                on_live=self.hub.publish, on_event=self.store.insert_event)
            rt.tasks = [asyncio.create_task(rt.strata.run(), name=f"basalt:{name}")]
            log.info("source %r started (basalt %s)", name, rt.strata.url)
        else:
            raise ValueError(f"unknown source kind {spec['kind']!r}")
        return rt

    async def _stop_runtime(self, rt: SourceRuntime) -> None:
        for t in rt.tasks:
            t.cancel()
        if rt.tasks:
            await asyncio.gather(*rt.tasks, return_exceptions=True)
        rt.tasks.clear()
        log.info("source %r stopped", rt.name)

    # -- introspection ---------------------------------------------------

    def status(self) -> dict:
        return {
            "sources": [rt.status() for rt in self.runtimes.values()],
            "gpu_devices": len(self.gpu.last.get("gpus", [])) if self.gpu else 0,
            "ollama_source": next((rt.name for rt in self.runtimes.values()
                                   if rt.kind == "ollama"), None),
            "vllm_sources": [rt.name for rt in self.runtimes.values()
                             if rt.kind == "vllm"],
"image_sources": [rt.name for rt in self.runtimes.values()
                               if rt.kind == "swarmui"],
            "exllama_sources": [rt.name for rt in self.runtimes.values()
                                if rt.kind == "exllama"],
            "strata_sources": [rt.name for rt in self.runtimes.values()
                               if rt.kind == "strata"],
            "maya_sources": [rt.name for rt in self.runtimes.values()
                             if rt.kind == "maya"],
            "basalt_sources": [rt.name for rt in self.runtimes.values()
                               if rt.kind == "basalt"],
        }

    def image_runtimes(self) -> list[SourceRuntime]:
        return [rt for rt in self.runtimes.values() if rt.kind == "swarmui"]

    def ollama_runtime(self) -> SourceRuntime | None:
        return next((rt for rt in self.runtimes.values() if rt.kind == "ollama"), None)
