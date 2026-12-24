"""Basalt: Strata's poller with Basalt's identity and field mapping.

What is particular to Basalt and tested here: it is recognised by /health
saying service=basalt; a request's prompt_tokens is the whole prompt and the
prompt rate is over the part not reused; its TTFT is the server's own; the
SSD share and draft length are stored; live.slots.active is the requests
running and live.tok_s their sum; the cards' PCIe readings are summed; the
12-request ring has no "all" form, so a possible gap is counted instead of
re-fetched; and its rows share the Strata tables without showing up as
Strata or Maya instances.
"""

import os
import shutil
import sqlite3
import tempfile
import unittest

from inferwatch import basalt_metrics, maya_metrics, strata_metrics
from inferwatch.basalt import BasaltPoller, basalt_request_row, basalt_sample_row
from inferwatch.store import Store

T0 = 1_796_661_000.0

# Shapes from a live Basalt 0.7.1 server (Qwen4-35B-A3B NVFP4, two RTX 5060 Ti).
REQ = {"id": "r_0022", "path": "/v1/chat/completions", "slot": 2, "time": T0 + 45.5,
       "duration_s": 14.0, "finish": "stop", "prompt_tokens": 45449, "reused": 40869,
       "output_tokens": 1994, "prompt_ms": 901.9, "decode_tok_s": 152.2, "hit_rate": 0.999,
       "pcie_share": 0.06, "ssd_share": None, "drafts_offered": 1560,
       "drafts_accepted": 1036, "ttft_s": 0.93, "draft_len": 2.08}
ENGINE = {"model": "qwen4-35b-a3b-nvfp4", "max_context": 262144, "version": "0.7.1",
          "context": 262144, "spec": 8, "batch_slots": 4, "kv": "int8", "kv_resident": 0,
          "expert_slots": 9556, "expert_cache_mib": 11345, "vram_free_mib": 510,
          "arena_mib": 17969}
LIVE_IDLE = {"state": "idle", "load": None, "queued": 0,
             "slots": {"total": 4, "active": 0, "queue_depth": 0}, "queue": [],
             "prompt_tokens": None, "generated": None, "elapsed_s": None, "tok_s": None,
             "phase": None, "prefill_tok_s_mean": None}
LIVE_BUSY = {**LIVE_IDLE, "state": "generating", "queued": 1,
             "slots": {"total": 4, "active": 3, "queue_depth": 1},
             "prompt_tokens": 20000, "generated": 400, "tok_s": 171.0}
HW = {"cpu": 1.0, "ram_used": 47958204416, "ram_total": 67314208768,
      "gpus": [{"index": 0, "pcie_rx_mb": 0.5, "pcie_tx_mb": 0.25},
               {"index": 1, "pcie_rx_mb": 1.5, "pcie_tx_mb": None}]}
CONV = {"parked": 4, "bytes": 1068595512, "evictions": 3}
HEALTH = {"status": "ok", "max_context": 262144, "model": "qwen4-35b-a3b-nvfp4",
          "images": True, "api_key": True, "loaded": True, "service": "basalt"}
STATUS = {"service": "basalt", "model": "qwen4-35b-a3b-nvfp4", "engine": "0.7.1",
          "started": T0 - 600, "concurrency": {"serving": 4, "requested": 4}}


def metrics(requests, live=None):
    return {"engine": ENGINE, "live": live or LIVE_IDLE, "requests": requests,
            "hardware": HW, "conversation": CONV}


def req(i, **kw):
    return {**REQ, "id": f"r_{i:04d}", "time": T0 + i, **kw}


class FakePoller(BasaltPoller):
    def __init__(self, store, answers, source="basalt"):
        super().__init__(store, source, {"url": "http://127.0.0.1:8001"})
        self.answers = answers
        self.asked = []

    def probe(self):
        import inferwatch.basalt as mod
        real = mod.fetch_json

        def fake(url, api_key="", timeout=5.0):
            path = url.split("8001", 1)[1]
            self.asked.append(path)
            if path not in self.answers:
                raise OSError("404")
            return self.answers[path]
        mod.fetch_json = fake
        try:
            return super().probe()
        finally:
            mod.fetch_json = real


class TestMapping(unittest.TestCase):
    def test_the_prompt_rate_is_over_what_was_not_reused(self):
        r = basalt_request_row("basalt", "m", REQ)
        self.assertEqual(r["prompt_tokens"], 4580)
        self.assertEqual(r["cached_tokens"], 40869)
        self.assertEqual(r["prompt_tokens_total"], 45449)
        self.assertAlmostEqual(r["prefill_tps"], 4580 / 0.9019, places=3)

    def test_ttft_is_the_server_own_and_extras_are_kept(self):
        r = basalt_request_row("basalt", "m", REQ)
        self.assertAlmostEqual(r["ttft_ms"], 930.0)
        self.assertEqual(r["prefill_ms"], 901.9)
        self.assertEqual(r["decode_tps"], 152.2)
        self.assertEqual(r["expert_hit_rate"], 0.999)
        self.assertEqual(r["pcie_share"], 0.06)
        self.assertIsNone(r["ssd_share"])
        self.assertEqual(r["draft_len"], 2.08)
        self.assertAlmostEqual(r["draft_accept"], 1036 / 1560)

    def test_running_is_the_active_slots_and_pcie_sums_the_cards(self):
        s = basalt_sample_row("basalt", T0, metrics([], LIVE_BUSY))
        self.assertEqual(s["running"], 3)
        self.assertEqual(s["queued"], 1)                 # not counted twice with queue_depth
        self.assertEqual(s["decode_tps"], 171.0)         # already the sum over the three
        self.assertEqual(s["host_pcie_rx_mb"], 2.0)
        self.assertEqual(s["host_pcie_tx_mb"], 0.25)     # a card with no reading is left out
        self.assertEqual(s["conv_cache_parked"], 4)
        self.assertEqual(s["kv_max"], 262144)

    def test_an_idle_engine_runs_nothing_and_decodes_nothing(self):
        s = basalt_sample_row("basalt", T0, metrics([]))
        self.assertEqual(s["running"], 0)
        self.assertIsNone(s["decode_tps"])
        self.assertEqual(s["kv_tokens"], 0)


def cluster(n, epoch="7", state="generating", host1=None):
    """A two-machine /metrics after n decode steps (shape from a live 0.7.3)."""
    def node(host, cpu, gpu, us):
        return {"host": host, "health": "fresh", "ready": True, "cpu_rows": cpu * n,
                "gpu_rows": gpu * n, "batches": 10 * n, "round_trip_us": us * 10 * n,
                "tx_bytes": 1_000_000 * n, "rx_bytes": 4_000_000 * n, "failures": 0,
                "hardware": {"cpu": 8.5, "ram_used": 50, "ram_total": 100, "gpus": [
                    {"index": i, "name": "x", "util": 40 + 10 * host + i, "power": 60.5,
                     "temp": 55, "mem_used": 13, "mem_total": 16} for i in (0, 1)]}}
    nodes = [node(0, 10, 90, 400), {**node(1, 0, 300, 600), **(host1 or {})}]
    return {**metrics([REQ], {**LIVE_BUSY, "state": state}),
            "cluster": {"schema": 1, "epoch": epoch, "coordinator_host": 0, "nodes": nodes}}


class TestPolling(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = Store(os.path.join(self.dir, "t.db"))
        for kind in ("basalt", "strata", "maya"):
            self.store.add_source(kind, kind, {"url": "http://127.0.0.1:8001"})

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def answers(self, m):
        return {"/health": HEALTH, "/v1/status": STATUS, "/metrics": m}

    def count(self):
        return self.store.query("SELECT COUNT(*) n FROM strata_requests")[0]["n"]

    def test_basalt_is_recognised_by_health(self):
        p = FakePoller(self.store, self.answers(metrics([REQ])))
        got = p.probe()
        self.assertTrue(got["is_strata"])
        p.ingest(T0 + 60, got)
        inst = strata_metrics.instances(self.store, "basalt")
        self.assertEqual([i["source"] for i in inst], ["basalt"])
        self.assertEqual(inst[0]["model"], "qwen4-35b-a3b-nvfp4")
        self.assertEqual(inst[0]["version"], "0.7.1")
        self.assertEqual(inst[0]["slots"], 4)
        self.assertEqual(inst[0]["vision"], 1)
        row = self.store.query("SELECT ssd_share, draft_len FROM strata_requests")[0]
        self.assertIsNone(row["ssd_share"])
        self.assertEqual(row["draft_len"], 2.08)

    def test_strata_on_the_port_records_nothing(self):
        p = FakePoller(self.store, {"/health": {**HEALTH, "service": "strata"},
                                    "/metrics": metrics([REQ])})
        got = p.probe()
        self.assertFalse(got["is_strata"])
        self.assertIn("service='strata'", got["error"])
        p.ingest(T0 + 60, got)
        self.assertEqual(self.count(), 0)

    def test_basalt_sources_are_not_strata_or_maya_instances(self):
        p = FakePoller(self.store, self.answers(metrics([REQ])))
        p.ingest(T0 + 60, p.probe())
        self.assertEqual(strata_metrics.instances(self.store, "strata"), [])
        self.assertEqual(strata_metrics.instances(self.store, "maya"), [])

    def test_the_ring_is_not_double_counted(self):
        p = FakePoller(self.store, self.answers(metrics([REQ])))
        p.ingest(T0 + 60, p.probe())
        p.ingest(T0 + 70, p.probe())
        self.assertEqual(self.count(), 1)

    def test_a_full_ring_past_what_is_stored_is_counted_not_refetched(self):
        p = FakePoller(self.store, self.answers(metrics([req(i) for i in range(12)])))
        p.ingest(T0 + 60, p.probe())                     # first poll: nothing to compare with
        self.assertEqual(p.stats["ring_gaps"], 0)
        p.answers = self.answers(metrics([req(i) for i in range(20, 32)]))
        p.ingest(T0 + 70, p.probe())
        self.assertEqual(p.stats["ring_gaps"], 1)
        self.assertNotIn("/metrics?requests=all", p.asked)
        self.assertEqual(self.count(), 24)

    def test_concurrency_split_uses_the_summed_live_rate(self):
        one = {**LIVE_BUSY, "queued": 0, "slots": {"total": 4, "active": 1, "queue_depth": 0},
               "tok_s": 150.0}
        p = FakePoller(self.store, self.answers(metrics([], one)))
        p.ingest(T0 + 1, p.probe())
        p.answers = self.answers(metrics([], LIVE_BUSY))
        p.ingest(T0 + 2, p.probe())
        rows = maya_metrics.by_concurrency(self.store, "basalt", T0, T0 + 10)
        self.assertEqual([r["running"] for r in rows], [1, 3])
        self.assertEqual(rows[1]["agg"], 171.0)
        self.assertAlmostEqual(rows[1]["per_request"], 57.0)

    def test_expert_series_are_weighted_by_tokens(self):
        p = FakePoller(self.store, self.answers(metrics([
            req(1, output_tokens=900, ssd_share=0.10, pcie_share=0.2),
            req(2, output_tokens=100, ssd_share=0.0, pcie_share=0.0)])))
        p.ingest(T0 + 60, p.probe())
        e = basalt_metrics.expert_timeseries(self.store, "basalt", T0, T0 + 600, step=600)
        self.assertAlmostEqual(e["ssd_share"][0], 0.09)
        self.assertAlmostEqual(e["pcie_share"][0], 0.18)
        self.assertAlmostEqual(e["draft_len"][0], 2.08)
        recent = basalt_metrics.recent_requests(self.store, "basalt", T0, T0 + 600)
        self.assertEqual(len(recent), 2)
        self.assertIn("ssd_share", recent[0])


class TestApiKey(unittest.TestCase):
    def test_a_key_reference_is_resolved_from_the_environment(self):
        """The source help recommends ${VAR}; the Strata-family pollers sent it verbatim."""
        os.environ["IW_TEST_BASALT_KEY"] = "k-123"
        try:
            p = BasaltPoller(None, "b", {"url": "http://x:1", "api_key": "${IW_TEST_BASALT_KEY}"})
            self.assertEqual(p.api_key, "k-123")
            p = BasaltPoller(None, "b", {"url": "http://x:1", "api_key": "plain"})
            self.assertEqual(p.api_key, "plain")
        finally:
            del os.environ["IW_TEST_BASALT_KEY"]


class TestMigration(unittest.TestCase):
    def test_a_schema_14_database_gains_the_basalt_columns(self):
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "t.db")
            Store(path).db.close()
            db = sqlite3.connect(path)
            # Rebuild the table as schema 14 had it: every column but the two.
            old = [r[1] for r in db.execute("PRAGMA table_info(strata_requests)")
                   if r[1] not in ("ssd_share", "draft_len")]
            db.execute("ALTER TABLE strata_requests RENAME TO s15")
            db.execute(f"CREATE TABLE strata_requests AS SELECT {', '.join(old)} FROM s15")
            db.execute("DROP TABLE s15")
            db.execute("UPDATE meta SET value='14' WHERE key='schema_version'")
            db.commit()
            db.close()
            st = Store(path)
            cols = {r["name"] for r in st.query("PRAGMA table_info(strata_requests)")}
            self.assertIn("ssd_share", cols)
            self.assertIn("draft_len", cols)
            st.insert_strata_request(basalt_request_row("b", "m", REQ))
            st.commit()
            self.assertEqual(st.query("SELECT draft_len FROM strata_requests")[0]["draft_len"], 2.08)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestCluster(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = Store(os.path.join(self.dir, "t.db"))
        self.sid = self.store.add_source("basalt", "basalt", {"url": "http://127.0.0.1:8001"})

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def polls(self, *readings, machines="one, two"):
        p = FakePoller(self.store, {})
        p.machines = BasaltPoller(self.store, "basalt", {"machines": machines}).machines
        for i, m in enumerate(readings):
            p.answers = {"/health": HEALTH, "/v1/status": STATUS, "/metrics": m}
            p.ingest(T0 + 5 * i, p.probe())
        return basalt_metrics.cluster(self.store, "basalt", T0, T0 + 600, step=600)

    def test_each_machine_has_its_share_round_trip_and_traffic(self):
        c = self.polls(cluster(1), cluster(3))
        one, two = c["machines"]
        self.assertEqual([one["name"], two["name"]], ["one", "two"])
        self.assertEqual([one["coordinator"], two["coordinator"]], [True, False])
        self.assertAlmostEqual(one["gpu_share"], 0.9)
        self.assertAlmostEqual(two["gpu_share"], 1.0)
        self.assertAlmostEqual(c["gpu_share"], 780 / 800)
        self.assertAlmostEqual(one["round_trip_ms"], 0.4)
        self.assertAlmostEqual(two["series"]["round_trip_ms"][0], 0.6)
        self.assertAlmostEqual(two["series"]["net_mb_s"][0], 2.0)        # 10 MB in 5 s
        self.assertEqual([g["util"][0] for g in two["series"]["gpu_util"]], [50, 51])
        self.assertEqual(two["gpus"][1]["power"], 60.5)

    def test_a_reading_window_is_left_out_of_the_round_trip_only(self):
        c = self.polls(cluster(1, state="reading"), cluster(3))
        self.assertIsNone(c["machines"][0]["round_trip_ms"])
        self.assertAlmostEqual(c["machines"][0]["gpu_share"], 0.9)

    def test_a_restart_is_not_counted_as_work(self):
        c = self.polls(cluster(50), cluster(60, epoch="8"), cluster(61, epoch="8"))
        self.assertEqual(c["machines"][1]["gpu_rows"], 300)              # one step, not eleven

    def test_failures_and_a_lost_machine_show(self):
        c = self.polls(cluster(1), cluster(2, host1={"failures": 2, "health": "stale", "ready": False}))
        two = c["machines"][1]
        self.assertEqual((two["failures"], two["health"], two["ready"]), (2, "stale", False))

    def test_the_coordinators_own_cache_figures_are_not_kept(self):
        self.polls(cluster(1))
        row = self.store.query("SELECT expert_hit_rate, pcie_share, decode_tps FROM strata_requests")[0]
        self.assertEqual((row["expert_hit_rate"], row["pcie_share"]), (None, None))
        self.assertEqual(row["decode_tps"], 152.2)

    def test_unnamed_machines_are_numbered(self):
        self.assertEqual([m["name"] for m in self.polls(cluster(1), machines="")["machines"]],
                         ["machine 0", "machine 1"])

    def test_a_basalt_on_one_machine_has_no_cluster(self):
        self.assertIsNone(self.polls(metrics([REQ])))

    def test_purging_the_source_takes_its_machines_too(self):
        self.polls(cluster(1), cluster(2))
        self.store.delete_source(self.sid, purge=True)
        self.assertEqual(self.store.query("SELECT COUNT(*) n FROM basalt_nodes")[0]["n"], 0)


if __name__ == "__main__":
    unittest.main()
