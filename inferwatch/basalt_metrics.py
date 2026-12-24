"""Query layer for Basalt: the Strata queries, plus what only Basalt reports.

Basalt's rows live in the Strata tables (see basalt.py), so summary,
timeseries, the concurrency split (maya_metrics.by_concurrency: Basalt's live
rate is summed over its slots as Maya's is) and the rest are shared.  Added:

  * where each finished request found its routed experts, per bucket: VRAM
    (hit rate), over PCIe from RAM, and from the model file (ssd_share --
    on this box an NFS read on the decode path), weighted by tokens generated
  * drafting per bucket: the share of drafts kept and tokens per window
  * recent requests with those two columns
  * a cluster's machines: the newest report of each, and over time how many
    of its expert rows ran on a GPU, the round trip a layer took, its network
    traffic and its cards
"""

from __future__ import annotations

import json

from . import metrics as _m
from .strata_metrics import _wmean


def expert_timeseries(store, source: str, start: float, end: float,
                      step: int | None = None) -> dict:
    span = max(1.0, end - start)
    step = step or _m.pick_step(span)
    base = int(start // step) * step
    n = max(1, int((end - base) // step) + 1)
    t = [base + i * step for i in range(n)]
    keys = ("expert_hit_rate", "pcie_share", "ssd_share", "draft_accept", "draft_len")
    acc = {k: [[] for _ in range(n)] for k in keys}
    for r in store.query(
            "SELECT ts, output_tokens, " + ", ".join(keys) +
            "  FROM strata_requests WHERE source=? AND ts >= ? AND ts < ?",
            (source, start, end)):
        i = min(n - 1, max(0, int((r["ts"] - base) // step)))
        for k in keys:
            acc[k][i].append((r[k], r["output_tokens"]))
    return {"t": t, "step": step,
            **{k: [_wmean(acc[k][i]) for i in range(n)] for k in keys}}


def recent_requests(store, source: str, start: float, end: float,
                    limit: int = 100) -> list[dict]:
    return [dict(r) for r in store.query(
        "SELECT ts, started_ts, model, finish, prompt_tokens, cached_tokens,"
        "       prompt_tokens_total, output_tokens, ttft_ms, latency_ms,"
        "       decode_tps, prefill_tps, expert_hit_rate, pcie_share,"
        "       ssd_share, draft_accept, draft_len"
        "  FROM strata_requests WHERE source=? AND ts >= ? AND ts < ?"
        " ORDER BY ts DESC LIMIT ?", (source, start, end, limit))]


NODE_COUNTERS = ("cpu_rows", "gpu_rows", "batches", "round_trip_us",
                 "net_tx_bytes", "net_rx_bytes", "failures")
# Two polls further apart than this are not a rate: the server was down or
# InferWatch was.
NODE_GAP_S = 120.0


def _node_steps(rows: list[dict]):
    """Each row of one machine with its counters' growth since the row before
    (None on the first, after a gap, and across a restart of the cluster)."""
    prev = None
    for r in rows:
        grew = None
        if (prev is not None and r["epoch"] == prev["epoch"] and
                0 < r["ts"] - prev["ts"] <= NODE_GAP_S and
                all(r[k] is not None and prev[k] is not None and r[k] >= prev[k]
                    for k in NODE_COUNTERS)):
            grew = {k: r[k] - prev[k] for k in NODE_COUNTERS}
            grew["s"] = r["ts"] - prev["ts"]
            # One reading window moves far more rows than a generated token,
            # so a round trip is only taken where both polls were generating.
            grew["generating"] = r["live_state"] == prev["live_state"] == "generating"
        yield r, grew
        prev = r


def _ratio(a, b, scale=1.0):
    return scale * a / b if b else None


def cluster(store, source: str, start: float, end: float,
            step: int | None = None) -> dict | None:
    """The machines of a source that runs across several; None for one that
    does not, or that has reported nothing in the window."""
    if not store.has_column("basalt_nodes", "host"):
        return None              # a read-only open of a database from before
    hosts: dict[int, list[dict]] = {}
    for r in store.query("SELECT * FROM basalt_nodes WHERE source=? AND ts >= ?"
                         " AND ts < ? ORDER BY ts", (source, start, end)):
        hosts.setdefault(r["host"], []).append(dict(r))
    if not hosts:
        return None
    span = max(1.0, end - start)
    step = step or _m.pick_step(span)
    base = int(start // step) * step
    n = max(1, int((end - base) // step) + 1)
    machines = []
    for host, rows in sorted(hosts.items()):
        total = dict.fromkeys(NODE_COUNTERS, 0)
        gen = {"batches": 0, "round_trip_us": 0}
        acc = [dict.fromkeys(("cpu_rows", "gpu_rows", "net", "s", "batches",
                              "round_trip_us"), 0) for _ in range(n)]
        util: dict[int, list[list]] = {}
        for r, grew in _node_steps(rows):
            b = min(n - 1, max(0, int((r["ts"] - base) // step)))
            for g in json.loads(r["gpus"] or "[]"):
                util.setdefault(g["index"], [[] for _ in range(n)])[b].append(g["util"])
            if grew is None:
                continue
            for k in NODE_COUNTERS:
                total[k] += grew[k]
            acc[b]["cpu_rows"] += grew["cpu_rows"]
            acc[b]["gpu_rows"] += grew["gpu_rows"]
            acc[b]["net"] += grew["net_tx_bytes"] + grew["net_rx_bytes"]
            acc[b]["s"] += grew["s"]
            if grew["generating"]:
                for d in (acc[b], gen):
                    d["batches"] += grew["batches"]
                    d["round_trip_us"] += grew["round_trip_us"]
        last = rows[-1]
        machines.append({
            "host": host, "name": last["name"], "coordinator": bool(last["coordinator"]),
            "ts": last["ts"], "health": last["health"], "ready": bool(last["ready"]),
            "cpu_pct": last["cpu_pct"], "ram_used_bytes": last["ram_used_bytes"],
            "ram_total_bytes": last["ram_total_bytes"],
            "gpus": json.loads(last["gpus"] or "[]"),
            "failures": total["failures"],
            "cpu_rows": total["cpu_rows"], "gpu_rows": total["gpu_rows"],
            "gpu_share": _ratio(total["gpu_rows"], total["cpu_rows"] + total["gpu_rows"]),
            "round_trip_ms": _ratio(gen["round_trip_us"], gen["batches"], 1e-3),
            "series": {
                "gpu_share": [_ratio(a["gpu_rows"], a["cpu_rows"] + a["gpu_rows"]) for a in acc],
                "round_trip_ms": [_ratio(a["round_trip_us"], a["batches"], 1e-3) for a in acc],
                "net_mb_s": [_ratio(a["net"], a["s"], 1e-6) for a in acc],
                "gpu_util": [{"index": i, "util": [
                    _wmean([(v, 1) for v in cell]) for cell in cells]}
                    for i, cells in sorted(util.items())],
            },
        })
    rows_gpu = sum(m["gpu_rows"] for m in machines)
    return {"t": [base + i * step for i in range(n)], "step": step, "machines": machines,
            "gpu_share": _ratio(rows_gpu, rows_gpu + sum(m["cpu_rows"] for m in machines))}
