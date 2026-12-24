"""Query layer for Basalt: the Strata queries, plus what only Basalt reports.

Basalt's rows live in the Strata tables (see basalt.py), so summary,
timeseries, the concurrency split (maya_metrics.by_concurrency: Basalt's live
rate is summed over its slots as Maya's is) and the rest are shared.  Added:

  * where each finished request found its routed experts, per bucket: VRAM
    (hit rate), over PCIe from RAM, and from the model file (ssd_share --
    on this box an NFS read on the decode path), weighted by tokens generated
  * drafting per bucket: the share of drafts kept and tokens per window
  * recent requests with those two columns
"""

from __future__ import annotations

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
