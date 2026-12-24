"""Collecting Basalt: Strata's server, forked for Blackwell cards, polled.

Basalt (github.com/jesdga95/basalt) is a fork of Strata, and its `/metrics`
keeps Strata's JSON shape -- `engine`, `live`, and a ring of finished
`requests` with the expert-cache hit rate and PCIe share -- so the Strata
poller does most of the work and the rows go into the Strata tables under
this source's name.  What differs (checked against Basalt 0.7.1's
serve/service.py and handler.py, and a live server):

  * identity: `/health` says `"service": "basalt"`
  * a request's `prompt_tokens` is the whole prompt, `reused` the part taken
    from the conversation cache; the prompt rate is over the rest, which is
    what the engine read.  `ttft_s` is the server's own first-token time.
  * each request also carries `ssd_share` (routed experts read from the model
    file rather than VRAM or RAM -- here that file is on NFS) and `draft_len`
    (tokens kept per verify window)
  * `live.slots.active` is the requests answered at once (`max-running`), and
    `live.tok_s` is the SUM of their rates (serve/router.py), as on Maya, so
    the concurrency split applies unchanged
  * `hardware` lists each card with its own PCIe reading; the host figure here
    is their sum.  The conversation cache is under `conversation`.
  * `/metrics` keeps the last 12 requests and has no "all" form, so when more
    than 12 finish between two polls the oldest of them are not seen.  That is
    counted (stats["ring_gaps"]) rather than hidden; a short poll interval
    avoids it.
"""

from __future__ import annotations

import logging
import urllib.error

from .strata import RING_DEFAULT, StrataPoller, _num, fetch_json, instance_fields, request_row, sample_row

log = logging.getLogger("inferwatch.basalt")


def basalt_request_row(source: str, model: str | None, h: dict) -> dict | None:
    row = request_row(source, model, h)
    if row is None:
        return None
    total = _num(h.get("prompt_tokens"))
    reused = _num(h.get("reused")) or 0
    read = (total - reused) if total is not None else None
    prompt_ms = _num(h.get("prompt_ms"))
    row["prompt_tokens"] = read
    row["prompt_tokens_total"] = total
    row["prefill_tps"] = (read / (prompt_ms / 1000.0)) if read and prompt_ms else None
    ttft_s = _num(h.get("ttft_s"))
    if ttft_s is not None:
        row["ttft_ms"] = ttft_s * 1000.0
    row["ssd_share"] = _num(h.get("ssd_share"))
    row["draft_len"] = _num(h.get("draft_len"))
    return row


def basalt_sample_row(source: str, ts: float, m: dict) -> dict:
    row = sample_row(source, ts, m)
    live = m.get("live") or {}
    # live.queued is already slots.queue_depth plus the router's waiting list.
    active = _num((live.get("slots") or {}).get("active"))
    if active is not None:
        row["running"] = active
    hw = m.get("hardware") or {}
    gpus = [g for g in (hw.get("gpus") or []) if isinstance(g, dict)]
    rx = [_num(g.get("pcie_rx_mb")) for g in gpus]
    tx = [_num(g.get("pcie_tx_mb")) for g in gpus]
    row["host_pcie_rx_mb"] = sum(v for v in rx if v is not None) if any(v is not None for v in rx) else None
    row["host_pcie_tx_mb"] = sum(v for v in tx if v is not None) if any(v is not None for v in tx) else None
    conv = m.get("conversation") or {}
    row["conv_cache_bytes"] = _num(conv.get("bytes"))
    row["conv_cache_parked"] = _num(conv.get("parked"))
    return row


def basalt_instance_fields(m: dict, status: dict | None, health: dict | None) -> dict:
    out = instance_fields(m, status, health)
    if out.get("slots") is None:
        out["slots"] = _num((m.get("engine") or {}).get("batch_slots"))
    return out


class BasaltPoller(StrataPoller):
    """StrataPoller with Basalt's identity check and field mapping."""

    ENGINE = "basalt"
    request_row = staticmethod(basalt_request_row)
    sample_row = staticmethod(basalt_sample_row)
    instance_fields = staticmethod(basalt_instance_fields)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.stats["ring_gaps"] = 0

    def probe(self) -> dict:
        out: dict = {"reachable": False, "is_strata": False, "error": None,
                     "health": None, "status": None, "metrics": None}
        try:
            health = fetch_json(f"{self.url}/health", self.api_key)
            out["reachable"] = True
            out["health"] = health if isinstance(health, dict) else {}
        except (urllib.error.URLError, OSError, ValueError) as e:
            out["error"] = f"{type(e).__name__}: {e}"
            return out
        service = (out["health"] or {}).get("service")
        if service != "basalt":
            out["error"] = f"port answered by another server (service={service!r})"
            return out
        # is_strata is the base class's "the expected engine answered".
        out["is_strata"] = True
        try:
            out["status"] = fetch_json(f"{self.url}/v1/status", self.api_key)
        except (urllib.error.URLError, OSError, ValueError):
            pass            # optional: slot count and start time only
        try:
            m = fetch_json(f"{self.url}/metrics", self.api_key)
            if self._ring_may_have_gap(m):
                # No ?requests=all on Basalt: say so instead of re-asking.
                self.stats["ring_gaps"] += 1
                log.info("basalt %s: the 12-request ring may have dropped requests "
                         "since the last poll; poll more often to avoid it", self.source)
            out["metrics"] = m
        except (urllib.error.URLError, OSError, ValueError) as e:
            out["error"] = f"/metrics: {type(e).__name__}: {e}"
        return out

    def _ring_may_have_gap(self, m: dict) -> bool:
        # The base rule also fires on the first poll after a start, which it
        # uses to backfill; here there is nothing more to fetch, so only a
        # full ring that starts after what is stored counts.
        if self.newest_started is None:
            return False
        ring = m.get("requests") or []
        if len(ring) < RING_DEFAULT:
            return False
        oldest = min((_num(h.get("time")) or 0.0) for h in ring)
        return oldest > self.newest_started
