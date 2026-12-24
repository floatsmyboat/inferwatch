"""SQLite storage: raw requests, samples, events, and re-aggregatable rollups.

Retention model (chosen deliberately):
  * raw `requests` rows are kept RAW_RETENTION_DAYS (default 7)
  * `rollup_1m` and `rollup_1h` are kept forever

Percentiles over long windows are the hard part of that model.  Storing a
bucket's p99 is a dead end -- percentiles of percentiles are not percentiles.
So each rollup row stores a fixed-bucket HISTOGRAM of latency and TTFT.
Histograms add, so a percentile over any range (an hour or a year) is computed
by summing buckets and walking to the target rank.  The result is exact to the
bucket width, and honest: `p_from_hist` reports the bucket's upper bound.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

SCHEMA_VERSION = 16

# Where each engine kind's rows live, as (table, time column), so deleting a
# source can say what it would destroy and then destroy exactly that.
#
# "registry" is derived live state -- what is reachable, which model is loaded,
# which GPUs are held -- and is always cleared with the source, because every
# row in it is an assertion about an engine that is being declared gone.  The
# vLLM instance picker is built from `vllm_instances` rather than from the
# `sources` table, so a row left behind there stayed in the dropdown for good;
# nothing prunes that table.
#
# "history" is what the user actually collected, and is only removed on an
# explicit purge.
#
# Ollama is deliberately absent.  Its tables (requests, rollups, ps_samples,
# ollama_cache_samples) carry NO source column -- one Ollama source runs at a
# time, see Supervisor.desired -- so "this source's rows" is not a thing that
# can be counted or deleted there.  Treating its whole tables as one source's
# data would turn removing a config entry into wiping every request ever
# recorded, so the answer is "not partitioned" instead.
SOURCE_DATA_TABLES: dict[str, dict[str, list[tuple[str, str | None]]]] = {
    "vllm": {
        "registry": [("vllm_instances", None)],
        "history": [("vllm_samples", "ts"), ("vllm_hist", "ts"),
                    ("vllm_client_requests", "ts")],
    },
    "ninfer": {
        "registry": [("ninfer_instances", None)],
        "history": [("ninfer_requests", "ts"), ("ninfer_samples", "ts"),
                    ("ninfer_client_samples", "ts")],
    },
    "swarmui": {
        "registry": [],
        "history": [("image_generations", "ts"), ("image_samples", "ts"),
                    ("image_events", "ts")],
    },
    "exllama": {
        "registry": [("exllama_instances", None)],
        "history": [("exllama_requests", "ts"),
                    ("exllama_cache_samples", "ts")],
    },
    "strata": {
        "registry": [("strata_instances", None)],
        "history": [("strata_requests", "ts"), ("strata_samples", "ts")],
    },
    # Maya is Strata's engine behind a different server: the same /metrics
    # shape, so the same tables, partitioned by source name like Strata's.
    "maya": {
        "registry": [("strata_instances", None)],
        "history": [("strata_requests", "ts"), ("strata_samples", "ts")],
    },
    "basalt": {
        "registry": [("strata_instances", None)],
        "history": [("strata_requests", "ts"), ("strata_samples", "ts"),
                    ("basalt_nodes", "ts")],
    },
}

# Log-spaced upper bounds in ms.  Fine where local inference actually lives
# (0.1s-30s), coarse in the tail.  Last bucket is the overflow (inf).
HIST_BOUNDS_MS = [10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000,
                  3000, 5000, 7500, 10_000, 15_000, 20_000, 30_000, 60_000,
                  120_000, 300_000]
NBUCKETS = len(HIST_BOUNDS_MS) + 1

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- One row per HTTP request seen in the access log.  Token/timing columns are
-- NULL for non-inference requests and for inference requests that failed
-- before reaching the runner (there are no timings to attribute).
CREATE TABLE IF NOT EXISTS requests (
    id                  INTEGER PRIMARY KEY,
    ts                  REAL NOT NULL,   -- completion time, epoch seconds
    started_ts          REAL,            -- ts - latency
    model               TEXT,
    endpoint            TEXT NOT NULL,
    method              TEXT,
    class               TEXT NOT NULL,   -- inference|embed|admin|health
    status              INTEGER,
    client_ip           TEXT,
    latency_ms          REAL,            -- wall clock, from the access log
    ttft_ms             REAL,            -- prompt eval time (server-side TTFT)
    decode_ms           REAL,
    total_ms            REAL,            -- runner total
    queue_ms            REAL,            -- latency - total: scheduler overhead
    prompt_tokens       INTEGER,         -- uncached prompt tokens actually run
    prompt_tokens_total INTEGER,         -- full prompt incl. cache hits
    cached_tokens       INTEGER,
    output_tokens       INTEGER,
    prefill_tps         REAL,
    decode_tps          REAL,
    draft_accept        REAL,
    draft_mean_len      REAL,
    truncated           INTEGER,
    context_tokens      INTEGER,         -- tokens resident in the slot's KV at release
    n_ctx_slot          INTEGER,         -- that slot's KV capacity; the ratio is
                                         -- how full the live KV cache got
    slot_id             INTEGER,
    task_id             INTEGER,
    attribution         TEXT             -- exact|ambiguous|none
);
CREATE INDEX IF NOT EXISTS idx_req_ts    ON requests(ts);
CREATE INDEX IF NOT EXISTS idx_req_class ON requests(class, ts);
CREATE INDEX IF NOT EXISTS idx_req_model ON requests(model, ts);

-- Periodic snapshots: GPU state and loaded models.
CREATE TABLE IF NOT EXISTS gpu_samples (
    ts        REAL NOT NULL,
    gpu_index INTEGER NOT NULL,
    name      TEXT,
    util_pct  REAL,
    mem_used  INTEGER,   -- MiB
    mem_total INTEGER,
    temp_c    REAL,
    power_w   REAL,
    pcie_rx_kbs REAL,   -- KB/s, NVML live rate (host->GPU)
    pcie_tx_kbs REAL,   -- KB/s, NVML live rate (GPU->host)
    PRIMARY KEY (ts, gpu_index)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS ps_samples (
    ts           REAL PRIMARY KEY,
    loaded_count INTEGER,
    models_json  TEXT,     -- /api/ps payload, trimmed
    inflight     INTEGER,  -- requests in flight per the correlator
    -- Concurrent slots across resident runners (the sum of each runner's -np).
    -- NULL when no load has been observed, which is different from zero.
    slots        INTEGER
) WITHOUT ROWID;

-- ----------------------------------------------------------------------
-- Ollama's prompt cache, sampled from the log.
--
-- This is the pool of saved prompt states that lets a returning conversation
-- skip prefill, and `cache state` lines report its occupancy outright -- the
-- one gauge ollama publishes that resembles vLLM's kv_cache_usage_perc.
--
-- It gets its own table rather than columns on `ps_samples` because the two
-- have different clocks: ps_samples is polled on a fixed interval, while these
-- appear only when ollama runs a cache update.  Blending them would make one
-- series look like it had gaps and the other like it had duplicates.
--
-- The counter columns are DELTAS since the previous row, not running totals:
-- llama.cpp resets its own counters when a runner restarts, and a delta cannot
-- go negative across that the way a monotonic counter would.
-- ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ollama_cache_samples (
    ts               REAL PRIMARY KEY,
    model            TEXT,      -- most recently active model; the line names none
    prompts          INTEGER,   -- prompt states resident
    used_mib         REAL,
    limit_mib        REAL,
    usage            REAL,      -- used_mib / limit_mib, NULL when unbounded
    token_limit      INTEGER,
    est_tokens       INTEGER,
    ckpt_used        INTEGER,   -- checkpoint high-water since the last sample
    ckpt_total       INTEGER,   -- checkpoint cap ("2 of 32")
    update_ms        REAL,      -- cost of the maintenance pass, inside TTFT
    evictions        INTEGER,
    evict_crowded    INTEGER,   -- capacity pressure
    evict_invalidated INTEGER,  -- cached positions no longer applied
    restores         INTEGER,
    ckpt_created     INTEGER,
    saves            INTEGER
) WITHOUT ROWID;

-- ----------------------------------------------------------------------
-- Image generation (SwarmUI / ComfyUI).
--
-- A third engine family with a genuinely different unit of work: there are no
-- tokens, no TTFT and no context window, so none of it belongs in `requests`.
-- What it has instead is a generation with a duration, a set of models the
-- workflow loaded, and a node that may have thrown.
--
-- Generations are counted ONCE, from ComfyUI's /history, because that is the
-- only source with a stable identity for them (`prompt_id`), node-level error
-- detail, and the model names read out of the workflow graph.  The SwarmUI
-- journal describes the same work from the orchestrator's side, but joining
-- the two would mean guessing which log line goes with which prompt_id -- so
-- it feeds `image_events` instead, as a timeline, and is never a second count.
-- ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS image_generations (
    source        TEXT NOT NULL,
    prompt_id     TEXT NOT NULL,   -- ComfyUI's uuid: the identity
    ts            REAL NOT NULL,   -- when it finished (or last was heard of)
    started_ts    REAL,
    status        TEXT,            -- success | error | running
    total_ms      REAL,
    model         TEXT,            -- primary checkpoint, for grouping
    models_json   TEXT,            -- every model the graph loaded, by node role
    node_count    INTEGER,
    cached_nodes  INTEGER,         -- nodes skipped because their result was cached
    error_node    TEXT,
    error_type    TEXT,            -- the node class that raised
    error_message TEXT,
    PRIMARY KEY (source, prompt_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_imggen_ts    ON image_generations(ts);
CREATE INDEX IF NOT EXISTS idx_imggen_model ON image_generations(model, ts);

-- Polled gauges: one row per backend per tick, plus one for the orchestrator
-- itself (backend '').  Queue depth is the number that explains a slow
-- generation that was not actually slow to generate.
CREATE TABLE IF NOT EXISTS image_samples (
    ts               REAL NOT NULL,
    source           TEXT NOT NULL,
    backend          TEXT NOT NULL DEFAULT '',   -- '' is the SwarmUI-level row
    status           TEXT,
    queue_running    INTEGER,
    queue_pending    INTEGER,
    live_gens        INTEGER,     -- SwarmUI's own view of in-flight work
    waiting_gens     INTEGER,
    loading_models   INTEGER,
    vram_total       INTEGER,     -- bytes, as the backend reports them
    vram_free        INTEGER,
    torch_vram_total INTEGER,
    torch_vram_free  INTEGER,
    gpu_indices      TEXT,        -- JSON array; NULL when not attributable
    PRIMARY KEY (ts, source, backend)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_imgsample ON image_samples(source, backend, ts);

-- The SwarmUI journal's timeline: request/finish lines with the prep-vs-gen
-- split, WebAPI failures that never reached a backend, backend lifecycle, and
-- the Python stderr behind a failed generation.
CREATE TABLE IF NOT EXISTS image_events (
    id            INTEGER PRIMARY KEY,
    ts            REAL NOT NULL,
    source        TEXT NOT NULL,
    kind          TEXT NOT NULL,
    level         TEXT,
    backend_index INTEGER,
    model         TEXT,
    user          TEXT,
    route         TEXT,
    prep_ms       REAL,        -- SwarmUI only: queue + model load
    gen_ms        REAL,        -- SwarmUI only: the sampling itself
    msg           TEXT,
    detail_json   TEXT,
    dedupe_key    TEXT
);
CREATE INDEX IF NOT EXISTS idx_imgev_ts   ON image_events(ts);
CREATE INDEX IF NOT EXISTS idx_imgev_kind ON image_events(kind, ts);

-- Model load/unload/warning/error timeline.
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    kind        TEXT NOT NULL,   -- model_loaded|unload|problem|truncation|...
    level       TEXT,
    model       TEXT,
    source      TEXT,
    msg         TEXT,
    duration_ms REAL,
    detail_json TEXT,
    dedupe_key  TEXT
);
CREATE INDEX IF NOT EXISTS idx_ev_ts   ON events(ts);
CREATE INDEX IF NOT EXISTS idx_ev_kind ON events(kind, ts);

-- Rollups.  bucket = unix time floored to the period.  Histograms are JSON
-- arrays of NBUCKETS ints so they can be summed across rows.
CREATE TABLE IF NOT EXISTS rollup_1m (
    bucket        INTEGER NOT NULL,
    model         TEXT    NOT NULL,   -- '' when unknown
    class         TEXT    NOT NULL,
    req_count     INTEGER NOT NULL,
    err_count     INTEGER NOT NULL,
    in_tokens     INTEGER NOT NULL,
    out_tokens    INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    decode_ms_sum REAL    NOT NULL,   -- for tokens/sec = out_tokens/decode_s
    ttft_sum      REAL    NOT NULL,
    ttft_n        INTEGER NOT NULL,
    ttft_max      REAL,
    lat_sum       REAL    NOT NULL,
    lat_n         INTEGER NOT NULL,
    lat_max       REAL,
    queue_sum     REAL    NOT NULL,
    queue_n       INTEGER NOT NULL,
    ttft_hist     TEXT    NOT NULL,
    lat_hist      TEXT    NOT NULL,
    PRIMARY KEY (bucket, model, class)
) WITHOUT ROWID;

-- UI-editable configuration.  Outranked by environment and command line.
CREATE TABLE IF NOT EXISTS config (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,      -- JSON scalar
    updated_at REAL NOT NULL
);

-- Monitored engines.  A variable-length list the settings screen edits, so it
-- gets a table rather than a config key.
CREATE TABLE IF NOT EXISTS sources (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,      -- ollama | vllm
    name        TEXT NOT NULL UNIQUE,
    enabled     INTEGER NOT NULL DEFAULT 1,
    config_json TEXT NOT NULL,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

-- ----------------------------------------------------------------------
-- vLLM lives in its own tables, deliberately.
--
-- vLLM's /metrics exposes pre-aggregated counters, gauges and histograms and
-- carries NO per-request identity, so there is nothing to put in `requests`.
-- Its histogram bucket bounds are also not a refinement of the ones used for
-- ollama, so re-bucketing into the shared rollups would mean interpolating --
-- inventing numbers.  Instead each scrape stores vLLM's own bounds alongside
-- its own counts, and percentiles are computed against those.
--
-- `metric` is a free-text column so a vLLM upgrade that adds metrics needs no
-- migration.
-- ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS vllm_samples (
    ts     REAL NOT NULL,
    source TEXT NOT NULL,
    metric TEXT NOT NULL,
    labels TEXT NOT NULL DEFAULT '',   -- canonical "k=v,k=v", '' when none
    model  TEXT,
    value  REAL,                       -- gauge value, or counter delta
    rate   REAL,                       -- per-second rate for counters
    PRIMARY KEY (ts, source, metric, labels)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_vllm_s_metric ON vllm_samples(source, metric, ts);

CREATE TABLE IF NOT EXISTS vllm_hist (
    ts        REAL NOT NULL,
    source    TEXT NOT NULL,
    metric    TEXT NOT NULL,
    model     TEXT,
    bounds    TEXT NOT NULL,   -- JSON array of le values, vLLM's own
    counts    TEXT NOT NULL,   -- JSON array of per-interval bucket deltas
    observations INTEGER,      -- delta of _count
    sum_value REAL,            -- delta of _sum
    PRIMARY KEY (ts, source, metric)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_vllm_h_metric ON vllm_hist(source, metric, ts);

-- NInfer: per-request rows AND evenly sampled gauges, both from its log.  It
-- publishes no /metrics (404), but its log carries what ollama's does and what
-- vLLM's gauges do, so unlike either it needs no caveat about which half is
-- missing.  Requests are joined to their submission by the id NInfer prints,
-- so `paired` records whether both halves were seen rather than being implied.
CREATE TABLE IF NOT EXISTS ninfer_requests (
    id                  INTEGER PRIMARY KEY,
    ts                  REAL NOT NULL,      -- completion time
    started_ts          REAL,
    source              TEXT NOT NULL,
    -- Server run: the [req N] counter restarts at 1 with the process, so an id
    -- is unique only within an epoch.
    epoch               INTEGER,
    req_id              INTEGER,
    model               TEXT,
    endpoint            TEXT,
    stream              INTEGER,
    messages            INTEGER,
    max_tokens          INTEGER,
    tools               INTEGER,
    thinking            INTEGER,
    -- stop_token | output_limit | tool_calls | error.  NInfer logs no HTTP
    -- status, so this is what stands in for one.
    finish              TEXT,
    tool_calls          INTEGER,
    error               TEXT,
    prompt_tokens       INTEGER,            -- actually evaluated
    cached_tokens       INTEGER,            -- saved by prefix reuse
    prompt_tokens_total INTEGER,            -- what the client sent
    output_tokens       INTEGER,
    reuse               TEXT,
    ttft_ms             REAL,
    latency_ms          REAL,
    decode_ms           REAL,
    prefill_tps         REAL,
    decode_tps          REAL,
    speculator          TEXT,
    draft_mean_len      REAL,
    draft_accept        REAL,
    paired              INTEGER,
    dedupe_key          TEXT
);
CREATE INDEX IF NOT EXISTS idx_nreq_ts ON ninfer_requests(source, ts);
CREATE UNIQUE INDEX IF NOT EXISTS idx_nreq_dedupe ON ninfer_requests(dedupe_key);

-- The 5s throughput line: queue depth and batch occupancy, which no
-- per-request row can show.
CREATE TABLE IF NOT EXISTS ninfer_samples (
    ts               REAL NOT NULL,
    source           TEXT NOT NULL,
    interval_s       REAL,
    prefill_tps      REAL,
    decode_tps       REAL,
    running          INTEGER,
    prefilling       INTEGER,
    decode_ready     INTEGER,
    waiting          INTEGER,
    avg_decode_batch REAL,
    PRIMARY KEY (ts, source)
) WITHOUT ROWID;

-- Who is connected to NInfer, sampled from the socket table.
--
-- NInfer logs no client address anywhere (24h of log: the only IPs are the
-- 0.0.0.0 it listens on), and unlike vLLM it has no proxy in front to ask --
-- it is reached directly.  So the only honest source of client identity is the
-- kernel's list of established connections to its port.
--
-- These are CONNECTIONS, not requests.  A client holding a keep-alive socket
-- open appears here while doing nothing at all, and one that connects, asks
-- and disconnects between two samples never appears.  Requests are tied to a
-- client only where the sampling makes it unambiguous -- see
-- ninfer_metrics.clients.
CREATE TABLE IF NOT EXISTS ninfer_client_samples (
    ts     REAL NOT NULL,
    source TEXT NOT NULL,
    client TEXT NOT NULL,
    conns  INTEGER NOT NULL,
    PRIMARY KEY (ts, source, client)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_ncs_src_ts ON ninfer_client_samples(source, ts);

CREATE TABLE IF NOT EXISTS ninfer_instances (
    source      TEXT PRIMARY KEY,
    last_seen   REAL,
    model       TEXT,
    reachable   INTEGER,
    error       TEXT,
    kv_tokens   INTEGER,
    load_ms     REAL,
    gpu_indices TEXT,
    gpu_source  TEXT,
    gpu_ts      REAL
);

-- ----------------------------------------------------------------------
-- Exllama (tabbyAPI / exllamav3): per-request rows from its log, plus
-- connection samples from the socket table.  Like NInfer it publishes no
-- /metrics, so everything measured comes from the log.  The log carries
-- per-request timings (TTFT, prefill/decode speed, cache, draft acceptance)
-- but no periodic throughput gauge, so there is no exllama_samples table.
-- ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS exllama_requests (
    id                  INTEGER PRIMARY KEY,
    ts                  REAL NOT NULL,      -- completion time
    started_ts          REAL,
    source              TEXT NOT NULL,
    epoch               INTEGER,
    req_id              INTEGER,
    model               TEXT,
    endpoint            TEXT,
    stream              INTEGER,
    max_tokens          INTEGER,
    tool_calls          INTEGER,
    finish              TEXT,               -- completed | error | disconnected
    error               TEXT,
    prompt_tokens       INTEGER,            -- actually evaluated (uncached)
    cached_tokens       INTEGER,
    prompt_tokens_total INTEGER,
    output_tokens       INTEGER,
    ttft_ms             REAL,
    latency_ms          REAL,
    prefill_ms          REAL,
    decode_ms           REAL,
    prefill_tps         REAL,
    decode_tps          REAL,
    draft_accept        REAL,
    draft_mean_len      REAL,
    paired              INTEGER,
    dedupe_key          TEXT
);
CREATE INDEX IF NOT EXISTS idx_exreq_ts ON exllama_requests(source, ts);
CREATE UNIQUE INDEX IF NOT EXISTS idx_exreq_dedupe ON exllama_requests(dedupe_key);

CREATE TABLE IF NOT EXISTS exllama_instances (
    source       TEXT PRIMARY KEY,
    last_seen    REAL,
    model        TEXT,
    reachable    INTEGER,
    error        TEXT,
    max_seq_len  INTEGER,
    cache_size   INTEGER,
    load_ms      REAL,
    gpu_indices  TEXT,
    gpu_source   TEXT,
    gpu_ts       REAL
);

-- Periodic KV-cache occupancy, polled from tabbyAPI's /v1/cache/stats (which
-- reads exllamav3's page table).  used_tokens/max_tokens is the true fraction
-- of the KV pool in use by active jobs -- the analog of vLLM's
-- kv_cache_usage_perc, which tabbyAPI does not otherwise publish.
CREATE TABLE IF NOT EXISTS exllama_cache_samples (
    ts           REAL NOT NULL,
    source       TEXT NOT NULL,
    used_tokens  INTEGER,
    max_tokens   INTEGER,
    active_jobs  INTEGER,
    pending_jobs INTEGER,
    hit_rate     REAL,
    PRIMARY KEY (ts, source)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_ecache_src_ts ON exllama_cache_samples(source, ts);

-- ----------------------------------------------------------------------
-- Strata: everything is POLLED, nothing is read from a log.  Its /metrics
-- answers JSON (Prometheus text only on request, under vLLM's names) holding
-- the engine's configuration, the running request, and a ring of the last
-- requests it finished -- each with numbers no other engine here has: the
-- share of routed experts the GPU's expert cache held (hit_rate) and the share
-- fetched over PCIe instead (pcie_share).  A request row is therefore the
-- server's own record, deduplicated by its start time; there is no submission
-- half to miss, so unlike the log-read engines there is no `paired` column.
-- ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS strata_requests (
    id                  INTEGER PRIMARY KEY,
    ts                  REAL NOT NULL,      -- completion time (started + duration)
    started_ts          REAL,
    source              TEXT NOT NULL,
    model               TEXT,
    -- stop | length | tool_calls | cancelled | error, as Strata states it.
    finish              TEXT,
    prompt_tokens       INTEGER,            -- read by the engine (seen)
    cached_tokens       INTEGER,            -- reused from the previous turn
    prompt_tokens_total INTEGER,            -- what the client sent
    output_tokens       INTEGER,
    ttft_ms             REAL,               -- the engine's prompt time
    latency_ms          REAL,
    prefill_ms          REAL,
    decode_ms           REAL,
    prefill_tps         REAL,
    decode_tps          REAL,
    expert_hit_rate     REAL,               -- routed experts found in VRAM
    pcie_share          REAL,               -- routed experts read over PCIe
    ram_blobs           INTEGER,
    file_blobs          INTEGER,            -- experts read from disk (low-RAM mode)
    file_mb             REAL,
    drafts_offered      INTEGER,
    drafts_accepted     INTEGER,
    draft_accept        REAL,
    reasoning_recoveries INTEGER,
    dedupe_key          TEXT,
    -- Basalt only: routed experts read from the model file (here on NFS), and
    -- the tokens kept per verify window.
    ssd_share           REAL,
    draft_len           REAL
);
CREATE INDEX IF NOT EXISTS idx_sreq_ts ON strata_requests(source, ts);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sreq_dedupe ON strata_requests(dedupe_key);

-- One poll of /metrics: what the engine is doing between requests, which no
-- request row can show.  kv_tokens is the running requests' context (prompt
-- plus generated) -- the quantity Strata itself exports as
-- vllm:kv_cache_usage_perc -- and kv_resident is how much of a context the
-- engine keeps in VRAM; past it the KV cache streams from RAM.
CREATE TABLE IF NOT EXISTS strata_samples (
    ts               REAL NOT NULL,
    source           TEXT NOT NULL,
    state            TEXT,                  -- idle | reading | generating | ...
    running          INTEGER,
    queued           INTEGER,
    kv_tokens        INTEGER,
    kv_max           INTEGER,
    kv_resident      INTEGER,
    prompt_read      INTEGER,
    prompt_total     INTEGER,
    decode_tps       REAL,                  -- live, over the last seconds
    prefill_tps      REAL,                  -- the running request's mean
    host_pcie_rx_mb  REAL,                  -- Strata's own NVML reading, MB/s
    host_pcie_tx_mb  REAL,
    cpu_pct          REAL,
    ram_used_bytes   INTEGER,
    ram_total_bytes  INTEGER,
    conv_cache_bytes INTEGER,
    conv_cache_parked INTEGER,
    -- Maya only: the expert tiers' latest STAT line, per token decoded.
    -- writing is the running requests already past their prompt.
    writing          INTEGER,
    vram_hit         REAL,
    ram_fetch        REAL,
    disk_fetch       REAL,
    promo            REAL,
    PRIMARY KEY (ts, source)
) WITHOUT ROWID;

-- Basalt on more than one machine: what each worker reported at a poll.  The
-- counters are the worker's own running totals, stored as read; an epoch is
-- one start of the cluster, so a difference is only taken inside one.
CREATE TABLE IF NOT EXISTS basalt_nodes (
    ts               REAL NOT NULL,
    source           TEXT NOT NULL,
    host             INTEGER NOT NULL,      -- its number in the cluster file
    name             TEXT,
    coordinator      INTEGER,
    epoch            TEXT,
    live_state       TEXT,                  -- the server's state at the poll
    health           TEXT,                  -- fresh | stale | ... as reported
    ready            INTEGER,
    cpu_rows         INTEGER,               -- expert rows computed on the CPU
    gpu_rows         INTEGER,
    batches          INTEGER,
    round_trip_us    INTEGER,
    net_tx_bytes     INTEGER,
    net_rx_bytes     INTEGER,
    failures         INTEGER,
    cpu_pct          REAL,
    ram_used_bytes   INTEGER,
    ram_total_bytes  INTEGER,
    gpus             TEXT,                  -- JSON, one object per card
    PRIMARY KEY (ts, source, host)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS strata_instances (
    source           TEXT PRIMARY KEY,
    last_seen        REAL,
    model            TEXT,
    version          TEXT,
    reachable        INTEGER,
    error            TEXT,
    started          REAL,
    max_context      INTEGER,
    kv_type          TEXT,
    kv_resident      INTEGER,
    slots            INTEGER,               -- "parallel": requests served at once
    expert_slots     INTEGER,
    expert_cache_mib INTEGER,
    arena_mib        INTEGER,
    vram_free_mib    INTEGER,
    spec             INTEGER,
    vision           INTEGER,
    gpu_indices      TEXT,
    gpu_source       TEXT,
    gpu_ts           REAL
);

-- Client-facing requests, read from the proxy in front of vLLM rather than from
-- vLLM itself.  vLLM's /metrics is pre-aggregated and carries no request
-- identity, and its own access log sees only the proxy, so this is the only
-- place a client address exists.  Status and duration are deliberately absent:
-- the proxy logs them on separate lines with no request id, and this workload
-- runs them concurrently, so attributing either to a client would be a guess.
-- See parse_proxy for the measurements behind that.
CREATE TABLE IF NOT EXISTS vllm_client_requests (
    id                    INTEGER PRIMARY KEY,
    ts                    REAL NOT NULL,
    source                TEXT NOT NULL,
    client                TEXT NOT NULL,
    endpoint              TEXT NOT NULL,
    model                 TEXT,
    messages              INTEGER,
    -- Exact, not estimated: the proxy tokenises upstream before forwarding.
    prompt_tokens         INTEGER,
    context_limit         INTEGER,
    max_tokens            INTEGER,
    max_completion_tokens INTEGER,
    stream                INTEGER,
    dedupe_key            TEXT
);
CREATE INDEX IF NOT EXISTS idx_vcr_ts ON vllm_client_requests(source, ts);
CREATE UNIQUE INDEX IF NOT EXISTS idx_vcr_dedupe
    ON vllm_client_requests(dedupe_key);

-- One row per instance: what it is, and when its engine last started (used to
-- detect a restart, after which counters begin again from zero).
CREATE TABLE IF NOT EXISTS vllm_instances (
    source       TEXT PRIMARY KEY,
    last_seen    REAL,
    engine_start REAL,
    model        TEXT,
    reachable    INTEGER,
    error        TEXT,
    info_json    TEXT,
    -- GPU indices this instance's processes actually hold, as a JSON array.
    -- NULL means attribution was not possible (remote instance, no cgroup
    -- visibility, or nvidia-smi cannot be asked) -- which is different from
    -- "[]", meaning asked and holding none.
    gpu_indices  TEXT,
    -- How that was resolved ("cgroup:vllm-qwen38.service", "port:8000", ...)
    -- and when.  Both exist because a stale attribution used to be
    -- indistinguishable from a current one: a failed resolution was COALESCEd
    -- over the last good answer, so a topology change never propagated and the
    -- UI kept presenting weeks-old indices as fact.
    gpu_source   TEXT,
    gpu_ts       REAL
);

CREATE TABLE IF NOT EXISTS rollup_1h (
    bucket        INTEGER NOT NULL,
    model         TEXT    NOT NULL,
    class         TEXT    NOT NULL,
    req_count     INTEGER NOT NULL,
    err_count     INTEGER NOT NULL,
    in_tokens     INTEGER NOT NULL,
    out_tokens    INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    decode_ms_sum REAL    NOT NULL,
    ttft_sum      REAL    NOT NULL,
    ttft_n        INTEGER NOT NULL,
    ttft_max      REAL,
    lat_sum       REAL    NOT NULL,
    lat_n         INTEGER NOT NULL,
    lat_max       REAL,
    queue_sum     REAL    NOT NULL,
    queue_n       INTEGER NOT NULL,
    ttft_hist     TEXT    NOT NULL,
    lat_hist      TEXT    NOT NULL,
    PRIMARY KEY (bucket, model, class)
) WITHOUT ROWID;
"""


def _f(v) -> str:
    """Render a value for a dedupe key; None and missing collapse to ''."""
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def request_key(r: dict) -> str:
    """Stable identity for a request row.

    Built from the journal timestamp (microsecond resolution) plus the fields
    that identify the exchange.  Two genuinely distinct requests would have to
    share a microsecond, an endpoint, a client, a status, a latency and a task
    id to collide.
    """
    return "|".join(_f(r.get(k)) for k in
                    ("ts", "endpoint", "method", "client_ip", "status",
                     "latency_ms", "task_id"))


def image_event_key(e: dict) -> str:
    """Stable identity for a SwarmUI log event.

    Includes the message because several of these repeat verbatim within a
    second (four identical WebAPI errors in the same millisecond appear in this
    host's history), and the timestamp alone would collapse them.
    """
    return "|".join(_f(e.get(k)) for k in
                    ("ts", "source", "kind", "backend_index", "msg", "route"))


def client_request_key(r: dict) -> str:
    """Identity of a proxy REQ line, for replay-safe inserts.

    The proxy logs no request id, so identity is the line's own content: the
    same client asking for the same thing at the same logged second IS the same
    line seen twice, which is what a journal replay produces.  Two genuinely
    distinct requests that collide on all of this are indistinguishable in the
    log as well, so collapsing them is the honest outcome rather than a loss.
    """
    return "|".join(_f(r.get(k)) for k in
                    ("ts", "source", "client", "endpoint", "model",
                     "messages", "prompt_tokens"))


def ninfer_request_key(r: dict) -> str:
    """Identity of a NInfer completion, for replay-safe inserts.

    The engine's own id plus its epoch would almost do, but a journal replay
    can re-deliver lines from a run this collector already read, and epoch is
    counted per reader rather than stamped by the server.  So identity is the
    completion's own content, which a replay reproduces exactly.
    """
    return "|".join(_f(r.get(k)) for k in
                    ("ts", "source", "req_id", "finish", "prompt_tokens",
                     "output_tokens", "ttft_ms", "latency_ms"))


def exllama_request_key(r: dict) -> str:
    """Identity of an exllama completion, for replay-safe inserts."""
    return "|".join(_f(r.get(k)) for k in
                    ("ts", "source", "req_id", "finish", "prompt_tokens",
                     "output_tokens", "ttft_ms", "latency_ms"))


def strata_request_key(r: dict) -> str:
    """Identity of a Strata request.

    Every poll returns the same ring of recent requests, so most of each poll is
    a request already stored.  Strata gives them no id; the start time it stamps
    (to the microsecond) plus the prompt it was given identifies one, and a
    re-poll reproduces both exactly.
    """
    return "|".join(_f(r.get(k)) for k in
                    ("source", "started_ts", "prompt_tokens_total"))


def event_key(e: dict) -> str:
    return "|".join(_f(e.get(k)) for k in ("ts", "kind", "model", "msg", "duration_ms"))


def hist_index(ms: float) -> int:
    for i, b in enumerate(HIST_BOUNDS_MS):
        if ms <= b:
            return i
    return NBUCKETS - 1


def hist_add(acc: list[int], ms: float | None) -> None:
    if ms is not None:
        acc[hist_index(ms)] += 1


def p_from_hist(hist: list[int], q: float) -> float | None:
    """Percentile from summed histogram buckets.

    Returns the upper bound of the bucket containing the target rank -- an
    upper estimate, never an interpolated guess between bounds.  The final
    overflow bucket has no upper bound, so it reports the last finite bound
    as a floor (callers should render it as '>300s').
    """
    total = sum(hist)
    if total == 0:
        return None
    target = q * total
    cum = 0
    for i, c in enumerate(hist):
        cum += c
        if cum >= target:
            return float(HIST_BOUNDS_MS[i]) if i < len(HIST_BOUNDS_MS) else float(HIST_BOUNDS_MS[-1])
    return float(HIST_BOUNDS_MS[-1])


def sum_hists(rows: list[str]) -> list[int]:
    acc = [0] * NBUCKETS
    for raw in rows:
        try:
            h = json.loads(raw)
        except (TypeError, ValueError):
            continue
        for i, c in enumerate(h[:NBUCKETS]):
            acc[i] += c
    return acc


class Store:
    """Thread-safe-enough SQLite wrapper (one connection guarded by a lock).

    WAL mode lets the API and MCP server read while the collector writes.
    """

    def __init__(self, path: str, read_only: bool = False):
        self.path = path
        self.read_only = read_only
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if read_only:
            uri = f"file:{os.path.abspath(path)}?mode=ro"
            self.db = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=5)
        else:
            self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        if not read_only:
            with self.lock:
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=NORMAL")
                self.db.executescript(DDL)
                self._migrate()
                self.db.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)",
                    (str(SCHEMA_VERSION),))
                self.db.commit()
        else:
            self.db.execute("PRAGMA query_only=ON")

    def _migrate(self) -> None:
        """Bring a pre-schema-2 database up to date, in place.

        Schema 2 adds dedupe_key + a unique index to requests and events.  Rows
        written before it have the column NULL, and SQLite counts NULLs as
        distinct, so they are backfilled first; any duplicates already present
        (from a replayed journal) are collapsed before the index is built,
        because CREATE UNIQUE INDEX would otherwise fail.
        """
        # schema 4: per-instance GPU attribution
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(vllm_instances)")}
        if cols and "gpu_indices" not in cols:
            self.db.execute("ALTER TABLE vllm_instances ADD COLUMN gpu_indices TEXT")

        # schema 15: Basalt's SSD share and draft length on the Strata request
        # rows.  Strata and Maya rows, old and new, keep NULL.
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(strata_requests)")}
        if cols:
            for col in ("ssd_share", "draft_len"):
                if col not in cols:
                    self.db.execute(f"ALTER TABLE strata_requests ADD COLUMN {col} REAL")

        # schema 14: Maya's expert tiers on the Strata samples.  Strata rows,
        # old and new, keep NULL: its /metrics has no tiers block.
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(strata_samples)")}
        if cols:
            for col, decl in (("writing", "INTEGER"), ("vram_hit", "REAL"),
                              ("ram_fetch", "REAL"), ("disk_fetch", "REAL"),
                              ("promo", "REAL")):
                if col not in cols:
                    self.db.execute(
                        f"ALTER TABLE strata_samples ADD COLUMN {col} {decl}")

        # schema 10: per-card PCIe throughput (KB/s) from NVML, the one GPU
        # number nvidia-smi does not expose.  Rows written before it keep NULL.
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(gpu_samples)")}
        if cols:
            for col in ("pcie_rx_kbs", "pcie_tx_kbs"):
                if col not in cols:
                    self.db.execute(
                        f"ALTER TABLE gpu_samples ADD COLUMN {col} REAL")

        # schema 8: slot capacity alongside the in-flight gauge, so
        # utilisation is computable rather than just occupancy.
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(ps_samples)")}
        if cols and "slots" not in cols:
            self.db.execute("ALTER TABLE ps_samples ADD COLUMN slots INTEGER")

        # schema 9: which GPUs ollama held at each sample.  Attribution is a
        # point-in-time fact, but the GPU charts cover a window, so without a
        # record over time the pane could only colour history by what happened
        # to be true at render.  Rows written before this keep NULL, which
        # reads as "not known for that sample" rather than "held nothing".
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(ps_samples)")}
        if cols and "gpu_indices" not in cols:
            self.db.execute("ALTER TABLE ps_samples ADD COLUMN gpu_indices TEXT")

        # schema 6: how and when GPU attribution was resolved.
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(vllm_instances)")}
        if cols:
            for col, decl in (("gpu_source", "TEXT"), ("gpu_ts", "REAL")):
                if col not in cols:
                    self.db.execute(
                        f"ALTER TABLE vllm_instances ADD COLUMN {col} {decl}")

        # schema 5: the slot KV capacity a request ran against.  Rows written
        # before it keep NULL, so live-KV occupancy is simply unavailable for
        # them rather than being back-computed from a capacity we never saw.
        cols = {c["name"] for c in self.db.execute("PRAGMA table_info(requests)")}
        if cols and "n_ctx_slot" not in cols:
            self.db.execute("ALTER TABLE requests ADD COLUMN n_ctx_slot INTEGER")

        for table, keyfn, index in (("requests", request_key, "idx_req_dedupe"),
                                    ("events", event_key, "idx_ev_dedupe")):
            cols = {c["name"] for c in self.db.execute(f"PRAGMA table_info({table})")}
            if "dedupe_key" not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN dedupe_key TEXT")
            if self._has_index(index):
                # Already migrated.  The unique index makes both steps below
                # impossible to need, and they are the expensive ones: the
                # backfill scans every NULL row and the collapse is a full scan
                # plus a GROUP BY over the whole table.  Running them on every
                # startup cost that for nothing.
                continue
            self._backfill_dedupe(table, keyfn)
            # Collapse duplicates already present (from a replayed journal),
            # keeping the earliest row, or CREATE UNIQUE INDEX below would fail.
            self.db.execute(
                f"DELETE FROM {table} WHERE id NOT IN"
                f" (SELECT MIN(id) FROM {table} GROUP BY dedupe_key)")
        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_imgev_dedupe"
            " ON image_events(dedupe_key)")
        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_req_dedupe ON requests(dedupe_key)")
        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_ev_dedupe ON events(dedupe_key)")

    def _has_index(self, name: str) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (name,)).fetchone()
        return row is not None

    def _backfill_dedupe(self, table: str, keyfn, batch: int = 5000) -> int:
        """Fill dedupe_key on pre-schema-2 rows, a bounded batch at a time.

        The key is computed in Python, so this cannot be one UPDATE statement.
        Reading the whole table with fetchall() could mean a multi-hundred-MB
        result and a long startup holding the write lock, so rows are taken in
        batches instead; each pass shrinks the candidate set because the rows it
        wrote no longer match.
        """
        done = 0
        while True:
            rows = self.db.execute(
                f"SELECT * FROM {table} WHERE dedupe_key IS NULL LIMIT ?",
                (batch,)).fetchall()
            if not rows:
                return done
            self.db.executemany(
                f"UPDATE {table} SET dedupe_key = ? WHERE id = ?",
                [(keyfn(dict(r)), r["id"]) for r in rows])
            done += len(rows)

    # -- config --------------------------------------------------------------

    def get_config(self, key: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_config(self, key: str, value: str) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO config(key,value,updated_at) VALUES(?,?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value,"
                " updated_at=excluded.updated_at", (key, value, time.time()))

    def delete_config(self, key: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM config WHERE key=?", (key,))

    def all_config(self) -> dict:
        with self.lock:
            rows = self.db.execute("SELECT key, value FROM config").fetchall()
        return {r["key"]: r["value"] for r in rows}

    # -- sources -------------------------------------------------------------

    def list_sources(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id,kind,name,enabled,config_json,created_at,updated_at"
                " FROM sources ORDER BY kind, name").fetchall()
        out = []
        for r in rows:
            try:
                cfg = json.loads(r["config_json"])
            except ValueError:
                cfg = {}
            out.append({"id": r["id"], "kind": r["kind"], "name": r["name"],
                        "enabled": bool(r["enabled"]), "config": cfg,
                        "created_at": r["created_at"], "updated_at": r["updated_at"]})
        return out

    def add_source(self, kind: str, name: str, config: dict, enabled: bool = True) -> int:
        now = time.time()
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO sources(kind,name,enabled,config_json,created_at,updated_at)"
                " VALUES(?,?,?,?,?,?)",
                (kind, name, 1 if enabled else 0, json.dumps(config), now, now))
            self.db.commit()
            return cur.lastrowid

    def update_source(self, source_id: int, name: str | None = None,
                      config: dict | None = None, enabled: bool | None = None) -> None:
        sets, params = [], []
        if name is not None:
            sets.append("name=?"); params.append(name)
        if config is not None:
            sets.append("config_json=?"); params.append(json.dumps(config))
        if enabled is not None:
            sets.append("enabled=?"); params.append(1 if enabled else 0)
        if not sets:
            return
        sets.append("updated_at=?"); params.append(time.time())
        params.append(source_id)
        with self.lock:
            self.db.execute(f"UPDATE sources SET {','.join(sets)} WHERE id=?", tuple(params))
            self.db.commit()

    def get_source(self, source_id: int) -> dict | None:
        return next((s for s in self.list_sources() if s["id"] == source_id), None)

    def source_data_stats(self, kind: str, name: str) -> dict:
        """Rows a source has collected, per table, with the span they cover.

        Shown before a purge so the confirmation names what would actually be
        destroyed rather than asking in the abstract.  `partitioned` is false
        for Ollama, whose tables carry no source column at all -- see
        SOURCE_DATA_TABLES -- so there is nothing there that can be counted or
        deleted per source, and saying so is the honest answer.
        """
        tables = SOURCE_DATA_TABLES.get(kind)
        if tables is None:
            return {"partitioned": False, "tables": {}, "rows": 0,
                    "first_ts": None, "last_ts": None}
        out, total, first, last = {}, 0, None, None
        for table, ts_col in tables["registry"] + tables["history"]:
            span = f", MIN({ts_col}) a, MAX({ts_col}) b" if ts_col else ", NULL a, NULL b"
            row = self.query(f"SELECT COUNT(*) n{span} FROM {table}"  # noqa: S608
                             " WHERE source=?", (name,))[0]
            n = row["n"] or 0
            if not n:
                continue
            out[table] = n
            total += n
            if row["a"] is not None:
                first = row["a"] if first is None else min(first, row["a"])
                last = row["b"] if last is None else max(last, row["b"])
        return {"partitioned": True, "tables": out, "rows": total,
                "first_ts": first, "last_ts": last}

    def delete_source(self, source_id: int, purge: bool = False) -> dict:
        """Remove a source, always clearing its derived registry rows.

        The registry (`vllm_instances`) is live state -- reachability, resident
        model, attributed GPUs -- about an engine that this call is declaring
        gone, and the vLLM instance picker is built from it rather than from
        the `sources` table.  Leaving it behind kept a deleted source in the
        dropdown permanently (nothing prunes that table), and because the
        picker defaults to the first name in sort order, a deleted source could
        capture the tab's default and show its last scrape as `reachable`
        forever.  So clearing it is not optional and not a purge: it is part of
        what deleting a source means.

        Collected history is different -- it is data the user gathered, and
        destroying months of it as a side effect of removing a config entry is
        not something to do silently.  That is what `purge` is for, and the UI
        asks first, naming the row counts from source_data_stats().
        """
        src = self.get_source(source_id)
        removed: dict[str, int] = {}
        with self.lock:
            self.db.execute("DELETE FROM sources WHERE id=?", (source_id,))
            if src:
                tables = SOURCE_DATA_TABLES.get(src["kind"])
                if tables:
                    wanted = list(tables["registry"])
                    if purge:
                        wanted += tables["history"]
                    for table, _ts in wanted:
                        n = self.db.execute(  # noqa: S608
                            f"DELETE FROM {table} WHERE source=?",
                            (src["name"],)).rowcount
                        if n:
                            removed[table] = n
            self.db.commit()
        return removed

    # -- vllm ----------------------------------------------------------------

    def insert_vllm_samples(self, rows: list[tuple]) -> None:
        """rows of (ts, source, metric, labels, model, value, rate)."""
        if not rows:
            return
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO vllm_samples"
                " (ts,source,metric,labels,model,value,rate) VALUES (?,?,?,?,?,?,?)", rows)

    def insert_vllm_hist(self, rows: list[tuple]) -> None:
        """rows of (ts, source, metric, model, bounds, counts, observations, sum_value)."""
        if not rows:
            return
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO vllm_hist"
                " (ts,source,metric,model,bounds,counts,observations,sum_value)"
                " VALUES (?,?,?,?,?,?,?,?)", rows)

    def upsert_vllm_instance(self, source: str, gpu_known: bool = False,
                             **fields) -> None:
        """Record one scrape's view of an instance.

        `gpu_known` says whether this caller actually looked at the GPUs.  It
        matters because the two failure modes need opposite handling:

          * an unreachable scrape looked at nothing, so it must not wipe the
            attribution learned while the engine was up (gpu_known=False, the
            stored value is kept);
          * a reachable scrape that tried and could not attribute has produced a
            real answer -- "no longer knowable" -- and must be allowed to CLEAR
            the old one (gpu_known=True).

        Collapsing those was the bug: a topology change turned resolution into a
        permanent NULL, every NULL was COALESCEd away, and the UI went on
        displaying the indices from before the change.
        """
        cols = ("last_seen", "engine_start", "model", "reachable", "error",
                "info_json", "gpu_indices", "gpu_source", "gpu_ts")
        vals = {c: fields.get(c) for c in cols}
        # Only an authoritative look may overwrite with NULL.
        gpu_set = ("gpu_indices=excluded.gpu_indices,"
                   " gpu_source=excluded.gpu_source, gpu_ts=excluded.gpu_ts"
                   if gpu_known else
                   "gpu_indices=COALESCE(excluded.gpu_indices, gpu_indices),"
                   " gpu_source=COALESCE(excluded.gpu_source, gpu_source),"
                   " gpu_ts=COALESCE(excluded.gpu_ts, gpu_ts)")
        with self.lock:
            self.db.execute(
                "INSERT INTO vllm_instances(source,last_seen,engine_start,model,"
                "reachable,error,info_json,gpu_indices,gpu_source,gpu_ts)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(source) DO UPDATE SET last_seen=excluded.last_seen,"
                " engine_start=COALESCE(excluded.engine_start, engine_start),"
                " model=COALESCE(excluded.model, model),"
                " reachable=excluded.reachable, error=excluded.error,"
                " info_json=COALESCE(excluded.info_json, info_json),"
                f" {gpu_set}",
                (source, vals["last_seen"], vals["engine_start"], vals["model"],
                 vals["reachable"], vals["error"], vals["info_json"],
                 vals["gpu_indices"], vals["gpu_source"], vals["gpu_ts"]))

    # -- meta ----------------------------------------------------------------

    def get_meta(self, key: str, default=None):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, value))

    # -- writes --------------------------------------------------------------

    def insert_request(self, r: dict) -> None:
        cols = ("ts", "started_ts", "model", "endpoint", "method", "class", "status",
                "client_ip", "latency_ms", "ttft_ms", "decode_ms", "total_ms", "queue_ms",
                "prompt_tokens", "prompt_tokens_total", "cached_tokens", "output_tokens",
                "prefill_tps", "decode_tps", "draft_accept", "draft_mean_len", "truncated",
                "context_tokens", "n_ctx_slot", "slot_id", "task_id", "attribution",
                "dedupe_key")
        r = dict(r)
        r["dedupe_key"] = request_key(r)
        placeholders = ",".join("?" * len(cols))
        quoted = ",".join(f'"{c}"' for c in cols)
        with self.lock:
            # OR IGNORE: re-reading the same journal lines is a no-op.
            self.db.execute(
                f"INSERT OR IGNORE INTO requests ({quoted}) VALUES ({placeholders})",
                tuple(r.get(c) for c in cols))

    def insert_event(self, e: dict) -> None:
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO events"
                " (ts,kind,level,model,source,msg,duration_ms,detail_json,dedupe_key)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (e.get("ts"), e.get("kind"), e.get("level"), e.get("model"), e.get("source"),
                 e.get("msg"), e.get("duration_ms"),
                 json.dumps(e["detail"]) if e.get("detail") else None,
                 event_key(e)))

    CACHE_COLS = ("ts", "model", "prompts", "used_mib", "limit_mib", "usage",
                  "token_limit", "est_tokens", "ckpt_used", "ckpt_total", "update_ms",
                  "evictions", "evict_crowded", "evict_invalidated", "restores",
                  "ckpt_created", "saves")

    def insert_cache_sample(self, row: dict) -> None:
        """One prompt-cache gauge sample.

        REPLACE rather than IGNORE on the timestamp: re-reading the same log
        lines must be a no-op, and a second read produces an identical row.
        """
        cols = ",".join(self.CACHE_COLS)
        placeholders = ",".join("?" * len(self.CACHE_COLS))
        with self.lock:
            self.db.execute(
                f"INSERT OR REPLACE INTO ollama_cache_samples ({cols})"
                f" VALUES ({placeholders})",
                tuple(row.get(c) for c in self.CACHE_COLS))

    # -- image generation ----------------------------------------------------

    GEN_COLS = ("source", "prompt_id", "ts", "started_ts", "status", "total_ms",
                "model", "models_json", "node_count", "cached_nodes",
                "error_node", "error_type", "error_message")

    def insert_image_generation(self, row: dict) -> None:
        """One generation, keyed by (source, prompt_id).

        REPLACE rather than IGNORE: a generation seen while still running is
        re-polled once it finishes, and the finished view supersedes it.
        """
        cols = ",".join(self.GEN_COLS)
        placeholders = ",".join("?" * len(self.GEN_COLS))
        with self.lock:
            self.db.execute(
                f"INSERT OR REPLACE INTO image_generations ({cols})"
                f" VALUES ({placeholders})",
                tuple(row.get(c) for c in self.GEN_COLS))

    SAMPLE_COLS = ("ts", "source", "backend", "status", "queue_running",
                   "queue_pending", "live_gens", "waiting_gens", "loading_models",
                   "vram_total", "vram_free", "torch_vram_total", "torch_vram_free",
                   "gpu_indices")

    def insert_image_sample(self, row: dict) -> None:
        cols = ",".join(self.SAMPLE_COLS)
        placeholders = ",".join("?" * len(self.SAMPLE_COLS))
        with self.lock:
            self.db.execute(
                f"INSERT OR REPLACE INTO image_samples ({cols})"
                f" VALUES ({placeholders})",
                tuple(row.get(c, "" if c == "backend" else None)
                      for c in self.SAMPLE_COLS))

    def insert_image_event(self, e: dict) -> None:
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO image_events"
                " (ts,source,kind,level,backend_index,model,user,route,prep_ms,"
                "  gen_ms,msg,detail_json,dedupe_key)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (e.get("ts"), e.get("source"), e.get("kind"), e.get("level"),
                 e.get("backend_index"), e.get("model"), e.get("user"),
                 e.get("route"), e.get("prep_ms"), e.get("gen_ms"), e.get("msg"),
                 json.dumps(e["detail"]) if e.get("detail") else None,
                 image_event_key(e)))

    def insert_gpu_samples(self, ts: float, gpus: list[dict]) -> None:
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO gpu_samples"
                " (ts,gpu_index,name,util_pct,mem_used,mem_total,temp_c,power_w,"
                "  pcie_rx_kbs,pcie_tx_kbs)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(ts, g["index"], g.get("name"), g.get("util_pct"), g.get("mem_used"),
                  g.get("mem_total"), g.get("temp_c"), g.get("power_w"),
                  g.get("pcie_rx_kbs"), g.get("pcie_tx_kbs")) for g in gpus])

    def insert_ps_sample(self, ts: float, loaded_count: int, models: list,
                         inflight: int, slots: int | None = None,
                         gpu_indices: list[int] | None = None) -> None:
        """One /api/ps sample.

        `gpu_indices` is the attribution at that moment: a list (possibly
        empty, meaning "resolved, and it held nothing") or None for "could not
        resolve".  Stored per sample because the GPU charts span a window and
        ollama's runner comes and goes within one -- see gpu_window().
        """
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO ps_samples"
                " (ts,loaded_count,models_json,inflight,slots,gpu_indices)"
                " VALUES (?,?,?,?,?,?)",
                (ts, loaded_count, json.dumps(models), inflight, slots,
                 None if gpu_indices is None else json.dumps(gpu_indices)))

    def insert_client_request(self, row: dict) -> None:
        """One proxy-observed client request, ignored if already stored."""
        row = dict(row)
        row["dedupe_key"] = client_request_key(row)
        cols = ("ts", "source", "client", "endpoint", "model", "messages",
                "prompt_tokens", "context_limit", "max_tokens",
                "max_completion_tokens", "stream", "dedupe_key")
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO vllm_client_requests"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(row.get(c) for c in cols))

    NINFER_REQUEST_COLS = (
        "ts", "started_ts", "source", "epoch", "req_id", "model", "endpoint",
        "stream", "messages", "max_tokens", "tools", "thinking", "finish",
        "tool_calls", "error", "prompt_tokens", "cached_tokens",
        "prompt_tokens_total", "output_tokens", "reuse", "ttft_ms",
        "latency_ms", "decode_ms", "prefill_tps", "decode_tps", "speculator",
        "draft_mean_len", "draft_accept", "paired", "dedupe_key")

    def insert_ninfer_request(self, row: dict) -> None:
        row = dict(row)
        row["dedupe_key"] = ninfer_request_key(row)
        cols = self.NINFER_REQUEST_COLS
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO ninfer_requests"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(row.get(c) for c in cols))

    def insert_ninfer_sample(self, row: dict) -> None:
        cols = ("ts", "source", "interval_s", "prefill_tps", "decode_tps",
                "running", "prefilling", "decode_ready", "waiting",
                "avg_decode_batch")
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO ninfer_samples"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(row.get(c) for c in cols))

    def insert_ninfer_client_samples(self, ts: float, source: str,
                                     counts: dict) -> None:
        """One socket-table reading: how many connections each peer holds."""
        if not counts:
            return
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO ninfer_client_samples"
                " (ts,source,client,conns) VALUES (?,?,?,?)",
                [(ts, source, c, n) for c, n in counts.items()])

    def upsert_ninfer_instance(self, source: str, **fields) -> None:
        cols = ("last_seen", "model", "reachable", "error", "kv_tokens",
                "load_ms", "gpu_indices", "gpu_source", "gpu_ts")
        sets = ",".join(f"{c}=excluded.{c}" for c in cols)
        with self.lock:
            self.db.execute(
                f"INSERT INTO ninfer_instances (source,{','.join(cols)})"
                f" VALUES ({','.join('?' * (len(cols) + 1))})"
                f" ON CONFLICT(source) DO UPDATE SET {sets}",
                (source, *(fields.get(c) for c in cols)))

    # -- exllama -----------------------------------------------------------

    EXLLAMA_REQUEST_COLS = (
        "ts", "started_ts", "source", "epoch", "req_id", "model", "endpoint",
        "stream", "max_tokens", "tool_calls", "finish", "error",
        "prompt_tokens", "cached_tokens", "prompt_tokens_total",
        "output_tokens", "ttft_ms", "latency_ms", "prefill_ms", "decode_ms",
        "prefill_tps", "decode_tps", "draft_accept", "draft_mean_len",
        "paired", "dedupe_key")

    def insert_exllama_request(self, row: dict) -> None:
        row = dict(row)
        row["dedupe_key"] = exllama_request_key(row)
        cols = self.EXLLAMA_REQUEST_COLS
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO exllama_requests"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(row.get(c) for c in cols))

    def insert_exllama_cache_sample(self, ts: float, source: str,
                                    used_tokens, max_tokens,
                                    active_jobs, pending_jobs,
                                    hit_rate) -> None:
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO exllama_cache_samples"
                " (ts,source,used_tokens,max_tokens,active_jobs,pending_jobs,"
                "  hit_rate) VALUES (?,?,?,?,?,?,?)",
                (ts, source, used_tokens, max_tokens, active_jobs,
                 pending_jobs, hit_rate))

    def upsert_exllama_instance(self, source: str, **fields) -> None:
        cols = ("last_seen", "model", "reachable", "error", "max_seq_len",
                "cache_size", "load_ms", "gpu_indices", "gpu_source", "gpu_ts")
        sets = ",".join(f"{c}=excluded.{c}" for c in cols)
        with self.lock:
            self.db.execute(
                f"INSERT INTO exllama_instances (source,{','.join(cols)})"
                f" VALUES ({','.join('?' * (len(cols) + 1))})"
                f" ON CONFLICT(source) DO UPDATE SET {sets}",
                (source, *(fields.get(c) for c in cols)))

    # -- strata ------------------------------------------------------------

    STRATA_REQUEST_COLS = (
        "ts", "started_ts", "source", "model", "finish", "prompt_tokens",
        "cached_tokens", "prompt_tokens_total", "output_tokens", "ttft_ms",
        "latency_ms", "prefill_ms", "decode_ms", "prefill_tps", "decode_tps",
        "expert_hit_rate", "pcie_share", "ram_blobs", "file_blobs", "file_mb",
        "drafts_offered", "drafts_accepted", "draft_accept",
        "reasoning_recoveries", "dedupe_key", "ssd_share", "draft_len")

    def insert_strata_request(self, row: dict) -> bool:
        """Store one finished request; False when it was already stored."""
        row = dict(row)
        row["dedupe_key"] = strata_request_key(row)
        cols = self.STRATA_REQUEST_COLS
        with self.lock:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO strata_requests"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(row.get(c) for c in cols))
        return cur.rowcount > 0

    STRATA_SAMPLE_COLS = (
        "ts", "source", "state", "running", "queued", "kv_tokens", "kv_max",
        "kv_resident", "prompt_read", "prompt_total", "decode_tps",
        "prefill_tps", "host_pcie_rx_mb", "host_pcie_tx_mb", "cpu_pct",
        "ram_used_bytes", "ram_total_bytes", "conv_cache_bytes",
        "conv_cache_parked", "writing", "vram_hit", "ram_fetch", "disk_fetch",
        "promo")

    def insert_strata_sample(self, row: dict) -> None:
        cols = self.STRATA_SAMPLE_COLS
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO strata_samples"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                tuple(row.get(c) for c in cols))

    BASALT_NODE_COLS = (
        "ts", "source", "host", "name", "coordinator", "epoch", "live_state",
        "health", "ready", "cpu_rows", "gpu_rows", "batches", "round_trip_us",
        "net_tx_bytes", "net_rx_bytes", "failures", "cpu_pct",
        "ram_used_bytes", "ram_total_bytes", "gpus")

    def insert_basalt_nodes(self, rows: list[dict]) -> None:
        cols = self.BASALT_NODE_COLS
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO basalt_nodes"
                f" ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                [tuple(r.get(c) for c in cols) for r in rows])

    def upsert_strata_instance(self, source: str, **fields) -> None:
        cols = ("last_seen", "model", "version", "reachable", "error", "started",
                "max_context", "kv_type", "kv_resident", "slots", "expert_slots",
                "expert_cache_mib", "arena_mib", "vram_free_mib", "spec",
                "vision", "gpu_indices", "gpu_source", "gpu_ts")
        # While another engine holds the port the configuration is unknown, not
        # gone: keep the last one Strata stated.  Reachability and the error
        # are what each poll found, so they are always replaced.
        fresh = ("last_seen", "reachable", "error")
        sets = ",".join(f"{c}=excluded.{c}" if c in fresh
                        else f"{c}=COALESCE(excluded.{c},{c})" for c in cols)
        with self.lock:
            self.db.execute(
                f"INSERT INTO strata_instances (source,{','.join(cols)})"
                f" VALUES ({','.join('?' * (len(cols) + 1))})"
                f" ON CONFLICT(source) DO UPDATE SET {sets}",
                (source, *(fields.get(c) for c in cols)))

    def commit(self) -> None:
        with self.lock:
            self.db.commit()

    def commit_nowait(self) -> bool:
        """Commit only if the lock is free.  Safe to call from a signal handler.

        A signal handler runs on the main thread between bytecodes, so blocking
        on a lock a worker thread happens to hold could deadlock.  Skipping is
        safe here: writes are committed every second anyway, and inserts are
        idempotent, so at worst a restart re-reads a second of journal and
        discards the duplicates.
        """
        if not self.lock.acquire(blocking=False):
            return False
        try:
            self.db.commit()
            return True
        finally:
            self.lock.release()

    # -- rollups -------------------------------------------------------------

    def rebuild_rollups(self, since: float, until: float) -> int:
        """(Re)build 1m and 1h rollups for [since, until) from raw requests.

        Idempotent: a bucket is fully recomputed, so re-running over a window
        that was already rolled up changes nothing.  Cheap enough to re-run the
        trailing few minutes on every tick, which is how late-arriving rows
        (the correlator can lag a request by seconds) get folded in.
        """
        written = 0
        for table, period in (("rollup_1m", 60), ("rollup_1h", 3600)):
            b0 = int(since // period) * period
            b1 = int(until // period) * period + period
            with self.lock:
                rows = self.db.execute(
                    "SELECT * FROM requests WHERE ts >= ? AND ts < ?", (b0, b1)).fetchall()
            agg: dict[tuple, dict] = {}
            for r in rows:
                key = (int(r["ts"] // period) * period, r["model"] or "", r["class"])
                a = agg.get(key)
                if a is None:
                    a = agg[key] = {
                        "req": 0, "err": 0, "in": 0, "out": 0, "cached": 0, "dec_ms": 0.0,
                        "ttft_sum": 0.0, "ttft_n": 0, "ttft_max": None,
                        "lat_sum": 0.0, "lat_n": 0, "lat_max": None,
                        "q_sum": 0.0, "q_n": 0,
                        "ttft_h": [0] * NBUCKETS, "lat_h": [0] * NBUCKETS,
                    }
                a["req"] += 1
                if r["status"] and r["status"] >= 400:
                    a["err"] += 1
                a["in"] += r["prompt_tokens"] or 0
                a["out"] += r["output_tokens"] or 0
                a["cached"] += r["cached_tokens"] or 0
                a["dec_ms"] += r["decode_ms"] or 0.0
                if r["ttft_ms"] is not None:
                    a["ttft_sum"] += r["ttft_ms"]; a["ttft_n"] += 1
                    a["ttft_max"] = max(a["ttft_max"] or 0, r["ttft_ms"])
                    hist_add(a["ttft_h"], r["ttft_ms"])
                if r["latency_ms"] is not None:
                    a["lat_sum"] += r["latency_ms"]; a["lat_n"] += 1
                    a["lat_max"] = max(a["lat_max"] or 0, r["latency_ms"])
                    hist_add(a["lat_h"], r["latency_ms"])
                if r["queue_ms"] is not None:
                    a["q_sum"] += r["queue_ms"]; a["q_n"] += 1

            with self.lock:
                self.db.execute(f"DELETE FROM {table} WHERE bucket >= ? AND bucket < ?", (b0, b1))
                self.db.executemany(
                    f"INSERT INTO {table} (bucket,model,class,req_count,err_count,in_tokens,"
                    "out_tokens,cached_tokens,decode_ms_sum,ttft_sum,ttft_n,ttft_max,lat_sum,"
                    "lat_n,lat_max,queue_sum,queue_n,ttft_hist,lat_hist)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(k[0], k[1], k[2], a["req"], a["err"], a["in"], a["out"], a["cached"],
                      a["dec_ms"], a["ttft_sum"], a["ttft_n"], a["ttft_max"], a["lat_sum"],
                      a["lat_n"], a["lat_max"], a["q_sum"], a["q_n"],
                      json.dumps(a["ttft_h"]), json.dumps(a["lat_h"]))
                     for k, a in agg.items()])
                self.db.commit()
            written += len(agg)
        return written

    def prune(self, raw_retention_days: float, sample_retention_days: float = 30.0,
              rollup_1m_days: float = 0.0, rollup_1h_days: float = 0.0) -> dict:
        """Drop rows past retention.

        The rollups default to 0, meaning keep forever, which is the behaviour
        they have always had: they exist so that a chart outlives the raw rows
        it was built from, and a default that silently deleted history on
        upgrade would be a poor trade for the space it saves.

        They are also the only tables here with no natural ceiling.  A minute
        rollup is one row per model per class that saw traffic, so its cost
        follows traffic rather than the calendar -- which is why it is worth
        being able to bound, and why the hour rollup, 36x coarser, is usually
        worth keeping forever even when the minute one is capped.
        """
        now = time.time()
        raw_cut = now - raw_retention_days * 86400
        samp_cut = now - sample_retention_days * 86400
        with self.lock:
            n_req = self.db.execute("DELETE FROM requests WHERE ts < ?", (raw_cut,)).rowcount
            n_gpu = self.db.execute("DELETE FROM gpu_samples WHERE ts < ?", (samp_cut,)).rowcount
            n_ps = self.db.execute("DELETE FROM ps_samples WHERE ts < ?", (samp_cut,)).rowcount
            n_cache = self.db.execute("DELETE FROM ollama_cache_samples WHERE ts < ?",
                                      (samp_cut,)).rowcount
            # Generations are the image equivalent of a request row, so they
            # follow raw retention; the gauges and the log timeline follow the
            # sample retention like every other polled series.
            n_ig = self.db.execute("DELETE FROM image_generations WHERE ts < ?",
                                   (raw_cut,)).rowcount
            n_is = self.db.execute("DELETE FROM image_samples WHERE ts < ?",
                                   (samp_cut,)).rowcount
            n_ie = self.db.execute("DELETE FROM image_events WHERE ts < ?",
                                   (samp_cut,)).rowcount
            n_ev = self.db.execute("DELETE FROM events WHERE ts < ?", (samp_cut,)).rowcount
            n_vs = self.db.execute("DELETE FROM vllm_samples WHERE ts < ?", (samp_cut,)).rowcount
            n_vh = self.db.execute("DELETE FROM vllm_hist WHERE ts < ?", (samp_cut,)).rowcount
            # Per-request rows, so they follow the raw window, not the sample one.
            n_vcr = self.db.execute("DELETE FROM vllm_client_requests WHERE ts < ?",
                                    (raw_cut,)).rowcount
            n_nr = self.db.execute("DELETE FROM ninfer_requests WHERE ts < ?",
                                   (raw_cut,)).rowcount
            n_ns = self.db.execute("DELETE FROM ninfer_samples WHERE ts < ?",
                                   (samp_cut,)).rowcount
            n_ncs = self.db.execute("DELETE FROM ninfer_client_samples WHERE ts < ?",
                                   (samp_cut,)).rowcount
            n_er = self.db.execute("DELETE FROM exllama_requests WHERE ts < ?",
                                   (raw_cut,)).rowcount
            n_eck = self.db.execute("DELETE FROM exllama_cache_samples WHERE ts < ?",
                                     (samp_cut,)).rowcount
            n_sr = self.db.execute("DELETE FROM strata_requests WHERE ts < ?",
                                   (raw_cut,)).rowcount
            n_ss = self.db.execute("DELETE FROM strata_samples WHERE ts < ?",
                                   (samp_cut,)).rowcount
            n_bn = self.db.execute("DELETE FROM basalt_nodes WHERE ts < ?",
                                   (samp_cut,)).rowcount
            # 0 means keep forever, so no cutoff is computed at all -- distinct
            # from a cutoff of now, which would delete everything.
            n_r1m = n_r1h = 0
            if rollup_1m_days > 0:
                n_r1m = self.db.execute("DELETE FROM rollup_1m WHERE bucket < ?",
                                        (now - rollup_1m_days * 86400,)).rowcount
            if rollup_1h_days > 0:
                n_r1h = self.db.execute("DELETE FROM rollup_1h WHERE bucket < ?",
                                        (now - rollup_1h_days * 86400,)).rowcount
            self.db.commit()
        return {"requests": n_req, "gpu_samples": n_gpu, "ps_samples": n_ps,
                "ollama_cache_samples": n_cache, "events": n_ev,
                "vllm_samples": n_vs, "vllm_hist": n_vh,
                "image_generations": n_ig, "image_samples": n_is,
                "image_events": n_ie, "rollup_1m": n_r1m, "rollup_1h": n_r1h,
                "vllm_client_requests": n_vcr,
                "ninfer_requests": n_nr, "ninfer_samples": n_ns,
                "ninfer_client_samples": n_ncs,
                "exllama_requests": n_er,
                "exllama_cache_samples": n_eck,
                "strata_requests": n_sr, "strata_samples": n_ss,
                "basalt_nodes": n_bn}

    # -- reads ---------------------------------------------------------------

    def has_column(self, table: str, column: str) -> bool:
        """Whether a column exists, for readers that may predate a migration.

        Migrations only run on a read-write open, deliberately: a read-only
        consumer must not mutate the file.  So the MCP server, which is always
        read-only, can be running new code against a database the collector has
        not upgraded yet -- and a query naming a new column would raise instead
        of degrading.
        """
        try:
            with self.lock:
                cols = {c["name"] for c in
                        self.db.execute(f"PRAGMA table_info({table})")}
        except sqlite3.Error:
            return False
        return column in cols

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, params).fetchall()
