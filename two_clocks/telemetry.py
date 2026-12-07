"""Engine telemetry: counters, histograms and the buffered JSONL step trace.

``Telemetry`` keeps plain Python values only.  It never reads a GPU tensor and
never synchronises the device: the engine reports host-clock times at points
where it already has host-ready values.  The step trace is buffered in memory
and written by :meth:`flush_trace` only, so the timed loop performs no file
I/O (DESIGN D.1, D.2).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from two_clocks.constants import D_BUCKETS

_MARGIN_BIN_WIDTH = 0.5


def bucket_label(d: int) -> str:
    """Return the DESIGN B.5 bucket label for a drift length ``d``."""
    value = max(0, int(d))
    for index, (low, high) in enumerate(D_BUCKETS):
        if low <= value <= high:
            if index == 0:
                return "0"
            return f"{low}-{high}"
    low, high = D_BUCKETS[-1]
    return f"{low}-{high}"


def _margin_bin(margin: float) -> str:
    """Map a margin in logit units to a stable histogram bin label."""
    if not math.isfinite(margin) or margin < 0.0:
        return "<0"
    index = int(math.floor(margin / _MARGIN_BIN_WIDTH))
    return f"{index * _MARGIN_BIN_WIDTH:.1f}"


def _bump(histogram: dict[str, int], key: str, amount: int = 1) -> None:
    histogram[key] = histogram.get(key, 0) + amount


class Telemetry:
    """Per-engine counters (DESIGN D.1) and the buffered step trace (D.2)."""

    def __init__(self, trace_path: str | None) -> None:
        self.trace_path = trace_path

        self.steps_total = 0
        self.step_wall_ms: list[float] = []
        self.decode_forwards_per_step: dict[str, int] = {}
        self.decode_batch_rows_hist: dict[str, int] = {}
        self.prefill_chunks_per_step_hist: dict[str, int] = {}
        self.prefill_chunk_tokens_hist: dict[str, int] = {}
        self.guard_rows_checked = 0
        self.guard_tier2_total = 0
        self.guard_tier3_total = 0
        self.guard_tier3_forwards = 0
        self.margin_hist_by_d: dict[str, dict[str, int]] = {}
        self.exact_sticky_requests = 0
        self.flips_outside_band = 0
        self.paranoid_delta1_max_by_d: dict[str, float] = {}
        self.prefix_lookups = 0
        self.prefix_hit_chunks = 0
        self.prefix_saved_tokens = 0
        self.prefix_full_hits = 0
        self.prefix_nodes = 0
        self.prefix_bytes = 0
        self.prefix_bytes_peak = 0
        self.prefix_evictions = 0
        self.admissions = 0
        self.max_queue_len = 0
        self.active_max = 0
        self.commits_total = 0
        self.max_commits_per_request_per_step = 0
        self.req_ttft_engine_ms: dict[str, float] = {}
        self.req_max_gap_engine_ms: dict[str, float] = {}
        self.decode_ms: list[float] = []
        self.prefill_ms: list[float] = []
        self.guard_ms: list[float] = []

        # Bookkeeping that is not part of the public snapshot.
        self._t_seen_ms: dict[str, float] = {}
        self._first_emit_ms: dict[str, float] = {}
        self._last_emit_ms: dict[str, float] = {}
        self._step_decode_forwards = 0
        self._step_prefill_chunks = 0
        self._step_decode_ms = 0.0
        self._step_prefill_ms = 0.0
        self._trace_records: list[dict[str, Any]] = []

    # -- request bookkeeping ------------------------------------------------

    def note_arrival(self, rid: str, t_seen_ms: float) -> None:
        """Remember the engine-clock ingest time used for TTFT."""
        self._t_seen_ms[rid] = float(t_seen_ms)

    # -- callbacks ----------------------------------------------------------

    def on_step(self, t_start_ms: float, t_end_ms: float, record: dict) -> None:
        """Close one engine step: wall time, histograms and trace record."""
        self.steps_total += 1
        self.step_wall_ms.append(max(0.0, float(t_end_ms - t_start_ms)))

        _bump(
            self.decode_forwards_per_step,
            str(self._step_decode_forwards),
        )
        _bump(self.prefill_chunks_per_step_hist, str(self._step_prefill_chunks))

        decode_ms = record.get("decode_ms", self._step_decode_ms)
        prefill_ms = record.get("prefill_ms", self._step_prefill_ms)
        guard_ms = record.get("guard_ms", 0.0)
        self.decode_ms.append(float(decode_ms))
        self.prefill_ms.append(float(prefill_ms))
        self.guard_ms.append(float(guard_ms))

        if "queue_len" in record:
            self.max_queue_len = max(self.max_queue_len, int(record["queue_len"]))
        if "active" in record:
            self.active_max = max(self.active_max, int(record["active"]))

        self._trace_records.append(record)
        self._step_decode_forwards = 0
        self._step_prefill_chunks = 0
        self._step_decode_ms = 0.0
        self._step_prefill_ms = 0.0

    def on_decode(self, rows: int, forwards: int, ms: float) -> None:
        """Record one batched decode forward and its B=1 forwards."""
        rows = int(rows)
        if rows > 0:
            _bump(self.decode_batch_rows_hist, str(rows))
            self.guard_rows_checked += rows
        self._step_decode_forwards += int(forwards)
        self._step_decode_ms += float(ms)

    def on_fallback(
        self, rid: str, tier: int, margin: float, d: int, forwards: int
    ) -> None:
        """Record a row that left the batched path for tier 2 or tier 3."""
        if tier >= 2:
            self.guard_tier2_total += 1
        if tier >= 3:
            self.guard_tier3_total += 1
            self.guard_tier3_forwards += int(forwards)

    def record_margin(self, d: int, margin: float) -> None:
        """Add one guarded row's ``m1`` to the per-``d`` margin histogram."""
        label = bucket_label(d)
        bins = self.margin_hist_by_d.setdefault(label, {})
        _bump(bins, _margin_bin(float(margin)))

    def on_prefill(self, rid: str, chunk_index: int, tokens: int, ms: float) -> None:
        """Record one oracle-shaped prefill chunk."""
        _bump(self.prefill_chunk_tokens_hist, str(int(tokens)))
        self._step_prefill_chunks += 1
        self._step_prefill_ms += float(ms)

    def on_prefix(
        self, rid: str, chunks: int, saved_tokens: int, full: bool
    ) -> None:
        """Record trie reuse for one admission or lazy re-match."""
        self.prefix_hit_chunks += int(chunks)
        self.prefix_saved_tokens += int(saved_tokens)
        if full:
            self.prefix_full_hits += 1

    def on_emit(self, rid: str, t_ms: float, step_commits: int) -> None:
        """Record one committed token for ``rid``."""
        self.commits_total += 1
        self.max_commits_per_request_per_step = max(
            self.max_commits_per_request_per_step, int(step_commits)
        )
        t_ms = float(t_ms)
        if rid not in self._first_emit_ms:
            self._first_emit_ms[rid] = t_ms
        else:
            gap = t_ms - self._last_emit_ms[rid]
            self.req_max_gap_engine_ms[rid] = max(
                self.req_max_gap_engine_ms.get(rid, 0.0), gap
            )
        self._last_emit_ms[rid] = t_ms

    # -- output -------------------------------------------------------------

    def _ttft_by_request(self) -> dict[str, float]:
        ttft: dict[str, float] = {}
        for rid, first in self._first_emit_ms.items():
            if rid in self._t_seen_ms:
                ttft[rid] = first - self._t_seen_ms[rid]
        return ttft

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe copy of every counter (DESIGN D.1)."""
        checked = self.guard_rows_checked
        fallback_rate = float(self.guard_tier2_total) / checked if checked else 0.0
        return {
            "steps_total": self.steps_total,
            "step_wall_ms": [float(value) for value in self.step_wall_ms],
            "decode_forwards_per_step": dict(self.decode_forwards_per_step),
            "decode_batch_rows_hist": dict(self.decode_batch_rows_hist),
            "prefill_chunks_per_step_hist": dict(self.prefill_chunks_per_step_hist),
            "prefill_chunk_tokens_hist": dict(self.prefill_chunk_tokens_hist),
            "guard_rows_checked": self.guard_rows_checked,
            "guard_tier2_total": self.guard_tier2_total,
            "guard_tier3_total": self.guard_tier3_total,
            "guard_tier3_forwards": self.guard_tier3_forwards,
            "fallback_rate": fallback_rate,
            "margin_hist_by_d": {
                label: dict(bins) for label, bins in self.margin_hist_by_d.items()
            },
            "exact_sticky_requests": self.exact_sticky_requests,
            "flips_outside_band": self.flips_outside_band,
            "paranoid_delta1_max_by_d": {
                label: float(value)
                for label, value in self.paranoid_delta1_max_by_d.items()
            },
            "prefix_lookups": self.prefix_lookups,
            "prefix_hit_chunks": self.prefix_hit_chunks,
            "prefix_saved_tokens": self.prefix_saved_tokens,
            "prefix_full_hits": self.prefix_full_hits,
            "prefix_nodes": self.prefix_nodes,
            "prefix_bytes": self.prefix_bytes,
            "prefix_bytes_peak": self.prefix_bytes_peak,
            "prefix_evictions": self.prefix_evictions,
            "admissions": self.admissions,
            "max_queue_len": self.max_queue_len,
            "active_max": self.active_max,
            "commits_total": self.commits_total,
            "max_commits_per_request_per_step": (
                self.max_commits_per_request_per_step
            ),
            "req_ttft_engine_ms": self._ttft_by_request(),
            "req_max_gap_engine_ms": dict(self.req_max_gap_engine_ms),
            "decode_ms": [float(value) for value in self.decode_ms],
            "prefill_ms": [float(value) for value in self.prefill_ms],
            "guard_ms": [float(value) for value in self.guard_ms],
        }

    def flush_trace(self) -> None:
        """Write the buffered JSONL trace once, at the end of the run."""
        if not self.trace_path:
            return
        path = Path(self.trace_path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for record in self._trace_records:
                handle.write(json.dumps(record, separators=(",", ":")))
                handle.write("\n")
