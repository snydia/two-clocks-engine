"""Telemetry counters and the buffered JSONL step trace (DESIGN D.1, D.2)."""

from __future__ import annotations

import json

from two_clocks.telemetry import Telemetry

TRACE_RECORD = {
    "step": 17,
    "t_start_ms": 412.3,
    "t_end_ms": 449.8,
    "arrivals": ["b4"],
    "admitted": ["b4"],
    "decode_rows": 7,
    "decode_ms": 31.2,
    "fallbacks": [{"rid": "b2", "tier": 2, "margin": 0.41, "d": 3}],
    "prefill": [{"rid": "b4", "chunk_index": 0, "tokens": 128, "ms": 34.0}],
    "prefix_hits": [{"rid": "b9", "chunks": 2, "full": True}],
    "emits": [["b0", 13], ["b9", 4]],
    "queue_len": 3,
    "active": 8,
}

DOCUMENTED_KEYS = {
    "steps_total",
    "step_wall_ms",
    "decode_forwards_per_step",
    "decode_batch_rows_hist",
    "prefill_chunks_per_step_hist",
    "prefill_chunk_tokens_hist",
    "guard_rows_checked",
    "guard_tier2_total",
    "guard_tier3_total",
    "guard_tier3_forwards",
    "fallback_rate",
    "margin_hist_by_d",
    "exact_sticky_requests",
    "flips_outside_band",
    "paranoid_delta1_max_by_d",
    "prefix_lookups",
    "prefix_hit_chunks",
    "prefix_saved_tokens",
    "prefix_full_hits",
    "prefix_nodes",
    "prefix_bytes",
    "prefix_evictions",
    "admissions",
    "max_queue_len",
    "active_max",
    "commits_total",
    "max_commits_per_request_per_step",
    "req_ttft_engine_ms",
    "req_max_gap_engine_ms",
    "decode_ms",
    "prefill_ms",
    "guard_ms",
}


def test_counters_move_as_design_d1_specifies() -> None:
    telemetry = Telemetry(None)
    telemetry.note_arrival("a", 10.0)
    telemetry.note_arrival("b", 12.0)

    telemetry.on_decode(rows=3, forwards=1, ms=2.5)
    telemetry.on_decode(rows=0, forwards=2, ms=1.5)  # exact-mode B=1 forwards

    telemetry.on_fallback("a", tier=2, margin=0.2, d=0, forwards=1)
    telemetry.on_fallback("b", tier=3, margin=0.1, d=4, forwards=3)

    telemetry.on_prefill("c", chunk_index=0, tokens=128, ms=4.0)
    telemetry.on_prefill("c", chunk_index=1, tokens=72, ms=3.0)

    telemetry.on_prefix("d", chunks=2, saved_tokens=256, full=False)
    telemetry.on_prefix("e", chunks=1, saved_tokens=128, full=True)

    telemetry.on_emit("a", 12.0, 1)
    telemetry.on_emit("a", 15.0, 2)
    telemetry.on_emit("b", 20.0, 3)

    telemetry.on_step(10.0, 20.0, dict(TRACE_RECORD))

    status = telemetry.snapshot()
    assert status["steps_total"] == 1
    assert status["step_wall_ms"] == [10.0]
    assert status["decode_forwards_per_step"] == {"3": 1}
    assert status["decode_batch_rows_hist"] == {"3": 1}
    assert status["guard_rows_checked"] == 3
    assert status["prefill_chunks_per_step_hist"] == {"2": 1}
    assert status["prefill_chunk_tokens_hist"] == {"128": 1, "72": 1}
    assert status["guard_tier2_total"] == 2
    assert status["guard_tier3_total"] == 1
    assert status["guard_tier3_forwards"] == 3
    assert status["prefix_lookups"] == 0
    assert status["prefix_hit_chunks"] == 3
    assert status["prefix_saved_tokens"] == 384
    assert status["prefix_full_hits"] == 1
    assert status["commits_total"] == 3
    assert status["max_commits_per_request_per_step"] == 3
    # ``on_step`` prefers an explicit record value, else the step accumulator.
    assert status["decode_ms"] == [31.2]
    assert status["prefill_ms"] == [7.0]
    assert status["guard_ms"] == [0.0]
    assert status["max_queue_len"] == 3
    assert status["active_max"] == 8


def test_fallback_rate_is_tier2_over_guard_rows() -> None:
    telemetry = Telemetry(None)
    telemetry.on_decode(rows=4, forwards=1, ms=1.0)
    telemetry.on_decode(rows=6, forwards=1, ms=1.0)
    telemetry.on_fallback("a", tier=2, margin=0.1, d=0, forwards=1)
    assert telemetry.snapshot()["guard_rows_checked"] == 10
    assert telemetry.snapshot()["fallback_rate"] == 0.1

    telemetry.on_fallback("b", tier=3, margin=0.1, d=5, forwards=4)
    snapshot = telemetry.snapshot()
    assert snapshot["guard_tier2_total"] == 2
    assert snapshot["fallback_rate"] == 2 / 10


def test_fallback_rate_is_zero_without_guarded_rows() -> None:
    telemetry = Telemetry(None)
    assert telemetry.snapshot()["fallback_rate"] == 0.0
    telemetry.on_fallback("a", tier=2, margin=0.0, d=0, forwards=1)
    # Tier-2 rows without a batched row counted is a degenerate state, but the
    # ratio must not divide by zero.
    assert telemetry.snapshot()["fallback_rate"] == 0.0


def test_emit_timing_feeds_engine_ttft_and_gap() -> None:
    telemetry = Telemetry(None)
    telemetry.note_arrival("a", 100.0)
    telemetry.on_emit("a", 104.0, 1)
    telemetry.on_emit("a", 107.5, 2)
    telemetry.on_emit("a", 111.0, 3)

    status = telemetry.snapshot()
    assert status["req_ttft_engine_ms"] == {"a": 4.0}
    assert status["req_max_gap_engine_ms"] == {"a": 3.5}


def test_record_margin_buckets_by_d() -> None:
    telemetry = Telemetry(None)
    telemetry.record_margin(0, 0.41)
    telemetry.record_margin(0, 0.41)
    telemetry.record_margin(3, 1.26)
    telemetry.record_margin(200, 0.0)
    telemetry.record_margin(1, float("-inf"))

    histogram = telemetry.snapshot()["margin_hist_by_d"]
    assert histogram["0"] == {"0.0": 2}
    assert histogram["1-8"] == {"1.0": 1, "<0": 1}
    assert histogram["33-64"] == {"0.0": 1}
    assert set(histogram) == {"0", "1-8", "33-64"}


def test_snapshot_contains_every_documented_key_and_is_json_safe() -> None:
    telemetry = Telemetry(None)
    telemetry.note_arrival("a", 0.0)
    telemetry.on_decode(rows=2, forwards=1, ms=1.0)
    telemetry.on_fallback("a", tier=2, margin=0.5, d=2, forwards=1)
    telemetry.on_prefill("a", 0, 128, 2.0)
    telemetry.on_prefix("a", 1, 128, False)
    telemetry.on_emit("a", 5.0, 1)
    telemetry.on_step(0.0, 10.0, dict(TRACE_RECORD))
    telemetry.record_margin(2, 0.5)

    snapshot = telemetry.snapshot()
    assert DOCUMENTED_KEYS <= set(snapshot)
    encoded = json.dumps(snapshot)
    assert json.loads(encoded) == snapshot


def test_trace_file_appears_only_after_flush(tmp_path) -> None:
    path = tmp_path / "nested" / "step_trace.jsonl"
    telemetry = Telemetry(str(path))
    telemetry.on_step(0.0, 10.0, dict(TRACE_RECORD))
    telemetry.on_step(10.0, 25.0, {**TRACE_RECORD, "step": 18})

    assert not path.exists()

    telemetry.flush_trace()

    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(TRACE_RECORD) <= set(first)
    assert first["step"] == 17
    assert json.loads(lines[1])["step"] == 18


def test_trace_flush_is_a_noop_without_a_path(tmp_path) -> None:
    telemetry = Telemetry(None)
    telemetry.on_step(0.0, 1.0, dict(TRACE_RECORD))
    telemetry.flush_trace()
    assert list(tmp_path.iterdir()) == []


def test_engine_writes_one_valid_jsonl_record_per_step(tmp_path) -> None:
    from tests.helpers.scripted_lm import canary_model
    from two_clocks.config import EngineConfig
    from two_clocks.engine import TwoClocksEngine

    path = tmp_path / "engine_trace.jsonl"
    engine = TwoClocksEngine(
        canary_model(),
        "cpu",
        0,
        8,
        EngineConfig.from_variant("optimized", env={"TWO_CLOCKS_TRACE": str(path)}),
    )
    emitted: list[int] = []
    request = {
        "request_id": "adapter-canary",
        "arrival_ms": 0,
        "prompt_ids": [1, 4],
        "output_tokens": 4,
    }

    engine.step([request], lambda rid, tok: emitted.append(tok))
    while len(emitted) < 4:
        engine.step([], lambda rid, tok: emitted.append(tok))

    assert emitted == [5, 2, 0, 7]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == engine.telemetry.steps_total
    for index, line in enumerate(lines):
        record = json.loads(line)
        assert set(TRACE_RECORD) <= set(record)
        assert record["step"] == index + 1
        assert record["t_start_ms"] <= record["t_end_ms"]
    assert [e for record in map(json.loads, lines) for e in record["emits"]] == [
        ["adapter-canary", tok] for tok in [5, 2, 0, 7]
    ]
