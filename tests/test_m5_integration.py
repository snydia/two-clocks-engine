"""Milestone 5 integration tests: batching, stalls and calibration end to end.

These tests exercise the changed M5 behavior through the public adapter and
the real tools, never through a mock engine:

* burst + pressure replays through ``submission.make_engine`` (optimized and
  ablation) must match ``two_clocks.oracle.oracle_generate`` exactly, respect
  the commit cap and start from fresh state;
* a 24-request mixed trace (lengths 1-768, budgets 1-64, 8 active) stays exact;
* a scripted model forces tier 2 and tier 3 in one step: every tier-1 and
  tier-2 token must be emitted before the tier-3 rebuild forwards, and that
  step must run no prefill chunk;
* ``prefill_budget`` isolates tier 3 and 2+ tier 2 forwards without starving
  prefill when every step falls back;
* ``compact_decode`` on/off must not change a token;
* the calibration safety ladder starts at 1.15, climbs on a flip and obeys
  ``--safety-factor``;
* the Colab runner previews 12 steps and the summary prints per-variant
  telemetry (``baseline: n/a``; a missing ablation file shows ``n/a``).

CPU only.  The expensive replays live in module-scoped fixtures; most of this
file is a handful of sub-second scripted runs plus two cheap subprocesses.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen2Config

import submission
from benchmark.calibrate_margin import (
    SAFETY_LADDER,
    _calibrate_ladder,
    _half,
)
from benchmark.replay import run_replay
from benchmark.run_colab_all import _print_summary
from benchmark.synthetic import make_public_shaped
from tests.helpers.drift_lm import DriftLM
from tests.helpers.tiny_qwen import make_tiny_qwen
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from two_clocks.oracle import oracle_generate
from two_clocks.scheduler import prefill_budget

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("optimized", "ablation")
FAMILIES = ("burst", "pressure")

# The DESIGN C.3 public-trace reuse targets.
BURST_PREFIX = {"prefix_hit_chunks": 8, "prefix_saved_tokens": 1024, "prefix_full_hits": 4}
PRESSURE_PREFIX = {"prefix_hit_chunks": 4, "prefix_saved_tokens": 512, "prefix_full_hits": 0}

_ORACLE: dict[tuple[tuple[int, ...], int], list[int]] = {}


def _reference(model, prompt: list[int], output_tokens: int) -> list[int]:
    key = (tuple(prompt), int(output_tokens))
    if key not in _ORACLE:
        _ORACLE[key] = oracle_generate(
            model, prompt, output_tokens, device="cpu"
        ).token_ids
    return _ORACLE[key]


def _assert_exact(model, requests: list[dict], tokens: dict[str, list[int]]) -> None:
    for request in requests:
        rid = str(request["request_id"])
        expected = _reference(model, request["prompt_ids"], request["output_tokens"])
        assert tokens[rid] == expected, (
            f"{rid}: engine {tokens[rid][:8]} != oracle {expected[:8]}"
        )
        assert len(tokens[rid]) == int(request["output_tokens"])


@dataclass
class Replay:
    engine: TwoClocksEngine
    record: Any
    snapshot: dict[str, Any]
    tokens: dict[str, list[int]]


@pytest.fixture(scope="module")
def tiny() -> Any:
    return make_tiny_qwen()


@pytest.fixture(scope="module")
def context(tiny) -> SimpleNamespace:
    return SimpleNamespace(target=tiny, device="cpu", eos_id=0, max_active=8)


@pytest.fixture(scope="module")
def smoke_traces(tiny) -> dict[str, list[dict]]:
    """The ``run_practice.py --smoke-cpu`` workload set."""
    return make_public_shaped(int(tiny.config.vocab_size))


@pytest.fixture(scope="module")
def end_to_end(context, smoke_traces) -> dict[tuple[str, str], Replay]:
    """One real-clock replay per (family, variant) through the adapter."""
    runs: dict[tuple[str, str], Replay] = {}
    for family in FAMILIES:
        for variant in VARIANTS:
            engine = submission.make_engine(context, variant)
            record = run_replay(engine, smoke_traces[family], family)
            runs[(family, variant)] = Replay(
                engine=engine,
                record=record,
                snapshot=engine.telemetry_snapshot(),
                tokens=record.token_ids,
            )
    return runs


# ---------------------------------------------------------------------------
# 1. Burst and Pressure end to end through submission.make_engine
# ---------------------------------------------------------------------------


def test_burst_and_pressure_replays_are_exact_for_both_variants(
    tiny, smoke_traces, end_to_end
) -> None:
    for family in FAMILIES:
        for variant in VARIANTS:
            run = end_to_end[(family, variant)]
            _assert_exact(tiny, smoke_traces[family], run.tokens)
            assert (
                run.snapshot["max_commits_per_request_per_step"] <= 8
            ), f"{family}/{variant} exceeded the commit cap"
            assert run.snapshot["active_max"] <= 8
            assert run.snapshot["commits_total"] == sum(
                int(request["output_tokens"]) for request in smoke_traces[family]
            )
            # Replay finished: every request has its full budget.
            for request in smoke_traces[family]:
                assert len(run.tokens[str(request["request_id"])]) == int(
                    request["output_tokens"]
                )


def test_pressure_trigger_is_the_fourth_steady_token(
    tiny, smoke_traces, end_to_end
) -> None:
    request_set = smoke_traces["pressure"]
    steady = [request for request in request_set if request.get("steady")]
    assert len(steady) == 4
    assert any(
        int(request["output_tokens"]) >= 12 for request in steady
    ), "steady streams must carry at least 12 outputs"

    for variant in VARIANTS:
        record = end_to_end[("pressure", variant)].record
        fourths = {
            str(request["request_id"]): record.commit_ms[str(request["request_id"])][3]
            for request in steady
        }
        assert record.trigger_ms is not None, f"{variant}: trigger never fired"
        assert record.trigger_ms == min(fourths.values())
        # Delayed requests are released at trigger + offset, never before the
        # trigger, and never emit before their release.
        for request in request_set:
            if request.get("steady"):
                continue
            rid = str(request["request_id"])
            release = record.scheduled_arrival_ms[rid]
            assert release >= record.trigger_ms
            assert release == pytest.approx(
                record.trigger_ms + float(request["arrival_ms"])
            )
            assert record.commit_ms[rid][0] >= release


def test_prefix_reuse_counters_hold_under_always_fallback(end_to_end) -> None:
    # TinyQwen margins sit below eps1, so every decode row leaves the batched
    # path: the isolation rules must not starve prefill or change reuse.
    for variant in VARIANTS:
        burst = end_to_end[("burst", variant)].snapshot
        pressure = end_to_end[("pressure", variant)].snapshot
        if variant == "optimized":
            # Ablation runs exact-mode B=1 forwards, so it has no guard rows.
            assert burst["guard_tier2_total"] > 0
            assert burst["fallback_rate"] > 0.5
            assert pressure["guard_tier2_total"] > 0
        for key, value in BURST_PREFIX.items():
            assert burst[key] == value, f"burst/{variant} {key}={burst[key]}"
        for key, value in PRESSURE_PREFIX.items():
            assert pressure[key] == value, f"pressure/{variant} {key}={pressure[key]}"


def test_always_fallback_steps_still_make_prefill_progress(end_to_end) -> None:
    for family in FAMILIES:
        for variant in VARIANTS:
            run = end_to_end[(family, variant)]
            chunks = sum(
                int(count) * int(tokens)
                for count, tokens in run.snapshot[
                    "prefill_chunk_tokens_hist"
                ].items()
            )
            assert chunks > 0, f"{family}/{variant} ran no prefill chunk"
            assert run.snapshot["steps_total"] > 0
            assert run.record.steps == run.snapshot["steps_total"]


def test_fresh_state_across_two_make_engine_calls(tiny, context) -> None:
    vocab = int(tiny.config.vocab_size)
    prompt_a = [(index * 11 + 3) % vocab for index in range(96)]
    prompt_b = [(index * 7 + 5) % vocab for index in range(20)]
    requests = [
        {"request_id": "f0", "arrival_ms": 0, "prompt_ids": prompt_a, "output_tokens": 4},
        {"request_id": "f1", "arrival_ms": 0, "prompt_ids": prompt_b, "output_tokens": 3},
        # Exact repeat: a full hit only exists inside one replay.
        {"request_id": "f2", "arrival_ms": 5, "prompt_ids": list(prompt_a), "output_tokens": 2},
    ]

    first = submission.make_engine(context, "optimized")
    assert first.trie.stats()["nodes"] == 0
    first_record = run_replay(first, [dict(r) for r in requests], "burst")
    first_snapshot = first.telemetry_snapshot()

    second = submission.make_engine(context, "optimized")
    assert second is not first
    assert second.trie.stats()["nodes"] == 0
    assert all(slot is None for slot in second.slots)
    assert second.telemetry.steps_total == 0
    second_record = run_replay(second, [dict(r) for r in requests], "burst")
    second_snapshot = second.telemetry_snapshot()

    assert second_record.token_ids == first_record.token_ids
    for key in ("prefix_hit_chunks", "prefix_saved_tokens", "prefix_full_hits", "commits_total"):
        assert second_snapshot[key] == first_snapshot[key], key
    assert first_snapshot["prefix_full_hits"] == 1
    _assert_exact(tiny, requests, second_record.token_ids)


# ---------------------------------------------------------------------------
# 2. 24-request mixed trace, compact on/off parity
# ---------------------------------------------------------------------------

MIXED_LENGTHS = [
    1, 3, 17, 33, 64, 100, 127, 128, 129, 200, 255, 256,
    300, 384, 400, 511, 512, 600, 700, 767, 768, 700, 600, 512,
]
MIXED_BUDGETS = [
    # The first eight all have budget >= 2 so the first step leaves all eight
    # slots active; budgets 1 and 64 still appear elsewhere in the trace.
    2, 2, 3, 5, 8, 13, 21, 34, 55, 64, 1, 2,
    3, 5, 8, 13, 21, 34, 55, 64, 1, 2, 3, 5,
]


def _mixed_trace(vocab: int) -> list[dict]:
    """24 requests, lengths 1-768, budgets 1-64, 8 at once then 1-16 ms."""
    requests: list[dict] = []
    for index, (length, budget) in enumerate(zip(MIXED_LENGTHS, MIXED_BUDGETS)):
        prompt = [
            (index * 13 + position * 7 + 1) % vocab for position in range(length)
        ]
        requests.append(
            {
                "request_id": f"m{index}",
                "arrival_ms": 0 if index < 8 else 1 + (index - 8),
                "prompt_ids": prompt,
                "output_tokens": budget,
            }
        )
    # An exact repeat (full hit) and a shared 128-token prefix.
    requests[23]["prompt_ids"] = list(requests[4]["prompt_ids"])
    requests[22]["prompt_ids"] = (
        list(requests[8]["prompt_ids"][:128])
        + list(requests[22]["prompt_ids"][128:])
    )
    return requests


@pytest.fixture(scope="module")
def mixed_trace(tiny) -> list[dict]:
    trace = _mixed_trace(int(tiny.config.vocab_size))
    assert len(trace) == 24
    assert min(len(request["prompt_ids"]) for request in trace) == 1
    assert max(len(request["prompt_ids"]) for request in trace) == 768
    assert min(int(request["output_tokens"]) for request in trace) == 1
    assert max(int(request["output_tokens"]) for request in trace) == 64
    return trace


@pytest.fixture(scope="module")
def mixed_runs(context, mixed_trace) -> dict[tuple[str, bool], Replay]:
    runs: dict[tuple[str, bool], Replay] = {}
    for variant in VARIANTS:
        for compact in (True, False):
            engine = TwoClocksEngine(
                context.target,
                "cpu",
                0,
                8,
                EngineConfig(variant, compact_decode=compact),
            )
            record = run_replay(engine, [dict(r) for r in mixed_trace], "burst")
            runs[(variant, compact)] = Replay(
                engine=engine,
                record=record,
                snapshot=engine.telemetry_snapshot(),
                tokens=record.token_ids,
            )
    return runs


def test_mixed_arrival_trace_stays_exact_with_eight_active(
    tiny, mixed_trace, mixed_runs
) -> None:
    for variant in VARIANTS:
        run = mixed_runs[(variant, True)]
        _assert_exact(tiny, mixed_trace, run.tokens)
        assert run.snapshot["active_max"] == 8, (
            f"{variant}: active_max {run.snapshot['active_max']}"
        )
        assert run.snapshot["max_queue_len"] >= 8
        assert run.snapshot["max_commits_per_request_per_step"] <= 8
        assert run.snapshot["commits_total"] == sum(
            int(request["output_tokens"]) for request in mixed_trace
        )
        assert run.snapshot["prefix_full_hits"] >= 1


def test_compact_decode_parity_on_24_request_trace(mixed_runs) -> None:
    for variant in VARIANTS:
        compact = mixed_runs[(variant, True)]
        fixed = mixed_runs[(variant, False)]
        assert compact.tokens == fixed.tokens, f"{variant}: compact changed tokens"
        assert compact.record.steps == fixed.record.steps
        for key in (
            "prefix_hit_chunks",
            "prefix_saved_tokens",
            "prefix_full_hits",
            "guard_tier2_total",
            "guard_tier3_total",
            "commits_total",
        ):
            assert compact.snapshot[key] == fixed.snapshot[key], (variant, key)


@pytest.fixture(scope="module")
def compact_smoke(tiny, smoke_traces) -> dict[str, dict[bool, Replay]]:
    runs: dict[str, dict[bool, Replay]] = {}
    for family in FAMILIES:
        runs[family] = {}
        for compact in (True, False):
            engine = TwoClocksEngine(
                tiny,
                "cpu",
                0,
                8,
                EngineConfig("optimized", compact_decode=compact),
            )
            record = run_replay(engine, smoke_traces[family], family)
            runs[family][compact] = Replay(
                engine=engine,
                record=record,
                snapshot=engine.telemetry_snapshot(),
                tokens=record.token_ids,
            )
    return runs


def test_compact_forward_uses_live_rows_with_free_slots(monkeypatch) -> None:
    """A freed low slot must not become an idle row in the compact path."""
    import two_clocks.engine as engine_module

    rows_seen: list[list[int] | None] = []
    original = engine_module.SlotBatchCache

    class RecordingCache(original):  # type: ignore[misc, valid-type]
        def __init__(self, pool, write_cols, kv_len, rows=None):
            rows_seen.append(None if rows is None else rows.tolist())
            super().__init__(pool, write_cols, kv_len, rows)

    monkeypatch.setattr(engine_module, "SlotBatchCache", RecordingCache)

    config = Qwen2Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )

    def rule(rows):
        out = []
        for row in rows:
            row_logits = [0.0] * 32
            row_logits[(row["tokens"][-1] + 1) % 32] = 6.0
            out.append(row_logits)
        return torch.tensor(out, dtype=torch.float32)

    from tests.helpers.drift_lm import DriftLM

    requests = [
        {"request_id": f"s{index}", "arrival_ms": 0, "prompt_ids": [index + 2], "output_tokens": budget}
        for index, budget in enumerate((1, 6, 6, 6))
    ]
    engine = TwoClocksEngine(
        DriftLM(config, rule), "cpu", 0, 4, EngineConfig("optimized", compact_decode=True)
    )
    tokens: dict[str, list[int]] = {request["request_id"]: [] for request in requests}

    def emit(rid: str, token: int) -> None:
        tokens[rid].append(token)

    engine.step([dict(request) for request in requests], emit)
    for _ in range(40):
        if all(len(tokens[request["request_id"]]) == request["output_tokens"] for request in requests):
            break
        engine.step([], emit)
    else:
        raise AssertionError("engine stalled")

    compact_rows = [rows for rows in rows_seen if rows is not None]
    assert compact_rows, "compact path never built a per-live-row cache"
    assert any(rows != list(range(len(rows))) for rows in compact_rows), compact_rows
    assert all(len(rows) < 8 for rows in compact_rows)
    # Slot 0 completed first; later forwards carry slots 1..3 only.
    assert [1] in compact_rows and [1, 2] in compact_rows and [1, 2, 3] in compact_rows
    assert all(len(tokens[request["request_id"]]) == request["output_tokens"] for request in requests)


def test_compact_decode_parity_on_smoke_practice_traces(tiny, smoke_traces, compact_smoke) -> None:
    for family in FAMILIES:
        on = compact_smoke[family][True]
        off = compact_smoke[family][False]
        _assert_exact(tiny, smoke_traces[family], on.tokens)
        assert on.tokens == off.tokens, f"{family}: compact changed tokens"
        for key in ("guard_tier2_total", "guard_tier3_total", "commits_total"):
            assert on.snapshot[key] == off.snapshot[key], (family, key)


# ---------------------------------------------------------------------------
# 3. Scripted tier-2 / tier-3 ordering and the tier-3 prefill gap
# ---------------------------------------------------------------------------

TIER_VOCAB = 64
TIER_T1A, TIER_T1B, TIER_T2A, TIER_T2B, TIER_T3A = 10, 11, 12, 13, 14
PREFILL_RID = "pfill"
PREFILL_PROMPT_LEN = 768


def _tier_rule(rows) -> torch.Tensor:
    out = []
    for row_view in rows:
        tokens = row_view["tokens"]
        committed = len(tokens) - 1
        head = tokens[0]
        row = [0.0] * TIER_VOCAB
        if head == TIER_T1A:
            row[40] = 6.0  # tier 1 every step
        elif head == TIER_T1B:
            row[41] = 6.0
        elif head == TIER_T2A:
            row[42] = 0.3  # d == 0: tier 2 accepted
        elif head == TIER_T2B:
            row[43] = 0.3
        elif head == TIER_T3A:
            if committed <= 0:
                row[44] = 6.0
            elif committed == 1:
                row[45] = 6.0
            else:
                row[46] = 0.3  # below eps1 and eps2(d>0): tier 3
        out.append(row)
    return torch.tensor(out, dtype=torch.float32)


class _RecordingModel:
    """Delegate to the model and record every forward's (rows, last id)."""

    def __init__(self, inner, events: list[tuple]) -> None:
        self.inner = inner
        self.events = events

    @property
    def config(self):
        return self.inner.config

    def eval(self):
        return self

    def to(self, *_args, **_kwargs):
        return self

    def __call__(self, **kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is not None:
            self.events.append(
                ("forward", int(input_ids.shape[0]), int(input_ids[0, -1]))
            )
        return self.inner(**kwargs)


@dataclass
class TierRun:
    record: dict
    events: list[tuple] = field(default_factory=list)
    trace_record: dict | None = None


@pytest.fixture(scope="module")
def tier_run(tmp_path_factory) -> TierRun:
    config = Qwen2Config(
        vocab_size=TIER_VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    events: list[tuple] = []
    model = _RecordingModel(DriftLM(config, _tier_rule), events)
    trace_path = tmp_path_factory.mktemp("m5-tier") / "trace.jsonl"
    engine = TwoClocksEngine(
        model,
        "cpu",
        0,
        8,
        # The replay cap has its own test; keep this fixture on the plain
        # tier-1/tier-2/tier-3 timeline.
        EngineConfig(
            "optimized",
            trace_path=str(trace_path),
            tier3_replay_cap=0,
        ),
    )
    # The tier-3 rebuild is the stall this milestone moves out of the way;
    # mark its entry so the test can compare it with the emit order.
    original_tier3 = engine.guard.resolve_tier3

    def resolve_tier3(req):
        events.append(("tier3", req.rid))
        return original_tier3(req)

    engine.guard.resolve_tier3 = resolve_tier3

    prompt_tokens = {
        "t1a": TIER_T1A,
        "t1b": TIER_T1B,
        "t2a": TIER_T2A,
        "t2b": TIER_T2B,
        "t3a": TIER_T3A,
    }
    requests = [
        {
            "request_id": rid,
            "arrival_ms": 0,
            "prompt_ids": [token],
            "output_tokens": 10,
        }
        for rid, token in prompt_tokens.items()
    ]
    def emit(rid: str, token: int) -> None:
        assert type(token) is int
        events.append(("emit", rid, token))

    engine.step(requests, emit)
    target: dict | None = None
    for _ in range(20):
        events.clear()
        engine.step([], emit)
        record = engine.telemetry._trace_records[-1]
        if int(record["tier3_total"]) >= 1:
            target = record
            break
        if all(slot is None for slot in engine.slots):
            break
    assert target is not None, "scripted model never forced a tier-3 rebuild"

    # Prove the record came through the real JSONL writer, not only the
    # in-memory buffer.
    engine.telemetry.flush_trace()
    lines = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trace_record = next(
        line for line in lines if int(line["step"]) == int(target["step"])
    )
    return TierRun(record=target, events=list(events), trace_record=trace_record)


def test_tier1_and_tier2_tokens_precede_any_tier3_rebuild(tier_run: TierRun) -> None:
    record = tier_run.record
    events = tier_run.events

    # t2a/t2b are accepted at d == 0; t3a also enters tier 2 before its
    # rejected forward, so the step ran three tier-2 forwards in total.
    assert record["tier2_total"] == 3, record["fallbacks"]
    assert record["tier3_total"] == 1, record["fallbacks"]
    assert [
        (fallback["rid"], fallback["tier"]) for fallback in record["fallbacks"]
    ] == [("t2a", 2), ("t2b", 2), ("t3a", 3)]

    emits = [event for event in events if event[0] == "emit"]
    # Two tier-1 rows, then both tier-2 rows, then the tier-3 row.
    assert emits == [
        ("emit", "t1a", 40),
        ("emit", "t1b", 41),
        ("emit", "t2a", 42),
        ("emit", "t2b", 43),
        ("emit", "t3a", 46),
    ]

    tier3_index = events.index(("tier3", "t3a"))
    ready = [
        index
        for index, event in enumerate(events)
        if event[0] == "emit" and event[1] in {"t1a", "t1b", "t2a", "t2b"}
    ]
    assert ready and max(ready) < tier3_index, events
    # The rebuild really ran forwards, and its token was emitted afterwards.
    rebuild_forwards = [
        event for event in events[tier3_index:] if event[0] == "forward"
    ]
    assert rebuild_forwards, events[tier3_index:]
    assert all(isinstance(event[1], int) and event[1] == 1 for event in rebuild_forwards)
    assert emits[-1][1] == "t3a"
    last_forward = max(
        index for index, event in enumerate(events) if event[0] == "forward"
    )
    assert events.index(("emit", "t3a", 46)) > last_forward


def test_tier3_step_runs_no_prefill_chunk(tmp_path) -> None:
    """A tier-3 step must run no chunk while a real prefill is still pending.

    The ``tier_run`` fixture finishes every prompt at admission, so an empty
    ``prefill`` record there proves nothing.  Here a 768-token prompt keeps
    prefilling for the whole short trace, which makes the isolation rule the
    only reason the tier-3 step runs no chunk.
    """
    config = Qwen2Config(
        vocab_size=TIER_VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = DriftLM(config, _tier_rule)
    trace_path = tmp_path / "tier3-prefill.jsonl"
    engine = TwoClocksEngine(
        model,
        "cpu",
        0,
        8,
        # The replay cap has its own test; keep this fixture on the plain
        # tier-1/tier-2/tier-3 timeline.
        EngineConfig(
            "optimized",
            trace_path=str(trace_path),
            tier3_replay_cap=0,
        ),
    )
    long_prompt = [TIER_T1A] + [
        (position * 3) % TIER_VOCAB for position in range(PREFILL_PROMPT_LEN - 1)
    ]
    long_request = {
        "request_id": PREFILL_RID,
        "arrival_ms": 0,
        "prompt_ids": long_prompt,
        "output_tokens": 2,
    }
    tier_request = {
        "request_id": "t3a",
        "arrival_ms": 0,
        "prompt_ids": [TIER_T3A],
        "output_tokens": 10,
    }

    def emit(rid: str, token: int) -> None:
        assert type(token) is int

    # Admit the long prompt first so it owns the prefill budget, then start
    # the request that reaches tier 3 two decode steps later.
    engine.step([long_request], emit)
    target: dict | None = None
    for index in range(12):
        engine.step([tier_request] if index == 0 else [], emit)
        record = engine.telemetry._trace_records[-1]
        if int(record["tier3_total"]) >= 1:
            target = record
            break
        assert not any(
            rid == PREFILL_RID for rid, _ in record["emits"]
        ), "the long prompt finished before the tier-3 step"
    assert target is not None, "scripted model never forced a tier-3 rebuild"

    earlier = [
        step_record
        for step_record in engine.telemetry._trace_records
        if int(step_record["step"]) < int(target["step"])
    ]
    chunks_before = sum(
        1
        for step_record in earlier
        for chunk in step_record["prefill"]
        if chunk["rid"] == PREFILL_RID
    )
    # The long prompt really was being prefilled, and the step would have run
    # its next chunk without the tier-3 isolation rule.
    assert 0 < chunks_before < 6, chunks_before
    assert prefill_budget(1, False, False, engine.cfg, tier2_count=1) == 1
    assert target["prefill"] == []
    assert target["tier2_total"] == 1
    assert [row["rid"] for row in target["fallbacks"]] == ["t3a"]


# ---------------------------------------------------------------------------
# 4. prefill_budget isolation rules
# ---------------------------------------------------------------------------


def test_prefill_budget_isolates_tier3_and_two_tier2_forwards() -> None:
    from two_clocks.scheduler import prefill_budget

    optimized = EngineConfig.from_variant("optimized", env={})
    # A tier-3 rebuild fills the step; no chunk may run, regardless of the
    # one-skip history.
    assert prefill_budget(4, True, False, optimized, tier3_ran=True) == 0
    assert prefill_budget(4, True, True, optimized, tier3_ran=True) == 0
    assert prefill_budget(4, False, False, optimized, tier3_ran=True) == 0
    # Two or more tier-2 forwards consume the forward budget.
    assert prefill_budget(4, False, False, optimized, tier2_count=2) == 0
    assert prefill_budget(4, False, True, optimized, tier2_count=3) == 0
    # One tier-2 forward keeps the pre-existing single-skip rule.
    assert prefill_budget(4, True, False, optimized, tier2_count=1) == 0
    assert prefill_budget(4, True, True, optimized, tier2_count=1) == 1
    # With no decoders the isolation rules do not fire: idle prefill proceeds.
    assert prefill_budget(0, True, True, optimized, tier3_ran=True) == 2
    assert prefill_budget(0, False, True, optimized, tier2_count=9) == 2


# ---------------------------------------------------------------------------
# 5. Calibration safety ladder
# ---------------------------------------------------------------------------


def _rid_in(half: str) -> str:
    for index in range(0, 400):
        candidate = f"r{index}"
        if _half(candidate) == half:
            return candidate
    raise AssertionError(f"no request id hashes to half {half!r}")


def _record(half: str, *, delta1: float, m1: float = 1.0, flip: int = 0) -> dict:
    return {
        "rid": _rid_in(half),
        "d": 0,
        "m1": m1,
        "delta1": delta1,
        "delta2": 0.01,
        "flip": flip,
    }


def test_calibration_ladder_starts_at_1_15_and_climbs_on_a_flip() -> None:
    assert SAFETY_LADDER[0] == 1.15

    clean = [_record("A", delta1=0.01), _record("B", delta1=0.01)]
    safety, _eps, report, ladder = _calibrate_ladder(clean)
    assert safety == 1.15
    assert [rung["safety"] for rung in ladder] == [1.15]
    assert ladder[0]["flips"] == 0 and ladder[0]["retry"] is False
    assert report["checks"]["flips_outside_band_B"] == 0

    flipped = [
        _record("A", delta1=0.5),
        _record("B", delta1=0.5, m1=1.8, flip=1),
    ]
    safety, _eps, report, ladder = _calibrate_ladder(flipped)
    assert safety == 2.0
    assert [rung["safety"] for rung in ladder] == [1.15, 1.5, 2.0]
    assert [rung["flips"] for rung in ladder] == [1, 1, 0]
    assert report["checks"]["flips_outside_band_B"] == 0


def test_calibration_safety_factor_pins_the_start(tmp_path: Path) -> None:
    output = tmp_path / "calibration.json"
    table = tmp_path / "table.json"
    completed = subprocess.run(
        [
            sys.executable,
            "benchmark/calibrate_margin.py",
            "--smoke-cpu",
            "--out",
            str(output),
            "--write-table",
            str(table),
            "--min-positions",
            "50",
            "--progress-every",
            "25",
            "--max-seconds",
            "5",
            "--safety-factor",
            "2.0",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    done = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("[calibrate] done ")
    ]
    assert done, completed.stdout
    assert "safety=2" in done[0]

    document = json.loads(output.read_text(encoding="utf-8"))
    params = document["params"]
    assert params["safety_factor"] >= 2.0
    assert params["safety_ladder"][0]["safety"] == 2.0
    assert params["safety_ladder"][0]["flips"] == 0
    written = json.loads(table.read_text(encoding="utf-8"))
    assert written["safety_factor"] == params["safety_factor"]


# ---------------------------------------------------------------------------
# 6. Colab runner preview and summary
# ---------------------------------------------------------------------------


def test_runner_dry_run_previews_twelve_steps() -> None:
    completed = subprocess.run(
        [sys.executable, "benchmark/run_colab_all.py", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    previews = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("[dry-run] ")
    ]
    assert len(previews) == 12, "\n".join(previews)
    assert previews[0].startswith("[dry-run] 1. environment:")
    assert "live_check_ablation" in previews[9]
    assert "mini_trace_ablation.json" in previews[9]
    assert previews[-1].startswith("[dry-run] 12. summary:")


def _smoke_document() -> dict:
    """A minimal schema-valid practice document (three trials per variant)."""
    trial = {
        "token_ids": {"x": [1, 2]},
        "scheduled_arrival_ms": {"x": 0.0},
        "commit_ms": {"x": [1.0, 2.0]},
        "peak_allocated_mib": 0.0,
    }
    return {
        "environment": {"gpu": "cpu"},
        "workloads": {
            workload: {
                variant: {"trials": [dict(trial), dict(trial), dict(trial)]}
                for variant in ("baseline", "optimized", "ablation")
            }
            for workload in ("burst", "pressure")
        },
    }


def test_summary_prints_variant_telemetry_and_missing_ablation_is_n_a(
    tmp_path: Path, capsys
) -> None:
    (tmp_path / "practice.json").write_text(
        json.dumps(_smoke_document()), encoding="utf-8"
    )
    (tmp_path / "mini_trace.json").write_text(
        json.dumps(
            {
                "parts": [
                    {
                        "name": name,
                        "counters": {
                            "fallback_rate": 0.25,
                            "guard_tier2_total": 3,
                            "guard_tier3_total": 1,
                            "prefix_saved_tokens": 12,
                            "max_commits_per_request_per_step": 2,
                        },
                    }
                    for name in ("burst", "pressure")
                ]
            }
        ),
        encoding="utf-8",
    )

    _print_summary(tmp_path)
    stdout = capsys.readouterr().out

    assert "Telemetry (live check):" in stdout
    assert "- baseline: n/a" in stdout
    assert (
        "- optimized: fallback_rate=burst=0.250, pressure=0.250, "
        "guard_tier2_total=6, guard_tier3_total=2, prefix_saved_tokens=24, "
        "max_commits_per_request_per_step=2"
    ) in stdout
    assert (
        "- ablation: fallback_rate=n/a, guard_tier2_total=n/a, "
        "guard_tier3_total=n/a, prefix_saved_tokens=n/a, "
        "max_commits_per_request_per_step=n/a"
    ) in stdout
