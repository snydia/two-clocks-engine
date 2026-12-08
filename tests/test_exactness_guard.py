"""Adversarial guard exactness tests on the drifting ``DriftLM`` (DESIGN B.3).

Every case runs the optimized engine over a trace whose scripted rule places
the batched margins where the guard needs them:

- ``small_margin = 0.2`` positions force ``m1 < eps1 = 1.0`` so the row leaves
  the batched path;
- ``big_margin = 6.0`` positions stay on tier 1 with the true winner, which is
  what lets drift accumulate (tier-1 commits never touch ``exact_len``);
- ``kv_drift = 0.2`` makes every batched write carry a residue that only a
  B=1 rebuild repairs, so ``d`` grows across tier-1 commits;
- ``batch_delta = 0.1`` (per-vocabulary bias, batched calls only) shifts every
  margin by at most ``0.2``.

The parity knob is chosen per trace so decode 0 is big or small on demand:
a decode at committed count ``k`` reads a prefix of length ``P + k``, so
``big_parity = (P + 1) % 2`` makes decode 0 big and ``big_parity =
(P + 2) % 2`` makes decode 0 small.

Each case asserts the full emitted list equals the single-request oracle
output, the commit cap holds, and the guard counters/trace records match the
designed tier path.  Timing assertions read the engine's JSONL step trace
(``fallbacks`` records carry ``tier``, ``margin`` and ``d``) and a slot spy
that snapshots ``exact_len`` / ``exact_mode`` after every step.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import Qwen2Config

from benchmark.replay import run_replay
from tests.helpers.drift_lm import DriftLM, margin_rule
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from two_clocks.oracle import oracle_generate

VOCAB = 64
BATCH_DELTA = 0.1
KV_DRIFT = 0.2
COMMIT_CAP = 8


@pytest.fixture(scope="module")
def drift_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )


class SlotSpy:
    """Wrap an engine to snapshot per-request state after every step."""

    def __init__(self, engine: TwoClocksEngine) -> None:
        self.engine = engine
        self.after_step: list[dict[str, dict[str, Any]]] = []

    def step(self, arrivals: list[dict], emit) -> None:
        self.engine.step(arrivals, emit)
        self.after_step.append(
            {
                req.rid: {
                    "exact_len": int(req.exact_len),
                    "committed": len(req.committed),
                    "exact_mode": bool(req.exact_mode),
                }
                for req in self.engine.slots
                if req is not None
            }
        )


def run_guard_case(
    model: DriftLM,
    prompt: list[int],
    output_tokens: int,
    tmp_path,
    *,
    config: EngineConfig | None = None,
) -> tuple[SlotSpy, dict, list[dict]]:
    """Replay one single-request trace and return spy, snapshot, trace rows."""
    config = config if config is not None else EngineConfig("optimized")
    engine = TwoClocksEngine(model, "cpu", 0, 8, config)
    spy = SlotSpy(engine)
    requests = [
        {
            "request_id": "g0",
            "arrival_ms": 0,
            "prompt_ids": prompt,
            "output_tokens": output_tokens,
        }
    ]
    record = run_replay(spy, requests, "burst")
    snapshot = engine.telemetry_snapshot()
    with open(config.trace_path, "r", encoding="utf-8") as handle:
        trace_rows = [json.loads(line) for line in handle if line.strip()]
    assert record.token_ids["g0"] == oracle_generate(
        model, prompt, output_tokens, device="cpu"
    ).token_ids, "engine output diverged from the oracle"
    assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
    return spy, snapshot, trace_rows


def fallback_records(trace_rows: list[dict]) -> list[dict]:
    found: list[dict] = []
    for row in trace_rows:
        for record in row["fallbacks"]:
            assert record["rid"] == "g0"
            found.append(record)
    return found


def make_trace_config(tmp_path, name: str, **overrides: Any) -> EngineConfig:
    return EngineConfig(
        "optimized", trace_path=str(tmp_path / f"{name}.jsonl"), **overrides
    )


def test_near_tie_at_d_zero_goes_to_tier_two(drift_config, tmp_path) -> None:
    prompt_len = 130
    rule = margin_rule(VOCAB, big_parity=(prompt_len + 2) % 2)
    model = DriftLM(
        drift_config, rule, batch_delta=BATCH_DELTA, kv_drift=KV_DRIFT
    )
    prompt = [(index * 5) % VOCAB for index in range(prompt_len)]
    config = make_trace_config(tmp_path, "near_tie")
    _spy, snapshot, trace_rows = run_guard_case(
        model, prompt, 3, tmp_path, config=config
    )

    records = fallback_records(trace_rows)
    assert len(records) == 1, f"expected exactly one fallback, got {records}"
    assert records[0]["tier"] == 2
    assert records[0]["d"] == 0
    assert 0.0 <= records[0]["margin"] < 1.0
    assert snapshot["guard_rows_checked"] == 2
    assert snapshot["guard_tier2_total"] == 1
    assert snapshot["guard_tier3_total"] == 0
    assert snapshot["exact_sticky_requests"] == 0


def test_small_margin_at_drift_gt_zero_escalates_to_tier_three(
    drift_config, tmp_path
) -> None:
    prompt_len = 130
    rule = margin_rule(VOCAB, big_parity=(prompt_len + 1) % 2)
    model = DriftLM(
        drift_config, rule, batch_delta=BATCH_DELTA, kv_drift=KV_DRIFT
    )
    prompt = [(index * 7) % VOCAB for index in range(prompt_len)]
    # This ladder test predates the one-rebuild default; keep three so it
    # still measures the tier-2 then tier-3 escalation.
    config = make_trace_config(tmp_path, "tier3", tier3_sticky_after=3)
    spy, snapshot, trace_rows = run_guard_case(
        model, prompt, 4, tmp_path, config=config
    )

    records = fallback_records(trace_rows)
    assert [record["tier"] for record in records] == [3]
    assert records[0]["d"] == 1, records
    assert snapshot["guard_tier3_total"] == 1
    # The rebuild teacher-forces positions exact_len..Lc: d + 1 forwards.
    assert snapshot["guard_tier3_forwards"] == 2
    assert snapshot["exact_sticky_requests"] == 0

    # exact_len advanced to Lc + 1 right after the rebuild: with ``committed``
    # tokens committed, Lc = P + committed - 1, so exact_len = P + committed - 1.
    rebuilt = spy.after_step[2]["g0"]
    assert rebuilt["committed"] == 3
    assert rebuilt["exact_len"] == prompt_len + rebuilt["committed"] - 1
    assert not rebuilt["exact_mode"]


def test_two_rebuilds_do_not_enter_sticky_exact_mode(drift_config, tmp_path) -> None:
    prompt_len = 130
    rule = margin_rule(VOCAB, big_parity=(prompt_len + 1) % 2)
    model = DriftLM(
        drift_config, rule, batch_delta=BATCH_DELTA, kv_drift=KV_DRIFT
    )
    prompt = [(index * 7) % VOCAB for index in range(prompt_len)]
    config = make_trace_config(tmp_path, "two_rebuilds", tier3_sticky_after=3)
    spy, snapshot, trace_rows = run_guard_case(
        model, prompt, 6, tmp_path, config=config
    )

    records = fallback_records(trace_rows)
    assert [record["tier"] for record in records] == [3, 3]
    assert snapshot["guard_tier3_total"] == 2
    assert snapshot["guard_tier3_forwards"] == 4
    # The sticky threshold is three clean rebuilds, so two leave the request
    # on the batched rows.
    assert snapshot["exact_sticky_requests"] == 0
    assert all(
        row["g0"]["exact_mode"] is False
        for row in spy.after_step
        if "g0" in row
    )
    assert len(records) == 2


def test_three_rebuilds_enter_sticky_exact_mode(drift_config, tmp_path) -> None:
    prompt_len = 130
    rule = margin_rule(VOCAB, big_parity=(prompt_len + 1) % 2)
    model = DriftLM(
        drift_config, rule, batch_delta=BATCH_DELTA, kv_drift=KV_DRIFT
    )
    prompt = [(index * 7) % VOCAB for index in range(prompt_len)]
    config = make_trace_config(tmp_path, "sticky", tier3_sticky_after=3)
    spy, snapshot, trace_rows = run_guard_case(
        model, prompt, 8, tmp_path, config=config
    )

    records = fallback_records(trace_rows)
    assert [record["tier"] for record in records] == [3, 3, 3]
    assert all(record["d"] == 1 for record in records)
    assert snapshot["guard_tier3_total"] == 3
    assert snapshot["guard_tier3_forwards"] == 6
    assert snapshot["exact_sticky_requests"] == 1

    # After the third rebuild the request left the batched rows for good and
    # stayed in exact mode until it completed.
    sticky_index = next(
        index
        for index, row in enumerate(spy.after_step)
        if row.get("g0", {}).get("exact_mode") is True
    )
    sticky = spy.after_step[sticky_index]["g0"]
    assert sticky["exact_len"] == prompt_len + sticky["committed"] - 1
    final = spy.after_step[-1].get("g0", spy.after_step[-2].get("g0"))
    assert final is not None and final["exact_mode"] is True
    # No further fallbacks exist once sticky exact mode took over.
    assert len(records) == 3


def test_batch_delta_alone_stays_exact_everywhere(drift_config, tmp_path) -> None:
    for name, prompt_len, output_tokens in (
        ("near_tie", 130, 3),
        ("sticky", 130, 6),
    ):
        rule = margin_rule(
            VOCAB,
            big_parity=(prompt_len + 2) % 2 if name == "near_tie"
            else (prompt_len + 1) % 2,
        )
        model = DriftLM(drift_config, rule, batch_delta=0.25, kv_drift=0.0)
        prompt = [
            (index * (5 if name == "near_tie" else 7)) % VOCAB
            for index in range(prompt_len)
        ]
        config = make_trace_config(tmp_path, f"delta_{name}")
        _spy, snapshot, _rows = run_guard_case(
            model, prompt, output_tokens, tmp_path, config=config
        )
        assert snapshot["commits_total"] == output_tokens
        assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP


def test_paranoid_drifting_trace_has_no_flips_outside_band(
    drift_config, tmp_path
) -> None:
    prompt_len = 130
    rule = margin_rule(VOCAB, big_parity=(prompt_len + 1) % 2)
    model = DriftLM(
        drift_config, rule, batch_delta=BATCH_DELTA, kv_drift=KV_DRIFT
    )
    prompt = [(index * 7) % VOCAB for index in range(prompt_len)]
    config = make_trace_config(tmp_path, "paranoid", paranoid=True)
    _spy, snapshot, _rows = run_guard_case(
        model, prompt, 6, tmp_path, config=config
    )

    assert snapshot["flips_outside_band"] == 0
    # Paranoid mode sends every batched row to tier 2.
    assert snapshot["guard_tier2_total"] == snapshot["guard_rows_checked"]
    assert snapshot["guard_tier3_total"] <= snapshot["guard_tier2_total"]
    assert snapshot["commits_total"] == 6
    assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
