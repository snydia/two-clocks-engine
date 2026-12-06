"""T4-only exactness checks (DESIGN F.4). Skipped automatically off a T4."""

from __future__ import annotations

import pytest

from benchmark.synthetic import make_public_shaped
from tests.helpers.tiny_qwen import make_tiny_qwen
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from two_clocks.oracle import oracle_generate

pytestmark = pytest.mark.cuda


def _drive(engine, requests: list[dict]) -> dict[str, list[int]]:
    tokens: dict[str, list[int]] = {request["request_id"]: [] for request in requests}
    budgets = {request["request_id"]: request["output_tokens"] for request in requests}

    def emit(rid: str, token: int) -> None:
        assert type(token) is int
        assert len(tokens[rid]) < budgets[rid]
        tokens[rid].append(token)

    engine.step([dict(request) for request in requests], emit)
    steps = 1
    while any(len(tokens[rid]) < budgets[rid] for rid in budgets):
        engine.step([], emit)
        steps += 1
        assert steps < 5000, "engine stalled"
    return tokens


@pytest.mark.parametrize("family", ["burst", "pressure"])
@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_public_traces_match_the_oracle_on_a_t4(variant: str, family: str) -> None:
    # The model load stays inside the test so collection off a T4 is free.
    model = make_tiny_qwen()
    model = model.to("cuda")
    requests = make_public_shaped(int(model.config.vocab_size))[family]
    expected = {
        request["request_id"]: oracle_generate(
            model, request["prompt_ids"], request["output_tokens"], device="cuda"
        ).token_ids
        for request in requests
    }

    engine = TwoClocksEngine(
        model, "cuda", 0, 8, EngineConfig.from_variant(variant, env={})
    )
    tokens = _drive(engine, requests)

    assert tokens == expected
    snapshot = engine.telemetry_snapshot()
    assert snapshot["active_max"] <= 8
    assert snapshot["max_commits_per_request_per_step"] <= 8
    if variant == "optimized" and family == "burst":
        assert snapshot["prefix_full_hits"] >= 1


def test_paranoid_mode_has_no_flips_outside_the_band_on_a_t4() -> None:
    model = make_tiny_qwen()
    model = model.to("cuda")
    requests = make_public_shaped(int(model.config.vocab_size))["pressure"]
    expected = {
        request["request_id"]: oracle_generate(
            model, request["prompt_ids"], request["output_tokens"], device="cuda"
        ).token_ids
        for request in requests
    }

    config = EngineConfig.from_variant(
        "optimized", env={"TWO_CLOCKS_PARANOID": "1"}
    )
    assert config.paranoid is True
    engine = TwoClocksEngine(model, "cuda", 0, 8, config)
    tokens = _drive(engine, requests)

    assert tokens == expected
    snapshot = engine.telemetry_snapshot()
    assert snapshot["flips_outside_band"] == 0
    assert snapshot["guard_rows_checked"] > 0
    assert snapshot["guard_tier2_total"] >= 1
