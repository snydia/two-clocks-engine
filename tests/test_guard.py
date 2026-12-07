"""Three-tier margin guard (DESIGN B.3 to B.5, F.1)."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config

import two_clocks.guard as guard_module
from tests.helpers.scripted_lm import ScriptedCausalLM
from two_clocks.constants import DECODE_WIDTH, POOL_COLS
from two_clocks.exact_call import new_cache, oracle_forward
from two_clocks.greedy import argmax_lowest
from two_clocks.guard import Guard, MarginTable
from two_clocks.kv_pool import KVPool
from two_clocks.oracle import oracle_generate
from two_clocks.request import Phase, ReqState
from two_clocks.telemetry import Telemetry

BUCKETS = ("0", "1-8", "9-16", "17-32", "33-64")


def _table(eps1: float = 1.0) -> MarginTable:
    return MarginTable(
        eps1={bucket: eps1 for bucket in BUCKETS},
        eps2={"0": 0.0, "1-8": 1.0, "9-16": 1.0, "17-32": 1.0, "33-64": 1.0},
        calibrated=False,
    )


def _model(vocab: int = 16, margin: float = 0.5) -> ScriptedCausalLM:
    """A model whose next token is ``last + 1`` with a fixed spare margin."""
    config = Qwen2Config(
        vocab_size=vocab,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        eos_token_id=0,
    )

    def rule(prefixes: list[list[int]]) -> torch.Tensor:
        rows = []
        for prefix in prefixes:
            row = torch.full((vocab,), 1.0 - margin, dtype=torch.float32)
            row[(prefix[-1] + 1) % vocab] = 1.0
            rows.append(row)
        return torch.stack(rows)

    return ScriptedCausalLM(config, rule)


@pytest.fixture
def harness():
    model = _model()
    pool = KVPool(model.config, DECODE_WIDTH, POOL_COLS, "cpu", torch.float32)
    telemetry = Telemetry(None)
    table = _table()
    prompt = [3, 5, 7, 9]
    cache = new_cache(model)
    rows = oracle_forward(model, torch.tensor([prompt]), cache)
    first_token = int(argmax_lowest(rows[-1]).item())
    pool.load_from_cache(0, cache, len(prompt))
    guard = Guard(model, pool, table, telemetry, False, sticky_after=2)
    return {
        "model": model,
        "pool": pool,
        "telemetry": telemetry,
        "guard": guard,
        "prompt": prompt,
        "first_token": first_token,
    }


def _request(harness, committed: list[int], exact_len: int, pending: int) -> ReqState:
    req = ReqState(
        rid="r",
        prompt=tuple(harness["prompt"]),
        P=len(harness["prompt"]),
        n_out=16,
        t_seen_ms=0.0,
        seq=0,
    )
    req.phase = Phase.DECODE
    req.slot = 0
    req.committed = list(committed)
    req.last_token = committed[-1]
    req.exact_len = exact_len
    req.pending_token = pending
    return req


def test_tier_1_commits_when_the_margin_clears_eps1(harness, monkeypatch) -> None:
    req = _request(harness, [harness["first_token"]], exact_len=4, pending=11)

    def boom(*_args, **_kwargs):
        raise AssertionError("tier 1 must not run a B=1 forward")

    monkeypatch.setattr(guard_module, "oracle_forward", boom)
    before = list(req.committed)

    token, tier = harness["guard"].resolve(req, 1.0)

    assert (token, tier) == (11, 1)
    assert req.committed == before
    assert harness["telemetry"].guard_tier2_total == 0
    assert harness["telemetry"].margin_hist_by_d["0"] != {}


def test_tier_1_requires_the_eps1_margin(harness) -> None:
    req = _request(harness, [harness["first_token"]], exact_len=4, pending=5)
    token, tier = harness["guard"].resolve(req, 1.0 - 1e-3)
    # Below eps1 the batched candidate is discarded and tier 2 decides.
    assert tier == 2
    assert token == (harness["first_token"] + 1) % 16
    assert token != 5


def test_tier_2_at_d_zero_commits_the_exact_argmax(harness) -> None:
    model = harness["model"]
    oracle = oracle_generate(model, harness["prompt"], 2, device="cpu")
    req = _request(
        harness, [harness["first_token"]], exact_len=len(harness["prompt"]), pending=1
    )

    token, tier = harness["guard"].resolve(req, 0.0)

    assert tier == 2
    assert token == oracle.token_ids[1]
    assert token == (harness["first_token"] + 1) % 16
    # d == 0 makes the tier-2 call oracle-shaped, so exact_len advances.
    assert req.exact_len == len(harness["prompt"]) + 1
    assert req.committed == [harness["first_token"]]
    status = harness["telemetry"].snapshot()
    assert status["guard_tier2_total"] == 1
    assert status["guard_tier3_total"] == 0


def test_tier_2_with_drift_and_small_eps2_escalates_to_tier_3(
    harness, monkeypatch
) -> None:
    model = harness["model"]
    oracle = oracle_generate(model, harness["prompt"], 3, device="cpu")
    committed = oracle.token_ids[:2]
    req = _request(harness, committed, exact_len=len(harness["prompt"]), pending=0)

    calls: list[int] = []
    original = guard_module.oracle_forward

    def recorder(model_arg, input_ids, cache):
        calls.append(int(input_ids.shape[1]))
        return original(model_arg, input_ids, cache)

    monkeypatch.setattr(guard_module, "oracle_forward", recorder)

    token, tier = harness["guard"].resolve(req, 0.0)

    # d = 1, so tier 2 runs on partially drifted KV and its margin (0.5)
    # stays below eps2(1) = 1.0; tier 3 rebuilds the d + 1 drifted positions.
    assert tier == 3
    assert token == oracle.token_ids[2]
    assert calls == [1, 1, 1]
    assert req.tier3_count == 1
    assert req.exact_len == len(harness["prompt"]) + 2
    assert req.exact_mode is False
    status = harness["telemetry"].snapshot()
    assert status["guard_tier2_total"] == 1
    assert status["guard_tier3_total"] == 1
    assert status["guard_tier3_forwards"] == 2


def test_two_rebuilds_switch_the_request_to_sticky_exact_mode(
    harness, monkeypatch
) -> None:
    model = harness["model"]
    oracle = oracle_generate(model, harness["prompt"], 5, device="cpu")
    req = _request(
        harness,
        oracle.token_ids[:2],
        exact_len=len(harness["prompt"]),
        pending=0,
    )

    calls: list[int] = []
    original = guard_module.oracle_forward

    def recorder(model_arg, input_ids, cache):
        calls.append(int(input_ids.shape[1]))
        return original(model_arg, input_ids, cache)

    monkeypatch.setattr(guard_module, "oracle_forward", recorder)

    token, tier = harness["guard"].resolve(req, 0.0)
    assert (token, tier) == (oracle.token_ids[2], 3)
    # The engine commits the resolved token; two tier-1 commits follow without
    # touching exact_len, which leaves d > 0 for the second rebuild.
    req.committed.append(token)
    req.last_token = token
    req.committed.append(oracle.token_ids[3])
    req.last_token = oracle.token_ids[3]

    calls.clear()
    token2, tier2 = harness["guard"].resolve(req, 0.0)

    assert (token2, tier2) == (oracle.token_ids[4], 3)
    assert calls == [1, 1, 1]
    assert req.tier3_count == 2
    assert req.exact_mode is True
    assert req.exact_cache is not None
    assert harness["telemetry"].exact_sticky_requests == 1


def test_artificial_batched_tie_resolves_to_the_lowest_token_id() -> None:
    vocab = 8
    config = Qwen2Config(
        vocab_size=vocab,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        eos_token_id=0,
    )
    tie_row = [0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0, 0.0]

    def rule(prefixes: list[list[int]]) -> torch.Tensor:
        return torch.tensor([tie_row for _ in prefixes], dtype=torch.float32)

    model = ScriptedCausalLM(config, rule)
    pool = KVPool(model.config, DECODE_WIDTH, POOL_COLS, "cpu", torch.float32)
    prompt = [1, 2, 3]
    cache = new_cache(model)
    first_token = int(
        argmax_lowest(oracle_forward(model, torch.tensor([prompt]), cache)[-1]).item()
    )
    assert first_token == 2
    pool.load_from_cache(0, cache, len(prompt))
    telemetry = Telemetry(None)
    guard = Guard(model, pool, _table(), telemetry, False, sticky_after=2)

    req = ReqState(
        rid="tie", prompt=tuple(prompt), P=3, n_out=4, t_seen_ms=0.0, seq=0
    )
    req.phase = Phase.DECODE
    req.slot = 0
    req.committed = [first_token]
    req.last_token = first_token
    req.exact_len = len(prompt)
    # The batched forward handed us the higher of the tied ids with m1 == 0.
    req.pending_token = 6

    token, tier = guard.resolve(req, 0.0)

    assert (token, tier) == (2, 2)
    assert token == 2 < 6


def test_paranoid_mode_routes_every_row_through_tier_2(harness) -> None:
    model = harness["model"]
    pool = harness["pool"]
    telemetry = Telemetry(None)
    table = _table(eps1=1e9)
    guard = Guard(model, pool, table, telemetry, True, sticky_after=2)
    first = harness["first_token"]
    exact = (first + 1) % 16

    same = _request(harness, [first], exact_len=4, pending=exact)
    token, tier = guard.resolve(same, 5.0)
    assert (token, tier) == (exact, 2)
    assert telemetry.flips_outside_band == 0

    other = _request(harness, [first], exact_len=4, pending=(exact + 3) % 16)
    token, tier = guard.resolve(other, 1e9)
    assert (token, tier) == (exact, 2)
    # m1 >= eps1(0) == 1e9 and the candidates differ: a counted flip.
    assert telemetry.flips_outside_band == 1

    below_band = _request(harness, [first], exact_len=4, pending=(exact + 3) % 16)
    token, tier = guard.resolve(below_band, 1e9 - 1.0)
    assert (token, tier) == (exact, 2)
    # m1 < eps1(0): outside the guard's band, so it is not a counted flip.
    assert telemetry.flips_outside_band == 1
    status = telemetry.snapshot()
    assert status["guard_tier2_total"] == 3
    assert status["guard_tier3_total"] == 0


def test_guard_never_mutates_committed(harness, monkeypatch) -> None:
    model = harness["model"]
    oracle = oracle_generate(model, harness["prompt"], 4, device="cpu")
    original = guard_module.oracle_forward

    def noop_recorder(model_arg, input_ids, cache):
        return original(model_arg, input_ids, cache)

    monkeypatch.setattr(guard_module, "oracle_forward", noop_recorder)

    tier1 = _request(harness, [oracle.token_ids[0]], exact_len=4, pending=9)
    before = tuple(tier1.committed)
    harness["guard"].resolve(tier1, 5.0)
    assert tuple(tier1.committed) == before

    tier2 = _request(harness, [oracle.token_ids[0]], exact_len=4, pending=9)
    before = tuple(tier2.committed)
    harness["guard"].resolve(tier2, 0.0)
    assert tuple(tier2.committed) == before

    tier3 = _request(harness, oracle.token_ids[:2], exact_len=4, pending=0)
    before = tuple(tier3.committed)
    harness["guard"].resolve(tier3, 0.0)
    assert tuple(tier3.committed) == before
