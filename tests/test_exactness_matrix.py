"""Adversarial exactness matrix for the Milestone 3 engine (DESIGN B.2-B.4).

The matrix runs the optimized engine, the ablation engine and (where cheap)
the Milestone 2 baseline over traces designed to break exactness:

- exact ties (every logit equal) must resolve to the lowest token id through
  the batched path (tier 2 decides, because an exact tie has margin 0) and
  through the exact path;
- EOS in the middle of a sequence is an ordinary token: exactly
  ``output_tokens`` tokens are emitted;
- the full prompt-length grid 1..768 around every chunk boundary crossed with
  every output budget in {1, 2, 17, 64};
- 24 simultaneously queued requests against the eight-active cap, with an
  exact repeat, a second exact repeat, a near match of a 256-token prompt, a
  near match of a 300-token prompt and a near match of a 129-token prompt;
- prefix reuse counters that must show the designed chunk hits and nothing
  else;
- zero state leakage across consecutive ``make_engine`` calls and across
  engines that never saw each other's prompts;
- the ``TWO_CLOCKS_ABLATE=prefix_cache`` and ``=prefill_policy`` ablation
  switches, on the ablation variant and ignored on the optimized variant.

Every emitted token list is compared with ``oracle_generate`` on the same
model.  The tie and EOS cases use the mask-aware ``DriftLM`` from
``tests/helpers/drift_lm.py``; the grid and the 24-request trace use the real
random TinyQwen so the guard, the pool and the trie run against genuine
float logits.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest
from transformers import Qwen2Config

from benchmark.replay import run_replay
from tests.helpers.drift_lm import DriftLM, margin_rule, tie_rule
from tests.helpers.tiny_qwen import make_tiny_qwen
from two_clocks.baseline import BaselineEngine
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from two_clocks.oracle import oracle_generate

TINY_VOCAB = 256
DRIFT_VOCAB = 64
COMMIT_CAP = 8

PROMPT_LENGTHS = (1, 2, 63, 127, 128, 129, 191, 255, 256, 257, 383, 511, 767, 768)
OUTPUT_BUDGETS = (1, 2, 17, 64)

EOS_TOKEN = 17
EOS_POSITION = 2  # zero-based output position of the scripted EOS


@pytest.fixture(scope="module")
def tiny():
    return make_tiny_qwen()


@pytest.fixture(scope="module")
def drift_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=DRIFT_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )


@pytest.fixture(scope="module")
def oracle_cache() -> dict:
    """Per-module memo: (prompt tuple, output_tokens) -> oracle token ids."""
    return {}


def oracle_tokens(model, prompt: Sequence[int], output_tokens: int, cache: dict) -> list[int]:
    key = (tuple(prompt), int(output_tokens))
    if key not in cache:
        cache[key] = oracle_generate(
            model, prompt, output_tokens, device="cpu"
        ).token_ids
    return cache[key]


def engine_for(model, variant: str = "optimized", **overrides) -> TwoClocksEngine:
    config = EngineConfig(variant, **overrides)
    return TwoClocksEngine(model, "cpu", 0, 8, config)


def run_trace(model, requests, *, variant="optimized", **overrides):
    engine = engine_for(model, variant, **overrides)
    record = run_replay(engine, requests, "burst")
    return engine, record, engine.telemetry_snapshot()


def assert_trace_exact(model, requests, record, cache) -> None:
    for request in requests:
        rid = request["request_id"]
        expected = oracle_tokens(model, request["prompt_ids"], request["output_tokens"], cache)
        assert record.token_ids[rid] == expected, (
            f"request {rid} diverged from the oracle: "
            f"engine={record.token_ids[rid]} oracle={expected}"
        )


def build_requests(specs, vocab: int = TINY_VOCAB) -> list[dict]:
    return [
        {
            "request_id": rid,
            "arrival_ms": 0,
            "prompt_ids": list(prompt),
            "output_tokens": output,
        }
        for rid, prompt, output in specs
    ]


# -- exact ties -------------------------------------------------------------


@pytest.mark.parametrize("batch_delta,kv_drift", [(0.0, 0.0), (0.1, 0.0), (0.0, 0.2)])
def test_exact_ties_resolve_to_lowest_token_id(drift_config, oracle_cache, batch_delta, kv_drift):
    model = DriftLM(drift_config, tie_rule(DRIFT_VOCAB),
                    batch_delta=batch_delta, kv_drift=kv_drift)
    requests = build_requests(
        [("t0", [(index * 3) % DRIFT_VOCAB for index in range(66)], 4),
         ("t1", [(index * 11) % DRIFT_VOCAB for index in range(200)], 3)]
    )
    for variant in ("optimized", "ablation"):
        _engine, record, snapshot = run_trace(model, requests, variant=variant)
        for request in requests:
            rid = request["request_id"]
            assert record.token_ids[rid] == [0] * request["output_tokens"], (
                f"{variant}/{rid}: tie did not resolve to the lowest id"
            )
            assert record.token_ids[rid] == oracle_tokens(
                model, request["prompt_ids"], request["output_tokens"], oracle_cache
            )
        if variant == "optimized":
            # Every batched decode row has margin 0 (or a sub-epsilon bias
            # spread), so the guard must have decided every position.
            decodes = sum(request["output_tokens"] for request in requests) - 2
            assert snapshot["guard_rows_checked"] == decodes
            assert snapshot["guard_tier2_total"] == decodes
        assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP


# -- EOS mid-sequence -------------------------------------------------------


def test_eos_mid_sequence_does_not_stop_the_request(drift_config, oracle_cache):
    prompt_len = 130
    rule = margin_rule(
        DRIFT_VOCAB,
        big_parity=(prompt_len + 1) % 2,
        eos_token=EOS_TOKEN,
        # A decode producing output position i reads a prefix of length
        # P + i, so the scripted EOS lands exactly at EOS_POSITION.
        eos_at_len=prompt_len + EOS_POSITION,
    )
    model = DriftLM(drift_config, rule, batch_delta=0.1, kv_drift=0.2)
    requests = build_requests(
        [("e0", [(index * 11) % DRIFT_VOCAB for index in range(prompt_len)], 8)]
    )
    for variant in ("optimized", "ablation"):
        _engine, record, snapshot = run_trace(model, requests, variant=variant)
        tokens = record.token_ids["e0"]
        assert len(tokens) == 8, f"{variant}: emitted {len(tokens)} of 8 tokens"
        assert tokens[EOS_POSITION] == EOS_TOKEN, (
            f"{variant}: EOS did not appear at position {EOS_POSITION}"
        )
        assert tokens == oracle_tokens(model, requests[0]["prompt_ids"], 8, oracle_cache)
        assert snapshot["commits_total"] == 8
        assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP


# -- prompt-length / output-budget grid -------------------------------------


@pytest.mark.parametrize("budget", OUTPUT_BUDGETS)
def test_non_aligned_prompt_grid_matches_oracle(tiny, oracle_cache, budget):
    requests = build_requests(
        [
            (f"g{index}",
             [(index * 7 + position * 13) % TINY_VOCAB
              for position in range(length)],
             budget)
            for index, length in enumerate(PROMPT_LENGTHS)
        ]
    )
    assert len(requests) == len(PROMPT_LENGTHS)

    _engine, record, snapshot = run_trace(tiny, requests, variant="optimized")
    assert_trace_exact(tiny, requests, record, oracle_cache)

    _engine, record_abl, snapshot_abl = run_trace(tiny, requests, variant="ablation")
    assert_trace_exact(tiny, requests, record_abl, oracle_cache)

    baseline = BaselineEngine(tiny, "cpu", 0, 8)
    record_base = run_replay(baseline, requests, "burst")
    assert_trace_exact(tiny, requests, record_base, oracle_cache)

    for snap in (snapshot, snapshot_abl):
        assert snap["commits_total"] == sum(budget for _ in PROMPT_LENGTHS)
        assert snap["max_commits_per_request_per_step"] <= COMMIT_CAP
        assert snap["active_max"] <= 8


# -- 24 queued requests -----------------------------------------------------


def designed_trace() -> list[dict]:
    """24 simultaneous requests with repeats, shared prefixes and near matches.

    Reuse structure (chunk = 128 tokens):

    - r1 repeats r0 (256 tokens): lazy full hit, 2 chunks, 256 saved tokens;
    - r3 repeats r2 (256 tokens): lazy full hit, 2 chunks, 256 saved tokens;
    - r4 near-matches r0 beyond token 128: 1 chunk, 128 saved tokens;
    - r6 near-matches r5 (300 tokens) in the last token only: the two full
      128-token chunks match, the 42-token partial chunk does not;
    - r8 near-matches r7 (129 tokens) in token 127: 1 chunk, 128 saved tokens.
    """
    vocab = TINY_VOCAB
    prompt_a = [(index * 3) % vocab for index in range(256)]
    prompt_b = [(index * 5) % vocab for index in range(256)]
    prompt_c = prompt_a[:128] + [((token + 1) % vocab) for token in prompt_a[128:]]
    prompt_d = [(index * 9) % vocab for index in range(300)]
    prompt_e = [(index * 17) % vocab for index in range(129)]
    fillers = [
        [(index * 13 + k * 7) % vocab for index in range(64 + (k % 5) * 17)]
        for k in range(15)
    ]

    specs = [
        ("r0", prompt_a, 2),
        ("r1", list(prompt_a), 2),
        ("r2", prompt_b, 2),
        ("r3", list(prompt_b), 2),
        ("r4", prompt_c, 2),
        ("r5", prompt_d, 2),
        ("r6", prompt_d[:-1] + [((prompt_d[-1] + 1) % vocab)], 2),
        ("r7", prompt_e, 2),
        ("r8", prompt_e[:128] + [((prompt_e[127] + 1) % vocab)], 2),
    ]
    specs += [(f"f{k}", fillers[k], 1 + (k % 4)) for k in range(15)]
    return build_requests(specs)


DESIGNED_HITS = {"chunks": 8, "saved": 1024, "full": 2}


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_24_queued_requests_exact_with_expected_prefix_counts(
    tiny, oracle_cache, variant
):
    requests = designed_trace()
    assert len(requests) == 24

    _engine, record, snapshot = run_trace(tiny, requests, variant=variant)
    assert_trace_exact(tiny, requests, record, oracle_cache)
    for request in requests:
        assert len(record.token_ids[request["request_id"]]) == request["output_tokens"]

    assert snapshot["active_max"] == 8
    assert snapshot["max_queue_len"] == 16
    assert snapshot["prefix_hit_chunks"] == DESIGNED_HITS["chunks"]
    assert snapshot["prefix_saved_tokens"] == DESIGNED_HITS["saved"]
    assert snapshot["prefix_full_hits"] == DESIGNED_HITS["full"]
    assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP


def test_full_hit_emits_stored_first_token_and_near_match_shares_chunks(
    tiny, oracle_cache
):
    vocab = TINY_VOCAB
    prompt_a = [(index * 3) % vocab for index in range(256)]
    near = prompt_a[:128] + [((token + 1) % vocab) for token in prompt_a[128:192]]
    requests = build_requests(
        [("s0", prompt_a, 3), ("s1", list(prompt_a), 3), ("s2", near, 3)]
    )
    _engine, record, snapshot = run_trace(tiny, requests, variant="optimized")
    assert_trace_exact(tiny, requests, record, oracle_cache)
    # The repeat full-hits (2 chunks + the stored first token); the near match
    # reuses exactly the one shared 128-token chunk.
    assert snapshot["prefix_full_hits"] == 1
    assert snapshot["prefix_hit_chunks"] == 3
    assert snapshot["prefix_saved_tokens"] == 384
    assert record.token_ids["s1"][0] == oracle_tokens(
        tiny, prompt_a, 3, oracle_cache
    )[0]
    assert record.token_ids["s2"][0] == oracle_tokens(
        tiny, near, 3, oracle_cache
    )[0]


# -- zero state leakage -----------------------------------------------------


WALL_CLOCK_KEYS = (
    "step_wall_ms",
    "decode_ms",
    "prefill_ms",
    "guard_ms",
    "req_ttft_engine_ms",
    "req_max_gap_engine_ms",
)


def snapshot_without_wall_clock(snapshot: dict) -> dict:
    return {key: value for key, value in snapshot.items() if key not in WALL_CLOCK_KEYS}


def test_zero_state_leakage_across_consecutive_engines(tiny, oracle_cache):
    vocab = TINY_VOCAB
    requests = build_requests(
        [
            ("z0", [(index * 3) % vocab for index in range(256)], 4),
            ("z1", [(index * 5) % vocab for index in range(200)], 3),
            ("z2", [(index * 7) % vocab for index in range(129)], 2),
            ("z3", [(index * 11) % vocab for index in range(66)], 4),
        ]
    )
    first = engine_for(tiny, "optimized")
    record_first = run_replay(first, requests, "burst")
    snapshot_first = snapshot_without_wall_clock(first.telemetry_snapshot())

    second = engine_for(tiny, "optimized")
    assert second.trie.stats()["nodes"] == 0, "second engine inherited trie nodes"
    record_second = run_replay(second, requests, "burst")
    snapshot_second = snapshot_without_wall_clock(second.telemetry_snapshot())

    assert record_second.token_ids == record_first.token_ids
    assert snapshot_second == snapshot_first, (
        "two fresh engines disagree on counters (excluding wall-clock lists)"
    )
    assert_trace_exact(tiny, requests, record_second, oracle_cache)


def test_no_prefix_hit_across_engines(tiny, oracle_cache):
    vocab = TINY_VOCAB
    prompt_a = [(index * 3) % vocab for index in range(256)]
    first_trace = build_requests(
        [("p0", prompt_a, 2), ("p0b", list(prompt_a), 2)]
    )
    shared_trace = build_requests([("p1", list(prompt_a), 2)])

    first = engine_for(tiny, "optimized")
    run_replay(first, first_trace, "burst")
    assert first.telemetry.prefix_full_hits == 1

    second = engine_for(tiny, "optimized")
    record = run_replay(second, shared_trace, "burst")
    assert_trace_exact(tiny, shared_trace, record, oracle_cache)
    assert second.telemetry.prefix_full_hits == 0, (
        "the second engine hit the first engine's trie"
    )
    assert second.telemetry.prefix_hit_chunks == 0


# -- ablation switches ------------------------------------------------------


def test_ablate_switches_stay_exact(tiny, oracle_cache):
    vocab = TINY_VOCAB
    prompt_a = [(index * 3) % vocab for index in range(256)]
    near = prompt_a[:128] + [((token + 1) % vocab) for token in prompt_a[128:192]]
    requests = build_requests(
        [("a0", prompt_a, 4),
         ("a1", list(prompt_a), 4),
         ("a2", near, 4),
         ("a3", [(index * 19) % vocab for index in range(191)], 4),
         ("a4", [(index * 23) % vocab for index in range(768)], 4)]
    )

    for ablate in ("prefix_cache", "prefill_policy"):
        config = EngineConfig.from_variant(
            "ablation", env={"TWO_CLOCKS_ABLATE": ablate}
        )
        engine = TwoClocksEngine(tiny, "cpu", 0, 8, config)
        record = run_replay(engine, requests, "burst")
        assert_trace_exact(tiny, requests, record, oracle_cache)
        snapshot = engine.telemetry_snapshot()
        assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
        if ablate == "prefix_cache":
            assert snapshot["prefix_full_hits"] == 0
            assert snapshot["prefix_hit_chunks"] == 0
            assert snapshot["prefix_saved_tokens"] == 0

        # The judged optimized variant ignores TWO_CLOCKS_ABLATE entirely.
        ignored = EngineConfig.from_variant(
            "optimized", env={"TWO_CLOCKS_ABLATE": ablate}
        )
        assert ignored == EngineConfig("optimized")
        engine = TwoClocksEngine(tiny, "cpu", 0, 8, ignored)
        record = run_replay(engine, requests, "burst")
        assert_trace_exact(tiny, requests, record, oracle_cache)
