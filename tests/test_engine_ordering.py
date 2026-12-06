"""Decode commit order (DESIGN A.2 steps 6 and 7).

A tier-1 commit in a later slot must not wait behind an earlier slot's
tier-2/3 fallback forward: the engine commits every row whose margin clears
``eps1(d)`` in one pass, then resolves the guarded rows in a second pass.
"""

from __future__ import annotations

import torch
from transformers import Qwen2Config

from tests.helpers.scripted_lm import ScriptedCausalLM
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine

VOCAB = 8
EARLY_PROMPT_TOKEN = 3
LATE_PROMPT_TOKEN = 4


def _ordering_rule(prefix_ids: list[list[int]]) -> torch.Tensor:
    """Small margin for the early row, a tier-1 margin for the late row."""
    rows = []
    for tokens in prefix_ids:
        row = [0.0] * VOCAB
        if EARLY_PROMPT_TOKEN in tokens:
            # margin 0.3 < eps1(0) = 1.0: forces a tier-2/3 forward.
            row[0] = 0.0
            row[1] = 0.3
        else:
            # margin 6.0: clears eps1 and commits on tier 1.
            row[0] = 6.0
            row[1] = 0.0
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


def _model() -> ScriptedCausalLM:
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    return ScriptedCausalLM(config, _ordering_rule)


def test_tier1_commit_in_a_later_slot_precedes_an_earlier_fallback() -> None:
    engine = TwoClocksEngine(
        _model(), "cpu", 0, 8, EngineConfig.from_variant("optimized", env={})
    )
    early = {
        "request_id": "early",
        "arrival_ms": 0,
        "prompt_ids": [EARLY_PROMPT_TOKEN],
        "output_tokens": 4,
    }
    late = {
        "request_id": "late",
        "arrival_ms": 0,
        "prompt_ids": [LATE_PROMPT_TOKEN],
        "output_tokens": 4,
    }

    emitted: list[str] = []

    def emit(rid: str, token: int) -> None:
        assert type(token) is int
        emitted.append(rid)

    # Step 1 admits both requests (slot 0 = early, slot 1 = late).  The idle
    # prefill loop stops after the first completion, so only early prefill
    # emits; step 2 is early's fallback decode and step 3 finishes late's
    # prefill.  Steps 2 and 3 are warmup for the ordering assertion.
    engine.step([early, late], emit)
    assert emitted == ["early"]
    emitted.clear()
    engine.step([], emit)
    assert emitted == ["early"]
    emitted.clear()
    engine.step([], emit)
    assert emitted == ["early", "late"]
    emitted.clear()

    # Step 4 is one batched decode forward with both slots live: the late
    # row's margin clears eps1(d) while the early row falls back.  The tier-1
    # pass runs first, so the later slot's token is emitted first.
    engine.step([], emit)

    assert emitted == ["late", "early"]
    assert [
        record["rid"] for record in engine.telemetry._trace_records[-1]["fallbacks"]
    ] == ["early"]
