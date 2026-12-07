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


# -- tier 2 before tier 3 ---------------------------------------------------

REBUILD_PROMPT_TOKEN = 3
LATE_PROMPT_TOKEN_B = 4
VOCAB_B = 32
LATE_PROMPT_LEN = 400


def _rebuild_rule(prefix_ids: list[list[int]]) -> torch.Tensor:
    """Scripted tiers for the tier-2-before-tier-3 ordering case.

    The early request commits three tier-1 tokens with a large margin and then
    presents a small margin at ``d == 4`` so tier 2 is rejected and tier 3
    must rebuild.  The late request's first decode is at ``d == 0``, so its
    tier-2 token is accepted.
    """
    rows = []
    for tokens in prefix_ids:
        length = len(tokens)
        row = [0.0] * VOCAB_B
        if REBUILD_PROMPT_TOKEN in tokens:
            if length == 1:
                row[10] = 6.0  # admission token
            elif length == 2:
                row[11] = 6.0
            elif length == 3:
                row[12] = 6.0
            elif length == 4:
                row[13] = 6.0
            elif length == 5:
                row[14] = 6.0
            else:
                row[15] = 0.3  # below eps1 and eps2: tier 3
        elif LATE_PROMPT_TOKEN_B in tokens:
            if length == LATE_PROMPT_LEN:
                row[20] = 6.0  # admission token
            elif length == LATE_PROMPT_LEN + 1:
                row[21] = 0.3  # d == 0: tier 2 accepted
            else:
                row[21] = 6.0
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


class _EventRecorder:
    """Delegate to the model, appending ``("call", rows, last_token)``."""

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
                ("call", int(input_ids.shape[0]), int(input_ids[0, -1]))
            )
        return self.inner(**kwargs)


def test_tier2_commit_precedes_an_earlier_rows_tier3_rebuild() -> None:
    config = Qwen2Config(
        vocab_size=VOCAB_B,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
    )
    scripted = ScriptedCausalLM(config, _rebuild_rule)
    events: list[tuple] = []
    model = _EventRecorder(scripted, events)
    engine = TwoClocksEngine(
        model, "cpu", 0, 8, EngineConfig.from_variant("optimized", env={})
    )

    rebuild = {
        "request_id": "rebuild",
        "arrival_ms": 0,
        "prompt_ids": [REBUILD_PROMPT_TOKEN],
        "output_tokens": 6,
    }
    late = {
        "request_id": "late",
        "arrival_ms": 0,
        "prompt_ids": [LATE_PROMPT_TOKEN_B] * LATE_PROMPT_LEN,
        "output_tokens": 2,
    }

    emitted: list[str] = []

    def emit(rid: str, token: int) -> None:
        assert type(token) is int
        emitted.append(rid)
        events.append(("emit", rid, int(token)))

    # Warm up until both rows are decoding and the early request has built
    # ``d == 4`` through tier-1 commits.  The late request finishes its
    # four-chunk prefill in step 5, so both first decode together in step 6.
    engine.step([rebuild, late], emit)
    for _ in range(4):
        engine.step([], emit)

    first_committed = int(engine.slots[0].committed[0])
    assert engine.slots[0].rid == "rebuild"
    assert engine.slots[1].rid == "late"
    assert engine.slots[0].committed == [10, 11, 12, 13, 14]
    emitted.clear()
    events.clear()

    engine.step([], emit)

    assert [event for event in events if event[0] == "emit"] == [
        ("emit", "late", 21),
        ("emit", "rebuild", 15),
    ]
    # The late row's tier-2 token was emitted before tier-3 rebuilt the early
    # row's first drifted position (its admission token, a batch-1 forward).
    tier3_start = events.index(("call", 1, first_committed))
    late_emit = events.index(("emit", "late", 21))
    assert late_emit < tier3_start
    assert [
        (record["rid"], record["tier"])
        for record in engine.telemetry._trace_records[-1]["fallbacks"]
    ] == [("late", 2), ("rebuild", 3)]
    assert engine.telemetry._trace_records[-1]["tier2_total"] == 2
    assert engine.telemetry._trace_records[-1]["tier3_total"] == 1
