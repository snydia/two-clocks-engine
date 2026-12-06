"""Literal reference baseline (DESIGN F.4 ``test_baseline.py``)."""

from __future__ import annotations

import pytest

from two_clocks.baseline import BaselineEngine
from two_clocks.oracle import oracle_generate
from two_clocks.request import Phase


def _drive(
    engine: BaselineEngine,
    first_arrivals: list[dict],
    budgets: dict[str, int],
    *,
    max_steps: int = 5000,
) -> tuple[dict[str, list[int]], list[str], int]:
    """Step ``engine`` until every request owns its full budget."""
    got: dict[str, list[int]] = {request_id: [] for request_id in budgets}
    emit_order: list[str] = []

    def emit(request_id: str, token: int) -> None:
        got[request_id].append(token)
        emit_order.append(request_id)

    engine.step(first_arrivals, emit)
    steps = 1
    while any(len(got[request_id]) < budgets[request_id] for request_id in budgets):
        engine.step([], emit)
        steps += 1
        assert steps < max_steps, f"engine stalled: {got}"
    return got, emit_order, steps


def _request(request_id: str, prompt_ids: list[int], output_tokens: int) -> dict:
    return {
        "request_id": request_id,
        "arrival_ms": 0,
        "prompt_ids": prompt_ids,
        "output_tokens": output_tokens,
    }


def test_fifo_admission_with_twelve_queued_requests(tiny_model) -> None:
    request_ids = [f"r{index}" for index in range(12)]
    requests = [_request(request_id, [index + 1], 2) for index, request_id in enumerate(request_ids)]
    budgets = {request_id: 2 for request_id in request_ids}

    engine = BaselineEngine(tiny_model, "cpu", 0)
    emitted: list[str] = []

    def emit(request_id: str, _token: int) -> None:
        emitted.append(request_id)

    engine.step(requests, emit)

    # Eight admitted in arrival order; the remaining four wait in FIFO order.
    assert len([slot for slot in engine.slots if slot is not None]) == 8
    assert [slot.rid for slot in engine.slots if slot is not None] == request_ids[:8]
    assert [queued.rid for queued in engine.queue] == request_ids[8:]

    max_active = 8
    steps = 1
    while any(emitted.count(request_id) < budgets[request_id] for request_id in request_ids):
        engine.step([], emit)
        steps += 1
        max_active = max(max_active, len([slot for slot in engine.slots if slot is not None]))
        assert steps < 200, "engine stalled"

    assert max_active <= 8
    # First appearance order proves queued requests are admitted FIFO.
    first_seen: list[str] = []
    for request_id in emitted:
        if request_id not in first_seen:
            first_seen.append(request_id)
    assert first_seen == request_ids


def test_decodes_precede_one_chunk_for_the_oldest_prefill(
    tiny_model, monkeypatch
) -> None:
    import two_clocks.baseline as baseline_module

    calls: list[int] = []
    original = baseline_module.oracle_forward

    def recording_forward(model, input_ids, cache):
        calls.append(int(input_ids.shape[1]))
        return original(model, input_ids, cache)

    monkeypatch.setattr(baseline_module, "oracle_forward", recording_forward)

    engine = BaselineEngine(tiny_model, "cpu", 0)
    a = _request("a", [3, 4], 5)
    b = _request("b", [5, 6], 5)

    step_emits: list[str] = []

    def emit(request_id: str, _token: int) -> None:
        step_emits.append(request_id)

    engine.step([a, b], emit)
    # Only the oldest prefilling request (a) received a chunk; b is untouched.
    assert calls == [2]
    slot_a = next(slot for slot in engine.slots if slot is not None and slot.rid == "a")
    slot_b = next(slot for slot in engine.slots if slot is not None and slot.rid == "b")
    assert slot_a.phase is Phase.DECODE
    assert slot_b.phase is Phase.PREFILL and slot_b.next_chunk == 0

    calls.clear()
    step_emits.clear()
    engine.step([], emit)
    # Decode a (one token), then one prefill chunk for b.
    assert calls == [1, 2]
    assert step_emits == ["a", "b"]
    assert len(slot_a.committed) == 2
    assert len(slot_b.committed) == 1
    assert slot_b.phase is Phase.DECODE and slot_b.next_chunk == 1

    calls.clear()
    step_emits.clear()
    c = _request("c", [7, 8, 9], 2)
    d = _request("d", [10, 11, 12, 13, 14], 2)
    engine.step([c, d], emit)
    # Two decoding requests first, then one chunk for the oldest prefilling
    # request (c).  d waits without a chunk.
    assert calls == [1, 1, 3]
    assert step_emits == ["a", "b", "c"]
    slot_c = next(slot for slot in engine.slots if slot is not None and slot.rid == "c")
    slot_d = next(slot for slot in engine.slots if slot is not None and slot.rid == "d")
    assert slot_c.phase is Phase.DECODE
    assert slot_d.phase is Phase.PREFILL and slot_d.next_chunk == 0


def test_outputs_equal_oracle_on_non_aligned_prompts_and_mixed_budgets(tiny_model) -> None:
    specs = [
        ("n0", [3, 4, 5], 1),
        ("n1", [7] * 127, 2),
        ("n2", [9] * 129, 3),
        ("n3", [11] * 130, 5),
        ("n4", [13, 17, 19, 23], 7),
    ]
    requests = [_request(request_id, prompt, budget) for request_id, prompt, budget in specs]
    budgets = {request_id: budget for request_id, _, budget in specs}

    engine = BaselineEngine(tiny_model, "cpu", 0)
    got, _, _ = _drive(engine, requests, budgets)

    reference = {
        request_id: oracle_generate(tiny_model, prompt, budget, device="cpu").token_ids
        for request_id, prompt, budget in specs
    }
    assert got == reference


def test_eos_does_not_stop_generation(canary_model) -> None:
    request = {
        "request_id": "canary",
        "arrival_ms": 0,
        "prompt_ids": [1, 4],
        "output_tokens": 4,
    }
    engine = BaselineEngine(canary_model, "cpu", 0)
    got, _, _ = _drive(engine, [request], {"canary": 4})
    assert got["canary"] == [5, 2, 0, 7]


def test_output_tokens_one_commits_from_prefill_logits(tiny_model, monkeypatch) -> None:
    import two_clocks.baseline as baseline_module

    calls: list[int] = []
    original = baseline_module.oracle_forward

    def recording_forward(model, input_ids, cache):
        calls.append(int(input_ids.shape[1]))
        return original(model, input_ids, cache)

    monkeypatch.setattr(baseline_module, "oracle_forward", recording_forward)

    prompt = [3, 4, 5]
    engine = BaselineEngine(tiny_model, "cpu", 0)
    got, _, steps = _drive(engine, [_request("one", prompt, 1)], {"one": 1})

    expected = oracle_generate(tiny_model, prompt, 1, device="cpu").token_ids
    assert steps == 1
    assert got["one"] == expected
    # Exactly one prefill forward; no decode forward was needed.
    assert calls == [len(prompt)]


def test_duplicate_request_id_raises(tiny_model) -> None:
    engine = BaselineEngine(tiny_model, "cpu", 0)
    request = _request("dup", [1, 2, 3], 2)

    engine.step([request], lambda _rid, _token: None)
    with pytest.raises(ValueError, match="duplicate"):
        engine.step([dict(request)], lambda _rid, _token: None)

    other = BaselineEngine(tiny_model, "cpu", 0)
    with pytest.raises(ValueError, match="duplicate"):
        other.step([dict(request), dict(request)], lambda _rid, _token: None)


def test_out_of_range_prompt_token_raises(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    for bad_token in (vocab, -1):
        engine = BaselineEngine(tiny_model, "cpu", 0)
        request = _request("bad", [1, bad_token], 1)
        with pytest.raises(ValueError, match="outside"):
            engine.step([request], lambda _rid, _token: None)
