"""Slot KV pool and fixed-width batched decode cache (DESIGN C.1, A.4, F.1)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config

from tests.helpers.scripted_lm import ScriptedCausalLM
from two_clocks.constants import DECODE_WIDTH, POOL_COLS, SCRATCH_COL
from two_clocks.exact_call import chunk_bounds, extract_chunk_kv, new_cache, oracle_forward
from two_clocks.greedy import argmax_lowest
from two_clocks.kv_pool import KVPool, SlotBatchCache, build_decode_inputs

PROMPT_LENGTHS = [130, 5, 200, 128, 77, 300, 1, 64]


def _prompt(seed: int, length: int, vocab: int) -> list[int]:
    return [(seed * 31 + index * 7 + 1) % vocab for index in range(length)]


def _prefill(model, prompt: list[int]):
    """Run the oracle-shaped chunked prefill and return ``(cache, first_token)``."""
    cache = new_cache(model)
    rows = None
    for start, end in chunk_bounds(len(prompt)):
        rows = oracle_forward(
            model, torch.tensor([prompt[start:end]], dtype=torch.int64), cache
        )
    assert rows is not None
    return cache, int(argmax_lowest(rows[-1]).item())


def _pool_for(model) -> KVPool:
    return KVPool(
        model.config, DECODE_WIDTH, POOL_COLS, "cpu", torch.float32
    )


def _batched_logits(model, pool, rows):
    inputs = build_decode_inputs(rows, DECODE_WIDTH, "cpu")
    cache = SlotBatchCache(pool, inputs.write_cols, inputs.kv_len)
    with torch.inference_mode():
        out = model(
            input_ids=inputs.input_ids,
            position_ids=inputs.position_ids,
            past_key_values=cache,
            use_cache=True,
            attention_mask={"full_attention": inputs.mask},
            logits_to_keep=0,
        )
        return out.logits[:, -1, :], cache, inputs


def test_eight_row_batched_decode_matches_per_row_oracle(tiny_model) -> None:
    pool = _pool_for(tiny_model)
    vocab = int(tiny_model.config.vocab_size)
    prompts = [_prompt(index, length, vocab) for index, length in enumerate(PROMPT_LENGTHS)]
    rows: list[tuple[int, int, int] | None] = [None] * DECODE_WIDTH
    reference = []

    for slot, prompt in enumerate(prompts):
        cache, first_token = _prefill(tiny_model, prompt)
        pool.load_from_cache(slot, cache, len(prompt))
        # The B=1 oracle decode on the same (bitwise copied) cache.
        reference.append(
            oracle_forward(tiny_model, torch.tensor([[first_token]]), cache)[-1]
        )
        rows[slot] = (first_token, len(prompt), len(prompt) + 1)

    logits, _cache, _inputs = _batched_logits(tiny_model, pool, rows)

    measured = max(
        float((logits[slot].float() - reference[slot].float()).abs().max())
        for slot in range(DECODE_WIDTH)
    )
    assert measured < 1e-5, f"batched/padded decode drift {measured} exceeds 1e-5"
    # A loose sanity floor: fp32 row-invariant shapes agree much more tightly.
    assert measured < 1e-6


def test_eight_row_batched_decode_is_bitwise_equal_for_the_scripted_model() -> None:
    vocab = 16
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
            row = torch.zeros(vocab, dtype=torch.float32)
            row[(prefix[-1] + 1) % vocab] = 1.0
            rows.append(row)
        return torch.stack(rows)

    model = ScriptedCausalLM(config, rule)
    pool = _pool_for(model)
    prompts = [_prompt(index + 1, 16, vocab) for index in range(DECODE_WIDTH)]
    rows: list[tuple[int, int, int] | None] = [None] * DECODE_WIDTH
    reference = []

    for slot, prompt in enumerate(prompts):
        cache, first_token = _prefill(model, prompt)
        pool.load_from_cache(slot, cache, len(prompt))
        reference.append(
            oracle_forward(model, torch.tensor([[first_token]]), cache)[-1]
        )
        rows[slot] = (first_token, len(prompt), len(prompt) + 1)

    logits, _cache, _inputs = _batched_logits(model, pool, rows)

    for slot in range(DECODE_WIDTH):
        assert torch.equal(logits[slot], reference[slot]), f"row {slot} is not bitwise"


def test_stale_columns_and_scratch_cannot_change_a_live_row(tiny_model) -> None:
    pool = _pool_for(tiny_model)
    vocab = int(tiny_model.config.vocab_size)
    prompts = [_prompt(index, length, vocab) for index, length in enumerate(PROMPT_LENGTHS[:6])]
    rows: list[tuple[int, int, int] | None] = [None] * DECODE_WIDTH
    valid_lengths = []

    for slot, prompt in enumerate(prompts):
        cache, first_token = _prefill(tiny_model, prompt)
        pool.load_from_cache(slot, cache, len(prompt))
        rows[slot] = (first_token, len(prompt), len(prompt) + 1)
        valid_lengths.append(len(prompt) + 1)
    # Slots 6 and 7 stay idle rows.

    reference, _cache, _inputs = _batched_logits(tiny_model, pool, rows)

    huge = torch.tensor(1e30, dtype=pool.tensor.dtype)
    for slot in range(6):
        pool.tensor[:, :, slot, :, valid_lengths[slot] :, :] = huge
    pool.tensor[:, :, :, :, SCRATCH_COL, :] = huge
    assert float(pool.tensor.abs().max()) >= 1e29

    polluted, _cache2, inputs2 = _batched_logits(tiny_model, pool, rows)

    assert torch.equal(polluted, reference)
    assert not bool(torch.isnan(polluted).any())
    assert bool(torch.isfinite(polluted).all())
    # The write columns of the six live rows survived the junk fill.
    for slot in range(6):
        assert inputs2.write_cols[slot].item() == valid_lengths[slot] - 1


def test_idle_rows_return_finite_logits_without_nan(tiny_model) -> None:
    pool = _pool_for(tiny_model)
    vocab = int(tiny_model.config.vocab_size)
    rows: list[tuple[int, int, int] | None] = [None] * DECODE_WIDTH
    reference = []
    for slot in (0, 4):
        prompt = _prompt(slot, 40 + slot, vocab)
        cache, first_token = _prefill(tiny_model, prompt)
        pool.load_from_cache(slot, cache, len(prompt))
        reference.append(
            (slot, oracle_forward(tiny_model, torch.tensor([[first_token]]), cache)[-1])
        )
        rows[slot] = (first_token, len(prompt), len(prompt) + 1)

    logits, cache, inputs = _batched_logits(tiny_model, pool, rows)

    assert not bool(torch.isnan(logits).any())
    assert bool(torch.isfinite(logits).all())
    for slot, expected in reference:
        # Padding changes the SDPA reduction length, so the live row is only
        # required to stay within the tiny-model tolerance (DESIGN C.1).
        drift = float((logits[slot].float() - expected.float()).abs().max())
        assert drift < 1e-5, f"idle-row padding drift {drift} exceeds 1e-5"
    for slot in (1, 2, 3, 5, 6, 7):
        assert inputs.write_cols[slot].item() == SCRATCH_COL
        assert inputs.mask[slot, 0, 0].sum().item() == 1
    assert cache.get_seq_length() == inputs.kv_len - 1


def test_load_from_cache_and_to_dynamic_cache_round_trip_bitwise(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    prompt = _prompt(3, 200, vocab)
    cache, _first = _prefill(tiny_model, prompt)

    pool = _pool_for(tiny_model)
    pool.load_from_cache(0, cache, len(prompt))

    restored = pool.to_dynamic_cache(tiny_model, 0, len(prompt))
    assert len(restored.layers) == int(tiny_model.config.num_hidden_layers)
    for original, copy in zip(cache.layers, restored.layers):
        assert torch.equal(original.keys, copy.keys)
        assert torch.equal(original.values, copy.values)
    assert restored.get_seq_length() == len(prompt)


def test_load_from_nodes_round_trips_bitwise(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    prompt = _prompt(5, 200, vocab)
    cache, _first = _prefill(tiny_model, prompt)
    first_node = SimpleNamespace(kv=extract_chunk_kv(cache, 0, 128))
    second_node = SimpleNamespace(kv=extract_chunk_kv(cache, 128, len(prompt)))

    pool = _pool_for(tiny_model)
    pool.load_from_nodes(0, [first_node, second_node])

    keys = torch.stack([layer.keys[0] for layer in cache.layers], dim=0)
    values = torch.stack([layer.values[0] for layer in cache.layers], dim=0)
    assert torch.equal(pool.tensor[:, 0, 0, :, : len(prompt), :], keys)
    assert torch.equal(pool.tensor[:, 1, 0, :, : len(prompt), :], values)


def test_store_column_from_cache_round_trips_bitwise(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    prompt = _prompt(7, 130, vocab)
    cache, first_token = _prefill(tiny_model, prompt)

    pool = _pool_for(tiny_model)
    pool.load_from_cache(0, cache, len(prompt))

    working = pool.to_dynamic_cache(tiny_model, 0, len(prompt))
    oracle_forward(tiny_model, torch.tensor([[first_token]]), working)
    pool.store_column_from_cache(0, len(prompt), working)

    keys = torch.stack([layer.keys[0, :, -1, :] for layer in working.layers], dim=0)
    values = torch.stack([layer.values[0, :, -1, :] for layer in working.layers], dim=0)
    assert torch.equal(pool.tensor[:, 0, 0, :, len(prompt), :], keys)
    assert torch.equal(pool.tensor[:, 1, 0, :, len(prompt), :], values)


def test_pool_is_zero_filled_and_reports_kv_len_minus_one() -> None:
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    pool = KVPool(config, DECODE_WIDTH, POOL_COLS, "cpu", torch.float32)

    assert pool.tensor.shape == (3, 2, DECODE_WIDTH, 2, POOL_COLS, 8)
    assert int(torch.count_nonzero(pool.tensor)) == 0

    write_cols = torch.zeros(DECODE_WIDTH, dtype=torch.int64)
    cache = SlotBatchCache(pool, write_cols, kv_len=57)
    assert cache.get_seq_length() == 56
    assert cache.get_seq_length(layer_idx=2) == 56
    assert all(layer.get_seq_length() == 56 for layer in cache.layers)
    assert cache.get_mask_sizes(query_length=1) == (57, 0)


def test_build_decode_inputs_rejects_a_wrong_width() -> None:
    with pytest.raises(ValueError, match="expected 8 rows"):
        build_decode_inputs([None] * 7, DECODE_WIDTH, "cpu")


def test_load_from_cache_rejects_a_length_beyond_the_cache(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    prompt = _prompt(11, 50, vocab)
    cache, _first = _prefill(tiny_model, prompt)
    pool = _pool_for(tiny_model)

    with pytest.raises(ValueError, match="slot 2"):
        pool.load_from_cache(2, cache, len(prompt) + 1)


def test_load_from_cache_rejects_a_length_beyond_the_pool(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    prompt = _prompt(13, 10, vocab)
    cache, _first = _prefill(tiny_model, prompt)
    pool = _pool_for(tiny_model)

    with pytest.raises(ValueError, match="slot 0"):
        pool.load_from_cache(0, cache, POOL_COLS + 1)
