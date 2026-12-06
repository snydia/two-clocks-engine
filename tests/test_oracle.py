"""Single-request oracle and chunk boundaries (DESIGN F.4 ``test_oracle.py``)."""

from __future__ import annotations

import pytest
import torch

from two_clocks.exact_call import chunk_bounds, new_cache, oracle_forward
from two_clocks.greedy import argmax_lowest
from two_clocks.oracle import oracle_generate


@pytest.mark.parametrize(
    ("prompt_len", "expected"),
    [
        (1, [(0, 1)]),
        (127, [(0, 127)]),
        (128, [(0, 128)]),
        (129, [(0, 128), (128, 129)]),
        (256, [(0, 128), (128, 256)]),
        (300, [(0, 128), (128, 256), (256, 300)]),
        (
            768,
            [
                (0, 128),
                (128, 256),
                (256, 384),
                (384, 512),
                (512, 640),
                (640, 768),
            ],
        ),
    ],
)
def test_chunk_bounds(prompt_len: int, expected: list[tuple[int, int]]) -> None:
    assert chunk_bounds(prompt_len) == expected
    assert sum(end - start for start, end in expected) == prompt_len
    # Each chunk starts where the previous one ended; only the last can be short.
    for index, (start, end) in enumerate(expected):
        assert start == (0 if index == 0 else expected[index - 1][1])
        if index < len(expected) - 1:
            assert end - start == 128


def test_oracle_is_deterministic_across_calls(tiny_model) -> None:
    prompt = [3, 9, 27, 81, 5, 13, 21, 34, 55, 89, 144]
    first = oracle_generate(tiny_model, prompt, 4, device="cpu").token_ids
    second = oracle_generate(tiny_model, prompt, 4, device="cpu").token_ids
    assert first == second
    assert len(first) == 4


def test_first_token_comes_from_the_final_chunk(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    prompt = [(index * 7 + 3) % vocab for index in range(129)]

    cache = new_cache(tiny_model)
    first_rows = oracle_forward(
        tiny_model, torch.tensor([prompt[:128]], dtype=torch.int64), cache
    )
    final_rows = oracle_forward(
        tiny_model, torch.tensor([prompt[128:]], dtype=torch.int64), cache
    )
    assert first_rows.shape[0] == 128
    assert final_rows.shape[0] == 1
    hand_token = int(argmax_lowest(final_rows[-1]).item())

    result = oracle_generate(tiny_model, prompt, 1, device="cpu", return_logits=True)
    assert result.token_ids == [hand_token]
    assert torch.equal(final_rows[-1].to(dtype=torch.float16), result.logits[0])


def test_return_logits_yields_one_fp16_cpu_row_per_token(tiny_model) -> None:
    vocab = int(tiny_model.config.vocab_size)
    result = oracle_generate(
        tiny_model, [1, 2, 3, 4, 5], 5, device="cpu", return_logits=True
    )
    assert result.logits is not None
    assert len(result.logits) == len(result.token_ids) == 5
    for row in result.logits:
        assert row.dtype == torch.float16
        assert row.device.type == "cpu"
        assert row.shape == torch.Size([vocab])


@pytest.mark.parametrize("output_tokens", [1, 64])
def test_oracle_supports_extreme_output_budgets(tiny_model, output_tokens: int) -> None:
    result = oracle_generate(tiny_model, [7, 8, 9], output_tokens, device="cpu")
    assert len(result.token_ids) == output_tokens
    assert all(type(token) is int for token in result.token_ids)


def test_eos_is_an_ordinary_token(canary_model) -> None:
    # Row 2 selects token 0 (EOS); generation must continue through row 3.
    result = oracle_generate(canary_model, [1, 4], 4, device="cpu")
    assert result.token_ids == [5, 2, 0, 7]
