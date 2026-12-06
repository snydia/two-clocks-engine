"""Single-request oracle used as the exactness reference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from two_clocks.exact_call import chunk_bounds, new_cache, oracle_forward
from two_clocks.greedy import argmax_lowest


@dataclass
class OracleResult:
    token_ids: list[int]
    logits: list[torch.Tensor] | None = None


def oracle_generate(
    model,
    prompt_ids: Sequence[int],
    output_tokens: int,
    *,
    device: str,
    return_logits: bool = False,
) -> OracleResult:
    """Greedy mock-model/target generation for one request.

    Prefill runs one ``chunk_bounds`` forward at a time; the first token is the
    lowest-id argmax of the final chunk's last logits row.  Each later token is
    one single-token decode forward.  EOS is an ordinary token.
    """
    if output_tokens < 1:
        raise ValueError(f"output_tokens must be at least 1, got {output_tokens}")
    prompt = list(prompt_ids)
    if not prompt:
        raise ValueError("prompt_ids must be non-empty")

    cache = new_cache(model)
    bounds = chunk_bounds(len(prompt))
    last_row = None
    for start, end in bounds:
        input_ids = torch.tensor(
            [prompt[start:end]], dtype=torch.int64, device=device
        )
        rows = oracle_forward(model, input_ids, cache)
        last_row = rows[-1]

    token_ids: list[int] = []
    saved: list[torch.Tensor] | None = [] if return_logits else None

    assert last_row is not None
    first_token = int(argmax_lowest(last_row).item())
    token_ids.append(first_token)
    if saved is not None:
        saved.append(last_row.to(device="cpu", dtype=torch.float16).clone())

    for _ in range(output_tokens - 1):
        input_ids = torch.tensor(
            [[token_ids[-1]]], dtype=torch.int64, device=device
        )
        rows = oracle_forward(model, input_ids, cache)
        row = rows[-1]
        token = int(argmax_lowest(row).item())
        token_ids.append(token)
        if saved is not None:
            saved.append(row.to(device="cpu", dtype=torch.float16).clone())

    return OracleResult(token_ids=token_ids, logits=saved)
