"""Tie-break greedy helpers.

The oracle contract is "per-position target argmax, lowest token ID wins a
tie".  ``torch.argmax`` does not document its tie order on CUDA, so the engine
never uses it: both helpers below select the lowest index explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def argmax_lowest(logits: torch.Tensor) -> torch.Tensor:
    """Return the lowest-index argmax over the last dimension.

    Accepts any floating dtype and any leading shape; returns ``int64`` on the
    input device.
    """
    vocab = logits.shape[-1]
    vmax = logits.max(dim=-1, keepdim=True).values
    ar = torch.arange(vocab, device=logits.device)
    return torch.where(logits == vmax, ar, vocab).amin(dim=-1)


def top1_margin(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(ids, margin)`` for the last dimension.

    The margin is computed in float32 as ``v1 - v2`` where ``v2`` is the best
    logit after masking the winner.  A NaN margin is reported as ``-inf`` so
    the guard always falls back.
    """
    ids = argmax_lowest(logits)
    # A NaN row makes ``argmax_lowest`` fall through to the vocabulary size.
    # Clamp so the gather stays in range; the row is forced to a -inf margin
    # below, which sends the guard to a fallback.
    vocab = logits.shape[-1]
    safe_ids = ids.clamp(max=vocab - 1)
    v1 = logits.gather(-1, safe_ids[..., None]).float()
    masked = logits.float().scatter(-1, safe_ids[..., None], float("-inf"))
    v2 = masked.max(dim=-1, keepdim=True).values
    m = (v1 - v2)[..., 0]
    nan_row = torch.isnan(logits).any(dim=-1)
    m = torch.where(
        nan_row | torch.isnan(m), torch.full_like(m, float("-inf")), m
    )
    return safe_ids, m


def greedy_from_rows(rows: Sequence[Sequence[float]]) -> list[int]:
    """Pure-Python lowest-index argmax per row, for the adapter canary.

    Comparison is exact, so a tie resolves to the lowest index.
    """
    result: list[int] = []
    for row in rows:
        if len(row) == 0:
            raise ValueError("each row must be non-empty")
        best_index = 0
        best_value = row[0]
        for index in range(1, len(row)):
            value = row[index]
            if value > best_value:
                best_value = value
                best_index = index
        result.append(best_index)
    return result
