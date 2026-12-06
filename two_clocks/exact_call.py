"""The single oracle-shaped forward and its cache helpers.

Every exact path in the engine (oracle, baseline, tier 2/3, prefill) calls
``oracle_forward`` with the same keyword arguments so the ATen op sequence is
identical to the reference.  No attention mask and no position ids are passed:
HF derives both from the cache length, which is what the judge's oracle does.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers.cache_utils import DynamicCache

from two_clocks.constants import CHUNK, ORACLE_LOGITS_TO_KEEP


def new_cache(model) -> DynamicCache:
    """Create an empty cache sized for ``model``."""
    return DynamicCache(config=model.config)


@torch.inference_mode()
def oracle_forward(
    model, input_ids: torch.Tensor, cache: DynamicCache
) -> torch.Tensor:
    """Run one oracle-shaped forward and return the first row's logits.

    ``input_ids`` is ``[1, c]`` int64 on the model device, with
    ``1 <= c <= CHUNK``.  The returned tensor is ``[c, V]``.
    """
    out = model(
        input_ids=input_ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=ORACLE_LOGITS_TO_KEEP,
    )
    return out.logits[0]


def chunk_bounds(prompt_len: int) -> list[tuple[int, int]]:
    """Split a prompt into oracle-shaped chunks ``[(0, 128), ..., (s, P)]``."""
    if prompt_len <= 0:
        return []
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < prompt_len:
        end = min(start + CHUNK, prompt_len)
        bounds.append((start, end))
        start = end
    return bounds


def cache_from_layers(
    model, kv: Sequence[tuple[torch.Tensor, torch.Tensor]]
) -> DynamicCache:
    """Build a dynamic cache from one ``(key, value)`` pair per layer.

    Each pair has shape ``[1, Hkv, L, D]`` (``[Hkv, L, D]`` is also accepted).
    Pairs are written in layer order
    through ``DynamicCache.update`` so the resulting cache is identical to one
    the model would have produced for the same tokens.
    """
    cache = new_cache(model)
    for layer_idx, (key_states, value_states) in enumerate(kv):
        if key_states.dim() == 3:
            key_states = key_states.unsqueeze(0)
        if value_states.dim() == 3:
            value_states = value_states.unsqueeze(0)
        cache.update(key_states, value_states, layer_idx)
    return cache


def extract_chunk_kv(
    cache: DynamicCache, start: int, end: int
) -> torch.Tensor:
    """Return columns ``[start, end)`` of every layer as ``[L, 2, Hkv, len, D]``."""
    keys = []
    values = []
    for layer in cache.layers:
        keys.append(layer.keys[0, :, start:end, :])
        values.append(layer.values[0, :, start:end, :])
    key_tensor = torch.stack(keys, dim=0)  # [L, Hkv, len, D]
    value_tensor = torch.stack(values, dim=0)
    return torch.stack((key_tensor, value_tensor), dim=1)  # [L, 2, Hkv, len, D]
