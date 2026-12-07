"""Slot KV pool and the fixed-width batched decode cache (DESIGN C.1, F.1).

The pool is the single owner of every decode KV column.  A ``SlotBatchCache``
is rebuilt per step and holds only views and index tensors, so no per-step
allocation of KV state happens.  Nothing in this module syncs the GPU: every
write is an ``index_put_`` and every read is a view.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from two_clocks.constants import SCRATCH_COL
from two_clocks.exact_call import cache_from_layers


def head_dim(model_config) -> int:
    """Return the KV head width, from the config and never hard-coded."""
    explicit = getattr(model_config, "head_dim", None)
    if explicit is not None:
        return int(explicit)
    hidden = int(model_config.hidden_size)
    heads = int(model_config.num_attention_heads)
    return hidden // heads


class KVPool:
    """Zero-filled KV columns ``[L, 2, width, Hkv, cols, D]``."""

    def __init__(
        self,
        model_config,
        width: int,
        cols: int,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self.layers = int(model_config.num_hidden_layers)
        self.kv_heads = int(model_config.num_key_value_heads)
        self.head_dim = head_dim(model_config)
        self.width = int(width)
        self.cols = int(cols)
        self.device = torch.device(device)
        self.dtype = dtype
        self.tensor = torch.zeros(
            (
                self.layers,
                2,
                self.width,
                self.kv_heads,
                self.cols,
                self.head_dim,
            ),
            dtype=dtype,
            device=self.device,
        )

    # -- copy helpers -------------------------------------------------------

    def load_from_cache(self, slot: int, cache, length: int) -> None:
        """Copy the first ``length`` columns of a contiguous cache into ``slot``.

        Strict validation: ``length`` must be within the pool column count and
        every layer must hold at least ``length`` key and value positions.
        """
        length = int(length)
        if length < 0 or length > self.cols:
            raise ValueError(
                f"slot {slot}: length {length} is outside 0..{self.cols}"
            )
        for layer_idx, layer in enumerate(cache.layers):
            key_len = int(layer.keys.shape[-2])
            value_len = int(layer.values.shape[-2])
            if key_len < length or value_len < length:
                raise ValueError(
                    f"slot {slot}: layer {layer_idx} has key length "
                    f"{key_len} and value length {value_len}, both must be "
                    f">= requested length {length}"
                )
        count = length
        for layer_idx, layer in enumerate(cache.layers):
            self.tensor[layer_idx, 0, slot, :, :count, :].copy_(
                layer.keys[0, :, :count, :]
            )
            self.tensor[layer_idx, 1, slot, :, :count, :].copy_(
                layer.values[0, :, :count, :]
            )

    def load_from_nodes(self, slot: int, nodes: Sequence["object"]) -> None:
        """Copy trie node KV runs into ``slot`` in order."""
        column = 0
        for node in nodes:
            kv = node.kv
            length = int(kv.shape[3])
            self.tensor[:, 0, slot, :, column : column + length, :].copy_(kv[:, 0])
            self.tensor[:, 1, slot, :, column : column + length, :].copy_(kv[:, 1])
            column += length

    def to_dynamic_cache(self, model, slot: int, length: int) -> object:
        """Build a contiguous ``DynamicCache`` from columns ``0..length-1``."""
        pairs = []
        for layer_idx in range(self.layers):
            pairs.append(
                (
                    self.tensor[layer_idx, 0, slot, :, :length, :],
                    self.tensor[layer_idx, 1, slot, :, :length, :],
                )
            )
        return cache_from_layers(model, pairs)

    def store_column_from_cache(self, slot: int, col: int, cache) -> None:
        """Write the last cache column of every layer into pool column ``col``."""
        for layer_idx, layer in enumerate(cache.layers):
            self.tensor[layer_idx, 0, slot, :, col, :].copy_(
                layer.keys[0, :, -1, :]
            )
            self.tensor[layer_idx, 1, slot, :, col, :].copy_(
                layer.values[0, :, -1, :]
            )


class SlotDecodeLayer(CacheLayerMixin):
    """One layer of a fixed-width batched decode cache.

    ``update`` writes each row's new KV at that row's write column with one
    ``index_put_`` per key and value tensor, then returns views of the pool
    truncated to ``kv_len`` columns.  Idle rows write ``SCRATCH_COL`` and the
    mask makes them attend column 0 only.
    """

    is_sliding = False

    def __init__(
        self,
        pool: KVPool,
        layer_idx: int,
        write_cols: torch.Tensor,
        kv_len: int,
        rows: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.pool = pool
        self.layer_idx = int(layer_idx)
        self.write_cols = write_cols
        # The batch width follows ``write_cols``: the fixed 8-row path passes
        # eight entries, the compact path passes one per live row.
        self.width = int(write_cols.numel())
        self.kv_len = int(kv_len)
        # ``rows`` maps each batch row to its pool slot.  The fixed path omits
        # it (batch row == slot); the compact path passes the live slots.
        if rows is None:
            rows = torch.arange(self.width, device=pool.device)
        self.slot_rows = rows
        self.gather_rows = self.width != pool.width or not torch.equal(
            self.slot_rows, torch.arange(self.width, device=pool.device)
        )
        self.heads = torch.arange(pool.kv_heads, device=pool.device)
        self.dims = torch.arange(pool.head_dim, device=pool.device)
        self.is_initialized = True
        self.dtype = pool.dtype
        self.device = pool.device

    def _index(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        width = self.width
        rows = self.slot_rows[:, None, None].expand(width, self.pool.kv_heads, self.pool.head_dim)
        heads = self.heads[None, :, None].expand(width, self.pool.kv_heads, self.pool.head_dim)
        cols = self.write_cols[:, None, None].expand(
            width, self.pool.kv_heads, self.pool.head_dim
        )
        dims = self.dims[None, None, :].expand(
            width, self.pool.kv_heads, self.pool.head_dim
        )
        return rows, heads, cols, dims

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        """The pool owns the storage; only the dtype/device shadow is set."""
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        index = self._index()
        keys = self.pool.tensor[self.layer_idx, 0]
        values = self.pool.tensor[self.layer_idx, 1]
        keys.index_put_(index, key_states[:, :, 0, :])
        values.index_put_(index, value_states[:, :, 0, :])
        if self.gather_rows:
            # Compact batch: hand the model its batch rows in batch order.
            # Slice to ``kv_len`` before the gather so the copy never touches
            # the unused tail of each row.
            return (
                keys[:, :, : self.kv_len, :].index_select(0, self.slot_rows),
                values[:, :, : self.kv_len, :].index_select(0, self.slot_rows),
            )
        return (
            keys[:, :, : self.kv_len, :],
            values[:, :, : self.kv_len, :],
        )

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.kv_len, 0

    def get_seq_length(self) -> int:
        return self.kv_len - 1

    def get_max_length(self) -> int:
        return self.pool.cols


class SlotBatchCache(Cache):
    """The decode cache view over one :class:`KVPool`."""

    def __init__(
        self,
        pool: KVPool,
        write_cols: torch.Tensor,
        kv_len: int,
        rows: torch.Tensor | None = None,
    ) -> None:
        self.pool = pool
        self.write_cols = write_cols
        self.kv_len = int(kv_len)
        self.rows = rows
        layers = [
            SlotDecodeLayer(pool, layer_idx, write_cols, self.kv_len, rows)
            for layer_idx in range(pool.layers)
        ]
        super().__init__(layers=layers)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.kv_len - 1

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.kv_len, 0


@dataclass
class DecodeInputs:
    """Host-side tensors for one fixed-width batched decode forward."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    mask: torch.Tensor
    write_cols: torch.Tensor
    kv_len: int


def build_decode_inputs(
    rows: Sequence[tuple[int, int, int] | None], width: int, device: str
) -> DecodeInputs:
    """Build decode tensors from per-slot ``(last_token, write_col, valid_len)``."""
    if len(rows) != width:
        raise ValueError(f"expected {width} rows, got {len(rows)}")
    kv_len = max((row[2] for row in rows if row is not None), default=1)
    kv_len = max(1, int(kv_len))

    input_ids = torch.zeros((width, 1), dtype=torch.int64, device=device)
    position_ids = torch.zeros((width, 1), dtype=torch.int64, device=device)
    write_cols = torch.full(
        (width,), SCRATCH_COL, dtype=torch.int64, device=device
    )
    valid = torch.ones((width,), dtype=torch.int64, device=device)

    for slot, row in enumerate(rows):
        if row is None:
            continue
        last_token, write_col, valid_len = row
        input_ids[slot, 0] = int(last_token)
        position_ids[slot, 0] = int(write_col)
        write_cols[slot] = int(write_col)
        valid[slot] = int(valid_len)

    columns = torch.arange(kv_len, device=device)
    mask = columns.view(1, 1, 1, kv_len) < valid.view(width, 1, 1, 1)
    return DecodeInputs(
        input_ids=input_ids,
        position_ids=position_ids,
        mask=mask,
        write_cols=write_cols,
        kv_len=kv_len,
    )
