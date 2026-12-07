"""Mask-aware scripted causal LM for the Milestone 3 adversarial tests.

This module does not edit ``tests/helpers/scripted_lm.py``; it imports
``_to_qwen_config`` from it and layers three knobs on top that the guard and
matrix tests need:

``attention_mask`` awareness
    The engine's batched decode call passes
    ``attention_mask={"full_attention": mask}`` with a right-padded bool mask
    ``[width, 1, 1, kv_len]``.  The plain ``ScriptedCausalLM`` reads the whole
    layer-0 key row, so a short row would also see the stale pool columns
    behind its own prefix.  :class:`DriftLM` reads each row's prefix from
    layer-0 keys truncated to that row's valid length ``mask.sum(-1)``, so
    batched rows are compared on their true prefix and never on stale columns.
    A plain ``attention_mask`` tensor is accepted as well.

``kv_drift`` (model knob, float, default 0.0)
    A value added only to the KV written by batched calls (``batch > 1``):
    every written key/value column holds ``float(token_id) + kv_drift``.
    A later reader recovers the true token from ``round(key[..., 0])`` and the
    drift residue from ``key[..., 1] - round(key[..., 0])``.  The residue is
    handed to the rule, so a rule can let drift perturb the logits exactly the
    way a real batched GEMM perturbs them, while a B=1 rebuild over the same
    pool keeps seeing the residue until it rewrites the column.  B=1 calls
    never write drift, so the exact paths stay clean.

``batch_delta`` (model knob, float, default 0.0)
    A per-vocabulary logit bias applied only when the call's batch dimension
    is larger than one.  The bias is the deterministic pattern
    ``pattern[v] = ((v * 48271) % 2000) / 1000 - 1`` scaled by
    ``batch_delta``, so it lands in ``[-batch_delta, +batch_delta]`` and moves
    the top-2 gap by at most ``2 * batch_delta``.  A uniform scalar bias
    cannot force near-ties or flips, hence the per-vocabulary pattern.

Rule protocol
    ``rule(rows) -> [batch, vocab]`` where ``rows`` is one dict per batch row::

        {"tokens": [int, ...],     # true prefix token ids, current input last
         "residue": [float, ...],  # KV drift residue per prefix position
         "valid_len": int}         # number of valid prefix positions

    ``tokens`` includes the current decode input token (its KV is written by
    the same forward), so ``len(tokens) == prompt_len + committed_tokens`` for
    every call shape: prefill chunk, B=1 decode, batched decode row and the
    tier-2/tier-3 rebuilds.  Two helper rule factories are provided:

    - :func:`margin_rule` — deterministic hash-chosen winner and runner-up
      with a margin that alternates on the prefix length parity
      (``big_margin`` on ``len(tokens) % 2 == big_parity``, else
      ``small_margin``), an optional EOS winner at one chosen prefix length
      (``eos_token``/``eos_at_len``), and a bounded drift perturbation driven
      by the residue signal (see the function docstring).
    - :func:`tie_rule` — every logit equal, so the lowest token id must win
      through any path.

It also carries a small hybrid clock used by the stress and matrix tests so
multi-second release waits do not burn wall time while still being charged to
the replay deadline.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import torch
from transformers.cache_utils import DynamicCache

from tests.helpers.scripted_lm import _to_qwen_config

# One batch row as handed to a rule (keys documented in the module docstring).
RowView = dict

Rule = Callable[[Sequence[RowView]], torch.Tensor]


def fold_hash(tokens: Sequence[int]) -> int:
    """Deterministic FNV-1a-style fold of a token prefix into 32 bits."""
    value = 2166136261
    for token in tokens:
        value = ((value * 16777619) ^ (int(token) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return value


def _bias_pattern(vocab: int) -> torch.Tensor:
    """Per-vocabulary bias pattern in ``[-1, 1)`` used by ``batch_delta``."""
    index = torch.arange(vocab, dtype=torch.float64)
    return ((index * 48271.0) % 2000.0) / 1000.0 - 1.0


def _drift_pattern(vocab: int) -> torch.Tensor:
    """Per-vocabulary perturbation pattern in ``[-1, 1)`` driven by residue."""
    index = torch.arange(vocab, dtype=torch.float64)
    return ((index * 7919.0) % 2000.0) / 1000.0 - 1.0


class DriftLM:
    """Callable model shim with mask-aware prefix reads and drift knobs."""

    def __init__(
        self,
        config: Any,
        rule: Rule,
        batch_delta: float = 0.0,
        kv_drift: float = 0.0,
    ) -> None:
        self.config = _to_qwen_config(config)
        self.rule = rule
        self.batch_delta = float(batch_delta)
        self.kv_drift = float(kv_drift)
        if self.kv_drift >= 0.5:
            # ``round(token + kv_drift)`` must recover the true token id.
            raise ValueError(
                f"kv_drift must stay below 0.5, got {self.kv_drift}"
            )
        vocab = int(self.config.vocab_size)
        self._bias = (
            _bias_pattern(vocab).to(torch.float32) * self.batch_delta
            if self.batch_delta
            else None
        )

    def eval(self) -> "DriftLM":
        return self

    def to(self, *args: Any, **kwargs: Any) -> "DriftLM":
        return self

    def __call__(
        self,
        input_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        logits_to_keep: int = 0,
        attention_mask: Any = None,
        position_ids: Any = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if input_ids is None:
            raise ValueError("DriftLM needs input_ids")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        batch, seq = input_ids.shape

        if past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        ids_float = input_ids.to(dtype=torch.float32)
        kv_heads = int(self.config.num_key_value_heads)
        head_dim = int(
            getattr(
                self.config,
                "head_dim",
                self.config.hidden_size // self.config.num_attention_heads,
            )
        )
        if head_dim < 2:
            raise ValueError(
                "DriftLM needs head_dim >= 2 to carry the drift residue"
            )

        layer_zero_keys: torch.Tensor | None = None
        for layer_idx in range(int(self.config.num_hidden_layers)):
            key_states = (
                ids_float[:, None, :, None]
                .expand(batch, kv_heads, seq, head_dim)
                .clone()
            )
            if batch > 1 and self.kv_drift:
                key_states = key_states + self.kv_drift
            value_states = key_states.clone()
            updated = past_key_values.update(key_states, value_states, layer_idx)
            if layer_idx == 0:
                if isinstance(updated, tuple) and len(updated) >= 2:
                    layer_zero_keys = updated[0]
                else:  # pragma: no cover - defensive
                    layer_zero_keys = past_key_values.layers[0].keys

        assert layer_zero_keys is not None
        # keys: [batch, kv_heads, total_columns, head_dim]
        valid_lengths: list[int]
        if attention_mask is not None:
            mask = (
                attention_mask.get("full_attention")
                if isinstance(attention_mask, dict)
                else attention_mask
            )
            counts = mask.sum(dim=-1).reshape(-1).tolist()
            valid_lengths = [int(count) for count in counts]
        else:
            total = int(layer_zero_keys.shape[-2])
            valid_lengths = [total] * batch

        rows: list[RowView] = []
        for row in range(batch):
            valid = min(valid_lengths[row], int(layer_zero_keys.shape[-2]))
            column0 = layer_zero_keys[row, 0, :valid, 0]
            tokens = column0.round().to(torch.int64).tolist()
            residue = (
                (layer_zero_keys[row, 0, :valid, 1] - column0.round())
                .to(torch.float64)
                .tolist()
            )
            rows.append(
                {
                    "tokens": tokens,
                    "residue": residue,
                    "valid_len": int(valid),
                }
            )

        logits_row = self.rule(rows)
        if logits_row.dim() == 1:
            logits_row = logits_row.unsqueeze(0)
        logits_row = logits_row.to(dtype=torch.float32)
        if batch > 1 and self.batch_delta:
            logits_row = logits_row + self._bias.to(logits_row.device)
        vocab = int(self.config.vocab_size)
        logits = logits_row.unsqueeze(1).expand(batch, seq, vocab).clone()
        if logits_to_keep and logits_to_keep > 0:
            logits = logits[:, -int(logits_to_keep):, :]
        return SimpleNamespace(logits=logits)


def margin_rule(
    vocab: int,
    *,
    big_margin: float = 6.0,
    small_margin: float = 0.2,
    big_parity: int = 0,
    eos_token: int | None = None,
    eos_at_len: int | None = None,
    drift_scale: float = 0.2,
) -> Rule:
    """Deterministic margin rule with parity margins, EOS and drift noise.

    For each row the winner ``w`` and runner-up ``r`` come from a hash of the
    full prefix, so they are deterministic but vary with the tokens:

    - ``w = fold_hash(tokens) % vocab``;
    - ``r = (w + 1 + (hash >> 9) % (vocab - 1)) % vocab`` (never ``w``).

    Base logits are ``-((v * 7919) % vocab) / 8`` (distinct multiples of 1/8,
    top value ``0.0`` at ``v == 0``), then ``logits[w] = 0 + margin`` and
    ``logits[r] = 0``.  The margin is ``big_margin`` when
    ``len(tokens) % 2 == big_parity`` else ``small_margin``; since a decode
    step at committed-count ``k`` has ``len(tokens) == prompt_len + k``, the
    margin alternates between decode steps for a fixed prompt length.

    EOS knob: when ``eos_token`` and ``eos_at_len`` are set, the winner at the
    prefix length ``eos_at_len`` becomes ``eos_token`` with the big margin, so
    EOS is emitted mid-sequence and the request must continue afterwards.

    Drift knob: the residue signal is ``min(1.0, sum(|residue|))`` and the
    perturbation is ``drift_pattern[v] * signal * drift_scale``, so every
    logit moves by at most ``drift_scale`` no matter how many drifted columns
    the prefix holds.  With the default ``drift_scale = 0.2`` the top-2 gap
    moves by at most ``2 * drift_scale = 0.4``, which keeps ``small_margin``
    positions under ``eps1 = 1.0`` (guard fires) and ``big_margin`` positions
    far above it (tier 1 stays on the true winner).
    """
    if vocab < 2:
        raise ValueError(f"margin_rule needs vocab >= 2, got {vocab}")
    index = torch.arange(vocab, dtype=torch.float64)
    base = -((index * 7919.0) % float(vocab)) / 8.0
    top = float(base.max())
    pattern = _drift_pattern(vocab)

    def rule(rows: Sequence[RowView]) -> torch.Tensor:
        out = []
        for row in rows:
            tokens = row["tokens"]
            n = len(tokens)
            logits = base.clone()
            hash_value = fold_hash(tokens)
            winner = hash_value % vocab
            runner_up = (winner + 1 + (hash_value >> 9) % (vocab - 1)) % vocab
            margin = big_margin if n % 2 == big_parity else small_margin
            if eos_token is not None and eos_at_len is not None and n == eos_at_len:
                winner = int(eos_token)
                margin = big_margin
            logits[winner] = top + margin
            logits[runner_up] = top
            signal = min(1.0, sum(abs(value) for value in row["residue"]))
            if signal > 0.0:
                logits = logits + pattern * (signal * drift_scale)
            out.append(logits)
        return torch.stack(out)

    return rule


def tie_rule(vocab: int, value: float = 1.0) -> Rule:
    """Rule whose every logit is ``value``: the lowest token id must win."""
    def rule(rows: Sequence[RowView]) -> torch.Tensor:
        return torch.full((len(rows), vocab), float(value), dtype=torch.float64)

    return rule


def drift_model(
    config: Any,
    rule: Rule,
    *,
    batch_delta: float = 0.0,
    kv_drift: float = 0.0,
) -> DriftLM:
    """Build a :class:`DriftLM` (convenience alias with keyword knobs)."""
    return DriftLM(config, rule, batch_delta=batch_delta, kv_drift=kv_drift)


class HybridClock:
    """Real time while the engine works; virtual jumps while the driver sleeps.

    Release waits are charged to the replay deadline (as the judged 90 s
    deadline requires) without burning wall time.
    """

    def __init__(self) -> None:
        self._virtual = 0.0
        self._last = time.perf_counter()

    def __call__(self) -> float:
        now = time.perf_counter()
        self._virtual += now - self._last
        self._last = now
        return self._virtual

    def sleep(self, seconds: float) -> None:
        self._virtual += max(0.0, seconds)
        self._last = time.perf_counter()
