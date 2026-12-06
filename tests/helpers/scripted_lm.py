"""A scripted language model that encodes prefixes in KV.

``ScriptedCausalLM`` is callable exactly like the HF models the engine sees:
keyword ``input_ids``, ``past_key_values``, ``use_cache`` and
``logits_to_keep``, returning an object with ``.logits`` shaped
``[batch, seq, vocab]``.  It writes the token ids of the prefix into the KV
cache (``float(token_id)`` broadcast across the head dimension) so a later
call can read the whole prefix back, and it produces next-token logits from a
deterministic ``rule``.  Tests use it to force ties, EOS, batched perturbations
and KV drift without needing a real model.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Callable, Sequence
from typing import Any

import torch
from transformers import Qwen2Config
from transformers.cache_utils import DynamicCache

Rule = Callable[[list[list[int]]], torch.Tensor]


def _to_qwen_config(config: Any) -> Qwen2Config:
    """Return a real transformer config so ``DynamicCache(config=...)`` works."""
    if hasattr(config, "get_text_config"):
        return config
    hidden = int(config.hidden_size)
    heads = int(config.num_attention_heads)
    return Qwen2Config(
        vocab_size=int(config.vocab_size),
        hidden_size=hidden,
        intermediate_size=int(getattr(config, "intermediate_size", 2 * hidden)),
        num_hidden_layers=int(config.num_hidden_layers),
        num_attention_heads=heads,
        num_key_value_heads=int(config.num_key_value_heads),
        head_dim=int(getattr(config, "head_dim", hidden // heads)),
        max_position_embeddings=int(getattr(config, "max_position_embeddings", 4096)),
        tie_word_embeddings=False,
        eos_token_id=int(getattr(config, "eos_token_id", 0)),
    )


class ScriptedCausalLM:
    def __init__(
        self,
        config: Any,
        rule: Rule,
        batch_delta: float = 0.0,
        drift: float = 0.0,
    ) -> None:
        self.config = _to_qwen_config(config)
        self.rule = rule
        self.batch_delta = float(batch_delta)
        self.drift = float(drift)

    def eval(self) -> "ScriptedCausalLM":
        return self

    def to(self, *args: Any, **kwargs: Any) -> "ScriptedCausalLM":
        return self

    def __call__(
        self,
        input_ids: torch.Tensor | None = None,
        past_key_values: DynamicCache | None = None,
        use_cache: bool = True,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if input_ids is None:
            raise ValueError("ScriptedCausalLM needs input_ids")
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
        layer_zero_keys: torch.Tensor | None = None
        for layer_idx in range(int(self.config.num_hidden_layers)):
            key_states = (
                ids_float[:, None, :, None]
                .expand(batch, kv_heads, seq, head_dim)
                .clone()
            )
            if batch > 1 and self.drift:
                key_states = key_states + self.drift
            value_states = key_states.clone()
            updated = past_key_values.update(key_states, value_states, layer_idx)
            if layer_idx == 0:
                if isinstance(updated, tuple) and len(updated) >= 2:
                    layer_zero_keys = updated[0]
                else:
                    layer_zero_keys = None

        # Read the whole prefix back from layer 0's keys.  ``update`` returns
        # the full KV for the layer on both HF and the engine's slot caches.
        if layer_zero_keys is None:
            layer_zero_keys = past_key_values.layers[0].keys
        keys = layer_zero_keys  # [batch, kv_heads, total, head_dim]
        prefix_ids = keys[:, 0, :, 0].round().to(torch.int64).tolist()

        logits_row = self.rule(prefix_ids)
        if logits_row.dim() == 1:
            logits_row = logits_row.unsqueeze(0)
        logits_row = logits_row.to(dtype=torch.float32)
        if batch > 1 and self.batch_delta:
            logits_row = logits_row + self.batch_delta
        vocab = int(self.config.vocab_size)
        logits = logits_row.unsqueeze(1).expand(batch, seq, vocab).clone()
        if logits_to_keep > 0:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)


def canary_rule(rows: Sequence[Sequence[float]], prompt_len: int) -> Rule:
    """Return a rule that replays ``adapter-canary.json`` rows in order."""
    table = [[float(value) for value in row] for row in rows]

    def rule(prefix_ids: list[list[int]]) -> torch.Tensor:
        index = len(prefix_ids[0]) - prompt_len
        if not 0 <= index < len(table):
            raise IndexError(
                f"canary rule has no row for prefix length {len(prefix_ids[0])}"
            )
        return torch.tensor([table[index]] * len(prefix_ids), dtype=torch.float32)

    return rule


def canary_model(path: str | Path | None = None) -> ScriptedCausalLM:
    """Build the scripted model for ``adapter-canary.json`` (vocab size 8)."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "adapter-canary.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["next_token_logits"]
    prompt_len = len(data["request"]["prompt_ids"])
    config = Qwen2Config(
        vocab_size=len(rows[0]),
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        eos_token_id=int(data.get("eos_id", 0)),
    )
    return ScriptedCausalLM(config, canary_rule(rows, prompt_len))
