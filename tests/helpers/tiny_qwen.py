"""A deterministic, randomly-initialized tiny Qwen2 model for CPU tests."""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def make_tiny_qwen(
    seed: int = 0,
    vocab: int = 256,
    hidden: int = 64,
    layers: int = 2,
    heads: int = 4,
    kv_heads: int = 2,
    intermediate: int | None = None,
) -> Qwen2ForCausalLM:
    """Return a real HF Qwen2 model with random weights on CPU in fp32.

    ``seed`` fully determines the weights so two calls give identical models.
    The model is small enough to run many forwards per second on CPU.
    """
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=intermediate if intermediate is not None else 2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=hidden // heads,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        eos_token_id=0,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(config)
    model = model.float()
    model.eval()
    model.to("cpu")
    return model
