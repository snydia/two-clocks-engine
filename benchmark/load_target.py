"""Target loading for practice runs and the CPU smoke path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from two_clocks.constants import TARGET_ID, TARGET_REVISION


@dataclass
class PracticeContext:
    target: Any
    device: str
    eos_id: int
    max_active: int = 8


def load_target(device: str = "cuda") -> PracticeContext:
    """Load the pinned FP16 Qwen2.5-1.5B target."""
    from transformers import Qwen2ForCausalLM

    target = (
        Qwen2ForCausalLM.from_pretrained(
            TARGET_ID,
            revision=TARGET_REVISION,
            dtype=torch.float16,
        )
        .to(device)
        .eval()
    )
    return PracticeContext(
        target=target,
        device=device,
        eos_id=int(target.config.eos_token_id),
    )


def load_tiny(seed: int = 0, device: str = "cpu") -> PracticeContext:
    """Load the small fp32 Qwen2 model used by ``--smoke-cpu``."""
    from tests.helpers.tiny_qwen import make_tiny_qwen

    model = make_tiny_qwen(
        seed=seed,
        vocab=128,
        hidden=32,
        layers=1,
        heads=2,
        kv_heads=1,
        intermediate=64,
    )
    model = model.to(device).eval()
    model.config.eos_token_id = 0
    return PracticeContext(target=model, device=device, eos_id=0)
