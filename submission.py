from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))

from two_clocks.engine import make_engine as _make_engine  # noqa: E402


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    return _make_engine(context, variant)
