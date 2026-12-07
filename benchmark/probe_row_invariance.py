"""Row-invariance probe for decision gate G1 (DESIGN B.6, roadmap M3 task 5).

For each op class that can diverge between a B=1 and a B=8 forward, this tool
reports whether the first row is bitwise equal, the maximum absolute
difference, and the SDPA backend in use.  It also compares the last logits row
for ``logits_to_keep`` 0 versus 1 (DESIGN B.1, open decision O2).

``--smoke-cpu`` runs on the TinyQwen fixture so CI proves the script works.
Without it the script probes the pinned target and requires CUDA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.load_target import load_target, load_tiny  # noqa: E402
from two_clocks.exact_call import new_cache  # noqa: E402

LENGTHS = (129, 300, 768, 832)
CUDA_REQUIRED = (
    "CUDA T4 is required for the row-invariance probe; "
    "rerun on the T4 host or use --smoke-cpu."
)


def _sdpa_backend() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    if torch.backends.cuda.flash_sdp_enabled():
        return "flash"
    if torch.backends.cuda.mem_efficient_sdp_enabled():
        return "mem_efficient"
    return "math"


def _compare(batched: torch.Tensor, single: torch.Tensor) -> dict[str, Any]:
    difference = (batched.float() - single.float()).abs().max()
    return {
        "bitwise_equal": bool(torch.equal(batched, single)),
        "max_abs_diff": float(difference.item()),
    }


def _config_sizes(model) -> tuple[int, int, int, int]:
    config = model.config
    hidden = int(config.hidden_size)
    heads = int(config.num_attention_heads)
    kv_heads = int(config.num_key_value_heads)
    dimension = int(getattr(config, "head_dim", None) or hidden // heads)
    return hidden, heads, kv_heads, dimension


def _probe_linear(model, hidden: int, dtype: torch.dtype, device: str) -> dict:
    weight = model.model.layers[0].self_attn.q_proj.weight.detach()
    low = torch.randn((1, hidden), dtype=dtype, device=device)
    high = low.expand(8, hidden)
    with torch.inference_mode():
        single = torch.nn.functional.linear(low, weight)
        batched = torch.nn.functional.linear(high, weight)
    return _compare(batched[0], single[0])


def _probe_rmsnorm(model, hidden: int, dtype: torch.dtype, device: str) -> dict:
    norm = model.model.layers[0].input_layernorm
    low = torch.randn((1, hidden), dtype=dtype, device=device)
    high = low.expand(8, hidden)
    with torch.inference_mode():
        single = norm(low)
        batched = norm(high)
    return _compare(batched[0], single[0])


def _probe_rope(model, dtype: torch.dtype, device: str) -> dict:
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    _, heads, _, dimension = _config_sizes(model)
    hidden = heads * dimension
    states = torch.randn((1, 1, hidden), dtype=dtype, device=device)
    low = torch.randn((1, heads, 1, dimension), dtype=dtype, device=device)
    high = low.expand(8, heads, 1, dimension).clone()
    position = torch.tensor([[5]], dtype=torch.int64, device=device)
    with torch.inference_mode():
        cos, sin = model.model.rotary_emb(states, position)
        single, _ = apply_rotary_pos_emb(low, low.clone(), cos, sin)
        positions = position.expand(8, 1)
        cos8, sin8 = model.model.rotary_emb(states.expand(8, 1, hidden), positions)
        batched, _ = apply_rotary_pos_emb(high, high.clone(), cos8, sin8)
    return _compare(batched[0], single[0])


def _probe_sdpa(model, dtype: torch.dtype, device: str) -> dict:
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    _, heads, kv_heads, dimension = _config_sizes(model)
    scaling = dimension**-0.5
    results: dict[str, Any] = {}
    for length in LENGTHS:
        query = torch.randn((1, heads, 1, dimension), dtype=dtype, device=device)
        key = torch.randn((1, kv_heads, length, dimension), dtype=dtype, device=device)
        value = torch.randn((1, kv_heads, length, dimension), dtype=dtype, device=device)
        with torch.inference_mode():
            try:
                single = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, is_causal=False,
                    scale=scaling, enable_gqa=True,
                )
            except TypeError:
                single = torch.nn.functional.scaled_dot_product_attention(
                    query, repeat_kv(key, heads // kv_heads),
                    repeat_kv(value, heads // kv_heads),
                    attn_mask=None, is_causal=False, scale=scaling,
                )
            mask = torch.ones(
                (8, 1, 1, length), dtype=torch.bool, device=device
            )
            batched = torch.nn.functional.scaled_dot_product_attention(
                query.expand(8, heads, 1, dimension),
                repeat_kv(key.expand(8, kv_heads, length, dimension), heads // kv_heads),
                repeat_kv(value.expand(8, kv_heads, length, dimension), heads // kv_heads),
                attn_mask=mask, is_causal=False, scale=scaling,
            )
        results[f"Lb={length}"] = _compare(batched[0], single[0])
    return results


def _probe_logits_to_keep(model, dtype: torch.dtype, device: str) -> dict:
    vocab = int(model.config.vocab_size)
    prompt = torch.randint(0, vocab, (1, 128), device=device)
    results = {}
    for keep in (0, 1):
        cache = new_cache(model)
        with torch.inference_mode():
            out = model(
                input_ids=prompt,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=keep,
            )
        results[keep] = out.logits[:, -1, :]
    return _compare(results[1][0], results[0][0])


def probe(model, label: str, device: str) -> dict[str, Any]:
    hidden, _, _, _ = _config_sizes(model)
    dtype = next(model.parameters()).dtype
    return {
        "model": label,
        "device": device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "sdpa_backend": _sdpa_backend(),
        "op_classes": {
            "linear_m1_vs_m8": _probe_linear(model, hidden, dtype, device),
            "rmsnorm_m1_vs_m8": _probe_rmsnorm(model, hidden, dtype, device),
            "rope_m1_vs_m8": _probe_rope(model, dtype, device),
            "sdpa_b1_vs_b8": _probe_sdpa(model, dtype, device),
        },
        "logits_to_keep": _probe_logits_to_keep(model, dtype, device),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="JSON output path")
    parser.add_argument(
        "--smoke-cpu", action="store_true", help="use the TinyQwen CPU fixture"
    )
    args = parser.parse_args(argv)

    if args.smoke_cpu:
        label, device = "TinyQwen", "cpu"
        context = load_tiny(device="cpu")
    else:
        if not torch.cuda.is_available():
            print(CUDA_REQUIRED)
            return 2
        label, device = "Qwen2.5-1.5B", "cuda"
        context = load_target(device="cuda")

    print(f"[probe] start model={label} device={device}", flush=True)
    document = probe(context.target, label, device)

    path = Path(args.out)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")

    keep = document["logits_to_keep"]
    print(
        f"[probe] wrote {path} model={document['model']} "
        f"sdpa={document['sdpa_backend']} "
        f"logits_to_keep_bitwise_equal={keep['bitwise_equal']} "
        f"max_abs_diff={keep['max_abs_diff']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
