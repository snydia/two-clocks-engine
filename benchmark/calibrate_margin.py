"""Margin calibration for the three-tier guard (DESIGN B.5, roadmap M3 task 5).

The script runs a teacher-forced replay: every row commits the oracle token,
so the pooled KV drifts exactly as it would in a normal tier-1 run.  At each
decode position it records ``d``, the batched margin ``m1``, the batched
deviation ``delta1`` and the tier-2 deviation ``delta2``.  Positions are split
50/50 by a stable hash of the request id; half A sets the per-bucket epsilon and
half B checks the bound.  Evaluation starts at the smallest safety factor
(``1.15``) and climbs ``SAFETY_LADDER`` while a B-side flip falls outside the
band or the B tail stays heavy; it stops at the first safety with zero flips and
no retry, and records every rung it tried.

``--smoke-cpu`` uses the TinyQwen fixture, small synthetic traces and a small
position target so it finishes in seconds.  Without it the script needs CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.load_target import load_target, load_tiny  # noqa: E402
from benchmark.synthetic import make_trace  # noqa: E402
from two_clocks.constants import D_BUCKETS, DECODE_WIDTH, POOL_COLS  # noqa: E402
from two_clocks.exact_call import chunk_bounds, new_cache, oracle_forward  # noqa: E402
from two_clocks.greedy import argmax_lowest, top1_margin  # noqa: E402
from two_clocks.kv_pool import (  # noqa: E402
    KVPool,
    SlotBatchCache,
    build_decode_inputs,
)
from two_clocks.telemetry import bucket_label  # noqa: E402

EPS_FLOOR = 0.03125
# Smallest safety factor first; bump only when the B-side evidence demands it.
SAFETY_LADDER = (1.15, 1.5, 2.0, 4.0)
BUCKET_LABELS = tuple(
    "0" if low == 0 else f"{low}-{high}" for low, high in D_BUCKETS
)
CUDA_REQUIRED = (
    "CUDA T4 is required for margin calibration; "
    "rerun on the T4 host or use --smoke-cpu."
)


def _parse_seeds(text: str) -> list[int]:
    """Parse ``"0-199"``, ``"3"`` or ``"0,2,5"`` into a seed list."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            start, stop = int(low), int(high)
            if stop < start:
                raise ValueError(f"bad seed range {part!r}")
            seeds.extend(range(start, stop + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError("no seeds selected")
    return seeds


def _half(rid: str) -> str:
    digest = hashlib.blake2b(rid.encode("utf-8"), digest_size=8).digest()
    return "A" if digest[0] % 2 == 0 else "B"


def _finite(value: float) -> float | None:
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def _oracle_run(model, prompt: list[int], n_out: int, device: str):
    """Return the oracle tokens and per-position FP32 logits (CPU rows)."""
    cache = new_cache(model)
    for start, end in chunk_bounds(len(prompt)):
        input_ids = torch.tensor(
            [prompt[start:end]], dtype=torch.int64, device=device
        )
        rows = oracle_forward(model, input_ids, cache)
    last = rows[-1]

    tokens = [int(argmax_lowest(last).item())]
    logits = [last.detach().to(device="cpu", dtype=torch.float32)]
    for _ in range(n_out - 1):
        input_ids = torch.tensor(
            [[tokens[-1]]], dtype=torch.int64, device=device
        )
        rows = oracle_forward(model, input_ids, cache)
        tokens.append(int(argmax_lowest(rows[-1]).item()))
        logits.append(rows[-1].detach().to(device="cpu", dtype=torch.float32))
    return tokens, logits


def _fill_slot(pool: KVPool, slot: int, model, prompt: list[int], device: str) -> None:
    cache = new_cache(model)
    for start, end in chunk_bounds(len(prompt)):
        input_ids = torch.tensor(
            [prompt[start:end]], dtype=torch.int64, device=device
        )
        oracle_forward(model, input_ids, cache)
    pool.load_from_cache(slot, cache, len(prompt))


def _process_group(
    model,
    pool: KVPool,
    requests: list[dict],
    device: str,
    records: list[dict],
    *,
    should_stop: Callable[[], bool] | None = None,
    on_record: Callable[[], None] | None = None,
) -> None:
    width = pool.width
    oracles = []
    for slot, request in enumerate(requests):
        tokens, logits = _oracle_run(
            model, list(request["prompt_ids"]), int(request["output_tokens"]), device
        )
        oracles.append((tokens, logits))
        _fill_slot(pool, slot, model, list(request["prompt_ids"]), device)

    max_out = max(len(tokens) for tokens, _ in oracles)
    for position in range(1, max_out):
        # Check the time bound only between positions, never mid-forward.
        if should_stop is not None and should_stop():
            break
        rows: list[tuple[int, int, int] | None] = [None] * width
        live: list[int] = []
        for slot, request in enumerate(requests):
            tokens, _ = oracles[slot]
            if position < len(tokens):
                prompt_len = len(request["prompt_ids"])
                rows[slot] = (
                    tokens[position - 1],
                    prompt_len + position - 1,
                    prompt_len + position,
                )
                live.append(slot)
        if not live:
            continue

        inputs = build_decode_inputs(rows, width, device)
        cache = SlotBatchCache(pool, inputs.write_cols, inputs.kv_len)
        with torch.inference_mode():
            out = model(
                input_ids=inputs.input_ids,
                attention_mask={"full_attention": inputs.mask},
                position_ids=inputs.position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=0,
            )
        batched_rows = out.logits[:, -1, :]

        for slot in live:
            request = requests[slot]
            tokens, logits = oracles[slot]
            prompt_len = len(request["prompt_ids"])
            batched = batched_rows[slot]
            ids, margin = top1_margin(batched)
            oracle_row = logits[position].to(device)
            delta1 = float(
                (batched.float() - oracle_row.float()).abs().max().item()
            )

            lc = prompt_len + position - 1
            tier2_cache = pool.to_dynamic_cache(model, slot, lc)
            tier2_row = oracle_forward(
                model,
                torch.tensor(
                    [[tokens[position - 1]]], dtype=torch.int64, device=device
                ),
                tier2_cache,
            )[0]
            delta2 = float(
                (tier2_row.float() - oracle_row.float()).abs().max().item()
            )

            records.append(
                {
                    "rid": request["request_id"],
                    "d": position - 1,
                    "m1": float(margin.item()),
                    "delta1": delta1,
                    "delta2": delta2,
                    "flip": int(ids.item()) != int(tokens[position]),
                }
            )
            if on_record is not None:
                on_record()


def _bucket_stats(records: list[dict], half: str) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {
        label: {"n": 0, "delta1": 0.0, "delta2": 0.0} for label in BUCKET_LABELS
    }
    for record in records:
        if _half(record["rid"]) != half:
            continue
        entry = stats[bucket_label(record["d"])]
        entry["n"] += 1
        entry["delta1"] = max(entry["delta1"], float(record["delta1"]))
        entry["delta2"] = max(entry["delta2"], float(record["delta2"]))
    return stats


def _epsilon(delta_max: float, safety: float) -> float:
    return max(EPS_FLOOR, 2.0 * safety * float(delta_max))


def _evaluate(
    records: list[dict], safety: float
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    stats_a = _bucket_stats(records, "A")
    stats_b = _bucket_stats(records, "B")

    eps1: dict[str, float] = {}
    eps2: dict[str, float] = {}
    buckets: dict[str, dict[str, Any]] = {}
    retry = False
    for label in BUCKET_LABELS:
        a, b = stats_a[label], stats_b[label]
        if a["n"] == 0:
            eps1[label] = 1.0
            eps2[label] = 0.0 if label == "0" else 1.0
        else:
            eps1[label] = _epsilon(a["delta1"], safety)
            eps2[label] = 0.0 if label == "0" else _epsilon(a["delta2"], safety)
            if b["n"] > 0 and b["delta1"] > 1.5 * a["delta1"]:
                retry = True
        buckets[label] = {
            "n_A": int(a["n"]),
            "n_B": int(b["n"]),
            "delta1_max_A": _finite(a["delta1"]),
            "delta1_max_B": _finite(b["delta1"]),
            "delta2_max_A": _finite(a["delta2"]),
            "delta2_max_B": _finite(b["delta2"]),
            "eps1": _finite(eps1[label]),
            "eps2": _finite(eps2[label]),
        }

    flips = 0
    delta_ok = True
    for record in records:
        if _half(record["rid"]) != "B":
            continue
        label = bucket_label(record["d"])
        if record["flip"] and float(record["m1"]) >= eps1[label]:
            flips += 1
        if stats_a[label]["n"] > 0:
            if float(record["delta1"]) > eps1[label] / 2.0:
                delta_ok = False
    checks = {
        "flips_outside_band_B": flips,
        "deltaB_within_half_eps": bool(delta_ok),
        "retry_with_S4": bool(retry and safety < 4.0),
    }
    return {"eps1": eps1, "eps2": eps2}, {"buckets": buckets, "checks": checks, "retry": retry}


def _ladder_rungs(start: float) -> list[float]:
    """The safety factors to try: ``start`` first, then the next rungs up."""
    rungs = [float(start)]
    rungs.extend(rung for rung in SAFETY_LADDER if rung > float(start))
    return rungs


def _calibrate_ladder(
    records: list[dict], start: float = SAFETY_LADDER[0]
) -> tuple[
    float,
    dict[str, dict[str, float]],
    dict[str, Any],
    list[dict[str, Any]],
]:
    """Evaluate ascending safety factors until the B-side evidence is clean.

    ``_evaluate`` runs with ``start`` first.  While a B-side flip falls outside
    the band or the B tail is heavy (the ``retry`` rule), the next ladder rung
    is tried.  The first safety with zero flips and no retry wins; if every rung
    fails, the largest one is kept.
    """
    ladder: list[dict[str, Any]] = []
    eps: dict[str, dict[str, float]] = {"eps1": {}, "eps2": {}}
    report: dict[str, Any] = {"buckets": {}, "checks": {}, "retry": False}
    safety = float(start)
    for safety in _ladder_rungs(start):
        eps, report = _evaluate(records, safety)
        flips = int(report["checks"]["flips_outside_band_B"])
        populated = [
            float(eps["eps1"][label])
            for label in BUCKET_LABELS
            if report["buckets"][label]["n_A"] > 0
        ]
        ladder.append(
            {
                "safety": float(safety),
                "flips": flips,
                "retry": bool(report["retry"]),
                # The largest epsilon the rung assigns to a bucket with A data.
                "eps1": max(populated) if populated else EPS_FLOOR,
            }
        )
        if flips == 0 and not report["retry"]:
            break
    return safety, eps, report, ladder


def _table_document(
    eps1: dict[str, float],
    eps2: dict[str, float],
    stats_a: dict[str, dict[str, float]],
    n_positions: int,
    safety: float,
    env: dict[str, Any],
) -> dict[str, Any]:
    delta1_max = {
        label: float(stats_a[label]["delta1"])
        for label in BUCKET_LABELS
        if stats_a[label]["n"] > 0
    }
    delta2_max = {
        label: float(stats_a[label]["delta2"])
        for label in BUCKET_LABELS
        if stats_a[label]["n"] > 0
    }
    return {
        "version": 1,
        "calibrated": True,
        "source": "calibration",
        "eps_floor": EPS_FLOOR,
        "safety_factor": float(safety),
        "buckets": [[low, high] for low, high in D_BUCKETS],
        "eps1": {label: float(eps1[label]) for label in BUCKET_LABELS},
        "eps2": {label: float(eps2[label]) for label in BUCKET_LABELS},
        "delta1_max": delta1_max,
        "delta2_max": delta2_max,
        "n_positions": int(n_positions),
        "gpu": env.get("gpu"),
        "torch": env.get("torch"),
        "transformers": env.get("transformers"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="JSON report path")
    parser.add_argument(
        "--write-table", default=None, help="write the calibrated margin table"
    )
    parser.add_argument("--seeds", default=None, help="seed range, for example 0-199")
    parser.add_argument(
        "--min-positions", type=int, default=None, help="target decode positions"
    )
    parser.add_argument(
        "--smoke-cpu", action="store_true", help="use the TinyQwen CPU fixture"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=1800.0,
        help="hard time bound for the calibration loops, in seconds",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="also print progress when the record count crosses this multiple",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=None,
        help=(
            "pin the starting safety factor instead of the ladder default; "
            "the ladder still climbs while B-side flips persist"
        ),
    )
    args = parser.parse_args(argv)

    if args.safety_factor is not None and not args.safety_factor >= 1.0:
        print(
            "[calibrate] error: --safety-factor must be >= 1.0 "
            f"(got {args.safety_factor})",
            file=sys.stderr,
            flush=True,
        )
        return 2

    if not args.smoke_cpu and not torch.cuda.is_available():
        print(CUDA_REQUIRED)
        return 2

    if args.smoke_cpu:
        seeds = _parse_seeds(args.seeds or "0-2")
        min_positions = args.min_positions or 200
        label = "TinyQwen"
        device = "cpu"
        n_requests = 8
    else:
        seeds = _parse_seeds(args.seeds or "0-199")
        min_positions = args.min_positions or 20000
        label = "Qwen2.5-1.5B"
        device = "cuda"
        n_requests = None

    seeds_repr = f"{seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else str(seeds[0])
    print(
        f"[calibrate] start model={label} device={device} seeds={seeds_repr} "
        f"min_positions={min_positions} max_seconds={args.max_seconds:g}",
        flush=True,
    )

    if args.smoke_cpu:
        context = load_tiny(device="cpu")
    else:
        context = load_target(device="cuda")

    model = context.target
    device = context.device
    vocab = int(model.config.vocab_size)
    pool = KVPool(
        model.config,
        DECODE_WIDTH,
        POOL_COLS,
        device,
        next(model.parameters()).dtype,
    )

    start = time.monotonic()
    last_progress = {"time": start, "multiple": 0}

    def _progress() -> None:
        n = len(records)
        now = time.monotonic()
        elapsed = now - start
        multiple = n // args.progress_every if args.progress_every > 0 else 0
        crossed = multiple > last_progress["multiple"]
        due = (now - last_progress["time"]) >= 5.0
        if not (crossed or due):
            return
        # Cap the output at five lines per second; retry on the next record.
        if now - last_progress["time"] < 0.2:
            return
        last_progress["time"] = now
        last_progress["multiple"] = multiple
        rate = n / elapsed if elapsed > 0 else 0.0
        remaining = max(min_positions - n, 0)
        eta = remaining / rate if rate > 0 else 0.0
        print(
            f"[calibrate] positions={n} elapsed={elapsed:.1f}s "
            f"rate={rate:.2f} eta={eta:.1f}s",
            flush=True,
        )

    records: list[dict] = []
    allow_stop = False
    truncated = False
    stop = False

    def _deadline_reached() -> bool:
        return (time.monotonic() - start) >= args.max_seconds

    def _should_stop() -> bool:
        # The first group always finishes so the document is usable.
        return allow_stop and _deadline_reached()

    for seed in seeds:
        if stop or len(records) >= min_positions:
            break
        for family in ("burst", "pressure"):
            trace = make_trace(seed, family, vocab, n_requests=n_requests)
            for position_start in range(0, len(trace), DECODE_WIDTH):
                if allow_stop and _deadline_reached():
                    truncated = True
                    stop = True
                    break
                group = trace[position_start : position_start + DECODE_WIDTH]
                _process_group(
                    model,
                    pool,
                    group,
                    device,
                    records,
                    should_stop=_should_stop,
                    on_record=_progress,
                )
                allow_stop = True
                if _deadline_reached():
                    truncated = True
                    stop = True
                    break
                if len(records) >= min_positions:
                    break
            if stop or len(records) >= min_positions:
                break
        if stop or len(records) >= min_positions:
            break

    elapsed_s = time.monotonic() - start

    if not records:
        print(
            "[calibrate] error: no calibration records were collected",
            file=sys.stderr,
            flush=True,
        )
        return 1

    start_safety = (
        args.safety_factor
        if args.safety_factor is not None
        else SAFETY_LADDER[0]
    )
    safety, eps, report, ladder = _calibrate_ladder(records, start_safety)

    stats_a = _bucket_stats(records, "A")
    transformers_version = __import__("transformers").__version__
    env = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "transformers": transformers_version,
        "device": device,
        "model": label,
    }
    document = {
        "environment": env,
        "params": {
            "seeds": seeds_repr,
            "min_positions": int(min_positions),
            "positions": len(records),
            "safety_factor": float(safety),
            "safety_ladder": ladder,
            "eps_floor": EPS_FLOOR,
            "elapsed_s": float(elapsed_s),
            "truncated": bool(truncated),
        },
        "buckets": report["buckets"],
        "checks": report["checks"],
        "eps1": {label_: _finite(eps["eps1"][label_]) for label_ in BUCKET_LABELS},
        "eps2": {label_: _finite(eps["eps2"][label_]) for label_ in BUCKET_LABELS},
    }

    path = Path(args.out)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")

    if args.write_table:
        table = _table_document(
            eps["eps1"], eps["eps2"], stats_a, len(records), safety, env
        )
        table_path = Path(args.write_table)
        if table_path.parent and not table_path.parent.exists():
            table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")

    eps1_text = ", ".join(
        f"{label_}={float(eps['eps1'][label_]):.6g}" for label_ in BUCKET_LABELS
    )
    print(
        f"[calibrate] done positions={len(records)} elapsed_s={elapsed_s:.1f} "
        f"truncated={truncated} safety={float(safety):g} "
        f"flips={int(report['checks']['flips_outside_band_B'])} "
        f"eps1=[{eps1_text}]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
