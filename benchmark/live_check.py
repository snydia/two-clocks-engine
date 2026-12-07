"""Five-minute live technical check on the fixed public-derived mini-trace.

The judges run this once with the optimized adapter.  It loads the target,
warms up with the shared warmup requests, then replays the burst part and the
pressure part once each through ``submission.make_engine``.  Every request is
checked against ``two_clocks.oracle.oracle_generate``; the tool prints one row
per request and the engine telemetry counters, then exits non-zero if any
request is inexact.

The default composition lives in ``benchmark/mini_trace.json`` (DESIGN F.2):
burst ``b0, b4, b8, b11`` and pressure ``s0-s3`` plus the two long prompts
released at trigger + 0 ms.  ``--smoke-cpu`` builds the same ids from the
public-shaped synthetic trace on TinyQwen, so it never touches the tokenizer or
the network.

CLI::

    python benchmark/live_check.py [--variant optimized|ablation]
        [--config benchmark/mini_trace.json] [--out results/mini_trace.json]
        [--smoke-cpu] [--inputs PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.replay import WARMUP_REQUESTS, run_replay  # noqa: E402
from two_clocks.constants import TARGET_ID, TARGET_REVISION  # noqa: E402

COUNTER_KEYS = (
    "steps_total",
    "commits_total",
    "fallback_rate",
    "guard_rows_checked",
    "guard_tier2_total",
    "guard_tier3_total",
    "exact_sticky_requests",
    "prefix_lookups",
    "prefix_hit_chunks",
    "prefix_saved_tokens",
    "prefix_full_hits",
    "admissions",
    "active_max",
    "max_queue_len",
    "max_commits_per_request_per_step",
    "pool_bytes",
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_inputs(path: Path) -> dict[str, list[dict]]:
    """Load the tokenized inputs, preparing them once when missing."""
    if path.is_file():
        return _load_json(path)

    from transformers import AutoTokenizer

    from benchmark.prepare_inputs import prepare

    manifest = _load_json(ROOT / "public-workloads.json")
    tokenizer = AutoTokenizer.from_pretrained(
        TARGET_ID, revision=TARGET_REVISION
    )
    prepared = prepare(manifest, tokenizer)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    return prepared


def _select_requests(
    part: dict, requests: list[dict], family: str
) -> list[dict]:
    """Filter ``requests`` to the part's request ids, keeping fixture order."""
    ids = part.get("request_ids")
    if ids is not None:
        # An explicit list, including the empty one, is honoured; only a
        # missing or null ``request_ids`` falls back to the default selection.
        chosen = {str(rid) for rid in ids}
    elif family == "pressure":
        steady = [r for r in requests if r.get("steady", False)]
        others = [r for r in requests if not r.get("steady", False)][:2]
        chosen = {str(r["request_id"]) for r in steady + others}
    else:
        chosen = {str(r["request_id"]) for r in requests}
    return [
        dict(request)
        for request in requests
        if str(request["request_id"]) in chosen
    ]


def _oracle_tokens(context, requests: list[dict]) -> dict[str, list[int]]:
    from two_clocks.oracle import oracle_generate

    return {
        str(request["request_id"]): oracle_generate(
            context.target,
            request["prompt_ids"],
            int(request["output_tokens"]),
            device=context.device,
        ).token_ids
        for request in requests
    }


def _rows(record, expected: dict[str, list[int]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rid, tokens in expected.items():
        commits = record.commit_ms.get(rid, [])
        scheduled = float(record.scheduled_arrival_ms[rid])
        first = float(commits[0]) if commits else None
        ttft = None if first is None else first - scheduled
        gaps = [
            float(later) - float(earlier)
            for earlier, later in zip(commits, commits[1:])
        ]
        got = list(record.token_ids.get(rid, []))
        rows.append(
            {
                "request_id": rid,
                "scheduled_arrival_ms": scheduled,
                "first_commit_ms": first,
                "ttft_ms": ttft,
                "max_gap_ms": max(gaps) if gaps else 0.0,
                "tokens": len(got),
                "exact": got == list(tokens),
            }
        )
    return rows


def _print_part(
    name: str,
    rows: list[dict[str, Any]],
    snapshot: dict | None,
    wall_ms: float,
    commits: dict[str, list[float]] | None = None,
) -> None:
    print(f"\n== {name} ==")
    print(
        f"{'request':<10}{'scheduled_ms':>14}{'first_commit':>14}"
        f"{'ttft_ms':>10}{'max_gap_ms':>12}{'tokens':>8}{'exact':>8}"
    )
    for row in rows:
        first = (
            "n/a"
            if row["first_commit_ms"] is None
            else f"{row['first_commit_ms']:.1f}"
        )
        ttft = "n/a" if row["ttft_ms"] is None else f"{row['ttft_ms']:.1f}"
        print(
            f"{row['request_id']:<10}{row['scheduled_arrival_ms']:>14.1f}"
            f"{first:>14}{ttft:>10}{row['max_gap_ms']:>12.1f}"
            f"{row['tokens']:>8}{('yes' if row['exact'] else 'no'):>8}"
        )

    print(f"-- {name} commit timeline (ms) --")
    for row in rows:
        rid = row["request_id"]
        stamps = [] if commits is None else commits.get(rid, [])
        print(f"{rid}: " + ", ".join(f"{value:.1f}" for value in stamps))

    print(f"-- {name} telemetry --")
    if snapshot is None:
        print("telemetry_snapshot(): not exposed by this engine")
    else:
        for key in COUNTER_KEYS:
            print(f"{key}: {snapshot.get(key, 'n/a')}")
    print(f"{name} wall: {wall_ms:.1f} ms")


def _environment(context) -> dict[str, str]:
    import torch
    import transformers

    gpu = (
        "cpu"
        if str(context.device) == "cpu"
        else torch.cuda.get_device_name(0)
    )
    return {
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=("optimized", "ablation"), default="optimized"
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "benchmark" / "mini_trace.json"),
        help="mini-trace composition JSON",
    )
    parser.add_argument("--out", default=None, help="JSON output path")
    parser.add_argument(
        "--smoke-cpu", action="store_true", help="run TinyQwen on CPU"
    )
    parser.add_argument(
        "--inputs",
        default=str(ROOT / "public-inputs.json"),
        help="tokenized inputs (prepared when missing)",
    )
    args = parser.parse_args(argv)

    config = _load_json(Path(args.config))

    if args.smoke_cpu:
        from benchmark.load_target import load_tiny
        from benchmark.synthetic import make_public_shaped

        print(
            "CPU smoke live check: TinyQwen with public-shaped synthetic "
            "requests (no tokenizer, no network, no CUDA)"
        )
        context = load_tiny()
        inputs = make_public_shaped(int(context.target.config.vocab_size))
    else:
        import torch

        if not torch.cuda.is_available():
            print(
                "refusing to run: CUDA is not available (requires a T4); "
                "use --smoke-cpu for the CPU path"
            )
            return 2
        device_name = torch.cuda.get_device_name(0)
        if "T4" not in device_name:
            print(f"refusing to run: requires a CUDA T4, found {device_name}")
            return 2
        print(f"device: {device_name}")
        from benchmark.load_target import load_target

        context = load_target("cuda")
        inputs = _load_inputs(Path(args.inputs))

    from submission import make_engine

    parts = [
        (
            "burst",
            _select_requests(config.get("burst", {}), inputs["burst"], "burst"),
        ),
        (
            "pressure",
            _select_requests(
                config.get("pressure", {}), inputs["pressure"], "pressure"
            ),
        ),
    ]

    # Warm up once on a throwaway engine, exactly like the practice driver.
    warm = make_engine(context, args.variant)
    run_replay(warm, WARMUP_REQUESTS, "burst")
    del warm

    started = time.perf_counter()
    outputs: list[dict[str, Any]] = []
    all_exact = True

    for name, requests in parts:
        engine = make_engine(context, args.variant)
        part_start = time.perf_counter()
        record = run_replay(engine, requests, name)
        wall_ms = (time.perf_counter() - part_start) * 1000.0

        snapshot = None
        if hasattr(engine, "telemetry_snapshot"):
            snapshot = engine.telemetry_snapshot()

        expected = _oracle_tokens(context, requests)
        rows = _rows(record, expected)
        if not all(row["exact"] for row in rows):
            all_exact = False

        _print_part(
            name,
            rows,
            snapshot,
            wall_ms,
            commits={
                rid: [float(value) for value in record.commit_ms.get(rid, [])]
                for rid in expected
            },
        )
        outputs.append(
            {
                "name": name,
                "requests": rows,
                "counters": {} if snapshot is None else snapshot,
                "wall_ms": wall_ms,
            }
        )
        del engine

    total_ms = (time.perf_counter() - started) * 1000.0
    print(f"\ntotal wall: {total_ms:.1f} ms")
    print(f"all requests exact: {'yes' if all_exact else 'no'}")

    if args.out:
        document = {
            "variant": args.variant,
            "environment": _environment(context),
            "exact": all_exact,
            "parts": outputs,
        }
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")

    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
