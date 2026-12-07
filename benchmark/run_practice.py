"""Practice experiment runner.

``baseline`` is the literal reference engine.  ``optimized`` and ``ablation``
run the Two Clocks engine from ``two_clocks.engine``; the only difference
between them is the ``batched_decode`` switch in ``EngineConfig`` (DESIGN C.4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import transformers

from benchmark.load_target import PracticeContext, load_target, load_tiny
from benchmark.metrics import (
    burst_p95_ttft,
    exact_fraction,
    makespan_ms,
    median,
    pressure_p95_ttft,
    pressure_p95_worst_gap,
)
from benchmark.replay import TrialRecord, run_variant
from benchmark.synthetic import make_public_shaped
from two_clocks.baseline import make_baseline
from two_clocks.constants import TARGET_ID, TARGET_REVISION
from two_clocks.engine import make_engine
from two_clocks.oracle import oracle_generate

VARIANTS = ("baseline", "optimized", "ablation")
WORKLOADS = ("burst", "pressure")


def _parse_list(value: str, allowed: tuple[str, ...], name: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise SystemExit(f"error: --{name} must not be empty")
    unknown = [item for item in items if item not in allowed]
    if unknown:
        raise SystemExit(f"error: unknown {name} {unknown!r}")
    return items


def _load_inputs(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        from transformers import AutoTokenizer

        from benchmark.prepare_inputs import prepare

        manifest = json.loads(
            (ROOT / "public-workloads.json").read_text(encoding="utf-8")
        )
        tokenizer = AutoTokenizer.from_pretrained(
            TARGET_ID, revision=TARGET_REVISION
        )
        prepared = prepare(manifest, tokenizer)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _trial_dict(trial: TrialRecord, request_ids: list[str]) -> dict:
    return {
        "peak_allocated_mib": float(trial.peak_allocated_mib),
        "token_ids": {
            rid: [int(token) for token in trial.token_ids[rid]]
            for rid in request_ids
        },
        "scheduled_arrival_ms": {
            rid: float(trial.scheduled_arrival_ms[rid]) for rid in request_ids
        },
        "commit_ms": {
            rid: [float(value) for value in trial.commit_ms[rid]]
            for rid in request_ids
        },
    }


def _summary_rows(
    workload: str,
    variant: str,
    trials: list[TrialRecord],
    reference: dict[str, list[int]],
    steady_ids: list[str],
) -> tuple[list[str], float]:
    exact = median([exact_fraction(trial, reference) for trial in trials])
    makespan = median([makespan_ms(trial) for trial in trials])
    peak = median([trial.peak_allocated_mib for trial in trials])
    if workload == "burst":
        ttft = median([burst_p95_ttft(trial) for trial in trials])
        gap = "n/a"
    else:
        ttft = median([pressure_p95_ttft(trial) for trial in trials])
        gap = f"{median([pressure_p95_worst_gap(trial, steady_ids) for trial in trials]):.1f}"
    row = [
        workload,
        variant,
        f"{exact:.3f}",
        f"{makespan:.1f}",
        f"{ttft:.1f}",
        gap,
        f"{peak:.1f}",
    ]
    return row, exact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs", default="public-inputs.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--variants", default="baseline,optimized,ablation")
    parser.add_argument("--workloads", default="burst,pressure")
    parser.add_argument(
        "--oracle-out",
        type=Path,
        default=None,
        help="write {workload: {request_id: token_ids}} for the oracle",
    )
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--telemetry-dir", default="results/telemetry")
    args = parser.parse_args(argv)

    variants = _parse_list(args.variants, VARIANTS, "variants")
    workloads = _parse_list(args.workloads, WORKLOADS, "workloads")

    if args.smoke_cpu:
        print(
            "CPU smoke run: tiny model with public-shaped synthetic workloads "
            "(no tokenizer, no network, no CUDA)"
        )
        context: PracticeContext = load_tiny()
        requests_by_workload = make_public_shaped(
            int(context.target.config.vocab_size)
        )
    else:
        if not torch.cuda.is_available():
            print("refusing to run: CUDA is not available (requires a T4)")
            return 2
        device_name = torch.cuda.get_device_name(0)
        if "T4" not in device_name:
            print(f"refusing to run: requires a CUDA T4, found {device_name}")
            return 2
        print(f"device: {device_name}")
        context = load_target("cuda")
        requests_by_workload = _load_inputs(Path(args.inputs))

    del args.telemetry_dir  # accepted for M4; unused in M2.

    def baseline_factory():
        return make_baseline(context)

    def engine_factory(variant):
        return lambda: make_engine(context, variant)

    factories = {"baseline": baseline_factory}
    for variant in variants:
        if variant == "baseline":
            continue
        factories[variant] = engine_factory(variant)

    results: dict[str, dict[str, list[TrialRecord]]] = {}
    references: dict[str, dict[str, list[int]]] = {}
    order: dict[str, list[str]] = {}
    steady_ids: dict[str, list[str]] = {}

    for workload in workloads:
        requests = requests_by_workload[workload]
        order[workload] = [str(request["request_id"]) for request in requests]
        steady_ids[workload] = [
            str(request["request_id"])
            for request in requests
            if request.get("steady", False)
        ]
        references[workload] = {
            str(request["request_id"]): oracle_generate(
                context.target,
                request["prompt_ids"],
                int(request["output_tokens"]),
                device=context.device,
            ).token_ids
            for request in requests
        }
        results[workload] = {}
        for variant in variants:
            results[workload][variant] = run_variant(
                factories[variant],
                requests,
                workload,
                trials=args.trials,
                cuda=not args.smoke_cpu,
            )

    if args.oracle_out is not None:
        args.oracle_out.parent.mkdir(parents=True, exist_ok=True)
        args.oracle_out.write_text(
            json.dumps(references, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote oracle {args.oracle_out}")

    failed = False
    for workload in workloads:
        baseline = results[workload].get("baseline")
        reference = references[workload]
        for variant in variants:
            trials = results[workload][variant]
            for index, trial in enumerate(trials):
                if (
                    variant != "baseline"
                    and baseline is not None
                    and index < len(baseline)
                ):
                    if trial.token_ids != baseline[index].token_ids:
                        failed = True
                        print(
                            f"MISMATCH {workload}/{variant} trial {index} "
                            "differs from baseline"
                        )
                for rid, expected in reference.items():
                    if trial.token_ids.get(rid) != expected:
                        failed = True
                        print(
                            f"MISMATCH {workload}/{variant} trial {index} "
                            f"{rid} differs from oracle"
                        )
                        break

    header = [
        "workload",
        "variant",
        "exact",
        "makespan_ms",
        "p95_ttft_ms",
        "p95_gap_ms",
        "peak_mib",
    ]
    print("\t".join(header))
    for workload in workloads:
        for variant in variants:
            row, _ = _summary_rows(
                workload,
                variant,
                results[workload][variant],
                references[workload],
                steady_ids[workload],
            )
            print("\t".join(row))

    environment = {
        "gpu": "cpu" if args.smoke_cpu else torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
    }
    document = {"environment": environment, "workloads": {}}
    for workload in workloads:
        document["workloads"][workload] = {}
        for variant in variants:
            document["workloads"][workload][variant] = {
                "trials": [
                    _trial_dict(trial, order[workload])
                    for trial in results[workload][variant]
                ]
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
