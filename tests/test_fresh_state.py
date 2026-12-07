"""Fresh engine state and module-level immutability (DESIGN A.4 rule 6, F.4)."""

from __future__ import annotations

import importlib
import pkgutil

import two_clocks
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from benchmark.synthetic import make_public_shaped

# Wall-clock lists and per-request host timings legitimately differ between two
# runs; every deterministic counter must match.
TIMING_KEYS = {
    "step_wall_ms",
    "decode_ms",
    "prefill_ms",
    "guard_ms",
    "req_ttft_engine_ms",
    "req_max_gap_engine_ms",
}

# Names a module keeps for the import machinery, not engine state.
EXCLUDED_GLOBAL_NAMES = {
    "__all__",
    "__annotations__",
    "__builtins__",
    "__cached__",
    "__doc__",
    "__file__",
    "__loader__",
    "__name__",
    "__package__",
    "__path__",
    "__spec__",
}


def _drive(engine, requests: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {request["request_id"]: [] for request in requests}
    budgets = {request["request_id"]: request["output_tokens"] for request in requests}

    def emit(rid: str, token: int) -> None:
        assert len(out[rid]) < budgets[rid], f"emit after completion for {rid!r}"
        out[rid].append(token)

    engine.step([dict(request) for request in requests], emit)
    steps = 1
    while any(len(out[rid]) < budgets[rid] for rid in budgets):
        engine.step([], emit)
        steps += 1
        assert steps < 5000, "engine stalled"
    return out


def _comparable(snapshot: dict) -> dict:
    return {key: value for key, value in snapshot.items() if key not in TIMING_KEYS}


def _modules():
    modules = []
    for info in pkgutil.iter_modules(two_clocks.__path__):
        modules.append(importlib.import_module(f"two_clocks.{info.name}"))
    return modules


def _mutable_globals() -> dict[str, tuple[int, str]]:
    inventory: dict[str, tuple[int, str]] = {}
    for module in _modules():
        for name, value in vars(module).items():
            if name in EXCLUDED_GLOBAL_NAMES:
                continue
            if isinstance(value, (dict, list, set)):
                inventory[f"{module.__name__}.{name}"] = (id(value), repr(value))
    return inventory


def test_two_engines_on_one_trace_match_tokens_and_counters(tiny_model) -> None:
    requests = make_public_shaped(int(tiny_model.config.vocab_size))["burst"]
    config = EngineConfig.from_variant("optimized", env={})

    first_engine = TwoClocksEngine(tiny_model, "cpu", 0, 8, config)
    first_tokens = _drive(first_engine, requests)
    first_snapshot = _comparable(first_engine.telemetry_snapshot())

    second_engine = TwoClocksEngine(tiny_model, "cpu", 0, 8, config)
    fresh = second_engine.telemetry.snapshot()
    assert second_engine.trie.stats()["nodes"] == 0
    assert list(second_engine.queue) == []
    assert all(slot is None for slot in second_engine.slots)
    assert fresh["steps_total"] == 0
    assert fresh["commits_total"] == 0
    assert fresh["prefix_full_hits"] == 0

    second_tokens = _drive(second_engine, requests)
    second_snapshot = _comparable(second_engine.telemetry_snapshot())

    assert second_tokens == first_tokens
    assert second_snapshot == first_snapshot
    # The trace really exercised state: 12 requests and a repeat prompt.
    assert first_snapshot["commits_total"] == 12 * 24
    assert first_snapshot["prefix_full_hits"] >= 1


def test_second_engine_starts_with_zero_nodes_and_an_empty_queue(tiny_model) -> None:
    requests = make_public_shaped(int(tiny_model.config.vocab_size))["burst"]
    config = EngineConfig.from_variant("optimized", env={})

    first_engine = TwoClocksEngine(tiny_model, "cpu", 0, 8, config)
    _drive(first_engine, requests)
    assert first_engine.trie.stats()["nodes"] > 0

    second_engine = TwoClocksEngine(tiny_model, "cpu", 0, 8, config)
    assert second_engine.trie.stats() == {"nodes": 0, "bytes": 0, "peak": 0}
    assert len(second_engine.queue) == 0
    assert second_engine.slots == [None] * 8
    assert second_engine.telemetry.snapshot()["steps_total"] == 0
    assert int(torch_count_nonzero(second_engine)) == 0


def torch_count_nonzero(engine) -> int:
    """Count non-zero pool cells without importing torch in the module header."""
    return int((engine.pool.tensor != 0).sum().item())


def test_no_module_level_mutable_state_changes_between_engine_runs(tiny_model) -> None:
    requests = make_public_shaped(int(tiny_model.config.vocab_size))["burst"]
    config = EngineConfig.from_variant("optimized", env={})

    before = _mutable_globals()
    _drive(TwoClocksEngine(tiny_model, "cpu", 0, 8, config), requests)
    _drive(TwoClocksEngine(tiny_model, "cpu", 0, 8, config), requests)
    after = _mutable_globals()

    # Scanned: every non-dunder dict/list/set in every two_clocks module
    # (exclusions documented in EXCLUDED_GLOBAL_NAMES).
    assert before == after
