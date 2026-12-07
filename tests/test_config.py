"""Engine configuration and the initial margin table (DESIGN C.4, B.5, F.1)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from two_clocks.config import EngineConfig
from two_clocks.guard import MarginTable

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "two_clocks" / "margin_table.json"


def _fields_without_variant(config: EngineConfig) -> dict[str, object]:
    return {
        field.name: getattr(config, field.name)
        for field in dataclasses.fields(config)
        if field.name != "variant"
    }


def test_optimized_and_ablation_differ_only_in_batched_decode() -> None:
    optimized = EngineConfig.from_variant("optimized", env={})
    ablation = EngineConfig.from_variant("ablation", env={})

    assert optimized.variant == "optimized"
    assert ablation.variant == "ablation"
    assert optimized.batched_decode is True
    assert ablation.batched_decode is False

    optimized_fields = _fields_without_variant(optimized)
    ablation_fields = _fields_without_variant(ablation)
    differing = {
        name
        for name in optimized_fields
        if optimized_fields[name] != ablation_fields[name]
    }
    assert differing == {"batched_decode"}
    assert ablation_fields["batched_decode"] is False


def test_ablate_prefix_cache_turns_off_the_trie_and_keeps_batching() -> None:
    config = EngineConfig.from_variant(
        "ablation", env={"TWO_CLOCKS_ABLATE": "prefix_cache"}
    )
    assert config.batched_decode is True
    assert config.prefix_cache is False
    assert config.prefill_policy == "srpf"
    assert config.k_busy == 1
    assert config.k_idle == 2


def test_ablate_prefill_policy_uses_fifo_and_k_idle_one() -> None:
    config = EngineConfig.from_variant(
        "ablation", env={"TWO_CLOCKS_ABLATE": "prefill_policy"}
    )
    assert config.batched_decode is True
    assert config.prefix_cache is True
    assert config.prefill_policy == "fifo"
    assert config.k_idle == 1
    assert config.k_busy == 1


@pytest.mark.parametrize("env", [{}, {"TWO_CLOCKS_ABLATE": ""}])
def test_default_ablation_is_batched_decode_off(env: dict[str, str]) -> None:
    config = EngineConfig.from_variant("ablation", env=env)
    assert config.batched_decode is False
    assert config.prefix_cache is True
    assert config.prefill_policy == "srpf"


def test_ablate_is_ignored_for_the_optimized_variant() -> None:
    baseline = EngineConfig.from_variant("optimized", env={})
    for value in ("prefix_cache", "prefill_policy", "batched_decode"):
        config = EngineConfig.from_variant(
            "optimized", env={"TWO_CLOCKS_ABLATE": value}
        )
        assert config == baseline
    assert baseline.batched_decode is True
    assert baseline.prefix_cache is True
    assert baseline.prefill_policy == "srpf"


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_paranoid_and_trace_switches_propagate(variant: str) -> None:
    config = EngineConfig.from_variant(
        variant,
        env={
            "TWO_CLOCKS_PARANOID": "1",
            "TWO_CLOCKS_TRACE": "/var/tmp/two-clocks-trace.jsonl",
        },
    )
    assert config.paranoid is True
    assert config.trace_path == "/var/tmp/two-clocks-trace.jsonl"


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_absent_switches_leave_defaults(variant: str) -> None:
    config = EngineConfig.from_variant(variant, env={})
    assert config.paranoid is False
    assert config.trace_path is None


def test_paranoid_requires_the_exact_value_one() -> None:
    config = EngineConfig.from_variant(
        "optimized", env={"TWO_CLOCKS_PARANOID": "0"}
    )
    assert config.paranoid is False


def test_unknown_variant_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        EngineConfig.from_variant("turbo", env={})


def test_unknown_ablate_value_raises_value_error() -> None:
    with pytest.raises(ValueError, match="TWO_CLOCKS_ABLATE"):
        EngineConfig.from_variant(
            "ablation", env={"TWO_CLOCKS_ABLATE": "scheduler"}
        )


def test_margin_table_json_holds_the_initial_conservative_values() -> None:
    document = json.loads(TABLE_PATH.read_text(encoding="utf-8"))

    assert document["version"] == 1
    assert document["calibrated"] is False
    assert document["source"] == "initial-conservative"
    assert document["buckets"] == [
        [0, 0],
        [1, 8],
        [9, 16],
        [17, 32],
        [33, 64],
    ]
    assert len(document["buckets"]) == 5
    assert set(document["eps1"]) == {"0", "1-8", "9-16", "17-32", "33-64"}
    assert all(value == 1.0 for value in document["eps1"].values())
    assert document["eps2"]["0"] == 0.0
    assert all(
        value == 1.0 for key, value in document["eps2"].items() if key != "0"
    )
    assert document["eps_floor"] == 0.03125


def test_margin_table_load_round_trips_the_json() -> None:
    table = MarginTable.load(str(TABLE_PATH))

    assert table.calibrated is False
    assert all(table.eps_tier1(d) == 1.0 for d in (0, 1, 8, 9, 33, 64))
    assert table.eps_tier2(0) == 0.0
    assert all(table.eps_tier2(d) == 1.0 for d in (1, 8, 9, 16, 17, 32, 33, 64))
    assert [table.bucket(d) for d in (0, 3, 12, 24, 60)] == [
        "0",
        "1-8",
        "9-16",
        "17-32",
        "33-64",
    ]
