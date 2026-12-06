"""Deterministic synthetic workload traces for CPU tests and calibration."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Literal


def _prompt(rng: random.Random, length: int, vocab_size: int) -> list[int]:
    return [rng.randrange(vocab_size) for _ in range(length)]


def _apply_patterns(
    rng: random.Random,
    prompts: list[list[int]],
    candidates: Sequence[int],
    vocab_size: int,
) -> None:
    """Force a repeated prompt, a shared-prefix pair and a near match.

    Pairs use disjoint indices, so one pattern cannot destroy another.  Traces
    with fewer than six mutable requests get the patterns that fit.
    """
    indices = list(candidates)

    if len(indices) >= 2:
        a, b = indices[0], indices[1]
        prompts[b] = list(prompts[a])

    if len(indices) >= 4:
        c, d = indices[2], indices[3]
        shared = min(len(prompts[c]), len(prompts[d]))
        if shared >= 2:
            prefix_len = rng.randint(1, shared - 1)
            prompts[d][:prefix_len] = prompts[c][:prefix_len]
            if prompts[d][prefix_len] == prompts[c][prefix_len] and vocab_size > 1:
                # Keep the pair a shared prefix that then diverges.
                prompts[d][prefix_len] = (prompts[c][prefix_len] + 1) % vocab_size
        elif shared == 1:
            prompts[d][0] = prompts[c][0]

    if len(indices) >= 6:
        e, f = indices[4], indices[5]
        prompts[f] = list(prompts[e])
        if vocab_size > 1:
            prompts[f][-1] = (prompts[f][-1] + 1) % vocab_size


def _burst_trace(
    rng: random.Random, vocab_size: int, n_requests: int | None
) -> list[dict]:
    n = n_requests if n_requests is not None else rng.randint(1, 24)
    n = max(1, n)

    lengths: list[int] = []
    for index in range(n):
        if index % 8 == 0:
            lengths.append(1)
        elif index % 8 == 4:
            lengths.append(768)
        else:
            lengths.append(rng.randint(1, 768))
    outputs = [rng.randint(1, 64) for _ in range(n)]
    arrivals = [rng.randint(0, 5000) for _ in range(n)]
    if n >= 2:
        arrivals[1] = arrivals[0]

    prompts = [_prompt(rng, length, vocab_size) for length in lengths]
    _apply_patterns(rng, prompts, range(n), vocab_size)

    return [
        {
            "request_id": f"r{index}",
            "arrival_ms": arrivals[index],
            "prompt_ids": prompts[index],
            "output_tokens": outputs[index],
        }
        for index in range(n)
    ]


def _pressure_trace(
    rng: random.Random, vocab_size: int, n_requests: int | None, seed: int
) -> list[dict]:
    total = n_requests if n_requests is not None else 12
    total = max(5, total)
    other_count = total - 4

    if seed % 4 == 0:
        steady_lengths = [rng.randint(1, 768) for _ in range(4)]
    else:
        steady_lengths = [128] * 4
    steady_outputs = [rng.randint(12, 64) for _ in range(4)]
    steady_prompts = [
        _prompt(rng, length, vocab_size) for length in steady_lengths
    ]

    other_lengths = [rng.randint(1, 768) for _ in range(other_count)]
    designated_long = other_count - 1
    other_lengths[designated_long] = 768
    other_outputs = [rng.randint(1, 64) for _ in range(other_count)]
    other_offsets = [rng.randint(0, 5000) for _ in range(other_count)]
    other_offsets[0] = 0
    other_prompts = [
        _prompt(rng, length, vocab_size) for length in other_lengths
    ]

    mutable = [
        index
        for index in range(other_count)
        if index != designated_long
    ]
    _apply_patterns(rng, other_prompts, mutable, vocab_size)

    requests = []
    for index in range(4):
        requests.append(
            {
                "request_id": f"r{len(requests)}",
                "arrival_ms": 0,
                "prompt_ids": steady_prompts[index],
                "output_tokens": steady_outputs[index],
                "steady": True,
            }
        )
    for index in range(other_count):
        requests.append(
            {
                "request_id": f"r{len(requests)}",
                "arrival_ms": other_offsets[index],
                "prompt_ids": other_prompts[index],
                "output_tokens": other_outputs[index],
                "steady": False,
            }
        )
    return requests


def make_trace(
    seed: int,
    family: Literal["burst", "pressure"],
    vocab_size: int,
    *,
    n_requests: int | None = None,
) -> list[dict]:
    """Build a deterministic trace for ``seed`` and ``family``."""
    if family not in ("burst", "pressure"):
        raise ValueError(f"unknown family {family!r}")
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    rng = random.Random(seed)
    if family == "burst":
        return _burst_trace(rng, vocab_size, n_requests)
    return _pressure_trace(rng, vocab_size, n_requests, seed)


def _repeat_topic(topic: Sequence[int], length: int) -> list[int]:
    if not topic:
        raise ValueError("topic must be non-empty")
    repeats = (length + len(topic) - 1) // len(topic)
    return (list(topic) * repeats)[:length]


def make_public_shaped(vocab_size: int) -> dict[str, list[dict]]:
    """Synthetic stand-in for the public tokenized workloads.

    The request shape, release order and output budgets match
    ``public-workloads.json``; the token ids are synthetic and deterministic,
    so ``--smoke-cpu`` needs neither the Qwen tokenizer nor the network.
    """
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    topics = [
        [(topic * 37 + position * 11 + 1) % vocab_size for position in range(64)]
        for topic in range(8)
    ]

    burst_lengths = [128, 512, 512, 256, 128, 512, 256, 512, 128, 256, 512, 128]
    burst_arrivals = [0, 0, 0, 0, 80, 80, 80, 160, 160, 160, 240, 240]
    burst_topics = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]
    burst = [
        {
            "request_id": f"b{index}",
            "arrival_ms": burst_arrivals[index],
            "prompt_ids": _repeat_topic(topics[burst_topics[index]], burst_lengths[index]),
            "output_tokens": 24,
        }
        for index in range(12)
    ]

    pressure = []
    for index, topic in enumerate((2, 3, 4, 5)):
        pressure.append(
            {
                "request_id": f"s{index}",
                "arrival_ms": 0,
                "prompt_ids": _repeat_topic(topics[topic], 128),
                "output_tokens": 48,
                "steady": True,
            }
        )
    offsets = [0, 0, 40, 40, 100, 100, 160, 160]
    for index in range(8):
        pressure.append(
            {
                "request_id": f"p{index}",
                "arrival_ms": offsets[index],
                "prompt_ids": _repeat_topic(topics[index], 768),
                "output_tokens": 16,
                "steady": False,
            }
        )

    return {"burst": burst, "pressure": pressure}
