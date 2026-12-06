"""Literal reference baseline from the problem statement.

The baseline is deliberately unoptimized: FIFO admission, one decode forward
per decoding request in admission order, then exactly one 128-token prefill
chunk for the oldest request still in prefill, all at batch size one and with
no prefix reuse.  It is the correctness and latency reference for every other
variant.
"""

from __future__ import annotations

import time
from collections import deque

import torch

from two_clocks.constants import COMMIT_CAP
from two_clocks.exact_call import chunk_bounds, new_cache, oracle_forward
from two_clocks.greedy import argmax_lowest
from two_clocks.request import Phase, ReqState, validate_request


class BaselineEngine:
    def __init__(
        self, model, device: str, eos_id: int, max_active: int = 8
    ) -> None:
        self.model = model
        self.device = device
        self.eos_id = eos_id
        self.max_active = max_active
        self.vocab_size = int(model.config.vocab_size)
        self.queue: deque[ReqState] = deque()
        self.slots: list[ReqState | None] = [None] * max_active
        self.seen: set[str] = set()
        self._seq = 0
        self._t0 = time.perf_counter()

    def _first_free_slot(self) -> int | None:
        for index, occupant in enumerate(self.slots):
            if occupant is None:
                return index
        return None

    def _commit(
        self,
        req: ReqState,
        token: int,
        step_commits: dict[str, int],
        emit,
    ) -> None:
        step_commits[req.rid] = step_commits.get(req.rid, 0) + 1
        assert step_commits[req.rid] <= COMMIT_CAP, "commit cap exceeded"
        req.committed.append(token)
        req.last_token = token
        emit(req.rid, int(token))

    def step(self, arrivals: list[dict], emit) -> None:
        # 1. Ingest.
        now = time.perf_counter()
        for arrival in arrivals:
            validate_request(arrival, self.vocab_size, self.seen)
            req = ReqState(
                rid=arrival["request_id"],
                prompt=tuple(arrival["prompt_ids"]),
                P=len(arrival["prompt_ids"]),
                n_out=int(arrival["output_tokens"]),
                seq=self._seq,
                t_seen_ms=(now - self._t0) * 1000.0,
            )
            self._seq += 1
            self.seen.add(req.rid)
            self.queue.append(req)

        step_commits: dict[str, int] = {}

        # 2. Admit FIFO while a slot is free.
        while self.queue:
            slot = self._first_free_slot()
            if slot is None:
                break
            req = self.queue.popleft()
            req.slot = slot
            req.phase = Phase.PREFILL
            req.next_chunk = 0
            req.n_chunks = len(chunk_bounds(req.P))
            req.prefill_cache = new_cache(self.model)
            self.slots[slot] = req

        # 3. Decode every request already in DECODE, in admission order.  The
        # baseline keeps one DynamicCache per request and reuses it for decode.
        decoding = sorted(
            (r for r in self.slots if r is not None and r.phase is Phase.DECODE),
            key=lambda r: r.seq,
        )
        for req in decoding:
            input_ids = torch.tensor(
                [[req.last_token]], dtype=torch.int64, device=self.device
            )
            rows = oracle_forward(self.model, input_ids, req.prefill_cache)
            token = int(argmax_lowest(rows[-1]).item())
            self._commit(req, token, step_commits, emit)
            if len(req.committed) >= req.n_out:
                req.phase = Phase.DONE

        # 4. One 128-token prefill chunk for the oldest request in PREFILL.
        prefilling = [r for r in self.slots if r is not None and r.phase is Phase.PREFILL]
        if prefilling:
            req = min(prefilling, key=lambda r: r.seq)
            bounds = chunk_bounds(req.P)
            start, end = bounds[req.next_chunk]
            input_ids = torch.tensor(
                [list(req.prompt[start:end])], dtype=torch.int64, device=self.device
            )
            rows = oracle_forward(self.model, input_ids, req.prefill_cache)
            final_chunk = req.next_chunk == req.n_chunks - 1
            if final_chunk:
                token = int(argmax_lowest(rows[-1]).item())
                self._commit(req, token, step_commits, emit)
                req.phase = Phase.DECODE
                if len(req.committed) >= req.n_out:
                    req.phase = Phase.DONE
            req.next_chunk += 1

        # 5. Advance state and free slots of DONE requests.
        for index, req in enumerate(self.slots):
            if req is not None and req.phase is Phase.DONE:
                req.slot = None
                self.slots[index] = None


def make_baseline(context) -> BaselineEngine:
    return BaselineEngine(
        context.target,
        context.device,
        context.eos_id,
        getattr(context, "max_active", 8),
    )
