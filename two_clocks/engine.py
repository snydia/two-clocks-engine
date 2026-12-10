"""The optimized and ablation engine (DESIGN A.2, C.4, F.1).

One :class:`TwoClocksEngine` owns every piece of mutable state for one replay:
the FIFO queue, the eight slot-table entries, the KV pool, the prefix trie, the
telemetry counters and the guard.  There is no module-level mutable state, so a
fresh ``make_engine`` call starts from an empty pool, trie and queue.

``step`` implements the DESIGN A.2 walkthrough in order: ingest, FIFO
admission with trie lookup, admission-token emit, one fixed-width batched
decode forward, batched argmax with the margin guard, exact-mode decoders, one
budgeted prefill loop with lazy trie re-match, then state advance and telemetry.
Every committed token is emitted synchronously; ready output is never buffered.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import torch

from two_clocks.config import EngineConfig
from two_clocks.constants import (
    COMMIT_CAP,
    DECODE_WIDTH,
    ORACLE_LOGITS_TO_KEEP,
    POOL_COLS,
)
from two_clocks.exact_call import (
    cache_from_layers,
    chunk_bounds,
    extract_chunk_kv,
    new_cache,
    oracle_forward,
)
from two_clocks.greedy import argmax_lowest, top1_margin
from two_clocks.guard import Guard, MarginTable
from two_clocks.kv_pool import KVPool, SlotBatchCache, build_decode_inputs
from two_clocks.prefix_cache import PrefixTrie
from two_clocks.request import Phase, ReqState, validate_request
from two_clocks.scheduler import PrefillScheduler, prefill_budget
from two_clocks.telemetry import Telemetry


def _model_dtype(model) -> torch.dtype:
    """Return the parameter dtype, defaulting to float32 for shim models."""
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        for parameter in parameters():
            return parameter.dtype
    return torch.float32


def _cache_from_nodes(model, nodes) -> Any:
    """Build a contiguous ``DynamicCache`` from trie node KV, in order.

    Concatenating the node runs reproduces the oracle cache after the same
    tokens (DESIGN A.4 rule 2), so the resulting cache is bit-for-bit the
    prefill state for the matched prompt prefix.
    """
    if not nodes:
        return new_cache(model)
    layers = int(nodes[0].kv.shape[0])
    pairs = []
    for layer_idx in range(layers):
        keys = torch.cat(
            [node.kv[layer_idx, 0] for node in nodes], dim=1
        )
        values = torch.cat(
            [node.kv[layer_idx, 1] for node in nodes], dim=1
        )
        pairs.append((keys, values))
    return cache_from_layers(model, pairs)


class TwoClocksEngine:
    """Exact batched-decode engine for one replay (DESIGN F.1)."""

    def __init__(
        self,
        model,
        device: str,
        eos_id: int,
        max_active: int,
        config: EngineConfig,
    ) -> None:
        if max_active < 1 or max_active > DECODE_WIDTH:
            raise ValueError(
                f"max_active must be in 1..{DECODE_WIDTH}, got {max_active}"
            )
        self.model = model
        self.device = device
        self.eos_id = int(eos_id)
        self.cfg = config
        self.max_active = int(max_active)
        self.vocab_size = int(model.config.vocab_size)

        # Per-engine state: nothing below is shared between engines.
        self.queue: deque[ReqState] = deque()
        self.slots: list[ReqState | None] = [None] * self.max_active
        self.seen: set[str] = set()
        self.pool = KVPool(
            model.config,
            width=DECODE_WIDTH,
            cols=POOL_COLS,
            device=device,
            dtype=_model_dtype(model),
        )
        self.trie = PrefixTrie(
            config.prefix_budget_bytes, enabled=config.prefix_cache
        )
        self.telemetry = Telemetry(config.trace_path)
        self.table = MarginTable.load(config.margin_table_path)
        self.scheduler = PrefillScheduler(
            config.prefill_policy, config.aging_ms_per_chunk
        )
        self.guard = Guard(
            model,
            self.pool,
            self.table,
            self.telemetry,
            config.paranoid,
            sticky_after=config.tier3_sticky_after,
        )

        self._seq = 0
        self._step_index = 0
        self._clock_origin: float | None = None
        self._skipped_last = False
        self._trace_flushed_steps = -1
        # Admitted requests that have not finished yet (DESIGN D.2).  The
        # trace is flushed only when this reaches zero with an empty queue.
        self._outstanding = 0

    # -- clock --------------------------------------------------------------

    def _now_ms(self) -> float:
        """Engine-clock milliseconds from the first ``step`` call."""
        if self._clock_origin is None:
            self._clock_origin = time.perf_counter()
        return (time.perf_counter() - self._clock_origin) * 1000.0

    # -- small helpers ------------------------------------------------------

    def _first_free_slot(self) -> int | None:
        for index, occupant in enumerate(self.slots):
            if occupant is None:
                return index
        return None

    def _unpin(self, req: ReqState) -> None:
        if req.pinned:
            self.trie.unpin(req.pinned)
            req.pinned = []

    def _finish(self, req: ReqState) -> None:
        """Mark ``req`` done and release its slot and trie pins."""
        req.phase = Phase.DONE
        req.pending_token = None
        req.pending_logits = None
        self._unpin(req)
        if req.slot is not None:
            self.slots[req.slot] = None
            req.slot = None
        self._outstanding -= 1

    def _commit(
        self,
        req: ReqState,
        token: int,
        step_commits: dict[str, int],
        emit,
        emits: list[list[Any]],
    ) -> None:
        """Commit one token: cap check, state update, synchronous emit."""
        count = step_commits.get(req.rid, 0) + 1
        assert count <= COMMIT_CAP, "commit cap exceeded"
        step_commits[req.rid] = count
        token = int(token)
        req.committed.append(token)
        req.last_token = token
        self.telemetry.on_emit(req.rid, self._now_ms(), count)
        emit(req.rid, token)
        emits.append([req.rid, token])
        if len(req.committed) >= req.n_out:
            self._finish(req)

    def _move_to_pool(self, req: ReqState) -> None:
        """Hand the exact prompt KV from the prefill cache to its owner."""
        if req.exact_mode or not self.cfg.batched_decode:
            req.exact_mode = True
            req.exact_cache = req.prefill_cache
        else:
            self.pool.load_from_cache(req.slot, req.prefill_cache, req.P)
        req.prefill_cache = None

    # -- admission ----------------------------------------------------------

    def _admit(
        self,
        req: ReqState,
        step_no: int,
        prefix_hits: list[dict],
    ) -> tuple[ReqState, Any] | None:
        """Admit one request and return its full-hit first-token tensor."""
        req.n_chunks = len(chunk_bounds(req.P))
        if (
            self.cfg.exact_mode_min_output_tokens > 0
            and req.n_out >= self.cfg.exact_mode_min_output_tokens
        ):
            req.exact_mode = True

        self.telemetry.prefix_lookups += 1 if self.trie.enabled else 0
        nodes = (
            self.trie.match(req.prompt, None, 0, step_no)
            if self.trie.enabled
            else []
        )
        full = len(nodes) == req.n_chunks
        if full and (
            not self.cfg.first_token_reuse or nodes[-1].first_token is None
        ):
            # No stored first token: recompute the final chunk as a miss.
            nodes = nodes[:-1]
            full = False

        if full:
            req.phase = Phase.DECODE
            req.next_chunk = req.n_chunks
            req.exact_len = req.P
            if req.exact_mode or not self.cfg.batched_decode:
                req.exact_mode = True
                req.exact_cache = _cache_from_nodes(self.model, nodes)
            else:
                self.pool.load_from_nodes(req.slot, nodes)
            self.telemetry.on_prefix(req.rid, len(nodes), req.P, True)
            prefix_hits.append(
                {"rid": req.rid, "chunks": len(nodes), "full": True}
            )
            return req, nodes[-1].first_token

        req.phase = Phase.PREFILL
        req.prefill_cache = _cache_from_nodes(self.model, nodes)
        req.trie_node = nodes[-1] if nodes else None
        req.next_chunk = len(nodes)
        if nodes:
            self.trie.pin(nodes)
            req.pinned = list(nodes)
            saved = sum(len(node.key) for node in nodes)
            self.telemetry.on_prefix(req.rid, len(nodes), saved, False)
            prefix_hits.append(
                {"rid": req.rid, "chunks": len(nodes), "full": False}
            )
        return None

    # -- lazy trie re-match -------------------------------------------------

    def _lazy_rematch(
        self,
        req: ReqState,
        step_no: int,
        prefix_hits: list[dict],
    ) -> bool:
        """Append newly matched nodes; return True when the prompt completes."""
        if not self.trie.enabled:
            return False
        self.telemetry.prefix_lookups += 1
        nodes = self.trie.match(
            req.prompt, req.trie_node, req.next_chunk, step_no
        )
        if not nodes:
            return False
        completes = req.next_chunk + len(nodes) >= req.n_chunks
        if completes and (
            not self.cfg.first_token_reuse or nodes[-1].first_token is None
        ):
            # No reusable first token: recompute the final chunk as a miss.
            nodes = nodes[:-1]
            if not nodes:
                return False
            completes = False

        for node in nodes:
            for layer_idx in range(self.pool.layers):
                req.prefill_cache.update(
                    node.kv[layer_idx, 0].unsqueeze(0),
                    node.kv[layer_idx, 1].unsqueeze(0),
                    layer_idx,
                )
        self.trie.pin(nodes)
        req.pinned.extend(nodes)
        req.trie_node = nodes[-1]
        req.next_chunk += len(nodes)
        saved = sum(len(node.key) for node in nodes)
        self.telemetry.on_prefix(req.rid, len(nodes), saved, completes)
        prefix_hits.append(
            {"rid": req.rid, "chunks": len(nodes), "full": completes}
        )
        if not completes:
            return False

        if req.exact_mode or not self.cfg.batched_decode:
            req.exact_mode = True
            req.exact_cache = req.prefill_cache
        else:
            self.pool.load_from_cache(req.slot, req.prefill_cache, req.P)
        req.prefill_cache = None
        req.phase = Phase.DECODE
        req.exact_len = req.P
        return True

    # -- one step -----------------------------------------------------------

    def step(self, arrivals: list[dict], emit) -> None:
        if self._clock_origin is None:
            self._clock_origin = time.perf_counter()
        t_start = self._now_ms()
        self._step_index += 1
        step_no = self._step_index

        step_commits: dict[str, int] = {}
        emits: list[list[Any]] = []
        admitted: list[str] = []
        fallbacks: list[dict] = []
        prefill_records: list[dict] = []
        prefix_hits: list[dict] = []

        # 1. Ingest.
        arrival_ids: list[str] = []
        for arrival in arrivals:
            validate_request(arrival, self.vocab_size, self.seen)
            rid = str(arrival["request_id"])
            prompt = tuple(int(token) for token in arrival["prompt_ids"])
            req = ReqState(
                rid=rid,
                prompt=prompt,
                P=len(prompt),
                n_out=int(arrival["output_tokens"]),
                t_seen_ms=self._now_ms(),
                seq=self._seq,
            )
            self._seq += 1
            self.seen.add(rid)
            self._outstanding += 1
            self.telemetry.note_arrival(rid, req.t_seen_ms)
            self.queue.append(req)
            arrival_ids.append(rid)

        # 2. FIFO admission into the lowest free slot.
        admission_tokens: list[tuple[ReqState, Any]] = []
        while self.queue:
            slot = self._first_free_slot()
            if slot is None:
                break
            req = self.queue.popleft()
            req.slot = slot
            self.slots[slot] = req
            self.telemetry.admissions += 1
            admitted.append(req.rid)
            hit = self._admit(req, step_no, prefix_hits)
            if hit is not None:
                admission_tokens.append(hit)

        # 3. Emit admission first tokens with one host transfer.
        if admission_tokens:
            packed = torch.stack(
                [tensor.reshape(()) for _, tensor in admission_tokens]
            ).to("cpu")
            for (req, _), token in zip(admission_tokens, packed.tolist()):
                self._commit(req, int(token), step_commits, emit, emits)

        # 4. Partition the decoders: batched rows vs exact-mode requests.
        live_rows: list[tuple[int, ReqState]] = []
        exact_rows: list[tuple[int, ReqState]] = []
        for slot in range(self.max_active):
            req = self.slots[slot]
            if req is None or req.phase is not Phase.DECODE:
                continue
            if req.exact_mode or not self.cfg.batched_decode:
                exact_rows.append((slot, req))
            else:
                live_rows.append((slot, req))

        decode_ms = 0.0
        guard_ms = 0.0
        fallback_ran = False
        tier2_count = 0
        tier3_count = 0

        # 5-7. One batched decode forward, then commit or guard.
        if self.cfg.batched_decode and live_rows:
            # Compact the active rows (DESIGN C.1): the forward width is the
            # number of live rows unless the fixed 8-row path is requested.
            # ``row_refs`` maps each forward row to ``(row_index, slot, req)``;
            # the row tuple's write column stays ``P + c - 1`` either way.
            compact = self.cfg.compact_decode and len(live_rows) < DECODE_WIDTH
            width = len(live_rows) if compact else DECODE_WIDTH
            rows: list[tuple[int, int, int] | None] = [None] * width
            row_refs: list[tuple[int, int, ReqState] | None] = [None] * width
            for position, (slot, req) in enumerate(live_rows):
                committed = len(req.committed)
                row = (
                    int(req.last_token),
                    req.P + committed - 1,
                    req.P + committed,
                )
                row_index = position if compact else slot
                rows[row_index] = row
                row_refs[row_index] = (row_index, slot, req)
            decode_start = time.perf_counter()
            inputs = build_decode_inputs(rows, width, self.device)
            slot_rows = (
                torch.tensor(
                    [slot for slot, _req in live_rows],
                    dtype=torch.int64,
                    device=self.device,
                )
                if compact
                else None
            )
            cache = SlotBatchCache(
                self.pool, inputs.write_cols, inputs.kv_len, slot_rows
            )
            with torch.inference_mode():
                out = self.model(
                    input_ids=inputs.input_ids,
                    position_ids=inputs.position_ids,
                    past_key_values=cache,
                    use_cache=True,
                    attention_mask={"full_attention": inputs.mask},
                    logits_to_keep=ORACLE_LOGITS_TO_KEEP,
                )
                logits = out.logits[:, -1, :]
                ids, margins = top1_margin(logits)
            # One device-to-host transfer for all ids and margins (B.4).
            packed = torch.cat(
                [
                    ids.to(torch.float64),
                    margins.to(torch.float64),
                ]
            ).to("cpu")
            id_host = packed[:width].tolist()
            margin_host = packed[width:].tolist()
            decode_ms = (time.perf_counter() - decode_start) * 1000.0
            self.telemetry.on_decode(len(live_rows), 1, decode_ms)

            # Read each row's candidate, margin and drift before any commit:
            # a tier-1 commit only changes its own request's state, so the
            # guarded rows' ``d`` values stay exact across the passes.
            checked: list[tuple[int, int, ReqState, int, float, int]] = []
            for ref in row_refs:
                if ref is None:
                    continue
                row_index, slot, req = ref
                committed = len(req.committed)
                lc = req.P + committed - 1
                d = lc - int(req.exact_len)
                checked.append(
                    (
                        row_index,
                        slot,
                        req,
                        int(id_host[row_index]),
                        float(margin_host[row_index]),
                        d,
                    )
                )

            # Pass 1 (DESIGN A.2 step 6): commit every row whose margin clears
            # ``eps1(d)``, in slot order, before any fallback forward runs.
            # A row that drifted further than ``tier3_replay_cap`` positions
            # skips this shortcut so the exact replay stays bounded.
            replay_cap = int(self.cfg.tier3_replay_cap)
            guarded: list[tuple[int, int, ReqState, int, float, int]] = []
            for row_index, slot, req, candidate, margin, d in checked:
                if (
                    not self.cfg.paranoid
                    and margin >= self.table.eps_tier1(d)
                    and (replay_cap <= 0 or d < replay_cap)
                ):
                    self.telemetry.record_margin(d, margin)
                    self._commit(
                        req, candidate, step_commits, emit, emits
                    )
                    continue
                guarded.append((row_index, slot, req, candidate, margin, d))

            # Pass 2a (DESIGN A.2 step 7): resolve every guarded row through
            # tier 2, in slot order, and commit each accepted token at once.
            deferred: list[tuple[int, ReqState, float, int]] = []
            for row_index, slot, req, candidate, margin, d in guarded:
                req.pending_token = candidate
                req.pending_logits = logits[row_index]
                guard_start = time.perf_counter()
                token, accepted = self.guard.resolve_tier2(req, margin)
                guard_ms += (time.perf_counter() - guard_start) * 1000.0
                req.pending_token = None
                req.pending_logits = None
                fallback_ran = True
                tier2_count += 1
                # A row that drifted further than the cap is replayed exactly
                # even when tier 2 would accept it, so one stall stays bounded.
                if accepted and not (replay_cap > 0 and d >= replay_cap):
                    fallbacks.append(
                        {
                            "rid": req.rid,
                            "tier": 2,
                            "margin": margin,
                            "d": int(d),
                        }
                    )
                    self._commit(req, token, step_commits, emit, emits)
                else:
                    deferred.append((slot, req, margin, d))

        # 8. Exact-mode decoders run BEFORE tier-3 rebuilds so already-exact
        # streams never freeze behind another row's rebuild.
        if exact_rows:
            exact_start = time.perf_counter()
            for _slot, req in exact_rows:
                if req.phase is not Phase.DECODE:
                    continue
                input_ids = torch.tensor(
                    [[int(req.last_token)]],
                    dtype=torch.int64,
                    device=self.device,
                )
                chunk = oracle_forward(self.model, input_ids, req.exact_cache)
                token = int(argmax_lowest(chunk[-1]).item())
                self._commit(req, token, step_commits, emit, emits)
            exact_ms = (time.perf_counter() - exact_start) * 1000.0
            self.telemetry.on_decode(0, len(exact_rows), exact_ms)
            decode_ms += exact_ms

        # Pass 2b: rebuild at most 1 rejected row per step to prevent
        # multi-row tier-3 pile-ups from stalling steady streams.
        if self.cfg.batched_decode and live_rows and deferred:
            slot, req, margin, d = deferred[0]
            guard_start = time.perf_counter()
            token = self.guard.resolve_tier3(req)
            guard_ms += (time.perf_counter() - guard_start) * 1000.0
            tier3_count += 1
            fallbacks.append(
                {
                    "rid": req.rid,
                    "tier": 3,
                    "margin": margin,
                    "d": int(d),
                }
            )
            self._commit(req, token, step_commits, emit, emits)

        # 9. Prefill budget and the chunk loop.  Count the requests still in
        # DECODE after the decode passes, so requests that finished in this
        # step do not shrink the budget (DESIGN A.3).
        n_decoders = sum(
            1
            for req in self.slots
            if req is not None and req.phase is Phase.DECODE
        )
        budget = prefill_budget(
            n_decoders,
            fallback_ran,
            self._skipped_last,
            self.cfg,
            tier3_ran=tier3_count > 0,
            tier2_count=tier2_count,
        )
        if (
            self._skipped_last
            and n_decoders > 0
            and budget == 0
            and tier3_count == 0
        ):
            # DESIGN A.3: a skip may happen at most one step in a row.  The
            # tier-2 isolation rule must not starve prefill when fallbacks
            # recur every step, so the step after a skip runs one chunk.  A
            # step that actually rebuilt still runs no chunk.
            budget = int(self.cfg.k_busy)
        self._skipped_last = budget == 0 and n_decoders > 0
        idle = n_decoders == 0
        idle_start = time.perf_counter()
        prefill_ms = 0.0

        for _ in range(budget):
            # Lazy re-match every prefill candidate before choosing a chunk.
            for req in self.slots:
                if req is None or req.phase is not Phase.PREFILL:
                    continue
                if self._lazy_rematch(req, step_no, prefix_hits):
                    token = int(req.trie_node.first_token.item())
                    self._unpin(req)
                    self._commit(req, token, step_commits, emit, emits)

            candidates = [
                req
                for req in self.slots
                if req is not None and req.phase is Phase.PREFILL
            ]
            pick = self.scheduler.pick(candidates, self._now_ms())
            if pick is None:
                break

            start, end = chunk_bounds(pick.P)[pick.next_chunk]
            input_ids = torch.tensor(
                [list(pick.prompt[start:end])],
                dtype=torch.int64,
                device=self.device,
            )
            chunk_start = time.perf_counter()
            chunk_rows = oracle_forward(
                self.model, input_ids, pick.prefill_cache
            )
            chunk_ms = (time.perf_counter() - chunk_start) * 1000.0
            prefill_ms += chunk_ms
            self.telemetry.on_prefill(
                pick.rid, pick.next_chunk, end - start, chunk_ms
            )

            final = pick.next_chunk == pick.n_chunks - 1
            if self.trie.enabled:
                chunk_kv = extract_chunk_kv(pick.prefill_cache, start, end)
                # A chunk node's first token is the token after that chunk,
                # final chunk or not (DESIGN C.3), so a prompt that ends on
                # this boundary can take a full hit and emit it.
                first_token = argmax_lowest(chunk_rows[-1])
                node = self.trie.insert(
                    pick.trie_node,
                    tuple(int(token) for token in pick.prompt[start:end]),
                    chunk_kv,
                    first_token,
                    step_no,
                )
                pick.trie_node = node
                if not final:
                    # Keep the node ``pick.trie_node`` points at alive even
                    # under a tight ``prefix_budget_bytes``.
                    self.trie.pin([node])
                    pick.pinned.append(node)
            pick.next_chunk += 1
            prefill_records.append(
                {
                    "rid": pick.rid,
                    "chunk_index": pick.next_chunk - 1,
                    "tokens": end - start,
                    "ms": chunk_ms,
                }
            )

            if final:
                token = int(argmax_lowest(chunk_rows[-1]).item())
                self._move_to_pool(pick)
                pick.next_chunk = pick.n_chunks
                pick.exact_len = pick.P
                pick.phase = Phase.DECODE
                self._unpin(pick)
                self._commit(pick, token, step_commits, emit, emits)
                if idle:
                    break
            elif idle and (
                (time.perf_counter() - idle_start) * 1000.0
                >= self.cfg.idle_quantum_ms
            ):
                break

        # 10. Telemetry close-out.
        active = sum(1 for req in self.slots if req is not None)
        t_end = self._now_ms()
        record = {
            "step": step_no,
            "t_start_ms": float(t_start),
            "t_end_ms": float(t_end),
            "arrivals": arrival_ids,
            "admitted": admitted,
            "decode_rows": len(live_rows),
            "decode_ms": float(decode_ms),
            "fallbacks": fallbacks,
            "tier2_total": int(tier2_count),
            "tier3_total": int(tier3_count),
            "prefill": prefill_records,
            "prefix_hits": prefix_hits,
            "emits": emits,
            "queue_len": len(self.queue),
            "active": active,
            "prefill_ms": float(prefill_ms),
            "guard_ms": float(guard_ms),
        }
        self.telemetry.on_step(t_start, t_end, record)

        # Flush the buffered trace only when the last admitted request has
        # finished and nothing is queued (DESIGN D.2).  The mid-replay idle
        # boundary is deliberately silent: arrivals may follow it.
        if (
            self.seen
            and self._outstanding == 0
            and not self.queue
            and self.telemetry.steps_total != self._trace_flushed_steps
        ):
            self.telemetry.flush_trace()
            self._trace_flushed_steps = self.telemetry.steps_total

    # -- output -------------------------------------------------------------

    def telemetry_snapshot(self) -> dict:
        """Return a JSON-safe snapshot plus trie stats and the pool size."""
        stats = self.trie.stats()
        self.telemetry.prefix_nodes = int(stats["nodes"])
        self.telemetry.prefix_bytes = int(stats["bytes"])
        self.telemetry.prefix_bytes_peak = int(stats["peak"])
        self.telemetry.prefix_evictions = int(self.trie.evictions)
        snapshot = self.telemetry.snapshot()
        snapshot["prefix_trie"] = {
            "nodes": int(stats["nodes"]),
            "bytes": int(stats["bytes"]),
            "peak": int(stats["peak"]),
            "evictions": int(self.trie.evictions),
            "enabled": bool(self.trie.enabled),
        }
        snapshot["pool_bytes"] = int(
            self.pool.tensor.numel() * self.pool.tensor.element_size()
        )
        self.telemetry.flush_trace()
        return snapshot


def make_engine(context, variant: str) -> TwoClocksEngine:
    """Build a fresh engine for ``variant`` (DESIGN F.1)."""
    config = EngineConfig.from_variant(variant)
    return TwoClocksEngine(
        context.target,
        context.device,
        int(context.eos_id),
        int(getattr(context, "max_active", DECODE_WIDTH)),
        config,
    )
