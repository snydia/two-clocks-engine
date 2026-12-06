# Live walkthrough

Use the seven beats in order. Each beat takes about 40 seconds, for 4:40 total;
leave 20 seconds for a final question. Milestone 3 is implemented and verified
on CPU. T4 calibration and performance gates are not verified. Do not present
the TinyQwen smoke as a T4 latency result.

## Beat 1 — Problem and the two clocks (0:00–0:40) — Show today

Open `two_clocks/baseline.py`, `BaselineEngine.step`, and
`benchmark/replay.py`, `run_replay`. The reference engine admits FIFO up to
eight active requests, decodes existing streams, and then runs one 128-token
prefill chunk. `benchmark/metrics.py` calculates TTFT and inter-token gaps.
These are the two clocks: time to first token and the gap between tokens in an
active stream. In telemetry, quote `req_ttft_engine_ms` and
`req_max_gap_engine_ms`; the public metric remains the replay driver's commit
timestamps.

## Beat 2 — Exactness constraint (0:40–1:20) — Show today

Open `two_clocks/exact_call.py`, `oracle_forward`, and `two_clocks/greedy.py`,
`argmax_lowest`. Oracle-shaped B=1 calls and prefill preserve the 128-token
chunk grid; the lowest ID wins ties and EOS is an ordinary token.
`tests/test_oracle.py` and `tests/test_engine_exactness_cpu.py` cover this
contract. On TinyQwen fp32, batched-vs-B=1 `oracle_forward` measured max abs
logit difference `1.49e-07`; the full CPU smoke reports `exact = 1.000` on all
six workload/variant rows. These CPU numbers do not verify T4 behavior.

## Beat 3 — Batched-decode path (1:20–2:00) — Show today

Open `two_clocks/kv_pool.py`, `build_decode_inputs` and `SlotBatchCache`, then
`two_clocks/engine.py`, `TwoClocksEngine.step`. A live row writes column
`P + c - 1`, has valid length `P + c`, and masks every column at or beyond that
length. Idle rows write scratch column 832 and attend column 0. Each step uses
one fixed-width-eight decode forward; the engine commits safe rows in a first
pass, then handles guard rows in a second pass. Quote `decode_forwards_per_step`
and `decode_batch_rows_hist`. `tests/test_kv_pool.py` compares the batch to B=1;
TinyQwen's measured max abs difference was `1.49e-07`.

## Beat 4 — Margin guard and KV drift (2:00–2:40) — Show today

Open `two_clocks/guard.py`, `Guard.resolve`, and `two_clocks/margin_table.json`.
Tier 1 accepts a row when `m1 >= eps1(d)`. Tier 2 rebuilds B=1 from current
pool KV. At `d == 0` that KV is oracle-exact, so identical token, prefix and
B=1 call shape make the tier-2 argmax exact; at `d > 0`, it needs `eps2(d)` or
an exact tier-3 rebuild. Two rebuilds make a request sticky exact. The current
table is uncalibrated (`eps1 = 1.0`); quote `fallback_rate` and
`guard_tier3_total`, not a T4 safety claim. A paranoid drifting trace measured
`flips_outside_band = 0` and five tier-2 rows. T4 calibration remains to be
run.

## Beat 5 — Prefill scheduling (2:40–3:20) — Show today

Open `two_clocks/scheduler.py`, `PrefillScheduler.pick` and `prefill_budget`,
plus `two_clocks/engine.py`. SRPF uses
`remaining_chunks - age_ms / 300`; the budget is computed from the number of
requests still in `Phase.DECODE` after decode, whether fallback ran, and whether
the prior budget was skipped. A busy step generally admits one chunk; a
fallback can suppress it, with the skip streak bounded. Idle steps may process
two chunks. Quote `prefill_chunks_per_step_hist`, `prefill_chunk_tokens_hist`,
and the measured `max_queue_len = 16` on the designed trace.

## Beat 6 — Prefix reuse (3:20–4:00) — Show today

Open `two_clocks/prefix_cache.py`, `TrieNode` and `PrefixTrie.match`, then the
admission path in `two_clocks/engine.py`. Keys are exact chunk tuples, and each
chunk node stores the argmax after that chunk as `first_token`; a matching
interior boundary can therefore supply a full-hit first token without
recomputing the final chunk. Only prompt KV is shared. On the public-shaped
burst workload, `prefix_hit_chunks = 8`, `prefix_saved_tokens = 1024`, and
`prefix_full_hits = 4`; all 288 emitted tokens matched the single-request
oracle. On a separate designed 24-request trace, full hits were 2. Read
`prefix_saved_tokens` and `prefix_full_hits` from `two_clocks/telemetry.py`'s
snapshot.

## Beat 7 — Results and ablation (4:00–4:40) — CPU smoke today; T4 not verified

Open `benchmark/run_practice.py` and `two_clocks/config.py`. CPU smoke gives
`exact = 1.000` for all six burst/pressure × baseline/optimized/ablation rows.
On TinyQwen, `fallback_rate = 1.0` because margins around 0.35–0.40 are below
the uncalibrated `eps1 = 1.0`; optimized is consequently slower than baseline.
That is an intentionally conservative tiny-model artifact, not a T4 latency
claim. The 24-request, 768-token-prompt, 64-output smoke took 3.76 s optimized
and 2.22 s ablation on CPU. T4 row-invariance, calibrated epsilons, latency,
TTFT and guard gates are not verified. Run the documented probes on Colab T4
before making GPU claims.

# Architecture decision records

These ADRs record implemented choices. The exactness, scheduling and
measurement evidence is CPU evidence unless marked otherwise. The current
margin table is not calibrated for the judged T4.

### ADR 1 — Batch decode, not prefill

- **Context:** Decode can share weight reads; prefill call shape must match the oracle.
- **Decision:** One fixed-width-eight batch for decode, one request per prefill forward.
- **Alternatives rejected:** Mix prefill with decode; compact to only live rows.
- **Consequence:** A fixed shape simplifies the batch; the margin guard handles numerical differences.
- **Proof:** `two_clocks/kv_pool.py`, `SlotBatchCache.update`; `decode_forwards_per_step`, `decode_batch_rows_hist`; batch-vs-B=1 max abs difference `1.49e-07` on TinyQwen.

### ADR 2 — Guard the batch in three tiers

- **Context:** A B=1 retry can still read KV drift written by earlier batched steps.
- **Decision:** Tier 1 margin accept, tier 2 B=1 on current KV, tier 3 exact rebuild; sticky exact after two rebuilds.
- **Alternatives rejected:** A single B=1 retry; always decode every request B=1.
- **Consequence:** Tier 2 is provably exact at `d == 0`; at `d > 0` use epsilon or rebuild.
- **Proof:** `two_clocks/guard.py`, `Guard.resolve`; `guard_rows_checked`, `fallback_rate`, `guard_tier3_total`, `guard_tier3_forwards`, `flips_outside_band`. Margin table remains uncalibrated.

### ADR 3 — Schedule exact prefill with SRPF and aging

- **Context:** Long prompts can delay short prompts, but more work in a busy step can widen stream gaps.
- **Decision:** `remaining_chunks - age_ms / 300`, with budget from `prefill_budget(n_decoders, fallback_ran, skipped_last)`.
- **Alternatives rejected:** FIFO-only prefill selection; two chunks on every busy step.
- **Consequence:** Decode passes run before the prefill budget; a fallback can suppress a chunk and a skipped budget cannot recur indefinitely.
- **Proof:** `two_clocks/scheduler.py`; `prefill_chunks_per_step_hist`, `prefill_chunk_tokens_hist`, `max_queue_len`, `test_scheduler.py`.

### ADR 4 — Key prefix cache by exact chunk tuples

- **Context:** Reused KV is exact only when prior chunks, tokens, offset and chunk shape agree.
- **Decision:** A chunk-aligned trie uses full token tuples and stores `first_token` at every chunk node.
- **Alternatives rejected:** Token-level partial-prefix reuse; hash-only keys.
- **Consequence:** Equal interior boundaries can yield a full hit and its next token; decode KV is never shared.
- **Proof:** `two_clocks/prefix_cache.py`; `prefix_hit_chunks = 8`, `prefix_saved_tokens = 1024`, `prefix_full_hits = 4` on public-shaped burst; `test_prefix_cache.py`.

### ADR 5 — Do not speculate in the judged path

- **Context:** Draft weights consume memory and multi-token verification changes call shape.
- **Decision:** Target-only greedy decoding; keep speculation out of the judged path.
- **Alternatives rejected:** Load Qwen2.5-0.5B as a draft; prompt-lookup verification.
- **Consequence:** No extra model load or verification shape; no speculative speedup claim.
- **Proof:** `two_clocks/engine.py`; `decode_forwards_per_step`, `exact_fraction = 1.000` on CPU smoke.

### ADR 6 — Bound each step

- **Context:** Arrivals that become due during a long step wait until its return.
- **Decision:** One decode iteration and a bounded prefill budget; idle prefill respects the configured quantum and completion conditions.
- **Alternatives rejected:** Drain all work until idle; perform only one total forward per step.
- **Consequence:** The driver receives calls between bounded scheduler iterations; active model work can exceed the idle time target.
- **Proof:** `two_clocks/engine.py`; `step_wall_ms`, `prefill_chunks_per_step_hist`, 90-second replay deadline check.

### ADR 7 — Ablate batched decode

- **Context:** The experiment needs a controlled comparison of the main mechanism and exactness risk.
- **Decision:** `batched_decode = False` for judged ablation; keep other policies fixed.
- **Alternatives rejected:** Disable prefix reuse; replace SRPF with FIFO as the judged ablation.
- **Consequence:** The comparison isolates decode batching; it does not isolate prefix or scheduler gains.
- **Proof:** `two_clocks/config.py`; `exact_fraction = 1.000` on all six CPU-smoke rows.

### ADR 8 — Keep the oracle's 128-token prefill chunk

- **Context:** Changing chunk shape can change exact outputs.
- **Decision:** Keep the fixed 128-token grid and adapt scheduling, not model-call shape.
- **Alternatives rejected:** Change chunk size to improve TTFT; batch prompt chunks across requests.
- **Consequence:** Prefill stays oracle-shaped.
- **Proof:** `two_clocks/exact_call.py`; `prefill_chunk_tokens_hist`, `test_engine_exactness_cpu.py`.

### ADR 9 — Use one oracle-shaped forward for exact paths

- **Context:** Baseline, oracle and exact fallback need the same cache and call contract.
- **Decision:** Share `oracle_forward` and use explicit lowest-ID argmax tie-breaking.
- **Alternatives rejected:** Separate baseline forward code; untied `torch.argmax`.
- **Consequence:** Cache handling and tie behavior have one implementation.
- **Proof:** `two_clocks/exact_call.py`, `two_clocks/greedy.py`; `exact_fraction = 1.000`, `tests/test_oracle.py`, `tests/test_greedy.py`.

### ADR 10 — Two-pass decode commits

- **Context:** Guard fallbacks can require extra B=1 work; safe batch rows should commit first.
- **Decision:** First pass commits every tier-1 row in slot order; second pass resolves the remaining rows in slot order.
- **Alternatives rejected:** Resolve each row fully before considering the next; run guard rows before safe batch commits.
- **Consequence:** Commit ordering is explicit and matches the design's batch-then-fallback phases.
- **Proof:** `two_clocks/engine.py`, decode commit passes; `max_commits_per_request_per_step = 2` on the designed trace; `tests/test_engine_ordering.py`.

### ADR 11 — Flush trace only at replay completion

- **Context:** Writing JSONL during a timed step adds I/O; a replay may pause at a mid-run idle boundary.
- **Decision:** Buffer step rows, flush after the last admitted request finishes and the queue is empty, or on explicit `telemetry_snapshot()`.
- **Alternatives rejected:** Flush every step; flush at any idle boundary.
- **Consequence:** No mid-replay idle flush and no trace write in the timed loop.
- **Proof:** `two_clocks/telemetry.py`, `flush_trace`; `steps_total`, buffered trace records, and `tests/test_telemetry.py`.

# Likely judge questions

### 1. Why is a batched forward not bit-exact?

Batch rows, mask shape and kernel reduction order can change last-bit logits.
Open `two_clocks/kv_pool.py`, `SlotBatchCache.update`; TinyQwen's measured
batch-vs-B=1 max abs difference is `1.49e-07`, and
`decode_batch_rows_hist` records live rows. This CPU figure does not establish
T4 invariance.

### 2. Why is tier 2 exact at `d == 0`, but not necessarily when `d > 0`?

At zero drift, the reconstructed cache contains exactly the oracle prefix and
B=1 receives the same token and call shape. At positive drift it reads a
possibly different cache. Open `two_clocks/guard.py`, `Guard.resolve`; quote
`guard_tier2_total` and `guard_tier3_total`.

### 3. Why not use one B=1 retry for every uncertain batch row?

A B=1 retry does not repair old KV drift; tier 3 rebuilds exact history from
`exact_len`. Open `two_clocks/guard.py`; `guard_tier3_forwards` counts the cost,
and `exact_sticky_requests` counts requests that stop rebuilding.

### 4. Why is `fallback_rate` 1.0 on TinyQwen?

The current uncalibrated table uses `eps1 = 1.0`, while TinyQwen margins are
about 0.35–0.40, so every checked row falls back. Open
`two_clocks/margin_table.json` and `two_clocks/telemetry.py`; quote
`fallback_rate = guard_tier2_total / guard_rows_checked` and `margin_hist_by_d`.

### 5. Why is optimized slower than baseline in CPU smoke?

With fallback rate 1.0, the optimized path pays batch plus B=1 guard work, and
the tiny CPU model does not model T4 weight-read savings. Open
`benchmark/run_practice.py` and `two_clocks/engine.py`; quote
`fallback_rate = 1.0` and `exact = 1.000`, and explicitly label it CPU-only.

### 6. What if `eps1` is calibrated too low?

A too-low threshold may accept a row whose batched argmax flipped, violating
exactness. The remedy is not to claim safety: validate held-out calibration
and paranoid flips, or choose exact decode. Open `two_clocks/guard.py` and
`benchmark/calibrate_margin.py`; quote `flips_outside_band` and
`fallback_rate`. T4 calibration and the T4 paranoid gate are not yet verified.

### 7. How does tier 3 preserve oracle tokens?

It starts from an exact prefix and teacher-forces already committed oracle
outputs through each drifted position; the last call provides exact logits.
Open `two_clocks/guard.py`; `guard_tier3_forwards` counts replay work and
`exact_sticky_requests` records sticky transitions.

### 8. How does prefix reuse stay exact, including first-token reuse?

The trie requires equal earlier full chunk tuples at the same offsets, and
stores each node's post-chunk argmax. Open `two_clocks/prefix_cache.py`;
public-shaped burst measured `prefix_hit_chunks = 8`, `prefix_saved_tokens =
1024`, `prefix_full_hits = 4`, and all 288 emitted tokens matched the oracle.

### 9. Why does an interior prefix boundary support a full hit?

Each chunk node has its own `first_token`, so when the requested prompt ends at
that matching node its saved argmax is precisely the first output token. Open
`two_clocks/prefix_cache.py` and `two_clocks/engine.py`; quote
`prefix_full_hits = 4` on public-shaped burst.

### 10. What does the prefill budget depend on?

It uses decoders still in `Phase.DECODE` after decode passes, whether a
fallback ran, and whether the previous budget was skipped. Open
`two_clocks/scheduler.py`; quote `prefill_chunks_per_step_hist` and
`prefill_chunk_tokens_hist`.

### 11. How is the eight-commit cap respected?

A request can receive at most an admission/prefill token and one decode token
in a step; the engine asserts the maximum. Open `two_clocks/engine.py` and
`benchmark/replay.py`; the designed trace measured
`max_commits_per_request_per_step = 2`, below cap 8.

### 12. Why are the public prefix counters sometimes different from the designed trace?

They are different workloads: public-shaped burst has four full hits, while
the designed 24-request trace measured two. Open `two_clocks/telemetry.py` and
`benchmark/synthetic.py`; compare `prefix_full_hits` and
`max_queue_len = 16` for the designed trace.

### 13. What does the 3.76-second smoke prove, and what does it not prove?

It proves the specified envelope completed under the 90-second replay limit on
TinyQwen CPU, not a T4 latency or guard claim. Open `benchmark/run_practice.py`;
quote 3.76 s optimized, 2.22 s ablation and `exact = 1.000`. T4 probes and gates
are not verified.

### 14. Why aren't the five CUDA tests a passing result?

They were skipped because this machine has no GPU; a skip is not GPU evidence.
Open `tests/test_cuda_gated.py` and `tests/conftest.py`; the local result
was `230 passed, 5 skipped`, so T4 row invariance and T4 gates remain
unverified.

### 15. What is measured for prefix reuse and exactness overall?

On public-shaped burst, 8 chunks and 1,024 tokens were reused with four full
hits; the run emitted 288 oracle-matching tokens. Open
`two_clocks/telemetry.py` and `tests/test_engine_exactness_cpu.py`; quote
`prefix_hit_chunks`, `prefix_saved_tokens`, `prefix_full_hits`, and CPU
`exact = 1.000`.

# Questions to ask yourself

- Does T4 calibration support the chosen epsilon across the judged shapes?
  Not yet verified. Run `benchmark/probe_row_invariance.py` and
  `benchmark/calibrate_margin.py`; report `flips_outside_band`, `fallback_rate`
  and the calibrated table only after the Colab T4 run.
- Could tier-3 rebuilds hurt stream gaps? Yes. Open `two_clocks/telemetry.py`;
  compare `guard_tier3_forwards` with `step_wall_ms`.
- Does SRPF guarantee prompt admission? No: slots remain occupied until output
  completion. Open `two_clocks/scheduler.py`; inspect `max_queue_len` and
  `req_ttft_engine_ms`.
- Is the 90-second deadline proven for every valid trace? No. Open
  `benchmark/replay.py`; the timeout is enforced and stress tests exercise
  traces, but this is not a formal runtime bound.
- Are the speedups established on a T4? No. Open `doc/DESIGN.md`, Milestone 3
  verification; the local evidence is CPU-only, and the T4 gates are not
  verified.
