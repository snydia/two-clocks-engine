# Live walkthrough

Use the seven beats in order. Each beat takes about 40 seconds. M2 baseline,
oracle, replay driver, and metrics can be shown today. Batched decode, the
guard, SRPF, prefix reuse, and the optimized ablation are planned for M3. Do
not present planned files or behavior as implemented. No T4 result exists yet.

## Beat 1 — Problem and the two clocks (0:00–0:40) — Show today

Show `two_clocks/baseline.py`, `BaselineEngine.step`, and
`benchmark/replay.py`, `run_replay`. The baseline admits requests FIFO up to
eight active slots. In each step, it decodes existing streams, then runs one
chunk for the oldest prefill request. `benchmark/metrics.py` measures first
token time and stream gaps. These are the two clocks: time to first token and
the gap between tokens in an active stream. The M2 baseline is target-only and
uses one request per forward. The engine interface and replay policy exist;
the optimized engine does not.

## Beat 2 — Exactness constraint (0:40–1:20) — Show today

Show `two_clocks/exact_call.py`, `oracle_forward`, `two_clocks/oracle.py`, and
`two_clocks/greedy.py`, `argmax_lowest`. The oracle and baseline share the same
forward helper and fixed 128-token prefill chunks. The first token comes from
the final chunk's last logits row. The lowest token ID wins a tie, and EOS does
not stop generation. Show `tests/test_oracle.py`, `tests/test_baseline.py`, and
`tests/test_canary.py`; `tests/helpers/scripted_lm.py` defines `canary_rule()`
and `canary_model()`. `logits_to_keep=0` is the current setting; O2, the choice
between 0 and 1 for the target, remains open.

## Beat 3 — Batched-decode path (1:20–2:00) — Planned for M3

Show the design in `doc/DESIGN.md`, C.1 and F.1. The planned files are
`two_clocks/kv_pool.py` and `two_clocks/engine.py`. They do not exist yet. The
planned pool has eight rows and one batched decode forward. Do not show a live
pool or claim batch performance today. M2 uses `BaselineEngine.step` with
batch size one.

## Beat 4 — Margin guard and KV drift (2:00–2:40) — Planned for M3

Show the design in `doc/DESIGN.md`, B.3–B.7. The planned files are
`two_clocks/guard.py` and `benchmark/calibrate_margin.py`; neither is
implemented yet. The design has three tiers: batched margin check, B=1 check
on current KV, then exact rebuild. Do not claim guard counters or calibration
results. M2 only verifies the oracle-shaped baseline and lowest-ID tie-break.

## Beat 5 — Prefill scheduling (2:40–3:20) — Baseline today; SRPF planned

Show `two_clocks/baseline.py` and `two_clocks/exact_call.py` today. The baseline
uses FIFO prefill selection and one 128-token chunk per step. SRPF and aging
are planned in `two_clocks/scheduler.py`; that file does not exist yet. The
fixed chunk grid is already shared with `two_clocks/oracle.py`. Do not claim
SRPF order or aging counters as current behavior.

## Beat 6 — Prefix reuse (3:20–4:00) — Planned for M3

Show the design in `doc/DESIGN.md`, C.3. `two_clocks/prefix_cache.py` and
`TwoClocksEngine` are planned, not implemented. The design uses a trie keyed by
full 128-token chunks and reuses prompt KV only. Do not claim prefix hits,
saved tokens, or full-hit first-token reuse today. The M2 baseline has no
prefix cache.

## Beat 7 — Results and ablation (4:00–4:40) — CPU smoke today; variants planned

Show `benchmark/run_practice.py` and its CPU smoke output. It reports six rows
with `exact=1.000`; in M2, `baseline`, `optimized`, and `ablation` all call the
baseline factory. The real optimized engine and controlled ablation are planned
for M3. `benchmark/validate_results.py` is planned for M4. These are CPU-only
results; no T4 measurement exists. Do not present the design's predicted
speedups as measured results.

# Architecture decision records

There are seven trade-off tables in section E of `doc/DESIGN.md`. These seven ADRs map one-to-one to those tables. ADR 8 records the fixed chunk-size choice in section C.2.

ADRs 1–8 describe planned M3/M4 mechanisms. Their proof references are design targets, not evidence that those modules exist today. ADR 9 records the M2 implementation.

### ADR 1 — Batch decode, not prefill

- **Context:** Decode is launch- and weight-read-bound. Prefill must keep the oracle call shape.
- **Decision:** Use one fixed-width-eight decode batch. Run prefill one request at a time.
- **Alternatives rejected:** Mix prefill and decode in one forward; compact to only live rows.
- **Consequence:** Idle rows add little cost. Decode still needs a margin guard.
- **Proof:** `two_clocks/kv_pool.py`, `SlotBatchCache.update`; `decode_batch_rows_hist` and `test_kv_pool.py`.

### ADR 2 — Guard the batch in three tiers

- **Context:** Batch shapes can change logits and KV. A B=1 retry can still read drifted KV.
- **Decision:** Use batched margin check, B=1 current-KV check, then exact rebuild. Make exact mode sticky after two rebuilds.
- **Alternatives rejected:** One B=1 retry only; exact B=1 decode for every request by default.
- **Consequence:** Most tokens can use the batch, while difficult rows return to exact state.
- **Proof:** `two_clocks/guard.py`, `Guard.resolve`; `guard_tier3_total`, `fallback_rate`, `flips_outside_band`, and `test_guard.py`.

### ADR 3 — Schedule exact prefill with SRPF and aging

- **Context:** Long prompts can block short prompts. More chunks per busy step harm stream gaps.
- **Decision:** Use `remaining_chunks - age_ms / 300`; run one chunk with decoders and two when idle.
- **Alternatives rejected:** FIFO oldest-first; two chunks per busy step.
- **Consequence:** Short prompts move earlier. Aging limits starvation to about 1,800 ms under the stated six-chunk bound.
- **Proof:** `two_clocks/scheduler.py`, `PrefillScheduler.pick`; `prefill_chunks_per_step_hist`, trace `prefill` order, and `test_scheduler.py`.

### ADR 4 — Key prefix cache by exact chunk tuples

- **Context:** Reused KV is exact only when tokens, earlier chunks and chunk shape match.
- **Decision:** Use a chunk-aligned trie with full token tuples as keys.
- **Alternatives rejected:** Token-level partial-prefix reuse; hash-only keys.
- **Consequence:** Near matches can reuse earlier full chunks, but not a partial chunk with a different shape. Tuple equality prevents hash-collision false hits.
- **Proof:** `two_clocks/prefix_cache.py`, `PrefixTrie.match`; `prefix_hit_chunks`, `prefix_saved_tokens`, and `test_prefix_cache.py`.

### ADR 5 — Do not speculate in the judged path

- **Context:** The target runs on a launch-bound T4. Draft weights cost memory; multi-token verification changes call shape.
- **Decision:** Use target-only greedy decode in the judged path. Defer prompt lookup unless measured Burst performance misses its target.
- **Alternatives rejected:** Qwen2.5-0.5B draft model; prompt-lookup verification now.
- **Consequence:** No extra model load or verification shape. The engine gives up possible gains on repetitive output.
- **Proof:** `two_clocks/engine.py`, `TwoClocksEngine.step`; exactness tests and `decode_forwards_per_step`.

### ADR 6 — Bound each step

- **Context:** Arrivals that become due during a long step wait until the next call. That delay affects TTFT and trigger time.
- **Decision:** Do one decode iteration and a bounded prefill budget. With no decoder, stop after 120 ms or earlier completion.
- **Alternatives rejected:** Drain all work until idle; do one forward total per call.
- **Consequence:** The driver sees new arrivals promptly. A step can still exceed the idle bound when model work is active.
- **Proof:** `two_clocks/engine.py`, `TwoClocksEngine.step`; `step_wall_ms`, `test_replay_driver.py`, and the `ReplayTimeout` check.

### ADR 7 — Ablate batched decode

- **Context:** The experiment needs one controlled comparison. Decode batching is the main Pressure mechanism and exactness risk.
- **Decision:** Set `batched_decode = False` in the judged ablation; keep the other policies fixed.
- **Alternatives rejected:** Disable prefix reuse; replace SRPF with FIFO as the judged ablation.
- **Consequence:** The comparison isolates decode batching. It does not isolate prefix or scheduler gains.
- **Proof:** `two_clocks/config.py`, `EngineConfig.from_variant`; `test_config.py` and baseline/optimized/ablation exactness checks.

### ADR 8 — Keep the oracle's 128-token prefill chunk

- **Context:** The oracle runs prompts in fixed chunks of 128. A different chunk shape may change the result.
- **Decision:** Keep chunk size fixed. Adapt the number of chunks per step and their order instead.
- **Alternatives rejected:** Change chunk size to reduce TTFT; batch prompt chunks across requests.
- **Consequence:** Prefill stays oracle-shaped. Scheduler flexibility does not alter token computation.
- **Proof:** `two_clocks/exact_call.py`, `chunk_bounds` and `oracle_forward`; `prefill_chunk_tokens_hist`, `test_oracle.py`, and `test_engine_exactness_cpu.py`.

### ADR 9 — Use one oracle-shaped forward for every exact path

- **Context:** The baseline and oracle must use the same model call shape before
  any optimized exact path can rely on that reference.
- **Decision:** Share `oracle_forward` from `two_clocks/exact_call.py` between
  `two_clocks/baseline.py` and `two_clocks/oracle.py`. Use
  `argmax_lowest` for every greedy choice.
- **Alternatives rejected:** Give the baseline a separate forward
  implementation; use untied `torch.argmax`.
- **Consequence:** One call contract controls cache use and logits retention.
  The explicit tie-break keeps equal maxima deterministic.
- **Proof:** `tests/test_baseline.py`, `tests/test_oracle.py`, and
  `tests/test_greedy.py`; `benchmark/metrics.py`, `exact_fraction`; the CPU
  smoke reports exact fraction `1.000` on all six rows. CPU-only, T4 not
  verified.

# Likely judge questions

Questions 1–19 include planned M3/M4 mechanisms. For any module not listed as built in the walkthrough, describe the design only; do not claim a current implementation or measurement.

1. **Why is a batched forward not bit-exact?** The row count and mask can change GEMM, RMSNorm and SDPA reduction order. Small logit changes can change an argmax. See `two_clocks/kv_pool.py`, `SlotBatchCache.update`; `test_kv_pool.py` measures row differences.

2. **What is the exact flip bound? Why use four times measured deviation?** If every logit differs by at most `δ`, a flipped winner needs batched margin `m1 ≤ 2δ`. Epsilon is `2 × S × Δmax`; with safety factor `S=2`, it is `4 × Δmax`. See `two_clocks/guard.py`, `MarginTable.eps_tier1`; calibration reports `delta1_max` and paranoid `flips_outside_band`.

3. **Why is tier 2 not enough when KV drift exists?** Its B=1 forward reads the current cache. If earlier batch steps wrote different KV, then it is not the oracle state. Tier 3 rebuilds the exact prefix and replays committed tokens. See `two_clocks/guard.py`, `Guard.resolve`; `guard_tier3_total` and `test_guard.py`.

4. **Why is prefill chunk size fixed at 128?** The oracle uses that chunk shape. A new size may change computation. We adapt chunk count and order, not chunk shape. See `two_clocks/exact_call.py`, `chunk_bounds`; `prefill_chunk_tokens_hist` and `test_oracle.py`.

5. **Why does the judged ablation turn off batched decode?** It isolates the main Pressure mechanism and its exactness risk while keeping scheduler and cache features the same. See `two_clocks/config.py`, `EngineConfig.from_variant`; `test_config.py` checks that variants differ only in `batched_decode`.

6. **Why is speculative decoding not in the judged path?** The draft model adds load, memory and a different verification shape; prompt lookup also needs multi-token verification. Neither is needed to test the selected mechanism. See `two_clocks/engine.py`, `TwoClocksEngine.step`; compare `decode_forwards_per_step` and exactness tests.

7. **How do you guarantee fresh state?** `make_engine` builds a new engine with a new queue, slots, pool, trie and telemetry. No request KV or prefix data is module-global. See `two_clocks/engine.py`, `make_engine`; `test_fresh_state.py` checks repeat outputs, zero initial trie nodes and counters.

8. **How does tie-break work? What if the batch creates an artificial tie?** `argmax_lowest` selects the smallest ID among equal maxima. A zero top-two margin falls below positive tier-1 epsilon and triggers a fallback. See `two_clocks/greedy.py`, `argmax_lowest` and `top1_margin`; `test_greedy.py` and `test_guard.py` check ties.

9. **How do you respect eight commits per request per step?** A request can get at most one prompt or admission token and one decode token in a step. The implementation also asserts the contract. See `two_clocks/engine.py`, `TwoClocksEngine.step`; `max_commits_per_request_per_step` and `test_stress.py`.

10. **What is worst-case latency, and how do you meet 90 seconds?** The design estimates the baseline largest-envelope replay at about 48 seconds and the optimized replay at 28–46% of baseline, but those are not guarantees. The 90-second limit includes release waits. We must run stress traces and fail at the deadline. See `benchmark/replay.py`, `run_replay`; `step_wall_ms`, `test_replay_driver.py`'s `ReplayTimeout` test, and `test_stress.py`.

11. **What if calibration shows heavy tails?** If the held-out maximum is over 1.5 times the calibration maximum, raise safety factor to four and retest. If held-out checks still fail, deviation grows without bound, or fallback exceeds 30%, use Plan B exact decode. Exactness wins over speed. See `benchmark/calibrate_margin.py`; `delta1_max`, `fallback_rate`, `flips_outside_band`, and the calibration gate.

12. **How are the latency guards enforced?** Burst is eligible only if all optimized runs are exact and median makespan is at most 125% of baseline. Pressure also requires median p95 TTFT and makespan at most 125%. See `benchmark/metrics.py`, `makespan_ms` and p95 functions; `benchmark/validate_results.py`, `validate`; `test_results_schema.py`.

13. **How do prefix hits stay exact?** The trie reuses only full equal chunks at the same offset, and only after equal earlier chunks. The cache stores prompt KV produced by the oracle-shaped call. See `two_clocks/prefix_cache.py`, `PrefixTrie.match`; `prefix_hit_chunks` and `test_prefix_cache.py`.

14. **How can a full hit provide the first output token without a forward?** The final prompt chunk node stores the argmax from its last logits row. That is the first token for this prompt. An exact full hit can emit the saved token. See `two_clocks/prefix_cache.py`, `TrieNode.first_token`, and `two_clocks/engine.py`, `TwoClocksEngine.step`; `prefix_full_hits` and `test_engine_exactness_cpu.py`.

15. **What do the metrics mean, and how do points convert?** Burst uses nearest-rank p95 TTFT. Pressure uses nearest-rank p95 of the four steady streams' worst token gaps. Per eligible trace, points are `20 × min(1, B / (2 × max(0.001, T)))`; each family averages four traces to 20 points. Exact output is a separate 30 points. See `benchmark/metrics.py`, `burst_p95_ttft` and `pressure_p95_worst_gap`; `benchmark/validate_results.py`, `summarize`; `test_metrics.py`.

16. **What is the commit cap in practice?** The design target is at most two commits for a request in a step, below the required eight. The driver independently rejects a ninth. See `two_clocks/engine.py`, `TwoClocksEngine.step`, and `benchmark/replay.py`, `run_replay`; `max_commits_per_request_per_step` and `test_replay_driver.py`.

17. **Why use an eight-row batch when fewer requests decode?** Fixed width keeps shapes and calibration stable. Idle rows cost little because decode is mainly weight-read-bound. See `two_clocks/kv_pool.py`, `build_decode_inputs`; `decode_batch_rows_hist` and `test_kv_pool.py`.

18. **How does aging prevent starvation?** Every 300 ms reduces priority by one remaining chunk. At 1,800 ms, even the maximum six-chunk request outranks a fresh request. See `two_clocks/scheduler.py`, `PrefillScheduler.pick`; prefill trace order and `test_scheduler.py`'s aging bound.

19. **Are the advertised speedups measured?** No. Section I labels them as simulation predictions. We only call them measured after three T4 trials pass exactness and guard validation. See `doc/DESIGN.md` section I and `benchmark/validate_results.py`; `results/practice.json`, exact fractions, medians and guard status are the evidence.

# Questions to ask yourself

- **Is epsilon safe beyond the calibration distribution?** Not by measurement alone. The design assumes exchangeable deviations. Use held-out checks and paranoid runs; choose exact decode if the assumption fails. Evidence: `delta1_max`, `flips_outside_band`, and `benchmark/calibrate_margin.py`.
- **Can tier-3 rebuilds hurt stream gaps?** Yes. Each rebuild adds forwards. Sticky exact mode bounds repeated rebuild cost, but latency can still worsen. Watch `guard_tier3_total`, `guard_tier3_forwards` and `step_wall_ms` in `two_clocks/telemetry.py`.
- **Does the aging formula fit every arrival pattern?** It bounds prefill selection under the stated six-chunk prompt limit, but admission is FIFO and slots can stay occupied until output completion. Test more than eight queued requests with `test_scheduler.py` and `test_stress.py`; inspect `max_queue_len` and TTFT.
- **Is the 90-second deadline proven for every valid trace?** No. The design has estimates and a timeout test, not a formal runtime bound. Run largest-envelope synthetic traces; check `ReplayTimeout`, `step_wall_ms` and total replay time in `benchmark/replay.py`.
- **Are the speedups established on a T4?** Not in Milestone 1. The public-trace figures are simulations. Do not report them as measurements. Run calibration, three trials and validation on a T4; cite `results/practice.json`, `fallback_rate`, prefix counters and the metric summary.

20. **How do you prove the baseline and oracle agree before reading timing results?** `benchmark/run_practice.py` builds per-request references with `oracle_generate` before replay and reports `exact_fraction` from the full token lists. `tests/test_baseline.py` compares baseline outputs with the oracle, and `tests/test_oracle.py` checks the oracle chunk path. I accept a timing only when `exact_fraction` is `1.000`; the CPU smoke reports `exact=1.000` for all six workload/variant rows. CPU-only, T4 not verified.

21. **How do you reproduce the Pressure trigger and delayed releases?** `benchmark/replay.py`, `run_replay`, records one callback timestamp and assigns it to `trigger_ms` on the earliest steady fourth commit; delayed requests release at `trigger_ms + offset`. `tests/test_replay_driver.py::test_pressure_trigger_and_delayed_releases` checks both the exact timestamp and a fractional offset. `tests/test_envelope.py::test_pressure_trigger_and_release_order` checks the same rule across the fixture. CPU-only, T4 not verified.
