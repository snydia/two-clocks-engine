# Design: exact batched-decode engine for Two Clocks

This document is the design of record for the Track 2 submission. It covers the
inference engine, the exactness argument, the scheduling rules, the ablation,
the measurement plan and the file interfaces for Milestones 2 to 5.

Read it in this order:

| Topic | Section |
| --- | --- |
| One full step | A.1, A.2 |
| Step quantum | A.3 |
| Cache ownership | A.4 |
| Exactness | B.1 to B.2 |
| Margin guard | B.3 to B.7 |
| Batched decode | C.1 |
| Chunked prefill and SRPF | C.2 |
| Prefix reuse | C.3 |
| Ablation | C.4 |
| Speculative decoding | C.5 |
| Telemetry | D |
| Trade-offs | E |
| Interfaces | F |
| Measurement plan | G |
| Risks | H |
| Expected numbers | I |
| Open decisions | Open decisions |

Scope: one NVIDIA T4 GPU, one Qwen2.5-1.5B target model in FP16, at most eight
active requests, and a 90 s replay deadline. Out of scope: multi-GPU, tensor
parallelism, quantisation, and any change to the model weights.

### As built: Milestones 2 and 3

Milestone 2 is implemented and tested on CPU. `two_clocks/baseline.py` provides
the target-only FIFO baseline. `two_clocks/oracle.py` provides the
single-request oracle. `two_clocks/greedy.py` implements the lowest-ID tie-break.
`two_clocks/exact_call.py` provides the shared forward and chunked-prefill
helpers. `benchmark/replay.py` provides the shared replay driver, and
`benchmark/metrics.py` provides the metrics. `benchmark/synthetic.py` creates
synthetic and public-shaped traces. `benchmark/run_practice.py` runs the
practice experiment. CPU fixtures and tests live in `tests/` and
`tests/helpers/`.

Milestones 3 and 4 are implemented. The module map and verification records
below distinguish CPU-only evidence from participant-run T4 evidence.
Milestone 5's guard, scheduler and compact-batch changes are implemented.
Milestone 6 adds early sticky demotion and a replay cap; its expected pressure
gap reduction is a hypothesis until the participant reruns on T4.

The report file `report.pdf` is hand-typed by the participant and is not part of
this document.

### As built: Milestone 3

The optimized path now uses `two_clocks/config.py` (`EngineConfig`, frozen;
`TWO_CLOCKS_ABLATE` applies only to ablation), `telemetry.py`, `kv_pool.py`,
`prefix_cache.py`, `scheduler.py`, `guard.py`, and `engine.py`. The pool owns
batched decode KV; `ReqState` owns its prefill cache until prefill finishes;
`PrefixTrie` owns only reusable prompt-chunk KV; tier-2/tier-3 caches are
temporary `DynamicCache` objects, and sticky exact requests own `exact_cache`.
`submission.py` is a thin adapter, and `benchmark/run_practice.py` routes
optimized and ablation to `make_engine`.

### As built: Milestone 4

The M4 user-facing tools are implemented:

- `benchmark/validate_results.py` independently checks the practice JSON and
  can print the metrics summary. It enforces the exact schema (including three
  trials per variant), plain integer token IDs and finite/nondecreasing
  timestamps; exactness against the baseline and, when `--oracle` is supplied,
  the separately written oracle; the 90 s replay deadline; and the 125% guards
  (Burst makespan; Pressure makespan and p95 TTFT). `--require-t4` additionally
  enforces the pinned T4/PyTorch/Transformers/target environment. With
  `environment.gpu == "cpu"`, the smoke document still has to pass schema,
  deadline and exactness checks, but latency guards are intentionally skipped,
  guard status is printed as not applicable, and no score is reported: this is
  a CPU correctness/schema smoke, not a T4 measurement.
- `benchmark/live_check.py` runs the public-derived burst and pressure parts
  once each, after warmup, checks every output against the oracle, and prints
  per-request timestamps/metrics, the commit timeline and telemetry. The
  compatibility alias is `benchmark/mini_trace.py`.
- `benchmark/run_colab_all.py` is the ordered Colab runner; its compatibility
  alias is `benchmark/t4_experiment.py`. The default pipeline has these 11
  ordered steps: (1) check CUDA, T4 name and pinned package versions; (2)
  prepare public tokenized inputs; (3) probe row invariance; (4) calibrate the
  margin table; (5) run the three-variant practice experiment while exporting
  oracle tokens; (6) independently validate the result against inputs and
  oracle; (7) run the `prefix_cache` extra ablation; (8) run the
  `prefill_policy` extra ablation; (9) run the optimized live mini-trace;
  (10) aggregate extra ablations; (11) print the Markdown metrics/score
  summary. Probe and calibration can be explicitly skipped; optional setup is
  prepended with `--install`. `--dry-run` only previews the ordered actions.
  The calibration step takes `--calibration-min-positions` (default 20000) and
  `--calibration-max-seconds` (default 1800) and forwards them as
  `--min-positions` and `--max-seconds`; it prints a start banner, throttled
  progress lines (`positions`, `elapsed`, `rate`, `eta`) and a final summary,
  and records `params.elapsed_s` and `params.truncated`.

The file interfaces are in F.2. The command sequence shown to participants in
the README is `python -m benchmark.run_colab_all --all` for the full pipeline,
`python benchmark/run_practice.py --out results/practice.json` for a measured
practice run on its own, and
`python benchmark/validate_results.py results/practice.json --require-t4 --summary`
for standalone strict validation. `run_practice.py --oracle-out PATH` writes
the independently generated reference token mapping used by the runner's
validator. The engine retains ownership of its per-replay pool, request state,
and prefix trie; the validator and pipeline do not own or reuse engine caches.
Correctness evidence is independent of timings: full token lists are compared
to the baseline and oracle, while the live check recomputes expected tokens
using the oracle for each selected request. The live-check telemetry snapshot
includes `fallback_rate`, `guard_tier3_total`, `prefix_saved_tokens`,
`prefix_hit_chunks`, `decode_batch_rows_hist`, and
`prefill_chunk_tokens_hist`.

M4 trade-offs: the end-to-end Python runner is chosen over manual notebook
steps or a shell-script orchestrator, because it names/stops at the failing
step and keeps the sequence inspectable in `--dry-run`; a manual sequence is
easy to reorder, while shell orchestration would duplicate Python argument,
path and summary logic. The validator re-derives metrics and checks from JSON
instead of trusting runner output, and uses explicit Python checks rather than
a schema-library dependency: trusting the runner couples producer and checker,
while a schema library would add a dependency and still would not implement
baseline/oracle parity, deadline and scoring guards. These alternatives are
also recorded as ADRs in `doc/interview_prep.md`.

### As built: Milestone 5

M5 changes the optimized decode and guard path in `two_clocks/engine.py`,
`guard.py`, `config.py`, `scheduler.py`, and `kv_pool.py`, and makes margin
calibration choose a safety factor from the ladder in
`benchmark/calibrate_margin.py`. The default calibration start is `1.15`,
then `1.5`, `2.0`, and `4.0`; for a bucket the epsilon is
`max(EPS_FLOOR, 2 * safety * delta_max)`. At the first rung this is
`2.3 * delta_max`, still greater than the `2 * delta_max` flip bound. The
calibrator advances when held-out split B has a flip outside the band or a
heavy tail, and selects the first rung with zero such flips and no retry.
`--safety-factor` pins a different starting rung/value but does not suppress
that climb. The written calibration JSON records `safety_factor`,
`safety_ladder`, and `checks.flips_outside_band_B`.

At the M5 implementation point, the configured sticky threshold was three;
Milestone 6 supersedes that setting with a one-rebuild default. Each `step` now
commits in three ordered passes: (1) all tier-1-safe rows in slot order; (2)
all tier-2 accepted rows in slot order; (3) only then tier-3 rebuild rows. Thus
no ready tier-1 or tier-2 token waits behind a tier-3 rebuild. Prefill is
isolated on any step with a tier-3 rebuild and on steps with at least two
tier-2 forwards. The existing one-skip anti-starvation rescue permits a busy
prefill chunk after one skipped step when no tier-3 rebuild occurred; a rebuild
step itself remains isolated.

Compact active batching is enabled by default: the model batch width `B` is
the number of live batched decode rows (below the maximum 8). The per-row
`slot_rows` map in `SlotBatchCache` keeps compact batch rows tied to their
owning `KVPool` slots; `write_cols`, `position_ids`, `kv_len` slicing and
logit-row references follow compact batch order, while writes scatter back to
the mapped pool slots. Exactness remains guarded by the same margin decision
and tier-2/tier-3 oracle-shaped paths; batching changes shape, not commit
authority. `decode_rows` records live rows and can be compared to the former
padded width of 8.

M5's measured T4 diagnosis is recorded separately below. The M5 change itself
has **not** been measured on T4: the requested 12-step rerun is pending, and
reducing the pressure tail gap is a hypothesis, not a result.

Implementation details that differ from a simple per-row guard walkthrough:

- Decode makes one forward per step with compact width equal to the live-row
  count by default (`B = live rows`, maximum 8). A live row writes column
  `P + c - 1`, has `valid_len = P + c`, and masks columns at or beyond that
  length. Compact batch row to pool-slot ownership is explicit in
  `slot_rows`; fixed-width mode retains idle rows that write `SCRATCH_COL = 832`
  and attend only column 0. Commits run in three passes: tier 1, accepted tier
  2, then tier 3.
- Tier 1 accepts the batch when `m1 >= eps1(d)`. Tier 2 reconstructs a
  `DynamicCache` from pool columns `0..Lc-1`, overwrites `Lc`, and is exact at
  `d == 0`: the prefix cache is oracle-exact, and the B=1 call sees the same
  cache, token and call shape as the oracle, so its argmax is exact and
  `exact_len` advances to `Lc+1`. For `d > 0`, tier 2 is accepted only when
  `m2 >= eps2(d)`; otherwise tier 3 rebuilds from `exact_len` through `Lc` in
  `d+1` teacher-forced calls. Under M6 defaults, the first tier-3 rebuild moves
  the request to sticky exact; custom configurations can set another threshold.
- Prefill calls `prefill_budget(n_decoders, fallback_ran, skipped_last,
  tier3_ran, tier2_count)`; `n_decoders` is counted from requests still in
  `Phase.DECODE` after decode passes. Any tier-3 rebuild or at least two tier-2
  forwards isolates prefill. A one-skip anti-starvation rescue permits a busy
  chunk after one skipped step only when no tier-3 rebuild ran. SRPF priority
  is `remaining_chunks - age_ms/300`.
- Every trie chunk node stores the argmax after that chunk as `first_token`.
  Consequently an interior matching boundary can serve a full hit and emit
  that boundary's next token without rerunning the final chunk. Trie keys
  remain exact chunk tuples and reuse remains prompt-only.
- Step JSONL records are buffered and flushed only after the last admitted
  request finishes and the queue is empty; an intermediate idle boundary in a
  replay does not flush. `telemetry_snapshot()` flushes on demand.
- `KVPool.load_from_cache` validates `0 <= length <= POOL_COLS` and that every
  layer's key and value length is at least the requested length. Invalid
  lengths raise `ValueError`; they are not silently clamped.

The implemented telemetry includes `steps_total`, `step_wall_ms`,
`decode_forwards_per_step`, `decode_batch_rows_hist`,
`prefill_chunks_per_step_hist`, `prefill_chunk_tokens_hist`,
`guard_rows_checked`, `guard_tier2_total`, `guard_tier3_total`,
`guard_tier3_forwards`, `fallback_rate`, `margin_hist_by_d`,
`exact_sticky_requests`, `flips_outside_band`, `paranoid_delta1_max_by_d`,
prefix lookup/hit/saved-token/full-hit/node/byte/eviction counters, admission,
queue and active maxima, commit totals/cap, per-request engine TTFT and maximum
gap, and decode/prefill/guard phase timings. The public-shaped burst workload
measured `prefix_hit_chunks = 8`, `prefix_saved_tokens = 1024`, and
`prefix_full_hits = 4`, with all 288 emitted tokens matching the single-request
oracle.

### As built: Milestone 6

M6 changes the guard policy defaults and pass routing in
`two_clocks/config.py`, `guard.py`, and `engine.py`. `EngineConfig` defaults to
`tier3_sticky_after=1` and `tier3_replay_cap=4`; setting the cap to `0` disables
it. `Guard.__init__` also defaults `sticky_after` to 1. The engine computes
drift distance `d` from the current logical position and `exact_len`: when the
cap is enabled and `d >= tier3_replay_cap`, pass 1 cannot commit through tier
1, and pass 2a skips tier 2 and defers the row directly to pass 2b's exact
tier-3 rebuild. Thus one stall can never replay more than the configured cap;
a row at the threshold cannot spend more steps growing its drift before
rebuilding. A cap does not weaken the exactness contract: all
replayed output still comes from the oracle-shaped exact rebuild path. For
`tier3_replay_cap=0`, the prior tier-routing policy is retained.

Workload-level cache ownership is unchanged: batched rows use their `KVPool`
slots; tier 3 reconstructs from the request's exact prefix, and a request moved
to sticky exact continues to own/use its exact cache. The cap bounds drift
accumulated within one stall, not cache capacity or total request length.
Existing telemetry exposes the effect: per-step `tier2_total` and
`tier3_total`, `guard_tier3_total`, `guard_tier3_forwards`, `guard_time_ms` /
`step_wall_ms`, and `exact_sticky_requests`. The request-level exactness
invariant is unchanged: emitted tokens remain oracle argmaxes; new tests cover
the one-rebuild default and bounded early-rebuild behavior.

The motivating participant T4 run measured the merged M5 implementation, not
M6. Exactness was `1.000` on every workload and variant. Burst p95 TTFT changed
from `7995.9` to `3393.5 ms`; Pressure p95 TTFT changed from `11607.9` to
`9669.1 ms`, and makespan from `13076.5` to `10836.6 ms`. However Pressure p95
worst gap worsened from `375.5` to `1053.8 ms`, lowering its score from `4.52`
to `3.56` of 20 and the total estimate from `54.52` to `53.56`. Calibration is
not the diagnosis: `safety_factor=1.15`, `flips_outside_band_B=0`,
`eps1=0.14–0.23`, and `eps2=0.0–0.225`; calibration was truncated at its
1800 s cap after 18,480 positions. In one 73-step optimized Pressure trace,
median step time was `112.5 ms`, p90 `221.7 ms`, and nine tier-3 rebuild steps
accounted for `3260.4 ms` guard time within a `10836.6 ms` makespan. The six
slowest steps cost `263.8–923.9 ms` of guard time each and block every row of
that step; replay cost was about `55 ms` per position (`d=17`: `923.9 ms`,
`d=8`: `351.6 ms`, `d=4`: `290.1 ms`, `d=1`: `109.9–151.9 ms`). Requests
replayed twice (`d=6`, then `d=17`) because the M5 sticky threshold was three.

The two M6 decisions follow from this trace. First, demote to sticky exact
after one rebuild (`tier3_sticky_after=1`), rather than permitting a second
expensive rebuild on a request that has already shown a stall; the expected
benefit is fewer repeated rebuilds, with the trade-off of earlier permanent
B=1 decoding. Second, force `d >= 4` to skip both the tier-1 shortcut and
tier-2 check and go straight to exact replay; the expected benefit is to
prevent a long stall growing to `d=17`, while preserving exact rebuild as the
authority. These are hypotheses, not measured effects. The predicted Pressure
p95 worst gap is roughly `330–500 ms`, **unverified until the participant
reruns on T4**. The participant has not verified M6 exactness, latency, score,
replay bounds, or any other T4 gate.

Two alternatives were rejected for each decision. For stickiness, keeping the
three-rebuild threshold leaves room for repeat stalls, while making every
request sticky at admission discards batching without rebuild evidence. For the
cap, leaving the path unbounded permits expensive `d` growth, while using a
smaller cap risks replacing moderate tier-2 checks with frequent full replays;
4 is an initial hypothesis grounded in the observed cost increase by `d=4`.

Known gaps:

- `two_clocks/margin_table.json` is still uncalibrated (`eps1 = 1.0` in all
  buckets; `eps2["0"] = 0.0`); the separate measured calibration sample below
  does not imply the checked-in table has been replaced.
- TinyQwen CPU smoke has `fallback_rate = 1.0`; its margins are about
  0.35–0.40, below the conservative epsilon. Optimized is slower than baseline
  there; this is not a T4 latency claim.
- Five CUDA-marked tests were skipped locally because this machine has no GPU.
- T4 row-invariance, the full calibration/probe gate, official practice JSON,
  and exactness/latency gates remain not verified. A participant calibration
  sample and a separate measured regression are documented below; neither
  verifies all judged shapes or replaces `benchmark/probe_row_invariance.py`.
  Calibration remains bounded by a hard time cap (default 1800 s).
- The CPU smoke path uses TinyQwen and no tokenizer or network.

### M5 T4 regression analysis and limits

Participant-run T4 observations (not the pending M5 12-step rerun): exact
fraction was `1.000` for every variant. Burst p95 TTFT changed from `8448.7`
to `4217.3 ms` (`20/20`) and makespan was `62.4%` of baseline. Pressure's
p95 worst gap changed from `400.0` to `885.8 ms` (`4.52/20`); makespan was
`91.3%` of baseline, and p95 TTFT was `11756.8 ms` versus `12589.8 ms`.
The Pressure guards passed.

The associated safety-`2.0` calibration covered `20,227` positions and reported
`flips_outside_band_B = 0`; `delta1_max` ranged `0.0625–0.1016` and
`delta2_max` ranged `0.0625–0.0977`. At safety `2.0`, `eps1` ranged
`0.25–0.406`. The live check measured `fallback_rate = 0.219` (Pressure) and
`0.304` (Burst), `guard_tier3_total = 8`, and `exact_sticky_requests = 4`.
Pressure wall time was `10.03 s` over `53` steps. These counters localize the
tail regression to tier-3 rebuild work and sticky demotion, not throughput.

The M5 implementation targeted that mechanism by ordering all accepted commits
before rebuilds, isolating prefill on expensive guard steps, using its then-
configured third-rebuild sticky threshold, and compacting the active batch.
Its effect on the measured T4 tail gap is **not measured**: the 12-step rerun
is pending. Gap reduction is a hypothesis to test against `guard_tier3_total`,
`exact_sticky_requests`, per-step `tier3_total`/`tier2_total`,
`step_wall_ms`, and the replay's pressure gap metric.

## 0. Ground facts

These facts drive the design. Quotes are exact.

| Topic | Fact |
| --- | --- |
| Adapter | `make_engine(context, variant)` returns an object with `step(arrivals, emit) -> None`. "Call `emit(request_id, token_id)` inside `step` as soon as a committed token is host-ready." |
| Commit cap | "Use at most eight commits per request per call to `step`." |
| Exactness | "The full output must match the oracle's per-position target argmax, with the lowest ID winning a tie." EOS is an ordinary token. |
| Oracle | "The oracle runs each request alone with the same chunk size and greedy argmax." |
| Baseline | "admit FIFO up to eight requests. In each step, decode one token for each already-decoding request in admission order, then process one 128-token prefill chunk for the oldest request still in prefill. Use one request per forward. Commit the first token from the final prefill chunk's logits." |
| Cadence | "Before each step, pass all due arrivals in scheduled time order. Break ties by fixture order." "Wait until the next release if no admitted or queued work remains. Stop after the step that completes every request's token budget." |
| Delivery delay | "Delivery at the next driver step includes any delay in TTFT." |
| Fresh state | "The request queue, KV state and any prefix-derived cache start empty on each call." "Prefix reuse based on inputs already seen in the current replay is allowed." |
| p95 | "nearest-rank p95 is the value at one-based index `ceil(0.95 × n)`". For n ≤ 19, p95 is the maximum. |
| Points | `20 × min(1, B / (2 × max(0.001, T)))` per trace. |
| Guards | Burst: median makespan ≤ 125% of baseline. Pressure: median p95 TTFT and median makespan each ≤ 125% of baseline. All requests exact in all 3 optimized runs. |
| Warmup | "two requests at time zero. The first has 32 copies of token ID 17 and the second has 160 copies of token ID 21. Both emit three tokens." |
| Peak memory | "Reset `torch.cuda.reset_peak_memory_stats()` after warmup and before timing each fresh replay, then read `torch.cuda.max_memory_allocated() / 2**20` after the replay." |
| Deadline | "90 seconds from replay start, including release waits and processing". |
| Live check | "The fixed mini-trace uses four short burst requests and four steady streams followed by two long prompts." The exact composition is not published. |

Model facts (pinned `Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`):

- 28 layers, hidden 1536, 12 query heads, 2 KV heads, head_dim 128, intermediate 8960, vocab 151936.
- `tie_word_embeddings` true, EOS 151643, `rope_theta` 1e6, no sliding window.
- About 1.54B parameters, about 3.09 GB in FP16. KV costs 28,672 bytes per token.

transformers 5.15.1 facts (wheel inspected):

- `Qwen2Model.forward` accepts `attention_mask` as a dict `{"full_attention": mask}` and uses it directly. This skips mask creation.
- With `position_ids=None`, positions come from `past_key_values.get_seq_length()`.
- SDPA uses `enable_gqa=True` only when the mask is None. With a mask, it calls `repeat_kv`. `is_causal = q_len > 1 and mask is None`.
- With no mask argument, the first prefill chunk runs with `is_causal`, later chunks get a bool mask, and decode (q_len 1) gets no mask.
- `DynamicLayer.update` uses `torch.cat`. The result is contiguous.
- The LM head returns FP16 logits. `logits_to_keep=0` keeps all rows.
- `from_pretrained` takes `dtype=`.
- Passing `position_ids` can start packed-sequence detection. Exact B=1 calls pass neither `position_ids` nor `attention_mask`.

Public trace facts (tokenizer checked):

- Each topic base prompt is 166 tokens. Different topics share only 16 tokens.
- Burst: b8 = b0, b9 is a prefix of b1, b10 = b2, b11 is a prefix of b3. All four queued requests are full prompt hits. This saves 8 of 30 chunks (1024 of 3840 tokens).
- Pressure: each long pair shares its first chunk with one steady stream. This saves 4 of 52 chunks. There are no full hits.

---

## A. Architecture: one full step

### A.1 State owned by one engine object

`Engine.__init__` (called by `make_engine`) creates all of this state fresh:

| Object | Content |
| --- | --- |
| `queue` | FIFO `deque[ReqState]` of arrived, not yet admitted requests. |
| `slots` | 8 entries; each is `None` or a `ReqState`. Compact decode row indices map to slots through `slot_rows`. |
| `pool` | `KVPool`: one FP16 tensor `[28, 2, 8, 2, 833, 128]` (layers, K/V, slot, KV head, column, head dim), zero-filled, about 191 MB. Column 832 is the scratch column. |
| `trie` | `PrefixTrie`, empty. |
| `telemetry` | `Telemetry`, all counters at zero. |
| `margins` | the epsilon table, loaded from `two_clocks/margin_table.json` (read-only data). |

`ReqState` fields: `rid`, `prompt` (tuple of ints), `P` (prompt length), `n_out`, `t_seen_ms` (engine clock at ingest), `phase` (`QUEUED`, `PREFILL`, `DECODE`, `DONE`), `slot`, `prefill_cache` (HF `DynamicCache` during prefill), `next_chunk`, `n_chunks = ceil(P/128)`, `trie_node`, `committed` (list of ints), `last_token`, `exact_len`, `tier3_count`, `exact_mode` (bool), `exact_cache` (`DynamicCache` or None).

### A.2 Numbered walkthrough of one `step(arrivals, emit)` call

1. **Ingest.** Read `t = perf_counter()`. Validate each arrival: `request_id` is a new str; `prompt_ids` has 1 to 768 ints in `[0, vocab)`; `output_tokens` is 1 to 64. On a bad request, raise `ValueError` (the engine must not emit a wrong stream). Append to `queue` in the given order. Set `t_seen_ms`.
2. **Admission.** While a slot is free and `queue` is not empty, pop the queue head (FIFO). Assign the lowest free slot. Look up the prompt in the trie (A.4, C.3).
   - Full hit (every chunk, including the final chunk, matches): copy the matched KV into the slot columns `0..P-1`. Take the stored first token of the final node. Put it in the emit list of this step. Set `phase = DECODE`, `exact_len = P`. In exact mode (ablation), build `exact_cache` from the nodes instead of the pool slot. With `first_token_reuse = False`, treat the final node as a miss and recompute the final chunk.
   - Partial or no hit: build `prefill_cache` from the matched nodes. Set `next_chunk` to the first unmatched chunk. Set `phase = PREFILL`.
3. **Emit admission tokens.** Read the first tokens of full hits with one `tolist()` call. Emit each one at once. A request with `n_out == 1` becomes `DONE` and frees its slot.
4. **Decode forward (one).** Let `D` = decoding requests that are not in exact mode. If `batched_decode` is on and `D` is not empty, run one forward through `SlotBatchCache` (C.1). By default its width is the number of live rows; the per-row pool-slot map preserves ownership.
5. **Argmax and tie-break.** On the GPU, compute for each row: `top1` id with the lowest-id rule, `v1`, `v2` and the margin `m1 = float32(v1) - float32(v2)` (B.4). Copy `[B]` ids and `[B]` margins to the host in one transfer.
6. **Three-pass commit and emit.** Pass one commits/emits every tier-1 row with `m1 >= eps_tier1(d)` in slot order. Pass two resolves all remaining rows through tier 2 and commits accepted rows in slot order. Pass three runs tier-3 rebuilds only for rows rejected by tier 2. Thus neither a ready tier-1 nor tier-2 token waits behind a rebuild.
7. **Exact-mode decoders.** For each request in exact mode (ablation, or sticky exact), run one B=1 `oracle_forward` on its `exact_cache` and emit at once.
8. **Prefill budget.** Compute `K = prefill_budget(n_decoders, fallback_ran, skipped_last, tier3_ran, tier2_count)`, where `n_decoders` counts requests still in `Phase.DECODE` after decode passes. A tier-3 rebuild or two-or-more tier-2 forwards isolates prefill; a one-skip anti-starvation rescue permits a busy chunk after one skipped step only when no tier-3 rebuild ran. Run up to `K` chunks, selecting with SRPF and aging (C.2), then lazily re-matching the trie. Each chunk uses one oracle-shaped forward.
9. **State advance.** For each commit: append the token, set `last_token`; when `len(committed) == n_out`, set `DONE`, free the slot and unpin trie nodes. Update telemetry.
10. **Return.** Return `None`. The driver delivers new arrivals at the next call.

Commit cap: a request commits at most 2 tokens in one step (one at admission or prefill end, one at decode). This is below the cap of 8. The engine asserts `commits_this_step[rid] <= 8`.

### A.3 Step quantum (how much work one `step` does)

Policy: one bounded scheduler iteration per call. Here "decoders" means requests in `DECODE` phase, in batched rows or in exact mode.

- If decoders exist: one batched decode forward, plus guard fallbacks; normally `K = 1` prefill chunk.
- If any tier-3 rebuild ran, or at least two tier-2 forwards ran, `K = 0` to isolate expensive guard work. The one-skip anti-starvation rescue forces the next eligible busy step to run a chunk, but never overrides a tier-3 rebuild step. This keeps rebuild steps free of prefill while preventing repeated tier-2 suppression from starving prefill.
- If no decoders exist: `K_idle = 2` chunks with an early stop when any prefill completes, or when the step time passes `Q = 120 ms`.
- If no work exists: return at once. The driver waits for the next release.

Justification from the documents:

- "Delivery at the next driver step includes any delay in TTFT." Long steps add delay to every new arrival. Short steps let the driver deliver arrivals and the Pressure trigger fast.
- "Stop after the step that completes every request's token budget" and "Wait until the next release if no admitted or queued work remains" show that the driver calls `step` in a tight loop. The cost of a return is a few microseconds, so short steps cost almost nothing.
- Decode commits run before prefill. A stream that is waiting gets a tier-1 or tier-2 token before any tier-3 rebuild, and rebuild steps run without prefill.
- The baseline also does one decode round and one chunk per step. The same quantum makes the comparison fair.

Rejected alternatives: see trade-off table E.6.

### A.4 Cache ownership

| Phase | Owner | Layout |
| --- | --- | --- |
| Prefill | the request (`ReqState.prefill_cache`, HF `DynamicCache`) | contiguous, grows by `torch.cat`, same as the oracle |
| Trie nodes | `PrefixTrie` | one tensor per node `[28, 2, 2, len, 128]` FP16 |
| Batched decode | `KVPool` slot; compact decode rows map through `slot_rows` | columns `0..len-1` valid, right padding |
| Exact B=1 paths | a temporary `DynamicCache` built from pool slices (tier 2, tier 3) or the request (`exact_cache`, exact mode) | contiguous |

Rules:

1. At prefill end, the engine copies `prefill_cache` layer KV into `pool[l, 0|1, slot, :, 0:P, :]`, then drops `prefill_cache`. In exact mode, the engine keeps it as `exact_cache` and does not need the pool.
2. Position ids in decode: row `b` uses `P_b + c_b - 1`, the column where the new KV goes. Exact B=1 calls pass no position ids; HF computes them from the cache length, as the oracle does.
3. Attention mask in decode: bool `[B, 1, 1, Lb]`, True where `col < len_b` and `len_b = P_b + c_b` (after the write). `B` is live-row count in compact mode (default), otherwise 8; `Lb = max_b len_b` exactly, with no bucketing. Fixed-width idle rows attend only column 0 and write to scratch column 832. Exact B=1 calls pass no mask.
4. Release: when a request is `DONE`, the slot becomes free. Stale finite values stay in the pool. A new owner overwrites columns `0..P-1` before use, and the mask hides the other columns. Zero-fill at creation makes sure that no column holds NaN or Inf, so masked columns cannot poison SDPA.
5. Trie nodes keep only prompt chunk KV. Decode KV is never shared, because it may hold drift.
6. Fresh state: `make_engine` builds a new `Engine`. The pool, trie, queue, slots and telemetry are instance fields. `two_clocks/` has no module-level mutable state. `tests/test_fresh_state.py` proves this: two engines in one process give identical outputs and counters for the same trace, and the second engine starts with zero trie nodes.
7. Memory release between trials is the driver's job: `del engine; gc.collect(); torch.cuda.empty_cache()` outside the timed region.

---

## B. Exactness first

### B.1 Assumption A1: the oracle call shape

The documents do not publish oracle code. The plan uses one shared function for the oracle, the baseline and every exact path of the engine:

```python
@torch.inference_mode()
def oracle_forward(model, input_ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
    # input_ids: [1, c] int64 on the model device, 1 <= c <= 128
    out = model(input_ids=input_ids, past_key_values=cache, use_cache=True,
                logits_to_keep=ORACLE_LOGITS_TO_KEEP)   # constant, default 0 (all rows)
    return out.logits[0]                                 # [c or 1, V] FP16
```

- Prefill: chunks of 128 tokens from the prompt start; the last chunk holds `P - 128*(n_chunks-1)` tokens.
- First token: lowest-id argmax of the last logits row of the final chunk.
- Decode: one token per call (`c = 1`).
- No `attention_mask`, no `position_ids`, `attn_implementation` as loaded by the judge (SDPA).
- Never change global flags: `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction`, SDPA backend switches, `torch.backends.cudnn.*`, `set_float32_matmul_precision`.

`ORACLE_LOGITS_TO_KEEP` lives in `constants.py`. The value 0 matches a literal "run the model on the chunk" loop. The value 1 matches HF `generate`. The LM head GEMM with M=128 and M=1 can differ in the last bits. Decision rule: when the official Qwen canary arrives, run both values on its input; keep the value that reproduces the 4 reference ids. If both reproduce it, keep 0. `probe_row_invariance.py` also reports whether the two values give bitwise-equal last rows on the T4. If they are equal, the question is moot.

### B.2 Which operations can diverge and which cannot

Two runs give bitwise-equal results when they launch the same kernels with the same shapes and the same input bits on the same GPU model and SM count, in one stream. cuBLAS and PyTorch reductions are deterministic under these conditions. The engine does not use atomics-based kernels.

| Operation | Divergence between batched decode (B=live rows, up to 8) and oracle decode (B=1) | Reason |
| --- | --- | --- |
| Embedding gather | Cannot diverge | pure copy |
| Elementwise ops (SiLU, mul, residual add, casts) | Cannot diverge | per-element, no reduction |
| RoPE | Cannot diverge | per-element; the cos/sin product has K=1 |
| Argmax on identical logits | Cannot diverge | deterministic with the lowest-id rule (B.4) |
| Linear GEMMs (q, k, v, o, gate, up, down, lm_head) | Can diverge | M changes from 1 to the number of live rows; cuBLAS picks a different kernel or split-K, so the sum order changes |
| RMSNorm | Can diverge | the PyTorch reduction config depends on the number of rows |
| SDPA | Can diverge | B=1 decode: no mask, `enable_gqa=True`; batched: bool mask and `repeat_kv`; the backend and tile split can change with `Lb` |
| Decode KV written by a batched forward | Can diverge (drift) | it is the output of the GEMMs above; later positions read it |

Prefill is exact by construction:

- Rule P1: every prefill forward holds one request and one chunk that starts at a multiple of 128 from the prompt start.
- Rule P2: the cache before chunk `i` holds exactly the oracle KV of chunks `0..i-1`. It is either computed by P1 forwards or copied bit-for-bit from trie nodes that P1 forwards produced for the same tokens.
- Then each prefill call has the same input bits, the same shapes and the same HF mask path (first chunk `is_causal`, later chunks bool mask from `create_causal_mask`) as the oracle. Its KV and logits are bitwise equal. By induction, the full prompt KV and the first token are exact.
- Prefill never pads and never batches requests. So "prefill padding divergence" cannot happen.

Only decode logits and decode KV go through batched shapes. The margin guard covers them.

### B.3 Margin-Guarded Exactness (three tiers)

Definitions for a decoding request after `c` commits:

- `Lc = P + c - 1`: cache length before this decode; the decode input is `last_token` at position `Lc`.
- `exact_len`: number of leading cache positions known to equal the oracle KV bitwise. After prefill, `exact_len = P`.
- `d = Lc - exact_len`: number of drifted KV positions read by this decode. Right after prefill, `d = 0`.

The literal guard ("if top1 - top2 < epsilon, recompute that single request at B=1 with identical sequence and position") is exact only when `d = 0`. If earlier batched steps wrote drifted KV, a B=1 recompute reads that drift and is not oracle-shaped. So the guard has three tiers:

1. **Tier 1 (batched).** Commit the batched argmax if `m1 >= eps1(d)`. The batched forward has written KV at column `Lc`; `exact_len` does not change, so `d` grows by 1 next step.
2. **Tier 2 (B=1 on current KV).** Build a contiguous `DynamicCache` from pool columns `0..Lc-1` of the row (`cache.update` per layer). Run `oracle_forward` on `last_token`. Overwrite pool column `Lc` with the new KV. Compute `m2`.
   - If `d == 0`: this call is oracle-shaped on exact KV. Its argmax is exact. Commit it. Set `exact_len = Lc + 1`.
   - If `d > 0`: commit if `m2 >= eps2(d)`. Else go to tier 3.
3. **Tier 3 (exact rebuild).** Build a `DynamicCache` from pool columns `0..exact_len-1`. Run teacher-forced B=1 `oracle_forward` calls, one per position, over the committed tokens at positions `exact_len..Lc` (`d + 1` forwards). Write each new KV into the pool. The last call gives exact logits; commit its argmax. Set `exact_len = Lc + 1`. Increment `tier3_count`.
   - The committed tokens are oracle tokens (the guard holds by induction), so each teacher-forced call equals the oracle decode call bitwise.
   - After 3 tier-3 rebuilds, the request enters sticky exact mode: it keeps the rebuilt `DynamicCache` as `exact_cache`, leaves the batched rows, and runs B=1 `oracle_forward` each step (like the ablation). Each position is rebuilt at most once, so the cost per request is bounded by `3 * 64` extra forwards before sticky mode.
   - Tier 3 runs inline in the current step (open decision O4).

Paranoid mode (`TWO_CLOCKS_PARANOID=1`):

- Every row goes to tier 2 after the batched forward, so `d` stays 0 and every commit is exact.
- The engine logs `m1`, `Δ1 = max_v |batched_v - exact_v|` (float32) and whether the batched argmax differs from the exact argmax ("flip").
- The counter `flips_outside_band` counts flips with `m1 >= eps1(0)`. It must stay 0. A non-zero value proves that epsilon is too small.

### B.4 Tie-break rule in code

```python
def argmax_lowest(logits: torch.Tensor) -> torch.Tensor:          # [..., V] -> [...] int64
    vmax = logits.max(dim=-1, keepdim=True).values
    ar = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(logits == vmax, ar, logits.shape[-1]).amin(dim=-1)

def top1_margin(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ids = argmax_lowest(logits)
    v1 = logits.gather(-1, ids[..., None]).float()
    masked = logits.float().scatter(-1, ids[..., None], float("-inf"))
    v2 = masked.max(dim=-1, keepdim=True).values
    m = (v1 - v2)[..., 0]
    m = torch.where(torch.isnan(m), torch.full_like(m, float("-inf")), m)
    return ids, m
```

- The lowest id wins any tie, including an artificial tie made by the batched forward: such a tie has `m1 = 0 < eps`, so tier 2 or 3 decides it.
- `torch.argmax` is not used, because its tie order is not documented for CUDA.
- NaN in batched logits gives `m1 = -inf`, which forces a fallback. NaN in exact logits raises `FloatingPointError`.

### B.5 Epsilon: rule, initial value and calibration

Flip bound. Let `o` be the oracle logits and `b` the batched logits, with `|b_v - o_v| <= δ` for every `v`. If the batched argmax `j` differs from the oracle argmax `i`, then `b_j >= b_i`, so `m1 <= b_j - b_i <= (o_j + δ) - (o_i - δ) <= 2δ`. So `m1 > 2δ` proves no flip.

Rule: `eps(d) = max(1/32, 2 * S * Δmax(d))`. Calibration starts at `S = 1.15`, giving `2.3 * Δmax(d)`, which remains above the proven `2 * Δmax(d)` flip bound; it climbs the ladder `1.15 -> 1.5 -> 2.0 -> 4.0` if held-out split B has an out-of-band flip or heavy tail. Buckets of `d`: `0`, `1-8`, `9-16`, `17-32`, `33-64`.

Initial table before calibration (`calibrated: false`): `eps1 = 1.0` for every bucket; `eps2["0"] = 0.0` (tier 2 at `d = 0` is exact); `eps2 = 1.0` for other buckets.

`two_clocks/margin_table.json` shape:

```json
{
  "version": 1,
  "calibrated": false,
  "source": "initial-conservative",
  "eps_floor": 0.03125,
  "safety_factor": 2.0,
  "buckets": [[0, 0], [1, 8], [9, 16], [17, 32], [33, 64]],
  "eps1": {"0": 1.0, "1-8": 1.0, "9-16": 1.0, "17-32": 1.0, "33-64": 1.0},
  "eps2": {"0": 0.0, "1-8": 1.0, "9-16": 1.0, "17-32": 1.0, "33-64": 1.0},
  "delta1_max": {}, "delta2_max": {}, "n_positions": 0,
  "gpu": null, "torch": null, "transformers": null
}
```

Calibration procedure on the T4 (`benchmark/calibrate_margin.py`):

1. Inputs: both public traces plus synthetic traces from `benchmark/synthetic.py` (seeds 0 to 199; random lengths 1 to 768, outputs 1 to 64, repeated and near-matching prompts). Target at least 20,000 decode positions.
2. For each request, run the oracle and store per-position FP16 logits on the CPU.
3. Run the engine in teacher-forced calibration mode: the replay schedule is real, but each row commits the oracle token, so the KV drift is the same as in normal tier-1 runs.
4. At each decode position, record: `d`, `m1`, `Δ1(d)` (batched vs oracle, L-infinity over the vocabulary, float32), and `Δ2(d)` (tier-2 B=1 on current KV vs oracle, computed without write-back).
5. Split positions 50/50 by request hash. On half A, compute `Δmax_A(d)` per bucket and the epsilon for the current rung. On held-out half B, check zero flips with `m1 >= eps1(d)` and `Δmax_B(d) <= eps/2`.
6. Try the safety ladder `1.15 -> 1.5 -> 2.0 -> 4.0`; advance while B has an out-of-band flip or the B tail is heavy (`Δmax_B(d) > 1.5 * Δmax_A(d)` for any bucket). Select the first rung with zero B flips and no retry; the report records every rung, its `eps1`, flip count and retry result.
7. Write the table with `calibrated: true`, the sample count, and the environment strings.
8. Run the public traces in paranoid mode. `flips_outside_band` must be 0.

If calibration shows the guard cannot be safe (half B still fails at `S = 4`, or `Δ` grows without bound with `d`, or the fallback rate at the calibrated epsilon is above 30%), use Plan B (B.6). Exactness outranks latency.

### B.6 Decision gate G1 (start of M3 on the T4) and Plan B

`benchmark/probe_row_invariance.py` checks bitwise row invariance on the T4 for each linear shape (M = 1 vs M = 8), RMSNorm, SDPA (B=1 no mask vs B=8 bool mask, for `Lb` in {129, 300, 768, 832}) and RoPE. It records the SDPA backend chosen.

Projected tier-3 events per Pressure trace `E3` = (tier-3 rate per decode position from calibration) × (decode positions per trace, about 344 for public Pressure):

| E3 | Action |
| --- | --- |
| ≤ 0.1 | Proceed with the design. |
| 0.1 to 0.5 | Proceed. Evaluate the lean exact forward. |
| > 0.5 | Plan B: run the non-invariant op classes per row in the lean exact forward, then measure again. If E3 stays above 0.5, the judged optimized path uses exact decode (ablation decode) and keeps SRPF and prefix reuse. |

Lean exact forward (stretch goal or Plan B): a re-implementation of the Qwen2 forward with the same ATen op sequence as HF, reusing HF `create_causal_mask` for later chunks. It must pass a bitwise logits test against HF on the T4 and on a CPU TinyQwen model. Adopt it only if the measured regime is CPU-bound (F1 minus GPU time above 8 ms) or a public ratio is below 2.3x.

### B.7 Guard failure probability

- Assumption: the per-position deviation `Δ1` in judged runs is exchangeable with the calibration samples (same GPU model, same kernels, same shapes, similar prompts).
- Measured quantity: `Δmax` over `N` calibration positions per bucket.
- Bound: under exchangeability, `P(Δ_new > Δmax_N) <= 1/(N+1)`. For the selected factor `S`, an unseen deviation exceeds the empirical epsilon half-band when `Δ_new > S * Δmax`; a flip also requires an oracle margin inside the band. At `S=1.15`, this is an empirical held-out safety check, not a distribution-free guarantee for unobserved tails. The B-side zero-flip gate remains mandatory.
- The participant's `20,227`-position run recorded `flips_outside_band_B = 0`; this supports that sample only. It does not establish probability for hidden shapes or remove the need for exact tier-2/tier-3 checks.
- Proof that the guard does not do all the work: `fallback_rate = guard_tier2_total / guard_rows_checked`. The report shows the fraction of decode tokens committed straight from the batched forward (`1 - fallback_rate`). Target: below 10% with the initial table and below 3% after calibration. The value is a measurement, not a promise.

---

## C. Mechanisms

### C.1 Batched decode

Rule: each step runs at most one batched decode forward. By default its width `B` equals the number of requests in `DECODE` phase that are not in exact mode; fixed-width mode may retain all 8 pool slots. In compact mode, `slot_rows[batch_row]` maps each batch row back to its `KVPool` slot.

Inputs of the forward:

| Input | Shape | Value |
| --- | --- | --- |
| `input_ids` | `[B, 1]` int64 | `last_token` for each live row; fixed-width idle rows use 0 |
| `position_ids` | `[B, 1]` int64 | `P_b + c_b - 1` for live rows; fixed-width idle rows use 0 |
| `attention_mask` | dict `{"full_attention": mask}`, mask `[B, 1, 1, Lb]` bool | True where `col < P_b + c_b`; fixed-width idle rows: True only at column 0 |
| `past_key_values` | `SlotBatchCache` | each batch row writes its `P_b + c_b - 1` column into its mapped pool slot; fixed-width idle rows write column 832 |
| `logits_to_keep` | int | 0 (q_len is 1) |

`SlotBatchCache(Cache)` holds 28 `SlotDecodeLayer` objects. `SlotDecodeLayer.update(key_states, value_states, *args, **kwargs)`:

1. `key_states` has shape `[B, 2, 1, 128]`. Scatter each row with `index_put_` into its mapped pool slot and `write_col`; do the same for values.
2. Gather the mapped slots back in batch order and return K/V sliced to `:Lb`. Fixed-width identity mapping can return the pool views directly.

`SlotBatchCache.get_seq_length()` returns `Lb - 1`. The pool is the single owner; the cache object is rebuilt per step and holds only views and indices.

Padding choice: right padding (valid columns start at column 0).

- Column index equals position, so prefill KV copies in place and RoPE positions are the plain column index.
- Left padding needs a shift of all rows when a longer request joins, or per-row offsets in the mask. Both cost copies and add bugs.

Padding invariance argument: a masked column gets `-inf` before softmax, so its weight is exactly 0 and adds exactly 0 to the weighted sum. Masked columns hold finite values (zero-fill), so `0 * value = 0` and no NaN appears. The output can still differ in the last bits from B=1, because the reduction length `Lb`, the tile split, the backend (`repeat_kv` with a mask vs `enable_gqa` without) and the GEMM row count M=8 all change the summation order. The margin guard covers these differences.

Compact width: batch shape follows active decode rows, avoids idle-row model work, and uses an explicit gather/scatter map. The rejected fixed width 8 keeps shapes constant and avoids the gather but spends work on idle rows; per-request decode avoids batch-shape drift but loses shared weight reads. The exactness guard remains responsible for batch-vs-oracle numerical differences.

### C.2 Adaptive chunked prefill with SRPF and aging

Exactness constraint: the chunk size is fixed at 128 tokens from the prompt start (rule P1). The adaptive dimensions are:

1. How many chunk forwards run per step (`K`, A.3).
2. Which request gets the next chunk.

Selection rule before each chunk:

- Candidates: requests in `PREFILL` phase.
- Lazy re-match: for each candidate, walk the trie from its current node with its next chunk tokens. Copy any newly found nodes into its `prefill_cache` and advance `next_chunk`. If this completes the prompt (full hit), emit the stored first token and move the request to `DECODE`.
- Priority: `prio = remaining_chunks - age_ms / 300`, with `age_ms = now_ms - t_seen_ms`. Pick the lowest `prio`. Break ties by `t_seen_ms`, then by ingest sequence number.

Anti-starvation bound: `remaining_chunks` is at most 6. After 1,800 ms of age, a request has `prio <= 0`, and a fresh request has `prio >= 1`. So no request waits more than 1,800 ms behind newer arrivals. Burst p95 over 12 requests is the maximum TTFT, so this bound protects the metric.

Admission stays FIFO. Slots free only when a request completes its output, so the admission order changes the queue wait very little. FIFO admission keeps the queue fair and easy to explain.

### C.3 In-replay exact prefix KV reuse

Matching rule: a node matches only if every token of the chunk and of all earlier chunks is equal, and the chunk has the same start (a multiple of 128) and the same length. These conditions make the cache state before the chunk identical to the oracle state (rule P2), so the stored KV is bitwise exact.

Key design: a chunk-aligned trie.

- Root children and node children are a Python `dict` keyed by `tuple(chunk_tokens)`.
- Full nodes have 128 tokens. A terminal partial node has fewer than 128 tokens and exists only for the final chunk of a prompt.
- Dict lookup uses hash plus full tuple equality, so a hash collision cannot give a false hit.
- A prompt of length 200 has a full node (128) and a partial node (72). A prompt of length 256 with the same first 200 tokens does not match the partial node, because its second key has 128 tokens. This is correct: the oracle KV of a 72-token chunk differs in shape from a 128-token chunk.

Node payload:

| Field | Type |
| --- | --- |
| `kv` | FP16 tensor `[28, 2, 2, len, 128]` on the GPU (3.67 MB for a full node) |
| `first_token` | GPU int64 scalar: lowest-id argmax of the chunk's last logits row; computed with no sync |
| `refcount` | int, number of in-flight prefills that pin this node |
| `last_used` | int step counter |
| `nbytes` | int |

What is shared: only prompt chunk KV and the first token of a chunk. Decode KV is never shared.

Full hit: the final chunk node of a new prompt matches. The engine copies the node KV into the slot (one strided copy per node), emits `first_token` at admission, and starts decode. The first token is exact: the oracle's final chunk call has the same input bits, so it has the same logits.

Eviction: budget 1 GiB. When `bytes > budget`, evict least-recently-used unpinned leaf nodes until under budget. The envelope maximum is about 528 MB (24 requests × 6 chunks × 3.67 MB), so eviction is a safety net.

Clearing: `PrefixTrie` is created in `Engine.__init__`. No other object holds nodes. A new `make_engine` call starts with zero nodes.

Public trace savings:

| Trace | Request | Shares with | Chunks reused | Full hit |
| --- | --- | --- | --- | --- |
| Burst | b8 (128) | b0 | 1 of 1 | yes |
| Burst | b9 (256) | b1 | 2 of 2 | yes |
| Burst | b10 (512) | b2 | 4 of 4 | yes |
| Burst | b11 (128) | b3 | 1 of 1 | yes |
| Burst | total | | 8 of 30 chunks (1,024 of 3,840 tokens) | 4 of 12 |
| Pressure | p2, p3, p4, p5 (768) | s0, s1, s2, s3 | 1 of 6 each | no |
| Pressure | total | | 4 of 52 chunks | 0 |

All four queued Burst requests get their first token with zero prefill forwards. The `prefix_hit_chunks`, `prefix_saved_tokens` and `prefix_full_hits` counters record this.

### C.4 Controlled ablation variant

Choice: the ablation turns off batched decode. `EngineConfig.batched_decode = False`.

- Every request enters exact mode at prefill end. It keeps its prefill `DynamicCache` as `exact_cache` and decodes with B=1 `oracle_forward` each step, in slot order. No guard is needed.
- Everything else stays the same: the code path, the step quantum, SRPF with aging, prefix reuse, telemetry, the pool allocation.
- Reason: batched decode is the main source of the Pressure gain and of the exactness risk. The ablation isolates it and gives an exact-by-construction comparison point.

Internal switch for extra one-at-a-time ablations: `TWO_CLOCKS_ABLATE` is read only when `variant == "ablation"`.

| Value | Effect |
| --- | --- |
| `batched_decode` (default, also when unset) | the judged ablation above |
| `prefix_cache` | batched decode on, prefix trie off (no lookups, no inserts) |
| `prefill_policy` | batched decode on, SRPF replaced by oldest-first, `K_idle = 1` |

The judged `optimized` variant ignores this variable. Extra ablation results go to `results/extra_ablations.json`, never into `results/practice.json`.

Other environment switches: `TWO_CLOCKS_PARANOID=1` (B.3), `TWO_CLOCKS_TRACE=<path>` (JSONL step trace, D.2). All are read once in `EngineConfig.from_variant`.

### C.5 Speculative decoding evaluation

Recommendation: exclude both options from the judged optimized path.

| Factor | Qwen2.5-0.5B draft | Prompt-lookup decoding |
| --- | --- | --- |
| Judge support | only `context.target` is guaranteed; the draft must load inside `make_engine` from the network or disk (a download failure on the judge machine is a crash) | no extra weights |
| Memory | about +1 GiB of weights plus draft KV | none |
| Cost per proposal | on a CPU-launch-bound T4, one draft forward costs about 85% of a target forward | near zero |
| Exactness | verify shape is q_len `k+1`, not the oracle shape (q_len 1); the margin guard is still needed for every verified position | same issue |
| Fit with batched decode | breaks the fixed-shape batch; rows need different `k` | same |
| Expected gain | negative in the launch-bound regime | positive only for repetitive output |

Decision rule for prompt-lookup (evaluate only after M4, only if a public Burst ratio is below 2.3x): adopt only if Burst p95 TTFT improves by at least 15%, exactness loss is zero in paranoid mode, and the Pressure worst gap gets no more than 5% worse. The deciding measurement would be the 3-trial median from a dedicated ablation run; the as-built `t4_experiment.py` aliases `run_colab_all.py` and has no extra variant flag.

---

## D. Telemetry

### D.1 Counters

`Telemetry` is an instance field of the engine. It uses plain Python ints, floats and lists. It never adds a GPU sync: GPU times come from host clocks at points where the engine already syncs (the decode D2H copy and the final-chunk first-token read). `Engine.telemetry_snapshot() -> dict` returns a JSON-safe copy.

| Counter | Unit | Meaning |
| --- | --- | --- |
| `steps_total` | count | calls to `step` |
| `step_wall_ms` | list of ms | wall time of each step |
| `decode_forwards_per_step` | histogram {n: steps} | batched plus B=1 decode forwards in a step |
| `decode_batch_rows_hist` | histogram {rows: forwards} | live rows per batched forward (1 to 8) |
| `prefill_chunks_per_step_hist` | histogram {k: steps} | chunk forwards per step |
| `prefill_chunk_tokens_hist` | histogram {tokens: chunks} | chunk sizes (128 or the final partial length) |
| `guard_rows_checked` | count | live rows of batched forwards |
| `guard_tier2_total` | count | rows sent to tier 2 |
| `guard_tier3_total` | count | tier-3 rebuilds |
| `guard_tier3_forwards` | count | B=1 forwards spent in tier 3 |
| `fallback_rate` | ratio | `guard_tier2_total / guard_rows_checked` |
| `margin_hist_by_d` | histogram per d bucket, bins in logit units | `m1` distribution |
| `exact_sticky_requests` | count | requests moved to sticky exact mode |
| `flips_outside_band` | count | paranoid mode only; must be 0 |
| `paranoid_delta1_max_by_d` | logit units | paranoid mode only |
| `prefix_lookups` | count | trie lookups (admission plus lazy re-match) |
| `prefix_hit_chunks` | count | chunks copied from the trie |
| `prefix_saved_tokens` | tokens | prompt tokens not recomputed |
| `prefix_full_hits` | count | first tokens emitted from the trie |
| `prefix_nodes` | count | live nodes at the end |
| `prefix_bytes` | bytes | live node bytes at the end (peak also kept) |
| `prefix_evictions` | count | evicted nodes |
| `admissions` | count | requests admitted |
| `max_queue_len` | count | largest queue length |
| `active_max` | count | largest number of active requests |
| `commits_total` | count | emitted tokens |
| `max_commits_per_request_per_step` | count | must be ≤ 8 (design value ≤ 2) |
| `req_ttft_engine_ms` | dict rid → ms | first emit time minus `t_seen_ms` (engine view) |
| `req_max_gap_engine_ms` | dict rid → ms | largest gap between emits of a request |
| `decode_ms`, `prefill_ms`, `guard_ms` | list of ms | host time per phase per step |

### D.2 JSONL step trace

With `TWO_CLOCKS_TRACE=<path>`, the engine buffers one record per step in
memory and writes the file only after the last admitted request finishes and
the queue is empty (no mid-replay idle-boundary flush and no file I/O inside
the timed loop). `telemetry_snapshot()` flushes on demand. Record fields:

```json
{"step": 17, "t_start_ms": 412.3, "t_end_ms": 449.8, "arrivals": ["b4"], "admitted": ["b4"],
 "decode_rows": 7, "decode_ms": 31.2, "tier2_total": 2, "tier3_total": 1,
 "fallbacks": [{"rid": "b2", "tier": 2, "margin": 0.41, "d": 3}],
 "prefill": [{"rid": "b4", "chunk_index": 0, "tokens": 128, "ms": 34.0}],
 "prefix_hits": [{"rid": "b9", "chunks": 2, "full": true}],
 "emits": [["b0", 13], ["b9", 4]], "queue_len": 3, "active": 8}
```

Times are engine-clock ms from the first `step` call. The judge's own timestamps stay the source of the metrics.

### D.3 Report claim to counter map

| Report claim | Evidence |
| --- | --- |
| Batched decode cuts the Pressure gap | `decode_forwards_per_step` (1 vs n in ablation), `decode_batch_rows_hist`, `step_wall_ms` |
| Exactness is guarded, not assumed | `guard_rows_checked`, `fallback_rate`, `guard_tier3_total`, `flips_outside_band = 0` |
| Most tokens come straight from the batch | `1 - fallback_rate` |
| Prefix reuse cuts Burst TTFT | `prefix_full_hits`, `prefix_saved_tokens`, trace `prefix_hits` records for b8 to b11 |
| SRPF keeps short prompts fast | trace `prefill` order and `req_ttft_engine_ms` per prompt length |
| Step quantum keeps arrivals prompt | `prefill_chunks_per_step_hist`, `step_wall_ms` p99 |
| Commit cap respected | `max_commits_per_request_per_step` |
| Memory cost | `prefix_bytes` peak plus pool size vs `peak_allocated_mib` |

---

## E. Trade-off tables

### E.1 Batching strategy

| Option | Decision | Reason |
| --- | --- | --- |
| Compact active batch for decode only (`B = live rows`), prefill one request per forward | Chosen in M5 | Avoids idle-row model work; `slot_rows` scatters writes to owning pool slots and gathers KV back in batch order. Exactness remains guarded. |
| Mixed prefill and decode in one forward (vLLM-style chunked batch) | Rejected | Prefill rows change GEMM shapes, so prefill KV and the first token lose bitwise exactness. A guard cannot fix KV, only argmax. |
| Fixed width 8 with idle rows | Rejected for the default M5 path | Stable shapes avoid gather/scatter, but still spend model work on rows without active decoders. |
| Per-request B=1 decode | Rejected | Avoids batch-shape differences but loses shared weight reads and batched decode throughput. |

### E.2 Exactness strategy

| Option | Decision | Reason |
| --- | --- | --- |
| Three-tier margin guard (batched, B=1 on current KV, exact rebuild) with calibrated epsilon and paranoid mode | Chosen | Commits most tokens from the batch. Handles KV drift, which the single-tier guard misses. Each position is rebuilt at most once. |
| Single-tier guard as stated (B=1 recompute when margin is small) | Rejected | Not exact when earlier batched steps wrote drifted KV (`d > 0`). |
| Exact decode always (B=1 per request) | Rejected as default, kept as ablation and Plan B | Exact by construction, but no Pressure gain: the step cost stays `n · F1 + FC`. |

### E.3 Prefill scheduling

| Option | Decision | Reason |
| --- | --- | --- |
| SRPF with aging (`remaining_chunks - age_ms/300`), normally 1 chunk per busy step and 2 when idle | Chosen | Simulation: SRPF beats FIFO (1,884 vs 2,018 ms Burst p95). Aging bounds the wait at 1.8 s. M5 isolates prefill on tier-3 rebuilds and 2+ tier-2 steps, with a one-skip rescue. |
| FIFO oldest-first (baseline policy) | Rejected | Long prompts block short ones; worse Burst p95. Kept as the `prefill_policy` extra ablation. |
| K = 2 chunks per step while decoders exist | Rejected | Simulation: the Pressure gap ratio falls to 2.25x (CPU-bound) or 1.65x (GPU-bound), below the 2x target. |

### E.4 Prefix-cache keying

| Option | Decision | Reason |
| --- | --- | --- |
| Chunk-aligned trie keyed by the exact token tuple per 128-token chunk | Chosen | Matches the oracle chunk grid, so reused KV is bitwise exact. Tuple equality gives zero false hits. |
| Token-level radix tree (SGLang-style, any prefix length) | Rejected | A match that ends inside a chunk gives KV from a different GEMM shape than the oracle chunk, so it is not exact. |
| Hash of the chunk (for example SHA-1 or xxhash) as the only key | Rejected | A collision gives a silent false hit. The full tuple compare costs microseconds. |

### E.5 Speculative decoding

| Option | Decision | Reason |
| --- | --- | --- |
| No speculation in the judged path | Chosen | No extra weights, no new verify shapes, no extra exactness risk. |
| Qwen2.5-0.5B draft | Rejected | Draft forward costs about 85% of a target forward in the launch-bound regime; +1 GiB; must load in `make_engine`; verify shape needs the guard. |
| Prompt-lookup decoding | Deferred | Cheap proposals, but q_len `k+1` verify is not oracle-shaped. Evaluate after M4 with the C.5 decision rule. |

### E.6 Step quantum

| Option | Decision | Reason |
| --- | --- | --- |
| One bounded iteration per call (1 decode forward + K chunks, `Q = 120 ms` when idle) | Chosen | "Delivery at the next driver step includes any delay in TTFT." Short steps deliver arrivals and the trigger fast. |
| Run until the engine is idle (drain) | Rejected | Arrivals that become due during the step wait until the drain ends; Burst TTFT and the Pressure trigger suffer. |
| One forward per call (decode or one chunk) | Rejected | Adds a driver round trip between decode and prefill with no gain; harder to reason about the gap. |

### E.7 Ablation target

| Option | Decision | Reason |
| --- | --- | --- |
| Turn off batched decode | Chosen | Main mechanism of the Pressure gain and the only source of exactness risk. Same code path, one boolean. |
| Turn off prefix reuse | Rejected as judged ablation, kept as extra | Shows only Burst effect on the public traces; Pressure saves 4 chunks. |
| Replace SRPF with FIFO | Rejected as judged ablation, kept as extra | Small effect (about 7% on Burst in simulation); weak evidence. |

### E.8 M5 margin, stickiness and guard scheduling

| Choice | Decision | Reason |
| --- | --- | --- |
| Start at safety 1.15 and climb 1.5, 2.0, 4.0 only when held-out B requires it | Chosen | The starting epsilon is `2.3 × delta_max`, above the theoretical `2 × delta_max` flip bound; B must show zero out-of-band flips at the selected rung. |
| Keep safety 2.0 as the unconditional starting point | Rejected | The participant's measured `eps1` was 0.25–0.406 and live `fallback_rate` remained 0.219/0.304; this keeps the old margin without testing lower rungs against held-out B evidence. |
| Drop the margin guard and trust batch argmax | Rejected | It can commit a flipped batched candidate and violates the exact-output contract. |
| M5: enter sticky exact mode after the third tier-3 rebuild | Superseded by M6 | M5 T4 exposed repeat rebuild costs; M6 defaults to demotion after the first rebuild. |
| M6: enter sticky exact mode after the first rebuild | Chosen | Avoid a second expensive rebuild on a request already shown to stall; exactness is retained, though batching is given up earlier. |
| Retain the third-rebuild threshold or demote at admission | Rejected | The former permits repeat stalls; the latter abandons batching without evidence. |
| Leave replay distance unbounded | Rejected | A stall can grow to costly d values before rebuilding. |
| Force exact replay at d >= 4 (default cap) | Chosen | Skip tier 1 and tier 2 once drift reaches the threshold; exact replay remains authoritative. |
| Use a smaller cap or disable the cap | Rejected | A smaller cap risks frequent full replays; disabling leaves the observed high-d stall possible. |
| Commit tier 1, then accepted tier 2, then tier 3; isolate prefill on rebuild and 2+ tier-2 steps | Chosen | The measured Pressure symptom was 885.8 ms p95 worst gap vs 400.0 ms, with 8 tier-3 rebuilds; no ready tier-1/tier-2 token waits behind a rebuild. |
| Resolve each row fully before considering the next | Rejected | An early tier-3 row blocks later rows that can already commit at tier 1 or tier 2. |
| Run prefill on every step regardless of rebuilds | Rejected | Chunk work extends the already-long rebuild step and worsens the stream tail; the one-skip rescue handles starvation without overriding rebuild isolation. |

---

## F. File-by-file interfaces (M2 to M6)

General rules:

- Read model sizes from `model.config` (`num_hidden_layers`, `num_key_value_heads`, `head_dim` or `hidden_size // num_attention_heads`, `vocab_size`). Do not hard-code 28 layers; tests use tiny models.
- No module-level mutable state in `two_clocks/`. Module constants and pure functions only.
- Every benchmark script starts with `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))` so it can import `two_clocks` and `benchmark.prepare_inputs` when run as `python benchmark/<script>.py`.

### F.1 Package `two_clocks/`

| File | Milestone | Responsibility |
| --- | --- | --- |
| `__init__.py` | M2 — done | exports `__version__ = "0.1.0"` only |
| `constants.py` | M2 — done | constants |
| `greedy.py` | M2 — done | tie-break argmax and margin |
| `exact_call.py` | M2 — done | the single oracle-shaped forward and cache helpers |
| `oracle.py` | M2 — done | single-request oracle |
| `request.py` | M2 — done | request validation and `ReqState` |
| `baseline.py` | M2 — done | literal reference baseline engine |
| `config.py` | M3/M5/M6 — done | frozen `EngineConfig`; `tier3_sticky_after=1`, `tier3_replay_cap=4` (0 disables), `compact_decode=True` |
| `telemetry.py` | M3 — done | counters and buffered JSONL trace |
| `kv_pool.py` | M3/M5 — done | `KVPool`, `SlotBatchCache`, `SlotDecodeLayer`; compact row-to-slot gather/scatter map |
| `prefix_cache.py` | M3 — done | `PrefixTrie`, `TrieNode` |
| `scheduler.py` | M3/M5 — done | SRPF picker and tier-aware prefill budget with one-skip rescue |
| `guard.py` | M3/M5/M6 — done | `MarginTable`, three-tier guard; default sticky threshold 1 rebuild |
| `engine.py` | M3/M5/M6 — done | `TwoClocksEngine`, `make_engine`; three-pass commits, replay-cap routing and compact active decode |
| `margin_table.json` | M3 — present, uncalibrated | initial epsilon table (B.5) |

Signatures:

```python
# constants.py
CHUNK = 128
COMMIT_CAP = 8
MAX_PROMPT = 768
MAX_OUTPUT = 64
DECODE_WIDTH = 8
POOL_COLS = MAX_PROMPT + MAX_OUTPUT + 1      # 833; column 832 is scratch
SCRATCH_COL = POOL_COLS - 1
ORACLE_LOGITS_TO_KEEP = 0
TARGET_ID = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
D_BUCKETS = ((0, 0), (1, 8), (9, 16), (17, 32), (33, 64))

# greedy.py
def argmax_lowest(logits: torch.Tensor) -> torch.Tensor: ...
def top1_margin(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
def greedy_from_rows(rows: Sequence[Sequence[float]]) -> list[int]: ...   # CPU helper for the canary

# exact_call.py
def new_cache(model) -> DynamicCache: ...                          # DynamicCache(config=model.config)
def oracle_forward(model, input_ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor: ...
def chunk_bounds(prompt_len: int) -> list[tuple[int, int]]: ...   # [(0,128),(128,256),...,(s,P)]
def cache_from_layers(model, kv: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache: ...
def extract_chunk_kv(cache: DynamicCache, start: int, end: int) -> torch.Tensor: ...  # [L,2,Hkv,end-start,D]

# oracle.py
@dataclass
class OracleResult:
    token_ids: list[int]
    logits: list[torch.Tensor] | None      # per output position, FP16 on CPU, when requested
def oracle_generate(model, prompt_ids: Sequence[int], output_tokens: int, *,
                    device: str, return_logits: bool = False) -> OracleResult: ...

# request.py
class Phase(enum.Enum): QUEUED = 0; PREFILL = 1; DECODE = 2; DONE = 3
@dataclass
class ReqState: ...                          # fields listed in A.1, including seq: int
def validate_request(req: Mapping[str, object], vocab_size: int, seen: set[str]) -> None: ...

# baseline.py
class BaselineEngine:
    def __init__(self, model, device: str, eos_id: int, max_active: int = 8) -> None: ...
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None: ...
def make_baseline(context) -> BaselineEngine: ...

# Baseline: `ReqState.seq` records admission order. In the optimized engine,
# `prefill_cache` is released at prefill end; `exact_cache` is used for sticky
# exact decode (and the ablation).

# config.py
@dataclass(frozen=True)
class EngineConfig:
    variant: str
    batched_decode: bool = True
    prefix_cache: bool = True
    first_token_reuse: bool = True
    prefill_policy: Literal["srpf", "fifo"] = "srpf"
    k_busy: int = 1
    k_idle: int = 2
    idle_quantum_ms: float = 120.0
    aging_ms_per_chunk: float = 300.0
    tier3_sticky_after: int = 1
    tier3_replay_cap: int = 4  # 0 disables the cap
    compact_decode: bool = True
    prefix_budget_bytes: int = 1 << 30
    paranoid: bool = False
    trace_path: str | None = None
    margin_table_path: str = str(Path(__file__).with_name("margin_table.json"))
    @classmethod
    def from_variant(cls, variant: str, env: Mapping[str, str] | None = None) -> "EngineConfig": ...

# telemetry.py
class Telemetry:
    def __init__(self, trace_path: str | None) -> None: ...
    def on_step(self, t_start_ms: float, t_end_ms: float, record: dict) -> None: ...
    def on_decode(self, rows: int, forwards: int, ms: float) -> None: ...
    def on_fallback(self, rid: str, tier: int, margin: float, d: int, forwards: int) -> None: ...
    def on_prefill(self, rid: str, chunk_index: int, tokens: int, ms: float) -> None: ...
    def on_prefix(self, rid: str, chunks: int, saved_tokens: int, full: bool) -> None: ...
    def on_emit(self, rid: str, t_ms: float, step_commits: int) -> None: ...
    def snapshot(self) -> dict: ...
    def flush_trace(self) -> None: ...

# kv_pool.py
class KVPool:
    def __init__(self, model_config, width: int, cols: int, device: str, dtype: torch.dtype) -> None: ...
    tensor: torch.Tensor                     # [L, 2, width, Hkv, cols, D], zero-filled
    def load_from_cache(self, slot: int, cache: DynamicCache, length: int) -> None: ...
    def load_from_nodes(self, slot: int, nodes: Sequence["TrieNode"]) -> None: ...
    def to_dynamic_cache(self, model, slot: int, length: int) -> DynamicCache: ...
    def store_column_from_cache(self, slot: int, col: int, cache: DynamicCache) -> None: ...
class SlotDecodeLayer:                       # subclass of transformers.cache_utils CacheLayerMixin
    def update(self, key_states, value_states, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]: ...
class SlotBatchCache(Cache):
    def __init__(self, pool: KVPool, write_cols: torch.Tensor, kv_len: int,
                 rows: torch.Tensor | None = None) -> None: ...
    def get_seq_length(self, layer_idx: int = 0) -> int: ...
@dataclass
class DecodeInputs:
    input_ids: torch.Tensor; position_ids: torch.Tensor; mask: torch.Tensor
    write_cols: torch.Tensor; kv_len: int
def build_decode_inputs(rows: Sequence[tuple[int, int, int] | None], width: int,
                        device: str) -> DecodeInputs: ...   # per slot: (last_token, write_col, valid_len) or None

# prefix_cache.py
@dataclass(eq=False)
class TrieNode:
    key: tuple[int, ...]; start: int; kv: torch.Tensor; first_token: torch.Tensor | None
    parent: "TrieNode | None"; children: dict[tuple[int, ...], "TrieNode"]
    refcount: int = 0; last_used: int = 0; nbytes: int = 0
class PrefixTrie:
    def __init__(self, budget_bytes: int, enabled: bool = True) -> None: ...
    def match(self, prompt: Sequence[int], from_node: TrieNode | None = None,
              from_chunk: int = 0, step: int = 0) -> list[TrieNode]: ...
    def insert(self, parent: TrieNode | None, key: tuple[int, ...], kv: torch.Tensor,
               first_token: torch.Tensor | None, step: int) -> TrieNode: ...
    def pin(self, nodes: Iterable[TrieNode]) -> None: ...
    def unpin(self, nodes: Iterable[TrieNode]) -> None: ...
    def evict_if_needed(self) -> int: ...
    def stats(self) -> dict[str, int]: ...

# scheduler.py
class PrefillScheduler:
    def __init__(self, policy: Literal["srpf", "fifo"], aging_ms_per_chunk: float) -> None: ...
    def pick(self, candidates: Sequence[ReqState], now_ms: float) -> ReqState | None: ...
def prefill_budget(n_decoders: int, fallback_ran: bool, skipped_last: bool,
                   cfg: EngineConfig, *, tier3_ran: bool = False,
                   tier2_count: int = 0) -> int: ...

# guard.py
@dataclass(frozen=True)
class MarginTable:
    eps1: dict[str, float]; eps2: dict[str, float]; calibrated: bool
    @classmethod
    def load(cls, path: str) -> "MarginTable": ...
    def bucket(self, d: int) -> str: ...
    def eps_tier1(self, d: int) -> float: ...
    def eps_tier2(self, d: int) -> float: ...
class Guard:
    def __init__(self, model, pool: KVPool, table: MarginTable, telemetry: Telemetry,
                 paranoid: bool) -> None: ...
    def resolve(self, req: ReqState, m1: float) -> tuple[int, int]: ...   # (token, tier used)

# engine.py
class TwoClocksEngine:
    def __init__(self, model, device: str, eos_id: int, max_active: int, config: EngineConfig) -> None: ...
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None: ...
    def telemetry_snapshot(self) -> dict: ...
def make_engine(context, variant: str) -> TwoClocksEngine: ...
```

Implementation notes for `kv_pool.py`: subclass `transformers.cache_utils.Cache` and pass the layer list to `super().__init__` as the installed 5.15.1 signature needs (check it in the wheel). `tests/test_kv_pool.py` locks the behavior, so an HF change fails a test, not a judged run.

`submission.py` (M3) keeps the kit `Request`, `Engine` and `Context` types and replaces the body:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from two_clocks.engine import make_engine as _make_engine

def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    return _make_engine(context, variant)
```

### F.2 Benchmark files

| File | Milestone | Responsibility and public interface |
| --- | --- | --- |
| `benchmark/replay.py` | M2 — done | Shared replay driver, `TrialRecord`, `run_replay`, and `run_variant`; exact signatures and field order are recorded below. |
| `benchmark/metrics.py` | M2 — done | Nearest-rank p95, TTFT, worst-gap, makespan, exact-fraction, and median metrics. |
| `benchmark/synthetic.py` | M2 — done | `make_trace(...)` for synthetic traces and `make_public_shaped(vocab_size)` for public-shaped traces. |
| `benchmark/load_target.py` | M2 — done | `PracticeContext`, pinned target loader, and `load_tiny(seed=0, device="cpu")`. The tiny shape is vocab 128, hidden 32, 1 layer, 2 heads, 1 KV head, and intermediate 64. |
| `benchmark/run_practice.py` | M2/M3 — done; M4 oracle export implemented, T4 run outstanding | CLI: `--out PATH [--inputs PATH] [--trials N] [--variants LIST] [--workloads LIST] [--oracle-out PATH] [--smoke-cpu] [--telemetry-dir PATH]`; `--oracle-out` writes `{workload: {request_id: token_ids}}`. Baseline uses the reference factory; optimized and ablation use `two_clocks.engine.make_engine`. |
| `benchmark/validate_results.py` | M4 — implemented, T4 run outstanding | `validate(doc, inputs=None, *, require_t4=False, oracle=None) -> list[str]`; `summarize(doc, inputs=None) -> str`; CLI: `PATH [--inputs PATH] [--oracle PATH] [--require-t4] [--summary]`; exit 1 on validation errors. Checks exact schema, baseline/oracle parity, 90 s deadline and 125% guards; CPU smoke skips guard enforcement and score reporting. |
| `benchmark/calibrate_margin.py` | M3/M5 — implemented; one participant T4 sample recorded, full gate not verified | CLI: `--out PATH`, `--write-table PATH`, `--seeds 0-199`, `--min-positions 20000`, `--max-seconds 1800`, `--progress-every 500`, `--safety-factor S` (optional starting rung; default 1.15), `--smoke-cpu`. Tries ladder `1.15, 1.5, 2.0, 4.0`; result JSON records selected `safety_factor`, per-rung `safety_ladder`, and `flips_outside_band_B`. |
| `benchmark/probe_row_invariance.py` | M3 — implemented, T4 run outstanding | CLI: `--out PATH`, `--smoke-cpu`. Per op class: bitwise equal (bool), max abs diff, SDPA backend; also `logits_to_keep` 0 vs 1 equality (B.1). |
| `benchmark/live_check.py` / `benchmark/mini_trace.py` + `benchmark/mini_trace.json` | M4 — implemented, T4 run outstanding | `live_check.py` CLI: `--variant optimized|ablation`, `--config PATH`, `--out PATH`, `--smoke-cpu`, `--inputs PATH`; `mini_trace.py` is its alias. Runs both parts after warmup, checks exactness against the oracle, and prints per-request timing rows, commit timeline and counters. |
| `benchmark/run_colab_all.py` / `benchmark/t4_experiment.py` | M4/M5/M6 — implemented; M6 T4 rerun pending | `run_colab_all.py` CLI: `--all [--out-dir results] [--trials 3] [--skip-calibration] [--skip-probe] [--install] [--dry-run]`; `t4_experiment.py` is its alias. Pipeline calibration uses the M5 ladder unless calibration is skipped. |

#### Driver and metric definitions as built

`TrialRecord` declares and serializes fields in this order: `peak_allocated_mib`,
`token_ids`, `scheduled_arrival_ms`, `commit_ms`, `trigger_ms`, `steps`. Its
custom constructor accepts `token_ids`, `scheduled_arrival_ms`, `commit_ms`,
`peak_allocated_mib=0.0`, `trigger_ms=None`, and `steps=0`, in that order; all
fields also accept keywords. `run_replay(engine, requests, family, *,
deadline_s=REPLAY_DEADLINE_S, clock=time.perf_counter, sleep=time.sleep)` has no
`poll_ms` parameter. `run_variant(make, requests, family, *, trials=3, cuda)` warms once and runs fresh trials. `ReqState.seq` records admission order. The baseline owns
one `DynamicCache` per request in `prefill_cache` and uses it for prefill and
decode.

The driver removes `steady` before calling `step`. It sorts due requests by
`(release, fixture_index)`. `trigger_ms` is the recorded timestamp of the
earliest steady request's fourth commit. A delayed Pressure request releases at
`trigger_ms + offset`. Nearest-rank p95 sorts values and selects the one-based
rank `ceil(0.95 * n)`. Burst p95 uses all request TTFT values. Pressure p95
uses the four steady streams' maximum consecutive commit gaps. Makespan is the
last commit timestamp minus the earliest scheduled arrival. `exact_fraction`
is the fraction of reference IDs whose full committed token lists equal their
full reference token lists.

`benchmark/mini_trace.json` default (public-derived; edit when judges publish the exact trace):

```json
{
  "burst": {"source": "public-burst", "request_ids": ["b0", "b4", "b8", "b11"],
            "keep_public_arrival_and_output": true},
  "pressure": {"source": "public-pressure", "request_ids": ["s0", "s1", "s2", "s3", "p0", "p1"],
               "steady_ids": ["s0", "s1", "s2", "s3"], "keep_public_arrival_and_output": true}
}
```

The default burst part uses the four 128-token public requests (arrivals 0, 80, 160, 240 ms, 24 tokens each). b8 repeats b0, so the live run shows one full prefix hit. The pressure part uses the four steady streams and the two long prompts released at trigger + 0 ms. Each part takes a few seconds on a T4; model load and warmup take most of the 5 minutes.

Replay driver rules (`run_replay`):

1. `t0 = clock()` after the engine exists. Release time of a Burst request = `arrival_ms`. Pressure: steady requests use `arrival_ms`; other requests wait for the trigger, then use `trigger_ms + arrival_ms`.
2. Loop: compute due requests (`release <= now_ms`, not yet sent), sort by `(release, fixture_index)`, remove `steady`, call `engine.step(due, emit)`.
3. `emit(rid, tok)`: reject an unknown or unreleased id, a token that is not exactly `int` (reject `bool` and numpy ints), a count above `output_tokens`, or more than 8 commits for one request in one step. Record `(clock() - t0) * 1000`. On the 4th commit of a steady request, set `trigger_ms` if unset.
4. If no released request has work left and some requests are not released, `sleep` until the next known release.
5. Stop after the step in which every request has `output_tokens` commits.
6. Raise `ReplayTimeout` if `now - t0 > 90 s`.

Peak memory per trial (CUDA): `make engine` → `torch.cuda.synchronize()` → `torch.cuda.reset_peak_memory_stats()` → `run_replay` → `torch.cuda.synchronize()` → `peak = torch.cuda.max_memory_allocated() / 2**20`. Between trials: `del engine; gc.collect(); torch.cuda.empty_cache()`.

### F.3 Root files

| File | Milestone | Content |
| --- | --- | --- |
| `requirements.txt` | M2 — done | one comment line: `# No extra packages. The judge environment (benchmark/requirements-t4.txt) is sufficient.` |
| `requirements-dev-cpu.txt` | M2 — done | `--extra-index-url https://download.pytorch.org/whl/cpu`, `torch==2.12.0`, `transformers==5.15.1`, `pytest==8.*` (pin the exact version found at build time) |
| `pyproject.toml` | M1 | pytest config only (M1 task 5) |
| `submission.py` | M3 | thin adapter (F.1) |
| `README.md` | M4 — implemented, T4 run outstanding | Full-run, standalone practice and validator commands; live-check entry point. |

### F.4 Tests

Helpers:

- `tests/helpers/tiny_qwen.py`: `make_tiny_qwen(seed=0, vocab=256, hidden=64, layers=2, heads=4, kv_heads=2, intermediate=None) -> Qwen2ForCausalLM` (real HF model, random weights, CPU, fp32, SDPA). `benchmark/load_target.py:load_tiny` uses vocab 128, hidden 32, 1 layer, 2 heads, 1 KV head, and intermediate 64.
- `tests/helpers/scripted_lm.py`: `ScriptedCausalLM(config, rule, batch_delta=0.0, drift=0.0)`, where `rule(prefix_ids) -> [batch, vocab]` logits and `prefix_ids` is reconstructed from KV. It writes token ids into KV through `cache.update`, adds `batch_delta` to logits for batches larger than one, and adds `drift` to KV written by batched calls. M2 uses it for canary, tie-break, and EOS tests; M3 exactness tests use `tests/helpers/drift_lm.py` for mask-aware injected batch and KV drift.
- `tests/helpers/drift_lm.py`: mask-aware `DriftLM` with injected `batch_delta` and `kv_drift` for guard and exactness-matrix tests.
- `tests/conftest.py`: fixtures for both models; `cuda` marker skip when `torch.cuda.is_available()` is false or the GPU is not a T4.

| Test file | Milestone | What it proves |
| --- | --- | --- |
| `test_repo_layout.py` | M1 | doc files exist; `make_engine` exists; no agent commit touched `report.pdf` |
| `test_greedy.py` | M2 — done | lowest id wins ties; margin 0 on a tie; NaN gives margin `-inf`; FP16 inputs work |
| `test_canary.py` | M2 — done | `greedy_from_rows` gives `[5, 2, 0, 7]`; `canary_model()` uses `canary_rule()` to script logits, and the baseline emits `[5, 2, 0, 7]` with `eos_id = 0` |
| `test_oracle.py` | M2 — done | `chunk_bounds` for 1, 127, 128, 129, 256, 300, 768; oracle output is deterministic; first token comes from the final chunk |
| `test_baseline.py` | M2 — done | FIFO admission with 12 queued; decode in admission order then one chunk for the oldest prefill; outputs equal oracle; EOS does not stop; `output_tokens = 1` |
| `test_replay_driver.py` | M2 — done | ordering and fixture-index ties; `steady` removed; trigger at the first steady 4th commit; delayed release = trigger + offset (fractional); idle wait; stop rule; deadline; every callback violation |
| `test_metrics.py` | M2 — done | nearest rank: n=12 gives 12th, n=4 gives 4th, n=20 gives 19th; makespan; worst gap |
| `test_results_schema.py` | M2 — done (M4 extends) | smoke output passes the validator; each mutated field fails with a message |
| `test_config.py` | M3 — done | variants differ only in `batched_decode`; `TWO_CLOCKS_ABLATE` ignored for optimized |
| `test_telemetry.py` | M3 — done | counters move as specified; snapshot is JSON-safe; trace written only at the end |
| `test_kv_pool.py` | M3 — done | slot batch logits equal per-row B=1 logits (TinyQwen, tolerance 1e-5; ScriptedCausalLM bitwise); idle rows and stale columns do not change live rows; no NaN |
| `test_prefix_cache.py` | M3 — done | exact-key hits only; partial vs full key; near match shares only earlier chunks; pin, LRU eviction, budget; fresh trie per engine |
| `test_scheduler.py` | M3 — done | SRPF order; aging overtakes after 300 ms per chunk; 1,800 ms bound; `K` rules |
| `test_guard.py` | M3/M5 — done | tier 1 commit; tier 2 at d=0 exact; tier 3 rebuild exact under drift; sticky after 3 rebuilds; artificial batched tie resolved to the lowest id; paranoid counters |
| `test_exactness_guard.py` | M3 — done | five focused exactness-guard cases, including fallback and drift behavior |
| `test_exactness_matrix.py` | M3 — done | 14 guard/exactness combinations using mask-aware injected batch and KV drift |
| `test_engine_exactness_cpu.py` | M3 — done | optimized and ablation equal oracle on public-shaped and synthetic traces (TinyQwen and mask-aware DriftLM with `batch_delta` and `kv_drift`); full prefix hits emit the correct first token |
| `test_engine_ordering.py` | M3/M5 — done | three-pass tier-1/tier-2/tier-3 commit order and prefill isolation |
| `test_stress_engine.py` (`slow`) | M3 — done | stress traces: exact output, commit/active limits, completion and no deadlock |
| `test_fresh_state.py` | M3 — done | two engines give identical outputs and counters; second engine starts empty; no module-level mutable state |
| `test_submission_adapter.py` | M3 — done | `submission.make_engine` returns fresh engines for both variants; rejects unknown variants; emits Python `int` |
| `test_cuda_gated.py` (`cuda`) | M3 — implemented, T4 not verified | on a T4: public traces, optimized and ablation equal oracle; paranoid `flips_outside_band = 0` |
| `test_compact_decode.py` | M5 — done | compact active widths, row-to-slot scatter/gather, logits-to-request mapping and exact outputs |
| `test_calibration.py` | M5 — done | held-out B flips, safety-ladder climb, `--safety-factor` start, and ladder fields |
| `test_m5_edge.py`, `test_m5_integration.py` | M5 — done | sticky threshold, pass ordering, tier-aware prefill rescue, compact decode and end-to-end behavior |

`filterwarnings = error` turns third-party warnings into failures. If transformers emits a known harmless warning, add a narrow `ignore` entry with the exact message and module, plus a comment. Do not add a broad ignore.

---

## G. Measurement plan

Procedure for each workload (`burst`, `pressure`) and each variant (`baseline`, `optimized`, `ablation`):

1. Load the target once per process (`load_target`). Load time is outside every timed region.
2. Warmup once per (workload, variant): a fresh engine runs `WARMUP_REQUESTS` through `run_replay` with no timing kept:
   - `{"request_id": "warmup-0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3}`
   - `{"request_id": "warmup-1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3}`
3. Three trials. Each trial: new engine, `torch.cuda.synchronize()`, `torch.cuda.reset_peak_memory_stats()`, start the host monotonic clock (`time.perf_counter`), `run_replay`, `torch.cuda.synchronize()`, read `torch.cuda.max_memory_allocated() / 2**20`.
4. Check every optimized and ablation token list against the baseline of the same trial index and against the oracle. Interpret timings only after this check passes.
5. Order: baseline, optimized, ablation for burst, then for pressure. Record the GPU clock with `nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv` before and after each workload (in `results/t4_env.json`, not in `practice.json`) to detect thermal throttling.

`results/practice.json` exact top-level shape:

```json
{
  "environment": {
    "gpu": "Tesla T4",
    "torch": "2.12.0+cu126",
    "transformers": "5.15.1",
    "target_revision": "8faed761d45a263340a0528343f099c05c9a4323"
  },
  "workloads": {
    "burst": {
      "baseline":  {"trials": [TRIAL, TRIAL, TRIAL]},
      "optimized": {"trials": [TRIAL, TRIAL, TRIAL]},
      "ablation":  {"trials": [TRIAL, TRIAL, TRIAL]}
    },
    "pressure": {
      "baseline":  {"trials": [TRIAL, TRIAL, TRIAL]},
      "optimized": {"trials": [TRIAL, TRIAL, TRIAL]},
      "ablation":  {"trials": [TRIAL, TRIAL, TRIAL]}
    }
  }
}
```

`TRIAL`:

```json
{
  "peak_allocated_mib": 3712.4,
  "token_ids": {"b0": [13, 2, 91]},
  "scheduled_arrival_ms": {"b0": 0.0},
  "commit_ms": {"b0": [312.5, 341.0, 369.8]}
}
```

- Keys of `token_ids`, `scheduled_arrival_ms` and `commit_ms` are the same set: every request id of the workload. Warmup ids are not included.
- `scheduled_arrival_ms` is the release time from replay start; for delayed Pressure requests it is `trigger_ms + offset`.
- `commit_ms` holds callback timestamps in ms from replay start, one per token.
- `environment.gpu` comes from `torch.cuda.get_device_name(0)`; `torch` and `transformers` from `__version__`.
- No other keys. Telemetry, extra ablations and environment details go to other files under `results/`.

Report metrics table template (filled by `validate_results.py --summary`; medians of 3 trials):

| Workload | Variant | Exact fraction | Makespan (ms) | Burst p95 TTFT (ms) | Pressure p95 TTFT (ms) | Pressure p95 worst gap (ms) | Peak MiB | Ratio vs baseline | Guards |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burst | baseline | 1.000 | measured | measured (expected 3,400 to 6,200) | n/a | n/a | measured | 1.00 | n/a |
| burst | optimized | 1.000 | measured | measured (expected 950 to 1,500) | n/a | n/a | measured | expected 3.5 to 4.2x | makespan ≤ 125% |
| burst | ablation | 1.000 | measured | measured | n/a | n/a | measured | measured | makespan ≤ 125% |
| pressure | baseline | 1.000 | measured | n/a | measured | measured (expected 130 to 230) | measured | 1.00 | n/a |
| pressure | optimized | 1.000 | measured | n/a | measured | measured (expected 48 to 68) | measured | expected 2.7 to 3.4x | p95 TTFT and makespan ≤ 125% |
| pressure | ablation | 1.000 | measured | n/a | measured | measured | measured | measured | p95 TTFT and makespan ≤ 125% |

README reproduction commands:

```bash
python -m benchmark.run_colab_all --all
python benchmark/run_practice.py --out results/practice.json
python benchmark/validate_results.py results/practice.json --require-t4 --summary
```

The first command runs the complete ordered Colab pipeline. The second is the
measured practice run by itself: it prepares inputs when missing, refuses a
non-T4 GPU, runs all 3 variants × 2 workloads × 3 trials, checks exactness and
writes the practice JSON. The third runs strict validation independently.
Expected run time on a T4 for the measured practice run: about 5 to 8 minutes
after model load; this remains a design estimate until a participant measures
it on a T4.

---

## Milestone 3 verification

- Full suite after the M3 fixes: `230 passed, 5 skipped`, zero warnings, about
  337 s. The five skipped tests are CUDA-marked; this machine has no GPU.
  Before M3 fixes the M2 baseline was `122 passed`; the first M3 pass was
  `227 passed, 5 skipped`.
- `benchmark/run_practice.py --smoke-cpu`: `exact = 1.000` on all six
  workload/variant rows (burst/pressure × baseline/optimized/ablation).
  Batched decode vs per-row B=1 `oracle_forward` had max absolute difference
  `1.49e-07` on TinyQwen fp32; the row-invariance prototype measured
  `1.192e-7`.
- The initial conservative table gives `fallback_rate = 1.0` for TinyQwen:
  its margins are about 0.35–0.40 against `eps1 = 1.0`. Optimized is slower
  than baseline in this CPU smoke. Neither observation is a T4 latency claim.
- Engine exactness tests include five tests in `test_exactness_guard.py`, 14
  in `test_exactness_matrix.py`, and three slow stress tests in
  `test_stress_engine.py` (441 s). A designed 24-request trace measured
  `prefix_hit_chunks = 8`, `prefix_saved_tokens = 1024`, `prefix_full_hits = 2`,
  `active_max = 8`, `max_queue_len = 16`, and
  `max_commits_per_request_per_step = 2`. A separate public-shaped burst
  assertion reaches four full hits; the complete workload emitted 288 oracle-
  matching tokens. A paranoid drifting trace measured
  `flips_outside_band = 0` and five tier-2 rows.
- The envelope smoke (24 requests × 768-token prompts × 64 output tokens) took
  3.76 s optimized and 2.22 s ablation on TinyQwen, under the 90 s replay
  limit. This is CPU-only.
- T4 row-invariance, calibration, calibrated epsilon values, latency/makespan,
  TTFT and guard gates are not verified. The current margin table is
  uncalibrated. The CPU smoke uses TinyQwen without tokenizer or network.
- The earlier replay-driver fix remains covered: `trigger_ms` equals the
  earliest fourth-commit timestamp, with delayed releases based on that time.

## Milestone 4 verification

- Full CPU suite: `430 passed, 5 skipped`, zero warnings, about 401 s. The
  skipped tests are CUDA-gated; this is not a T4 run.
- M4 implementation is present in the validator, live check and end-to-end
  runner. The independent oracle export is available as
  `benchmark/run_practice.py --oracle-out PATH`; the README documents both the
  full pipeline and standalone measurement/validation commands.
- At the M4 handoff, every T4-only acceptance gate was **not verified**:
  `probe_row_invariance.py` on a real T4; margin calibration and its written
  table on a T4; a T4 `results/practice.json`; `live_check.py` on a real T4;
  and the live check's under-5-minute runtime. The T4 CUDA suite, exact T4
  parity, calibrated guard safety, 125% latency guards and actual score are
  likewise not verified as full M4/M5 acceptance gates. No full-pipeline
  result is claimed here; partial participant T4 observations are documented
  in the M5 regression analysis above.

## Milestone 5 verification

- Full CPU suite at the M5 handoff: `489 passed, 5 skipped`, zero warnings. The skipped
  tests are CUDA-gated; this is not a T4 rerun of the M5 implementation.
- M5 implementation and regression documentation are present: safety ladder,
  delayed sticky exact transition, three-pass commit order, tier-aware prefill
  isolation/rescue and compact active batching. The selected T4 symptom and
  measurements that motivated these changes are recorded above.
- The M5 participant run is measured as described above; the requested M5
  12-step rerun was not performed. M6 has not been measured on T4; its
  predicted reduction in Pressure p95 worst gap remains a hypothesis.
- Keep the remaining T4 gates not verified: row-invariance probe; full
  calibration/table gate across judged shapes; T4 `results/practice.json` and
  independent validation; full live-check runtime gate; T4 CUDA exactness and
  parity across traces; 125% latency guards on required practice/official
  traces; and actual score. The participant's 20,227-position calibration
  sample and live-check regression counters do not discharge these gates.

## Milestone 6 verification

- Collection reports 496 tests, including 5 CUDA-gated skips (491 CPU tests).
  The full run completed with `491 passed, 5 skipped in 404.15s`, zero warnings.
  `tests/test_repo_layout.py` passes (4 tests).
- New coverage: `test_default_config_demotes_after_one_rebuild` pins the new
  sticky default, and `test_replay_cap_forces_an_early_rebuild_and_bounds_it`
  proves the cap forces a `d=2` rebuild on a trace whose margins never fall
  back. The tier-ordering fixtures set `tier3_replay_cap=0`, because their
  purpose is the plain tier-1/tier-2/tier-3 timeline, and older ladder tests
  pin `tier3_sticky_after=3` explicitly.
- T4 verification is absent: no M6 run exists, so the predicted `330-500 ms`
  Pressure gap and the replay-cap effect on `guard_tier3_forwards` are
  hypotheses.
- M6 code is present: sticky demotion defaults to the first tier-3 rebuild and
  `tier3_replay_cap=4` routes `d >= 4` directly to tier 3; `0` disables this
  routing cap. Exactness remains guarded by tier-3 replay and M6 edge tests.
- The supplied participant T4 numbers are M5 measurements and motivate the
  change; no M6 T4 outcome is established. The predicted Pressure p95 worst gap
  of roughly `330–500 ms` is a hypothesis, **not verified until the participant
  reruns on T4**.
- T4 row-invariance probe, full calibration/table gate, T4 practice JSON and
  independent validation, live-check runtime, CUDA exactness, M6 exactness,
  latency, replay-bound behavior, score, and all remaining T4 acceptance gates
  stay **not verified**.

## H. Risk register

| Risk | Detection signal | Mitigation |
| --- | --- | --- |
| Guard fallback rate too high | `fallback_rate` > 10% after calibration; Pressure ratio < 2x | Calibrate with more samples; check `margin_hist_by_d`; if Δ is large, adopt the lean exact forward (B.6) |
| KV drift causes tier-3 storms | `guard_tier3_total` per trace > 0.5; `step_wall_ms` spikes | Inspect three-pass ordering, prefill isolation and sticky transition after 3 rebuilds; compare tier-3 totals and pressure gaps before/after M5; Plan B exact decode |
| A1 mismatch (oracle call shape differs) | official Qwen canary mismatch; first mismatch at position 0 | Switch `ORACLE_LOGITS_TO_KEEP`; compare with HF `generate` on the canary input; debug the first different token as the brief says |
| Prefill padding divergence | any prefill-position mismatch in paranoid runs | Design has no prefill padding or batching (rules P1, P2); test `test_engine_exactness_cpu.py` covers non-aligned lengths |
| T4 throughput lower than assumed | measured F1, FB, FC from telemetry differ from I.1 by > 30% | Re-run the simulator with measured costs; tune `k_idle` and `idle_quantum_ms` only (not chunk size) |
| Prefix cache false hit | mismatch on a request with `prefix_hit_chunks > 0` | Exact tuple keys; chunk-aligned; test near matches and partial nodes; `TWO_CLOCKS_ABLATE=prefix_cache` to isolate |
| Driver cadence ambiguity | judge TTFT higher than practice TTFT for queued requests | One bounded iteration per step; driver loop with no sleep while work exists; same quantum for the baseline |
| Colab memory limits | `peak_allocated_mib` > 6,000 or an OOM | Pool 191 MB; trie budget 1 GiB with LRU; predicted peak 3.5 to 4.5 GiB of 15 GiB |
| 90 s deadline | replay time > 45 s in synthetic largest-envelope traces | Optimized makespan is 28% to 46% of baseline; baseline worst case is about 48 s; `ReplayTimeout` test in CI with scripted model |
| Thermal throttling | SM clock drop in `results/t4_env.json`; trial-to-trial spread > 10% | Medians of 3; cool-down pause between workloads; report the spread |
| GC pauses | `step_wall_ms` outliers with no GPU work | `gc.collect()` between trials; `gc.freeze()` after engine creation; no per-step allocation of large Python objects |
| HF internal API change breaks `SlotBatchCache` | `test_kv_pool.py` fails | Pinned `transformers==5.15.1`; fallback to exact decode if the cache class fails at import time (log a warning to stderr) |
| NaN or Inf in the pool | `m1 = -inf` events; exact-path `FloatingPointError` | Zero-filled pool; idle rows attend column 0; masked columns finite |

---

## I. Expected numbers

### I.1 Latency model for the T4

| Quantity | Estimate | Basis |
| --- | --- | --- |
| Weights | 3.09 GB FP16 | 1.54B parameters |
| Decode GPU time (B=1 or B=8) | 10 to 12 ms | weight read at 250 to 300 GB/s (320 GB/s peak) |
| 128-token chunk GPU time | about 16 ms | about 0.39 TFLOP at about 25 TFLOP/s effective |
| HF eager CPU time per forward | 20 to 28 ms | about 400+ kernel launches on a Colab CPU |
| `F1` (B=1 decode forward) | 14 to 28 ms | max of CPU and GPU time |
| `FB` (batched decode forward, 8 rows) | 17 to 32 ms | `F1` plus mask, index_put and margin ops |
| `FC` (128-token chunk) | 30 to 35 ms | GPU time plus launch, partly overlapped |
| `OV` (per-step overhead) | 1.0 to 1.5 ms | Python scheduling |

Baseline step: `n_dec · F1 + FC`. Optimized step with decoders: `FB + FC` (plus rare fallbacks). Optimized idle step: up to `2 · FC`.

### I.2 Predicted results (simulation of the public traces)

| Regime (F1/FB/FC/OV ms) | Burst p95 TTFT baseline → optimized | Pressure p95 worst gap baseline → optimized | Optimized makespan / baseline |
| --- | --- | --- | --- |
| CPU-bound 28/32/35/1.5 | 6,186 → 1,471 ms (4.20x; 3.28x without prefix reuse) | 232 → 68 ms (3.39x) | 28% to 38% |
| GPU-bound 14/17/30/1.0 | 3,357 → 952 ms (3.53x; 2.71x without prefix reuse) | 129 → 48 ms (2.69x) | 33% to 46% |

- Pressure p95 TTFT of the optimized engine: 31% to 42% of baseline. Both guards pass with a wide margin.
- Pressure lower bound on the ratio: `(4·F1 + FC) / (FB + FC)` = 2.2x (CPU-bound) or 1.83x (GPU-bound) when only the 4 steady streams decode.
- Random envelope traces (200 seeds): Burst median ratio 1.98 (CPU-bound) or 1.60 (GPU-bound), p10 about 1.0; expected Burst points 16.7 or 15.5 of 20. Pressure p10 ratio 2.58 or 2.10; expected Pressure points about 20.
- Structural limit: a light trace with one request at a time gives about 1x, because one request's prefill cannot be faster than the oracle-shaped prefill.
- Peak memory: baseline about 3.1 to 3.3 GiB; optimized about 3.5 to 4.5 GiB.
- Fallback rate: below 10% with the initial table; below 3% after calibration (to be measured).

Falsification rule: if a measured public ratio is more than 25% below the band above, re-measure F1, FB and FC from `step_wall_ms`, `decode_ms` and `prefill_ms`, re-run the simulator, and record the cause in `doc/DESIGN.md`.

---

## Open decisions

| ID | Gap in the documents | Recommendation | Reason |
| --- | --- | --- | --- |
| O1 | How much work one `step` should do | One bounded iteration (A.3) | "Delivery at the next driver step includes any delay in TTFT." |
| O2 | Exact oracle call shape (A1), including `logits_to_keep` | Literal chunk loop with `logits_to_keep = 0`; confirm with the official Qwen canary | Matches "runs each request alone with the same chunk size and greedy argmax" |
| O3 | First-token reuse on a full prompt match | Yes, with `EngineConfig.first_token_reuse` to turn it off | Exact under A1; it is the largest Burst gain (4 of 12 public requests) |
| O4 | Tier-3 rebuild inline or spread over steps | Inline | The victim stream waits either way; inline keeps the state machine simple |
| O5 | Speculative decoding in the judged path | Exclude | C.5 |
| O6 | Live mini-trace composition | Configurable `benchmark/mini_trace.json` with a public-derived default | The exact composition is not published |
| O7 | Extra results in `results/practice.json` | Keep extras in separate files | The schema lists exact fields |
| O8 | pytest exit 5 with no tests in M1 | Add `pyproject.toml` and `tests/test_repo_layout.py` in M1 | `AGENTS.md` requires exit 0 before each commit |
| O9 | Decode width | Fixed 8 rows | Stable shapes and one calibration set |
| O10 | Invalid request input | Raise `ValueError` | The envelope says inputs are valid; a loud error beats a wrong stream |

---

### Testing

Focused verification per milestone:

- M1: `pytest -q` exits 0; the `doc/` heading checks in M1 tasks 2 to 4 pass.
- M2: `pytest -q tests/test_greedy.py tests/test_canary.py tests/test_oracle.py tests/test_baseline.py tests/test_replay_driver.py tests/test_metrics.py tests/test_results_schema.py`; `python benchmark/run_practice.py --smoke-cpu --out /var/tmp/practice-smoke.json`.
- M3: `pytest -q` (all CPU tests, zero warnings); `pytest -q -m slow tests/test_stress.py`; probe and calibration scripts in `--smoke-cpu` mode.
- M4: `python benchmark/validate_results.py /var/tmp/practice-smoke.json --summary`; `python benchmark/mini_trace.py --smoke-cpu`.

Integration verification on a Colab T4 (participant):

1. `python benchmark/setup_t4.py`
2. `pytest -q -m cuda tests/test_cuda_gated.py`
3. `python benchmark/probe_row_invariance.py --out results/probe_t4.json`
4. `python benchmark/calibrate_margin.py --out results/calibration_t4.json --write-table two_clocks/margin_table.json`
5. `python benchmark/run_practice.py --out results/practice.json`
6. `python benchmark/validate_results.py results/practice.json --require-t4 --summary`
7. `TWO_CLOCKS_PARANOID=1 python benchmark/run_practice.py --variants optimized --out /var/tmp/paranoid.json` and check `flips_outside_band = 0` in the telemetry.
8. `time python benchmark/mini_trace.py --out results/mini_trace.json` (under 5 minutes).

Pass criteria: every token exact in all trials; both guards pass; Burst and Pressure ratios at least 2x on the public traces; `fallback_rate` and `guard_tier3_total` reported.
