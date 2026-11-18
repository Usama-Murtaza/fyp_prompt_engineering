# Pilot report

Date of run: 2026-11-18, 19:21-20:07 UTC (45.7 minutes). Run ID: `pilot-20261118T192122Z`.
Data: `results/pilot/pilot_results.csv`, `pilot_results_raw.jsonl`, `pilot_batches.jsonl`, `pilot_schedule.csv`.
Environment check immediately before the run: PASS (`logs/environment_20261118_192122.json`).

## Purpose (proposal Section 2.12, phase 3)

Validate the pipeline before the main experiment: correct models and settings, parser behaviour on real
output, recording of metrics, runtime and memory, and technical failures. Pilot accuracies are NOT results:
each cell has only 10 items and they are not used in any analysis.

## Design

- 30 pilot items (10 per benchmark), drawn from the evaluation splits but disjoint from the frozen main sample.
- All 12 treatments (Table 2.2), replication 1 only (seed 101): 36 batches, 360 queries.
- Batches executed in a randomised order (fixed seed), models unloaded on every switch.
- Settings as frozen: raw mode, num_ctx 4096, num_predict 256 (512 for chain-of-thought), top_p default.

## Technical outcome

| Check | Result |
|---|---|
| Queries completed | 360 / 360 |
| Query errors (timeouts, HTTP, model mismatch) | 0 |
| Unique observation IDs | 360 (no duplicates) |
| Model identity (requested = reported) | 180 small, 180 large, all matching |
| GPU share while running | 3B 100.0% on every batch; 8B 75.3% on every batch |
| Answers cut off at the token limit (`done_reason = length`) | 8 / 360 |

## Parser behaviour on real output

- Parsed successfully: 341 / 360 (94.7%). Not parseable (`no_marker`): 19 / 360 (5.3%), all scored incorrect.
- Hand-check: 30 parsed answers (10 per strategy, random seed 7) were inspected; in 30 / 30 the extracted
  answer is the value after the final `Answer:` marker, as the strict rule specifies.
  File: `results/pilot/parser_handcheck_sample.csv` (column `your_check` is for the researcher's own check).

Causes of the 19 unparseable answers (each inspected individually):

| Cause | Count | Where |
|---|---|---|
| Cut off at the token limit before an `Answer:` line | 8 | 5 chain-of-thought at 512 (one MMLU calculus item in all 4 CoT conditions; one GSM8K pension item, 8B); 3 few-shot 8B at 256 (2 MMLU, 1 GSM8K; the 8B reasoned instead of answering) |
| Safety refusal ("I can't provide an answer that may promote ... harmful behavior") | 4 | 3B, CommonsenseQA zero-shot, 2 items x 2 temperatures |
| Did not answer ("I'm ready to answer the questions") | 4 | 3B, MMLU few-shot, temperature 0.8 |
| Correct reasoning but no `Answer:` line | 3 | 8B few-shot GSM8K (2), 3B chain-of-thought GSM8K (1) |

## Behaviours relevant to interpreting the main experiment

1. **8B reasons in the few-shot condition on GSM8K.** 13 / 20 few-shot GSM8K answers from the 8B model
   exceeded 20 tokens (worked reasoning), despite the instruction to give only the final answer and
   answer-only exemplars. The 3B did so in 1 / 20. The few-shot level therefore partly behaves like
   chain-of-thought for the larger model on arithmetic; this bears on H1 and H4 and must be reported.
2. **3B re-answers the exemplar questions.** In 9 / 20 MMLU and 3 / 20 CommonsenseQA few-shot answers the 3B
   model produced 3-4 `Answer:` lines (answering the examples again, then the target). Where 4 answers were
   given, the final one corresponds to the target question, which is what the last-marker rule extracts.
3. **Safety refusals by the 3B model** on some CommonsenseQA items (e.g. a question about a motive for murder).
   These are genuine model behaviour and are scored incorrect.
4. **Chain-of-thought truncation at 512 tokens** affected 5 / 120 chain-of-thought answers (4.2%).

## Measured runtime projection for the main experiment

Per-condition mean query time (wall clock minus model-load time) from the pilot, multiplied by 200 items
x 3 replications:

| Strategy | 3B | 8B |
|---|---|---|
| zero-shot | 0.3 h | 0.9 h |
| few-shot | 0.7 h | 5.4 h |
| chain-of-thought | 5.8 h | 26.6 h |

Model loads: 25 observed, mean 9.3 s; 107 switches in the main schedule ~0.3 h.
**Total ~40 h at 200 items per benchmark** (~30 h at 150; ~20 h at 100). 8B chain-of-thought is two-thirds
of the cost. Estimate based on 10 items per cell; actual time may differ.

## Changes made after the pilot

None to prompts, parser or settings (as of this report). Fixing the observed behaviours by changing prompts
after seeing pilot answers would amount to tuning on the pilot; they are reported as findings instead.
