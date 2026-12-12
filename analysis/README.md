# MedMCQA preparation and paired-output analysis

Run commands from the repository root. Dataset preparation uses the standard library. The fitted-model replay uses the packages listed below.

## Active router study and historical configuration

`project-context/protocol-step01.md` is the active protocol: router-only,
disagreement-only and combined models for both aggregation failure and helpful
aggregation. `primary-study.json` records the superseded same-model plan. The routed primary run completed on 4,178 questions with the seed-0 manifest and a two-percentage-point tolerance. The measured allocation is recorded in [the GPU ledger](../experiments/gpu-budget.json).

`recruit_agents.py --log-router` now records the actual normalized sampling
distribution, maximum probability and fallback flag in its solver CSV. The flag
is opt-in and preserves the draw sequence and RNG state. Annotation and matched
profile inputs must exist before this command can run. The analysis consumes
these CSV fields, validates the probability vector, and stores it in each record.
Manual smoke fixtures continue to have null router information.

```bash
python3 -m unittest discover -s analysis -p 'test_*.py'
python3 analysis/prepare_medmcqa.py dataset \
  --test test_data/MedMCQA_test.json \
  --train test_data/MedMCQA_train.json \
  --exposed-csv smoke-runs/medmcqa-step03/run/fixture_medmcqa_smoke.csv \
  --output analysis/medmcqa-data
python3 analysis/prepare_medmcqa.py records \
  --run-dir smoke-runs/medmcqa-step03/substitute-JOBID \
  --splits analysis/medmcqa-data/split_manifest.json
```

## Dataset audit and provisional splits

Question IDs are SHA-256 hashes of NFKC-normalized, case-folded question text
with whitespace collapsed. Choices are already embedded in upstream question
text. Duplicate rows share an ID and split. Label conflicts and exact-normalized
train overlap are excluded from experimental splits. Smoke-exposed questions
are reserved as `development_smoke`, never held out. Add all previously exposed
questions to the exposure CSV before freezing a primary-run split.

Split assignment hashes `seed:question_id` into provisional 60/20/20 ranges;
counts are approximate proportions rather than exactly sized samples. This
is stable under row reordering and adding unrelated questions. Seed defaults
to 0. The manifest stores source-row indices and exclusion/exposure flags.
Dataset files and exposure CSV are hashed in the audit. External provenance,
near-duplicates, and checkpoint training contamination remain unverified.

## Question-record schema (version 1.1)

`question-records.jsonl` contains one record per CSV row:

- `question_id`, `source_index` (row within this run), `run_id`, `split`,
  `question`, `gold_answer`.
- `experts`: ordered draw list with `slot` (zero-based), solver, source column,
  raw output, normalized answer, parse status, model, prompt/output token counts,
  finish/stop reason, batch generation duration, token cap, and thinking mode.
- `aggregator`: the same response fields.
- `router`: full candidate probabilities, maximum probability, and fallback
  provenance when logged. Probabilities must sum to one and each selected
  expert must have positive probability. Confidence is computed over the full
  distribution, including experts not selected in the three draws.
- `features`: only pre-aggregation information: modal disagreement, normalized
  entropy, selected/unique expert counts, valid/invalid answer counts, and
  nullable router confidence. Manual fixtures have no router probabilities;
  confidence is never invented.
- `vote`: modal valid answer, tie flag, and distinct-expert sensitivity vote.
- `labels`: vote/aggregation correctness, aggregation failure, helpful,
  harmful, neutral, and net gain. These and the gold answer must never be
  policy inputs.
- `paired_eligible`: false when any selected expert or aggregator output is
  missing. Missing records are excluded from paired metrics with coverage
  reported; present but invalid/truncated outputs count as incorrect.

The upstream writer labels repeated draws in reverse (`answer_N` first), so
column order is not draw order. We reconstruct the draw order before voting.
Ties select the earliest valid draw among tied answers. Distinct-expert voting
retains the first draw for each expert, even when that first draw is invalid.

## Strict parsing and quality checks

Require `answer is (A)` through `(D)`, case-insensitive, outside a completed
thinking block. The last explicit answer wins. A `length` finish reason is
invalid, even if an earlier explicit answer appears. Unclosed thinking blocks,
missing text and absent explicit answers receive separate statuses. No letter
is guessed from reasoning. Older runs without generation telemetry have null
token/finish fields; truncation cannot be established solely from token count.

Modal disagreement is `1 - max(valid counts)/valid draws`; normalized entropy
uses `log(4)`. Both are null when no valid expert answers exist. The summary
reports that coverage, ties and parse failures alongside accuracy and outcomes.
Telemetry is matched against raw responses and rejected on missing, duplicate,
unmatched, or mismatched events. Aggregation/reference/CSV row counts must match.

## Timing and cost

`generation-events.jsonl` is generated by the isolated vLLM smoke copies.
The timer surrounds `llm.generate`; it excludes model loading and most startup.
Batch duration is repeated per response for association, **not per-question
latency**. Summary durations count each solver batch once. Token totals are
measured generated/request tokens, not dollar cost; expert generation remains
necessary even when a future policy bypasses aggregation. Original batch logs
contain full job runtime. `analysis-summary.json` hashes input artifacts.

## Scope

This directory contains the dataset and smoke diagnostics, the routed scorer,
and the CPU-only calibration and policy evaluator. The five development
questions and repeated draws from a single model are smoke evidence. The
historical same-model settings in `primary-study.json` are superseded.
The dataset audit's
"provisional" wording records its creation state; the exact manifest hash is
now approved without rewriting that historical artifact.

## Routed primary collection scoring (Steps 06–07)

Use the saved predictions from Cheaha job `41603829`. The [CPU replay below](#reproduce-the-completed-primary-run) creates all outputs in a new directory.

The output directory must be new. `features.csv` contains identifiers,
pre-aggregation features, and vote diagnostics. `outcomes.csv` contains
paired eligibility and outcome labels, keyed by question ID, source index and
split. `summary.json` records source hashes, coverage, repeats, ties, and
the paired correctness table. A generated but invalid response scores
incorrect and contributes no expert vote. An absent response, recorded as
`missing`, excludes the row from paired outcome analysis. Blank feature
values indicate that no valid expert answer was available. The distinct-expert
analysis uses each solver's first draw, even when that draw is invalid.

The scorer processes only fit and validation records. Freeze the policy
using validation before enabling held-out scoring in a separate step.

## Model fitting, policy freeze, and held-out replay (Steps 08–10)

The freeze command uses fit alone to standardize predictors and fit L2
logistic regression (C=1, no additional recalibration). It compares router
confidence, disagreement plus entropy, and the combined predictors, for both
aggregation failure and helpful aggregation. The same analysis is repeated
with the first draw per distinct expert. A model uses paired rows with every
requested predictor available. Unsupported models and undefined discrimination
metrics are represented by nulls. Validation reports coverage, prevalence,
AUROC, average precision as AUPRC, Brier score, and ten equal-width reliability
bins. See [Huang et al.](https://pubmed.ncbi.nlm.nih.gov/32106284/) and the
[scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html).

The primary adaptive policy uses the combined helpful-aggregation model.
Validation considers the always-call rule and every distinct eligible score
as an inclusive skip threshold. It selects the largest feasible skip set
within the 2-percentage-point absolute accuracy-loss limit. Equal scores move
together, and a missing vote or missing score forces aggregation for the
threshold policies. The raw-disagreement baseline tunes under the same
constraint. Matched random bypass samples exactly the adaptive skip count,
uniformly without replacement from questions with a valid vote, using seeds
0–99. Always-vote uses voting on every question, so missing votes are incorrect.

The freeze saves validation probabilities, reliability, fitted scaler and logistic parameters, exact thresholds, seeds, and input/code hashes before held-out scoring.

The held-out command checks the frozen signatures before any held-out scoring.
It writes held-out probabilities, metrics and policy comparisons, a reliability
plot, and accuracy versus call rate. The paired 95% bootstrap intervals
resample per-question accuracy differences from the fixed policies. Matched
random reports a seed-to-seed range. The policies are replayed against the same
saved outputs, so call count is a cost proxy and expert generation is fixed.

## Reproduce the completed primary run

The grading source includes the predictions from Cheaha job `41603829`, the reference, the split manifest, and the archived policy. From the project root, create a Python 3.11 environment and install the reference versions:

```bash
venv=$(mktemp -d)
python3.11 -m venv "$venv"
source "$venv/bin/activate"
python -m pip install -r analysis/requirements.txt
```

Run the following block in Bash. It reads the included predictions and writes to a fresh directory. If the predictions are absent and you have access to the original Cheaha run, set `CHEAHA_PREDICTIONS` to your SSH source (for example `cheaha:skillmoe-routed-v1/experiments/runs/routed-primary/evaluate-records.json`). The optional download is verified before use.

```bash
set -eu
archive=experiments/runs/routed-primary
replay=$(mktemp -d)
records="$archive/evaluate-records.json"
if [ ! -f "$records" ]; then
  scp "${CHEAHA_PREDICTIONS:?Provide the saved prediction source}" "$replay/download.part"
  records="$replay/download.part"
fi
python - "$records" <<'CHECK'
from hashlib import sha256
from pathlib import Path
import sys
if sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != "2cf3bf2f326d402c5f69c0848d1ac30165113f81817d2cee47d6ecdd577a2e64":
    sys.exit("Prediction checksum mismatch")
CHECK
python analysis/score_routed.py "$records" "$replay/fit-validation"
python analysis/evaluate_routed.py freeze "$replay/fit-validation" "$replay/policy"
python analysis/evaluate_routed.py held-out "$records" "$archive/policy/frozen-policy.json" "$replay/held-out"
python analysis/supplement_routed.py "$records" "$archive/policy/frozen-policy.json" "$replay/supplement.json"
python output/build-poster.py --run-dir "$archive" --output "$replay/poster.pdf"
printf 'Replay outputs in %s\n' "$replay"
```

The freeze step independently re-estimates model parameters from fit and thresholds from validation. The last two analyses use the archived full-precision policy so a different numerical library cannot change the reported intervention. Compare the new and archived policy files with `cmp` in the reference environment. ReportLab rebuilds the 36 × 24 inch PDF from the saved reports.

Paired coverage was 2,507/2,507 fit, 831/831 validation, and 840/840 held-out.
The primary helpfulness threshold froze at 0.3177912503. Validation skipped
826/831 calls at 66.19% accuracy versus 68.11% for always aggregating.

| Held-out draw-level policy | Accuracy | Aggregator calls | Skip rate |
| --- | ---: | ---: | ---: |
| Always aggregate | 64.64% | 840 | 0.00% |
| Always vote | 63.81% | 0 | 100.00% |
| Matched random, mean over 100 seeds | 63.81% | 7 | 99.17% |
| Raw disagreement | 64.29% | 62 | 92.62% |
| Frozen calibrated | 64.17% | 7 | 99.17% |

The calibrated policy changed accuracy by −0.48 percentage points
(95% paired bootstrap interval −2.38 to +1.43). Its point estimate met the
two-point tolerance. The first-draw-per-distinct-expert sensitivity policy
skipped 88.45% and lost 2.38 points, exceeding the tolerance.

| Held-out target / features | AUROC | Average precision | Brier |
| --- | ---: | ---: | ---: |
| Aggregation failure / router | 0.516 | 0.362 | 0.229 |
| Aggregation failure / disagreement | 0.666 | 0.477 | 0.206 |
| Aggregation failure / combined | 0.675 | 0.505 | 0.206 |
| Helpfulness / router | 0.554 | 0.060 | 0.043 |
| Helpfulness / disagreement | 0.819 | 0.160 | 0.039 |
| Helpfulness / combined | 0.817 | 0.263 | 0.039 |

Router-only scored 840 questions. Models using disagreement scored 839
because one question had no valid vote. Helpful aggregation was rare
(38/840). The held-out JSON records calibration bins and coverage.
Skipped calls are a replay cost proxy. Expert generation is fixed across policies.

Andrew DePass contributed the Cheaha adaptation, experiment execution, scoring,
calibration, and policy evaluation.

### Verification

A clean local source archive of `fc02fb7`, with the working scoring and
evaluation files copied into it, reproduced both the frozen policy and the
held-out JSON byte for byte. The frozen policy SHA-256 was
`be984d993e32b53c88d4645257fb9b2e42867e39f764ae7c66da80b1717c0468`.
A clean extraction of the grading source reproduced all 11 original CSV, JSON and PNG artifacts, the overlap/cost supplement, and the 36 × 24 inch poster byte for byte. The 11 analysis and collection unit tests passed. The numerical replay used Python 3.11.16 with the reference scientific packages. The PDF build used ReportLab 4.4.9. On Cheaha the archived `fc02fb7` source passed both read-only validators against the original stage caches. The full final grading archive was verified locally.

### Descriptive breakdown by answer agreement

These counts describe the held-out replay after the policy threshold was frozen.
Agreement is computed over valid expert answers.

| Expert answers | Questions | Vote correct | Aggregator correct | Helped | Harmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Valid answers agree | 480 | 368 | 371 | 3 | 0 |
| Valid answers disagree | 359 | 168 | 172 | 35 | 31 |
| No valid expert answer | 1 | 0 | 0 | 0 | 0 |

Disagreement identifies questions on which aggregation is more likely to change
correctness in either direction. It accounts for 35 of 38 helpful outcomes and
all 31 harmful outcomes. The helpfulness model's combined features increased
average precision over disagreement alone even though its AUROC was slightly
lower. These results describe MedMCQA and this checkpoint pool.


## Cross-split overlap and post-hoc sensitivity

The frozen manifest hashes the complete question, including choice order and punctuation. We audited all 504 training and 4,183 reference rows with two outcome-independent matching rules. Both use NFKC normalization, case folding, and sequences of word characters. The stricter rule also requires the same multiset of normalized choice texts. The broader rule accepts the same stem with different choices. We compared keyed answer **text** after finding the groups.

Four pairs shared stems and choices across partitions. Three linked fit to validation (zero-based source indices 3331/2754, 455/2966, and 3212/925). The doxycycline pair 455/2966 has conflicting keys despite identical choices. Validation 2342 and held-out 2340 have reordered choices and the same keyed answer text. The stem-only rule found seven cross-split groups in total. Neither rule found a training match across partitions. Paraphrases and checkpoint pretraining overlap remain outside this check.

For each evaluation split we excluded rows matching any earlier partition in the order training, exposed smoke, fit, validation, held-out. Neither the models nor the thresholds were re-estimated. This post-hoc analysis tests the influence of the identified evaluation rows. It cannot undo their prior presence during development.

| Screen | Validation retained | Held-out retained | Calibrated correct | Always aggregate correct | Calls / skips | Paired difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original manifest | 831 | 840 | 539 (64.17%) | 543 (64.64%) | 7 / 833 | −0.48 pp |
| Stem and choices | 828 | 839 | 538 (64.12%) | 542 (64.60%) | 7 / 832 | −0.48 pp |
| Stem only | 827 | 837 | 536 (64.04%) | 540 (64.52%) | 7 / 830 | −0.48 pp |

The paired 95% intervals were −2.38 to +1.43 points for stem-and-choices matching and −2.39 to +1.43 for stem-only matching. Both cross the two-point loss boundary. All policies, fixed thresholds, intervals, group members, and excluded indices are in the [supplement](../experiments/runs/routed-primary/supplement.json). The original 840-question [results](../experiments/runs/routed-primary/held-out/held-out.json) remain the primary analysis.

## Measured generation and allocated time

| Scope and stage | Responses | Prompt tokens | Output tokens | Timed batches | Generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full primary collection, experts | 12,534 | 1,672,479 | 1,673,981 | 393 | 1,198.45 |
| Full primary collection, aggregator | 4,178 | 2,346,585 | 572,077 | 131 | 504.57 |
| Held-out, experts | 2,520 | 335,462 | 337,826 | — | — |
| Held-out, aggregator | 840 | 472,672 | 114,263 | — | — |

Generation seconds sum the measured duration once per job and batch ID. Mixed-split batches prevent a direct timing attribution to held-out rows. Token totals come from the original generated responses. Every policy requires expert generation. The 833 bypasses are a replayed call count. The full primary job used 2,689 allocated GPU-seconds including cleanup. Across both pilots, profiling, recruited smoke and primary collection, the total was 5,722 of 28,800 seconds. The pilot throughput projections are historical estimates.
