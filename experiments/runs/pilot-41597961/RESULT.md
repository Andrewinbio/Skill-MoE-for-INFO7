# Initial biomedical-pool pilot — budget gate not passed

Slurm job `41597961` completed with exit `0:0` in **17m43s**. The budget ledger
conservatively charges **17m48s** including extern cleanup: **0.2967 GPU-hours**,
leaving **7.7033** of the eight-GPU-hour cap. No full profiling or primary
evaluation has started.

## Pool and environment

| Role | Checkpoint | Revision |
|---|---|---|
| Expert / aggregator | Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |
| Expert | lighteternal/biodecision-v2-4b | 181a2148dd6e8b815f220b2a090c27b6f69b4b9c |
| Expert | unsloth/medgemma-27b-text-it | b780610baf99c087ba3719a77cf0dacec7261a65 |

All loaded separately on an A100 80 GB. Runtime versions: vLLM 0.28.0+cu129,
PyTorch 2.13.0+cu129, Transformers 5.15.1. BF16, eager execution,
max_model_len=8192, max_num_seqs=8, GPU utilization=0.85, seed=0,
temperature=0.7, output cap=4096, enable_thinking=False where supported.

Inputs: the five already-exposed development questions and 12 seed-0 sampled
rows from the 504-row training file. Full indices and question-only worker
inputs are in `pilot-inputs.json`, written before inference. No held-out
question was used; gold labels were omitted from worker inputs. Qwen keyword
timing used five annotations per training question (60 requests).

## Measurements

| Stage | Load seconds | Development answers parsed | 12-row training generation seconds | Training answers parsed |
|---|---:|---:|---:|---:|
| Qwen3 | 67.78 | 4/5 | 19.58 | 12/12 |
| BioDecision | 136.09 | 3/5 | 31.12 | 10/12 |
| MedGemma | 93.49 | 5/5 | 272.91 | 12/12 |
| Qwen3 aggregation | 41.11 | 4/5 | — | — |

Five aggregator requests took **17.62 seconds**; 60 keyword requests took
**3.98 seconds**. Parsing here requires the literal explicit parenthesized
answer pattern. Qwen's two rejected answers used Markdown around the answer.
Three BioDecision answers used an explicit unparenthesized letter, and one
development response hit the 4096-token cap. These are retained as failures
under the pilot parser; they were not silently rescored or regenerated.

**Peak GPU memory is unavailable for this run.** The monitor passed a UUID
without the `GPU-` prefix, so nvidia-smi rejected it. The current pilot script
normalizes the prefix for the next allocation; this fix has not yet produced
a measured peak. vLLM logged model-loading memory of **15.27 / 7.99 / 50.74 GiB**
for Qwen/BioDecision/MedGemma. Those numbers are **not peak GPU memory**.
The original executed source is preserved as `executed_pilot.py` and matches
the script hash in the manifest.

## Conditional cost estimate

Extrapolation uses observed batch elapsed time per response, not advertised
model throughput. The router draw distribution is not yet known.

- Profiles on all 504 training questions, all three models: **3.78 GPU-hours**.
- Five keyword draws per training/evaluation question: **0.43 GPU-hours**.
- 4,178 evaluation questions, three expert slots, equal expected draw shares:
  **31.30 GPU-hours** for expert generation.
- Aggregation on 4,178 questions: **4.09 GPU-hours**.
- Total balanced scenario including pilot and one future load per stage:
  **39.98 GPU-hours**, before further retries/routing overhead.
- Even the hypothetical all-draws-to-fastest-model scenario needs **9.77 hours**
  for evaluation plus aggregation at these measured settings, before profiling.

These are small-sample estimates, not predictions guaranteed to hold for the
full dataset. Longer batches, compiled execution, response lengths and actual
routing shares can change throughput materially. The evidence does not justify
starting either full run under the current budget. Reducing only the profile
training set would not resolve the observed evaluation bottleneck.

## Proposed next pilot

Replace MedGemma with cached **QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ**,
revision `c58857a7f41c0920f73d1b56678640f9c02017d7`, subject to user approval
and runtime testing. This is a lower-memory sparse alternative (~16.8 GB cached
weights versus ~54.0 GB), not a smaller total-parameter model; it has about 3B
active parameters and is coding-oriented rather than biomedical-specialized.

Also pilot larger batches/compiled execution, corrected memory monitoring and
more explicit final-answer formatting before choosing a profiling subset.
Do not assume replacement alone meets the cap. A fixed seeded profile subset
will be selected only after throughput estimates leave sufficient time for
evaluation and aggregation. The study remains a three-model adaptation of
Skill-MoE, with real profile-derived routing still to be implemented.
