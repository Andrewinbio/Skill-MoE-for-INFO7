# Biomedical-pool feasibility pilot

The project owner approved piloting Qwen3-8B, BioDecision-v2-4B and
MedGemma-27B-text-it with Qwen3 aggregation before any full profiling or
evaluation. All new pilot/profiling allocations count toward eight GPU-hours.

- `biomedical_pilot.py`: isolated per-model workers; fixed development and
  seeded training inputs; explicit revisions; output and timing records.
- `biomedical-pilot.sbatch`: 30-minute, one-A100 Slurm allocation; configurable
  repository, container and cache roots through `SKILL_MOE_ROOT`,
  `SKILL_MOE_IMAGE`, `SKILL_MOE_HUB`.
- `gpu-budget.json`: allocation accounting; overlapping Slurm steps are not summed.
- `summarize_pilot.py`: measured-throughput scenarios and remaining budget.
- `runs/pilot-41597961/RESULT.md`: first pilot results and proposed replacement.

The first pilot completed, but its projected cost exceeded the budget. The replacement pilot used Qwen3-8B, BioDecision-v2-4B and QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ with Qwen3 aggregation. Job `41599259` used 32 training questions and the five exposed development questions. Both pilots kept reference answers out of generation prompts.

To inspect the first pilot with the current summarizer, write a new file. The historical summary preserves the decision wording and fields used at the time. For the replacement pilot, use `--allocated-seconds 643 --prior-gpu-seconds 1068`.

```bash
pilot_output=$(mktemp -d)
python3 experiments/summarize_pilot.py experiments/runs/pilot-41597961 --allocated-seconds 1068 --output "$pilot_output/summary.json"
```

## Routed collection on Cheaha

The replacement pilot passed the feasibility check. The pinned Qwen3-8B,
BioDecision-v2-4B, and Qwen3-Coder-A3B-AWQ pool uses Qwen3-8B as aggregator.
The deployed source, data, split manifest, and MiniLM encoder were SHA-256
verified in `~/skillmoe-routed-v1`. Run artifacts live under
`experiments/runs/routed-primary` in that directory.

- Profiling job `41603728`: completed, 752 GPU-seconds charged; all 504
  training rows have keywords, and all three checkpoint-matched profiles
  were independently recomputed from their training outputs. Strict parse
  counts were 504/504 Qwen, 496/504 BioDecision, and 504/504 Coder.
- Recruited smoke job `41603767`: completed, 570 GPU-seconds charged. All
  15 expert and five aggregator responses parsed. Draw counts were 3 Qwen,
  9 BioDecision, and 3 Coder; actual router confidence ranged from 0.5290
  to 0.7813. Repeat execution preserved all response caches, routes, and
  final smoke records byte-for-byte. Both scoring paths got 5/5 on the
  five previously exposed examples; this is a development check.
- Primary job `41603829`: completed with exit `0:0`. Structural validation
  confirmed 4,178 questions, 12,534 expert outputs, and 4,178 aggregator
  outputs. The reconciled ledger charges 5,722 GPU-seconds across the study.
  The saved `evaluate-records.json` supports [CPU reproduction and held-out
  replay](../analysis/README.md#reproduce-the-completed-primary-run).

The collector is a Skill-MoE adaptation with deterministic per-request seeds,
concise prompts, and a pinned three-model pool. Collection produces response and
routing records; primary labels are joined later for the planned paired analysis.

## Reproduce on Cheaha

The checkout includes the pinned MedMCQA train and reference datasets in
`test_data/` and the seed-0 split manifest in `analysis/medmcqa-data/`.
The collector checks the training data, reference data, and split manifest
before freezing the run manifest. It verifies the staged encoder before routing.

The batch scripts use Cheaha's shared vLLM Singularity image and Hugging Face
cache by default. The required snapshots are pinned in
`REPLACEMENT_MODELS` in [biomedical_pilot.py](biomedical_pilot.py).
If using another accessible cache, set `SKILL_MOE_HUB` to its Hugging Face hub
directory with these exact snapshot IDs:

| Model | Snapshot |
| --- | --- |
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| lighteternal/biodecision-v2-4b | `181a2148dd6e8b815f220b2a090c27b6f69b4b9c` |
| QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ | `c58857a7f41c0920f73d1b56678640f9c02017d7` |

Run `python3 experiments/stage_minilm.py` from the checkout on a networked
host to obtain the pinned MiniLM encoder. If staging on another machine,
copy `experiments/model-cache/all-MiniLM-L6-v2/` with its generated
`source-manifest.json` into the Cheaha checkout.

For a new collection, run these commands from a separate Cheaha checkout.
The smoke job depends on successfully completed profiling:

```bash
export SKILL_MOE_ROOT="$PWD"
profiles_job=$(SKILL_MOE_PHASE=profiles sbatch --parsable experiments/collection.sbatch)
sbatch --dependency="afterok:${profiles_job%%;*}" experiments/recruited-smoke.sbatch
```

The smoke job uses only the five exposed development questions, validates
response counts and checkpoint identity, and checks that a repeat preserves
the cached responses and routes. A fresh evaluation allocation uses
`SKILL_MOE_PHASE=evaluate sbatch experiments/collection.sbatch` after
profiling and smoke validation. The completed study can be reproduced using
the saved predictions and CPU replay.

To validate the existing Cheaha collection without allocating a GPU, mount a
clean source tree and the saved run artifacts read-only:

```bash
source /etc/profile.d/modules.sh
module load Singularity/3.5.2-GCC-5.4.0-2.26
saved="$HOME/skillmoe-routed-v1/experiments/runs/routed-primary"
image=/data/project/nlplabs/singularity_images/vllm.sif
singularity exec --cleanenv --bind "$PWD:/workspace:ro,$saved:/saved:ro" "$image" \
  python3 /workspace/experiments/validate_primary_collection.py /saved
singularity exec --cleanenv --bind "$PWD:/workspace:ro,$saved:/saved:ro" "$image" \
  python3 /workspace/experiments/validate_routed.py /saved --smoke
```

The historical substitute-model wrapper is separate from this routed smoke
test. Its original configuration is preserved at revision `fc02fb7`.
The current wrapper resolves the checkout and dependency directories from the
submission environment.

A fresh source archive of commit `fc02fb7` passed both read-only checks on
Cheaha against the saved artifacts. The
primary validator matched all 4,178 questions to the split manifest and
verified all 12,534 expert outputs and 4,178 aggregator outputs against their
caches. Strict parsing accepted 12,451 expert answers and 4,177 aggregator
answers. The smoke validator accepted all 15 expert and five aggregator
answers. No Slurm job was submitted for these checks.
