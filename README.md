# INFO 762: Skill-MoE aggregation and calibration

The primary INFO 762 experiment is complete. It uses trained skill profiles
to route MedMCQA questions to Qwen3-8B, BioDecision-v2-4B, and Qwen3-Coder-A3B-AWQ,
with Qwen3-8B aggregation. See the [active protocol](project-context/protocol-step01.md),
[Cheaha collection notes](experiments/README.md), and
[CPU replay instructions and results](analysis/README.md#reproduce-the-completed-primary-run).

On 840 held-out questions, the frozen calibrated policy skipped 833 calls
(99.17%) at 64.17% accuracy versus 64.64% for always aggregating.
Always voting also met the two-point tolerance on this held-out split.
Counting only the first draw per distinct expert increased the loss to 2.38 points. The primary paired 95% interval (−2.38 to +1.43 points) crosses the two-point loss boundary.

Four question pairs share a normalized stem and the same choices across splits. One fit/validation pair has conflicting answer keys. With the original policy fixed, removing the held-out match gave 64.12% versus 64.60% on 839 questions. A broader stem-only screen gave 64.04% versus 64.52% on 837. The policy used seven aggregator calls in each replay. [Overlap analysis and measured costs](analysis/README.md#cross-split-overlap-and-post-hoc-sensitivity)

The original held-out expert draws generated 337,826 tokens and the aggregator generated 114,263. The 99.17% skip rate measures aggregator calls in replay. Deployment speedup remains unmeasured.

## Reproduce the course project

- **CPU replay.** From the grading source or branch `info762-experiments`, use the included MedMCQA reference and split manifest,
  saved predictions from Cheaha job `41603829`, and
  `analysis/requirements.txt`. The [replay instructions](analysis/README.md#reproduce-the-completed-primary-run)
  regenerate the tables and figures without using a GPU.
- **Cheaha setup and smoke test.** See the [collection commands](experiments/README.md#reproduce-on-cheaha)
  for pinned models, the shared container and cache, the five-question smoke
  run, and CPU-only validation of saved artifacts.
- **Presentation.** [36 × 24 inch poster](output/pdf/skill-moe-poster.pdf) · [90-second walkthrough and Q&A](output/poster-walkthrough.md). Run `python output/build-poster.py` from the repository root to rebuild from the archived reports. Print at actual size, landscape.

Andrew DePass adapted the collector for Cheaha, conducted the experiments, and
developed the scoring, calibration, and policy evaluation. Course-project code
commits include `49a28c6`, `065a91a`, and `fc02fb7`.

The course pipeline uses the pinned Cheaha snapshots in the collection notes. The original upstream entry points below use the default model cache or the directory in `SKILL_MOE_MODEL_CACHE`.

The original upstream project documentation follows.

# [Skill-Based Mixture-of-Experts: Adaptive Routing for Heterogeneous Reasoning via Inferred Skills](https://arxiv.org/abs/2503.05641)

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2503.05641)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Justin Chih-Yao Chen*](https://dinobby.github.io/) | [Sukwon Yun*](https://sukwonyun.github.io/) | [Elias Stengel-Eskin*](https://esteng.github.io/) | [Tianlong Chen](https://tianlong-chen.github.io/) | [Mohit Bansal](https://www.cs.unc.edu/~mbansal/)

*Equal contribution

<div align="center">
  <img width="1000" alt="Symbolic Mixture-of-Experts Architecture" src="https://i.imgur.com/83vc7bz.png">
</div>

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Running Experiments](#running-experiments)
  - [Shared Arguments](#shared-arguments)
  - [Step-by-Step Guide](#step-by-step-guide)
- [Quick Start with Pre-Generated Outputs](#quick-start-with-pre-generated-outputs)
- [Citation](#citation)

## Overview
This repository contains the implementation of Symbolic Mixture-of-Experts, a novel approach for adaptive skill-based routing to enable scalable heterogeneous reasoning across multiple domains.

## Installation
This repository is tested on Python 3.10.12. All dependencies can be installed as follows:

```bash
pip install -r requirements.txt
```

## Running Experiments

### Shared Arguments
- `--task`: Specifies which dataset to run. Options include:
  - `MMLU_Pro`
  - `AIME24`
  - `GPQA`
  - `MedMCQA`
- `--gpus`: Number of GPUs to use for the experiment
- `--seed`: Random seed for reproducibility

### Step-by-Step Guide

#### Step 1: Annotate Keywords
Annotate keywords for the validation and testing data:
```bash
python annotate_keywords.py
```

#### Step 2: Create Model Profiles
Create profiles for all models:
1. Edit `run_create_profile.sh` to ensure that the `--task` and `--gpus` arguments are correct
2. Run the script:
```bash
bash run_create_profile.sh
```

#### Step 3: Create Aggregator Benchmark
Create the aggregator benchmark for all models:
1. Edit `run_bench_aggr.sh` to ensure that the `--task` and `--gpus` arguments are correct
2. Run the script:
```bash
bash run_aggr_bench.sh
```

#### Step 4: Recruit Experts
Recruit experts for each instance:
```bash
python recruit_agents.py --task GPQA --seed 0
```

#### Step 5: Generate Initial Responses
Generate the initial responses from the k experts:
```bash
CUDA_VISIBLE_DEVICES=0 python expert_inference.py --task GPQA --gpus 1 --seed 0
```

#### Step 6: Aggregate Outputs
Use the aggregator to generate the final output and evaluate the results:
```bash
CUDA_VISIBLE_DEVICES=0 python aggregate.py --task GPQA --aggregator QwenR1 --gpus 1 --seed 0
```

The aggregator we use for each task can be found in the following table (and Table 9 in the paper):

| Dataset | Model |
|------|-------|
| MMLU-Pro | LlamaR1 |
| AIME | QwenR1 |
| GPQA | QwenR1 |
| MedMCQA | Qwen |

## Quick Start with Pre-Generated Outputs
You can skip Steps 1-4 by downloading the stored outputs here ([Google Drive](https://drive.google.com/file/d/1niCr2H7eec7CDMM6cvyK3pJoEXOFkLa1/view?usp=sharing)). 

Extract all files in `skill.zip` and placing all the folders in the root directory of this project:

```bash
unzip skill.zip
```

After extraction, you can proceed directly to Steps 5-7 to complete the experiment.

## Citation
If you find this work useful, please consider citing us:

```bibtex
@article{chen2025skillmoe,
  title={Skill-Based Mixture-of-Experts: Adaptive Routing for Heterogeneous Reasoning via Inferred Skills},
  author={Chen, Justin Chih-Yao and Yun, Sukwon and Stengel-Eskin, Elias and Chen, Tianlong and Bansal, Mohit},
  journal={arXiv preprint arXiv:2503.05641},
  year={2025}
}
```
