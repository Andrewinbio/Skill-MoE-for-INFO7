# Replacement-pool feasibility pilot

Slurm job `41599259` completed with exit `0:0` in 10m40s. The ledger charges
10m43s including cleanup. Both pilots together used 1,711 GPU-seconds, leaving
27,089 seconds of the eight-hour cap.

| Stage | Development parseable | Training parseable | 32-row generation | Sampled peak MiB |
|---|---:|---:|---:|---:|
| Qwen3-8B | 5/5 | 32/32 | 2.62s | 68,179 |
| BioDecision-v2-4B | 4/5 | 32/32 | 1.79s | 68,491 |
| Qwen3-Coder-A3B-AWQ | 5/5 | 32/32 | 2.18s | 69,251 |
| Qwen3-8B aggregation | 5/5 | 32/32 | 3.55s | 70,049 |

Peak memory includes the vLLM KV cache. The BioDecision development format
failure remains invalid. Checkpoint revisions and exact settings are in the
input manifest and worker reports. No held-out questions were used in the pilot.

The balanced-share projection is 1.08 GPU-hours including both pilots, or
1.23 with 25% headroom on modeled future work. Small batches, CPU routing,
reloads and retries limit extrapolation. This supports profiling all 504
training rows with the replacement pool before the recruited smoke test.
