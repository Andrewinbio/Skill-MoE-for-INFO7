"""Summarize pilot quality and conditional, measured-throughput budget estimates."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(root, allocated_seconds, questions=4178, profile_rows=504, prior_gpu_seconds=0):
    manifest = json.loads((root / "pilot-inputs.json").read_text())
    reports = {key: json.loads((root / f"{key}.json").read_text())
               for key in [*manifest["models"], "aggregate"]}
    charged_seconds = allocated_seconds + prior_gpu_seconds
    summary = {"job_id": root.name.removeprefix("pilot-"), "allocated_seconds_charged": allocated_seconds,
               "prior_gpu_seconds": prior_gpu_seconds,
               "gpu_hour_cap": 8, "gpu_hours_used": charged_seconds / 3600,
               "gpu_hours_remaining": 8 - charged_seconds / 3600,
               "models": {}, "method": "Elapsed generation time divided by requests in each measured batch; all figures are conditional estimates, not measured full-run times."}
    training_rates = {}
    startup = 0
    for key, report in reports.items():
        batches = report["batches"]
        startup += report["load_seconds"]
        summary["models"][key] = {
            "model": report["model"], "revision": report["revision"],
            "status": report["status"], "load_seconds": report["load_seconds"],
            "worker_seconds": report["worker_seconds"], "gpu_memory": report["memory"],
            "batches": [{"name": b["name"], "requests": b["count"], "seconds": b["seconds"],
                         "seconds_per_response": b["seconds"] / b["count"],
                         "parseable_answers": sum(x["answer"] is not None for x in b["records"]),
                         "finish_counts": dict(Counter(x["finish_reason"] for x in b["records"])),
                         "output_tokens": sum(x["output_tokens"] for x in b["records"])} for b in batches],
        }
        timing = next((b for b in batches if b["name"] == "training_timing"), None)
        if timing:
            training_rates[key] = timing["seconds"] / timing["count"]
    agg = next((b for b in reports["aggregate"]["batches"] if b["name"] == "aggregation_training_timing"),
               reports["aggregate"]["batches"][0])
    aggregation_seconds = questions * agg["seconds"] / agg["count"]
    keyword = next(b for b in reports["qwen"]["batches"] if b["name"] == "keyword_timing")
    annotation_seconds = (questions + profile_rows) * 5 * keyword["seconds"] / keyword["count"]
    profiling_seconds = profile_rows * sum(training_rates.values())
    balanced_expert_seconds = questions * sum(training_rates.values())
    # Unknown router weights: give a range, not an assumed realized routing distribution.
    fastest_expert_seconds = questions * 3 * min(training_rates.values())
    slowest_expert_seconds = questions * 3 * max(training_rates.values())
    summary["estimates_gpu_hours"] = {
        "profile_all_models_504_rows": profiling_seconds / 3600,
        "five_keyword_draws_training_and_evaluation": annotation_seconds / 3600,
        "evaluation_experts_equal_expected_draw_share": balanced_expert_seconds / 3600,
        "evaluation_experts_all_draws_fastest_observed_model": fastest_expert_seconds / 3600,
        "evaluation_experts_all_draws_slowest_observed_model": slowest_expert_seconds / 3600,
        "evaluation_aggregation": aggregation_seconds / 3600,
        "one_future_load_per_stage": startup / 3600,
        "balanced_total_including_pilot": (charged_seconds + startup + annotation_seconds + profiling_seconds
                                          + balanced_expert_seconds + aggregation_seconds) / 3600,
        "fastest_case_evaluation_and_aggregation_only": (fastest_expert_seconds + aggregation_seconds) / 3600,
    }
    summary["limitations"] = [
        "Seeded training batches and five previously exposed development questions are small throughput samples.",
        "Router draw shares are unknown until matching profiles exist; equal share is only a scenario.",
        "Generation rate depends on output length, batch size, warmup, eager mode and sequence limits.",
        "No allowance is included for routing preprocessing, later reloads, failures or additional pilots; estimates need headroom.",
        "Check each model's memory record: null peak means sampling failed; vLLM model-load memory is not peak GPU memory.",
    ]
    needed = startup + annotation_seconds + profiling_seconds + balanced_expert_seconds + aggregation_seconds
    summary["balanced_total_with_25_percent_future_headroom"] = (charged_seconds + needed * 1.25) / 3600
    summary["all_stages_completed"] = all(r.get("status") == "completed" for r in reports.values())
    summary["decision"] = ("Potentially feasible under the balanced draw scenario; validate output quality and routing-share sensitivity before launching."
                           if summary["balanced_total_with_25_percent_future_headroom"] <= 8
                           else "Do not start full profiling or evaluation at these settings; projected cost exceeds the cap. Re-pilot or obtain an explicit sample/budget revision.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--allocated-seconds", type=float, required=True)
    parser.add_argument("--prior-gpu-seconds", type=float, default=0)
    parser.add_argument("--output", type=Path, help="Write the summary to a fresh file outside the archived run.")
    args = parser.parse_args()
    result = summarize(args.run_dir, args.allocated_seconds, prior_gpu_seconds=args.prior_gpu_seconds)
    destination = args.output or args.run_dir / "pilot-summary.json"
    with destination.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k != "models"}, indent=2))
