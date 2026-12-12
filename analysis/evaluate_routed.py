"""Fit routed MedMCQA models, freeze bypass thresholds, and replay them on held-out."""
import argparse
from collections import Counter
import csv
import json
from math import exp
from pathlib import Path
import random

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

import score_routed as scoring
from prepare_medmcqa import digest, write_json


IDENTIFIERS = ("question_id", "source_index", "split")
FEATURE_SETS = {
    "router": ["router_confidence"],
    "disagreement": ["modal_disagreement", "normalized_entropy"],
    "combined": ["router_confidence", "modal_disagreement", "normalized_entropy"],
}
RANDOM_SEEDS = tuple(range(100))
TOLERANCE_PERCENT = 2
VARIANTS = ("draw", "distinct")
TARGETS = ("aggregation_failure", "helpful")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_development(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["held_out_scored"] is not False
            or summary["split_manifest_sha256"] != scoring.MANIFEST_HASH
            or summary["reference_sha256"] != scoring.REFERENCE_HASH):
        raise ValueError("Expected tables from the frozen fit/validation scoring")
    features, outcomes = (read_csv(folder / name) for name in ("features.csv", "outcomes.csv"))

    def index(rows):
        keyed = {
            (r["question_id"], int(r["source_index"]), r["split"]): r for r in rows
        }
        if len(keyed) != len(rows):
            raise ValueError("Duplicate analysis row")
        return keyed

    labels = index(outcomes)
    expected = {
        (g["question_id"], i, g["split"])
        for g in json.loads(scoring.MANIFEST.read_text())
        if g["split"] in scoring.FIT_VALIDATION_COUNTS for i in g["source_indices"]
    }
    if set(index(features)) != set(labels) or set(labels) != expected:
        raise ValueError("Tables do not match the frozen fit/validation IDs and source indices")

    paired = []
    for (qid, source_index, split), feature in sorted(index(features).items()):
        outcome = labels[qid, source_index, split]
        f = {key: float(val) if val else None for key, val in feature.items()
             if key not in IDENTIFIERS and not key.endswith("_tied")}
        if outcome["paired_eligible"] == "True":
            paired.append(({"question_id": qid, "source_index": source_index, "split": split, **f},
                           {key: value == "True" for key, value in outcome.items() if key not in IDENTIFIERS}))
    return paired, summary


def feature_names(group, variant):
    return [
        "distinct_" + name if variant == "distinct" and name != "router_confidence" else name
        for name in FEATURE_SETS[group]
    ]


def target_name(target, variant):
    return "distinct_helpful" if target == "helpful" and variant == "distinct" else target


def fit_model(rows, target, columns):
    valid = [(f, y) for f, y in rows if all(f[key] is not None for key in columns)]
    labels = [y[target] for _, y in valid]
    model = {"columns": columns, "fit_rows": len(valid), "fit_events": sum(labels), "parameters": None}
    if len(set(labels)) < 2:
        return model
    matrix = [[f[key] for key in columns] for f, _ in valid]
    scaler = StandardScaler().fit(matrix)
    estimator = LogisticRegression(C=1, solver="lbfgs", max_iter=1000)
    estimator.fit(scaler.transform(matrix), labels)
    model["parameters"] = {
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coefficients": estimator.coef_[0].tolist(), "intercept": float(estimator.intercept_[0]),
    }
    return model


def probability(feature, model):
    values = [feature[key] for key in model["columns"]]
    p = model["parameters"]
    if p is None or None in values:
        return None
    logit = p["intercept"] + sum(
        coefficient * (value - mean) / scale
        for coefficient, value, mean, scale in zip(p["coefficients"], values, p["mean"], p["scale"])
    )
    return 1 / (1 + exp(-logit)) if logit >= 0 else exp(logit) / (1 + exp(logit))


def calibration_metrics(pairs, total):
    y, p = zip(*pairs) if pairs else ([], [])
    bins = [[] for _ in range(10)]
    for label, prediction in pairs:
        bins[min(int(prediction * 10), 9)].append((label, prediction))
    return {
        "scored": len(y), "paired_rows": total, "coverage": len(y) / total if total else None,
        "event_prevalence": sum(y) / len(y) if y else None,
        "auroc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "auprc_average_precision": float(average_precision_score(y, p)) if len(set(y)) == 2 else None,
        "brier": float(brier_score_loss(y, p)) if y else None,
        "reliability": [
            {"bin": index, "count": len(bucket), "mean_probability": sum(p for _, p in bucket) / len(bucket),
             "event_fraction": sum(label for label, _ in bucket) / len(bucket)}
            for index, bucket in enumerate(bins) if bucket
        ],
    }


def calibrate(rows, models):
    metrics, predictions = {}, []
    for key, model in models.items():
        variant, target, _ = key.split("/")
        label = target_name(target, variant)
        pairs = []
        for features, outcome in rows:
            prediction = probability(features, model)
            if prediction is not None:
                pairs.append((outcome[label], prediction))
            predictions.append({**{k: features[k] for k in IDENTIFIERS}, "model": key, "probability": prediction})
        metrics[key] = calibration_metrics(pairs, len(rows))
    return metrics, predictions


def bypass(score, threshold, has_vote):
    return has_vote and score is not None and threshold is not None and score <= threshold


def policy_inputs(rows, variant, model):
    prefix = "distinct_" if variant == "distinct" else ""
    return [
        (f["question_id"], f[prefix + "valid_expert_answers"] > 0,
         y[prefix + "vote_correct"], y["aggregator_correct"],
         f[prefix + "modal_disagreement"], probability(f, model))
        for f, y in rows
    ]


def choose_threshold(inputs, score_index):
    """For equal scores, skip the whole group or keep calling for the whole group."""
    by_score = {}
    for row in inputs:
        _, has_vote, vote_correct, aggregate_correct, *_ = row
        score = row[score_index]
        if has_vote and score is not None:
            group_size, gain = by_score.get(score, (0, 0))
            by_score[score] = group_size + 1, gain + int(vote_correct) - int(aggregate_correct)
    skipped, gain, threshold = 0, 0, None
    for score, (group_size, group_gain) in sorted(by_score.items()):
        skipped += group_size
        gain += group_gain
        if 100 * gain >= -TOLERANCE_PERCENT * len(inputs):
            threshold = score
    return threshold


def policy_report(inputs, thresholds, random_seeds, tolerance_percent):
    size = len(inputs)
    raw = {row[0] for row in inputs if bypass(row[4], thresholds["raw"], row[1])}
    adaptive = {row[0] for row in inputs if bypass(row[5], thresholds["calibrated"], row[1])}
    eligible = sorted(row[0] for row in inputs if row[1])

    def summarize(skips, bootstrap=False):
        changes = [int(v) - int(a) if qid in skips else 0 for qid, _, v, a, *_ in inputs]
        result = {
            "accuracy": (sum(row[3] for row in inputs) + sum(changes)) / size,
            "accuracy_difference": sum(changes) / size,
            "aggregator_calls": size - len(skips), "skip_rate": len(skips) / size,
            "meets_tolerance": 100 * sum(changes) >= -tolerance_percent * size,
            "helpful_aggregation_skipped": changes.count(-1), "harmful_aggregation_skipped": changes.count(1),
        }

        if bootstrap:
            counts = Counter(changes)
            draws = np.random.default_rng(0).multinomial(
                size, [counts[value] / size for value in (-1, 0, 1)], size=10000
            )
            result["paired_bootstrap_95_ci"] = np.quantile((draws[:, 2] - draws[:, 0]) / size, [.025, .975]).tolist()
        return result

    policies = {
        "always_aggregate": summarize(set(), bootstrap=True),
        "always_vote": summarize({row[0] for row in inputs}, bootstrap=True),
        "raw_disagreement": summarize(raw, bootstrap=True),
        "calibrated": summarize(adaptive, bootstrap=True),
    }
    samples = [summarize(set(random.Random(seed).sample(eligible, len(adaptive)))) for seed in random_seeds]
    policies["matched_random"] = {
        "accuracy": sum(s["accuracy"] for s in samples) / len(samples),
        "accuracy_difference": sum(s["accuracy_difference"] for s in samples) / len(samples),
        "aggregator_calls": size - len(adaptive), "skip_rate": len(adaptive) / size,
        "fraction_meeting_tolerance": sum(s["meets_tolerance"] for s in samples) / len(samples),
        "accuracy_range": [min(s["accuracy"] for s in samples), max(s["accuracy"] for s in samples)],
    }
    return policies


def write_predictions(path, predictions):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*IDENTIFIERS, "model", "probability"])
        writer.writeheader()
        writer.writerows(predictions)


def plot_results(folder, metrics, split, policies=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for row, variant in zip(axes, VARIANTS):
        for axis, target in zip(row, TARGETS):
            axis.plot([0, 1], [0, 1], color="gray", linestyle="--")
            for group in FEATURE_SETS:
                bins = metrics[f"{variant}/{target}/{group}"]["reliability"]
                if bins:
                    axis.plot([b["mean_probability"] for b in bins], [b["event_fraction"] for b in bins],
                              marker="o", label=group)
            axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
                     ylabel="Observed fraction", title=f"{variant.title()} · {target.replace('_', ' ')}")
            if axis.get_legend_handles_labels()[0]:
                axis.legend()
    figure.suptitle(f"{split} reliability")
    figure.savefig(folder / "reliability.png", dpi=160)
    plt.close(figure)
    if policies is None:
        return
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, result in policies["draw"].items():
        axis.scatter(100 * (1 - result["skip_rate"]), 100 * result["accuracy"], label=name.replace("_", " "))
    floor = policies["draw"]["always_aggregate"]["accuracy"] * 100 - TOLERANCE_PERCENT
    axis.axhline(floor, color="gray", linestyle="--", label="accuracy floor")
    axis.set(xlabel="Aggregator call rate (%)", ylabel="Answer accuracy (%)", xlim=(-3, 103))
    axis.legend()
    figure.savefig(folder / "accuracy-vs-call-rate.png", dpi=160)
    plt.close(figure)


def signatures():
    return {"evaluator": digest(__file__), "scorer": digest(scoring.__file__),
            "parser_and_features": digest(Path(__file__).with_name("prepare_medmcqa.py")),
            "reference": scoring.REFERENCE_HASH, "split_manifest": scoring.MANIFEST_HASH}


def freeze(development, output):
    paired, summary = load_development(development)
    fit, validation = ([r for r in paired if r[0]["split"] == split] for split in ("fit", "validation"))
    if not fit or not validation:
        raise ValueError("Paired rows are required in both development splits")
    models = {
        f"{variant}/{target}/{group}": fit_model(fit, target_name(target, variant), feature_names(group, variant))
        for variant in VARIANTS for target in TARGETS for group in FEATURE_SETS
    }
    metrics, predictions = calibrate(validation, models)
    thresholds, policies = {}, {}
    for variant in VARIANTS:
        inputs = policy_inputs(validation, variant, models[f"{variant}/helpful/combined"])
        thresholds[variant] = {"raw": choose_threshold(inputs, 4), "calibrated": choose_threshold(inputs, 5)}
        policies[variant] = policy_report(inputs, thresholds[variant], RANDOM_SEEDS, TOLERANCE_PERCENT)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "validation.json", {"calibration": metrics, "policies": policies,
                                            "coverage": summary["splits"]["validation"]["paired_coverage"]})
    write_predictions(output / "validation-probabilities.csv", predictions)
    plot_results(output, metrics, "Validation")
    write_json(output / "frozen-policy.json", {
        "schema_version": 1, "collection_sha256": summary["collection_sha256"],
        "signatures": signatures(), "thresholds": thresholds, "models": models, "sklearn_version": sklearn.__version__,
        "random_seeds": RANDOM_SEEDS, "tolerance_percentage_points": TOLERANCE_PERCENT,
        "method": "Fit-only standardized L2 logistic regression (C=1), no separate recalibration.",
        "policy_model": "combined helpful-aggregation model",
        "bypass_rule": "Valid vote and available score <= threshold. A null threshold never bypasses.",
        "validation_artifacts": {name: digest(development / name)
                                 for name in ("summary.json", "features.csv", "outcomes.csv")},
    })


def held_out(records, frozen_path, output):
    frozen = json.loads(frozen_path.read_text())
    if (frozen["schema_version"] != 1 or frozen["signatures"] != signatures()
            or frozen["collection_sha256"] != digest(records)):
        raise ValueError("Held-out input or analysis code differs from the frozen policy")
    if output.exists():
        raise FileExistsError(output)
    splits = {"held_out": 840}
    predictors, outcomes = scoring.build_tables(records, splits)
    rows = sorted(zip(predictors, outcomes), key=lambda pair: pair[0]["question_id"])
    paired = [(f, y) for f, y in rows if y["paired_eligible"]]
    if not paired:
        raise ValueError("No paired held-out outcomes")
    metrics, predictions = calibrate(paired, frozen["models"])
    policies = {}
    for variant in VARIANTS:
        inputs = policy_inputs(paired, variant, frozen["models"][f"{variant}/helpful/combined"])
        policies[variant] = policy_report(inputs, frozen["thresholds"][variant], frozen["random_seeds"],
                                          frozen["tolerance_percentage_points"])
    output.mkdir(parents=True, exist_ok=False)
    write_predictions(output / "held-out-probabilities.csv", predictions)
    plot_results(output, metrics, "Held-out", policies)
    write_json(output / "held-out.json", {
        "frozen_policy_sha256": digest(frozen_path), "summary": scoring.summarize(predictors, outcomes, splits),
        "calibration": metrics, "policies": policies,
        "cost_note": "Aggregator call count is a replay proxy. Expert generation is fixed across policies.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("freeze")
    fitting.add_argument("development", type=Path)
    fitting.add_argument("output", type=Path)
    evaluation = commands.add_parser("held-out")
    evaluation.add_argument("records", type=Path)
    evaluation.add_argument("frozen_policy", type=Path)
    evaluation.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.development, args.output)
    else:
        held_out(args.records, args.frozen_policy, args.output)


if __name__ == "__main__":
    main()
