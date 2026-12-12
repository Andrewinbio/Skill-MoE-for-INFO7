"""Audit cross-split item overlap and summarize measured costs for the archived replay."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

import evaluate_routed as evaluation
import score_routed as scoring
from prepare_medmcqa import digest


POLICY_HASH = "be984d993e32b53c88d4645257fb9b2e42867e39f764ae7c66da80b1717c0468"
TRAIN = scoring.ROOT / "test_data/MedMCQA_train.json"
TRAIN_HASH = "dcc23c9d819d0dfe8d92dc7f146e201c43a102afa51e98c3acabd31c5d6b61b0"
PARTITIONS = ("training", "development_smoke", "fit", "validation", "held_out")
CHOICES = re.compile(r"\s*\(A\)\s*(.*?)\s+\(B\)\s*(.*?)\s+\(C\)\s*(.*?)\s+\(D\)\s*(.*)", re.S)


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def overlap_groups():
    groups = {"stem_and_choices": defaultdict(list), "stem_only": defaultdict(list)}
    manifest = json.loads(scoring.MANIFEST.read_text())
    partition = {i: group["split"] for group in manifest for i in group["source_indices"]}
    for path in (TRAIN, scoring.REFERENCE):
        for index, row in enumerate(json.loads(path.read_text())):
            split = "training" if path == TRAIN else partition[index]
            stem, separator, options = row["question"].rpartition("The options are:")
            choices = CHOICES.fullmatch(options)
            if not separator or choices is None or not normalize(stem):
                raise ValueError(f"Cannot separate stem and choices at {split} row {index}")
            answers = [normalize(choice) for choice in choices.groups()]
            member = {"split": split, "source_index": index,
                      "keyed_answer_text": answers["ABCD".index(row["gold_answer"])]}
            groups["stem_and_choices"][normalize(stem), tuple(sorted(answers))].append(member)
            groups["stem_only"][normalize(stem)].append(member)
    return {rule: [{"stem": key[0] if rule == "stem_and_choices" else key,
                    "members": members,
                    "different_keyed_text": len({m["keyed_answer_text"] for m in members}) > 1}
                   for key, members in sorted(group.items()) if len({m["split"] for m in members}) > 1]
            for rule, group in groups.items()}


def filtered_report(groups, split, paired, policy):
    earlier = set(PARTITIONS[:PARTITIONS.index(split)])
    excluded = {m["source_index"] for group in groups
                if any(m["split"] in earlier for m in group["members"])
                for m in group["members"] if m["split"] == split}
    kept = [(f, y) for f, y in paired if f["source_index"] not in excluded]
    policies = {}
    for variant in evaluation.VARIANTS:
        inputs = evaluation.policy_inputs(kept, variant, policy["models"][f"{variant}/helpful/combined"])
        policies[variant] = evaluation.policy_report(inputs, policy["thresholds"][variant],
                                                      policy["random_seeds"], policy["tolerance_percentage_points"])
    return {"original_paired": len(paired), "retained_paired": len(kept),
            "excluded_source_indices": sorted(excluded), "policies": policies}


def stage_cost(outputs, include_timing):
    result = {"responses": len(outputs), "prompt_tokens": sum(x["prompt_tokens"] for x in outputs),
              "output_tokens": sum(x["output_tokens"] for x in outputs)}
    if include_timing:
        batches = {}
        for x in outputs:
            key = (x["slurm_job_id"], x["batch_id"])
            if batches.setdefault(key, x["batch_seconds"]) != x["batch_seconds"]:
                raise ValueError(f"Inconsistent timing for batch {key}")
        result.update(batches=len(batches), generation_seconds=sum(batches.values()))
    return result


def supplement(records, frozen):
    policy = json.loads(frozen.read_text())
    if (digest(frozen) != POLICY_HASH or policy["signatures"] != evaluation.signatures()
            or digest(records) != policy["collection_sha256"] or digest(TRAIN) != TRAIN_HASH):
        raise ValueError("Inputs differ from the archived study")
    counts = {"validation": 831, "held_out": 840}
    features, outcomes = scoring.build_tables(records, counts)
    paired = sorted(((f, y) for f, y in zip(features, outcomes) if y["paired_eligible"]),
                    key=lambda pair: pair[0]["question_id"])
    groups = overlap_groups()
    sensitivity = {}
    for rule, matches in groups.items():
        sensitivity[rule] = {
            split: filtered_report(matches, split, [p for p in paired if p[0]["split"] == split], policy)
            for split in counts
        }
    rows = json.loads(records.read_text())
    costs = {}
    for scope, selected in (("full_collection", rows), ("held_out", [r for r in rows if r["split"] == "held_out"])):
        costs[scope] = {"questions": len(selected),
                        "experts": stage_cost([e for r in selected for e in r["experts"]], scope == "full_collection"),
                        "aggregator": stage_cost([r["aggregator"] for r in selected], scope == "full_collection")}
    return {"collection_sha256": policy["collection_sha256"], "frozen_policy_sha256": digest(frozen),
            "thresholds": policy["thresholds"], "cross_split_groups": groups,
            "post_hoc_sensitivity": sensitivity, "measured_costs": costs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("frozen_policy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = supplement(args.records, args.frozen_policy)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
