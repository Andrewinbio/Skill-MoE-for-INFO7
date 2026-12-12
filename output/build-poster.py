"""Build the 36-by-24 inch INFO 762 poster from the saved CPU reports."""
import argparse
import hashlib
import json
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas


root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", type=Path, default=root / "experiments/runs/routed-primary")
parser.add_argument("--output", type=Path, default=root / "output/pdf/skill-moe-poster.pdf")
args = parser.parse_args()


def read(name):
    return json.loads((args.run_dir / name).read_text())


held = read("held-out/held-out.json")
validation = read("policy/validation.json")
policy = read("policy/frozen-policy.json")
development = read("fit-validation/summary.json")
supplement = read("supplement.json")
fingerprint = hashlib.sha256((args.run_dir / "policy/frozen-policy.json").read_bytes()).hexdigest()
if (held["frozen_policy_sha256"] != fingerprint or supplement["frozen_policy_sha256"] != fingerprint
        or development["collection_sha256"] != policy["collection_sha256"]
        or supplement["collection_sha256"] != policy["collection_sha256"]):
    raise ValueError("Poster inputs must come from the same collection and policy")
summary = held["summary"]["held_out"]
total = summary["paired_questions"]
draw = held["policies"]["draw"]
adaptive = draw["calibrated"]
baseline = draw["always_aggregate"]
distinct = held["policies"]["distinct"]["calibrated"]
valid = validation["policies"]["draw"]["calibrated"]
n_valid = development["splits"]["validation"]["paired_questions"]
skipped = total - adaptive["aggregator_calls"]
counts = summary["draw_level"]["paired_outcomes"]
low, high = adaptive["paired_bootstrap_95_ci"]
screen = supplement["post_hoc_sensitivity"]
cost = supplement["measured_costs"]["held_out"]

args.output.parent.mkdir(parents=True, exist_ok=True)
c = canvas.Canvas(str(args.output), pagesize=(2592, 1728), invariant=True)
c.scale(2, 2)
c.setTitle("When should Skill-MoE aggregate?")
c.setAuthor("Andrew DePass")
navy, ink, teal, muted, pale = map(HexColor, ("#10243A", "#163149", "#007F77", "#435E72", "#EAF3F5"))


def box(x, y, w, h, color):
    c.setFillColor(color)
    c.rect(x, y, w, h, fill=1, stroke=0)


def line(x, y, text, size=16, color=ink, bold=False):
    c.setFillColor(color)
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawString(x, y, text)


def paragraph(x, y, title, body):
    line(x, y, title, 16, teal, True)
    y -= 22
    for row in simpleSplit(body, "Helvetica", 14.5, 378):
        line(x, y, row, 14.5)
        y -= 18
    return y - 13


box(0, 0, 1296, 864, white)
box(0, 679, 1296, 185, navy)
line(42, 821, "UAB   /   INFO 762 BIOMEDICAL NLP   /   ANDREW DEPASS", 16, white, True)
line(42, 755, "When should Skill-MoE aggregate?", 53, white, True)
line(44, 712, "Can expert disagreement identify questions that benefit from an aggregator call?", 23, white)
box(42, 567, 1212, 85, pale)
line(62, 601, f"{skipped} / {total}", 34, teal, True)
line(251, 603, "aggregator calls skipped in held-out replay", 21, ink, True)
line(777, 603, f"{adaptive['accuracy']:.2%} vs. {baseline['accuracy']:.2%} accuracy", 24, ink, True)
for x, title in [(42, "Routing and validation"), (451, "Predicting outcomes"), (860, "Held-out replay")]:
    line(x, 528, title, 26, navy, True)
    box(x, 512, 394, 3, teal)

y = paragraph(42, 485, "Three routed draws",
              "Profiles from 504 MedMCQA training questions guide draws from Qwen3-8B, BioDecision-v2-4B and Qwen3-Coder-A3B-AWQ. Qwen3-8B aggregates. Five smoke questions were excluded.")
y = paragraph(42, y, "Choose the threshold on validation",
              f"Fit logistic models on {development['splits']['fit']['paired_questions']:,} questions using router confidence, vote disagreement and entropy. "
              f"Skip when a valid vote exists and predicted helpfulness is at most {policy['thresholds']['draw']['calibrated']:.4f}. "
              f"Validation skipped {n_valid-valid['aggregator_calls']}/{n_valid} calls and lost {abs(valid['accuracy_difference'])*100:.2f} points against a two-point limit.")
y = paragraph(42, y, "What was measured",
              f"The held-out expert draws generated {cost['experts']['output_tokens']:,} tokens. "
              f"Always aggregating generated another {cost['aggregator']['output_tokens']:,}. "
              "All replay policies pay the expert cost. Deployment speedup remains unmeasured.")
if y < 50:
    raise ValueError("Left column extends into footer")

x = 451
line(x, 483, "Held-out prediction metrics", 17, ink, True)
for off, label in [(0, "Features"), (164, "AUROC"), (255, "AP"), (326, "Brier")]:
    line(x+off, 451, label, 15, muted, True)
y = 422
for target, title in [("aggregation_failure", "Aggregator answers incorrectly"), ("helpful", "Aggregator corrects a wrong vote")]:
    line(x, y, title, 16, teal, True)
    y -= 27
    for group, label in [("router", "Router confidence"), ("disagreement", "Disagreement"), ("combined", "Combined")]:
        metric = held["calibration"][f"draw/{target}/{group}"]
        line(x, y, label, 15)
        for off, key in [(164, "auroc"), (255, "auprc_average_precision"), (326, "brier")]:
            line(x+off, y, f"{metric[key]:.3f}", 15)
        y -= 25
    y -= 9
line(x, 187, f"Aggregation helped {counts['vote_0_aggregate_1']} and harmed {counts['vote_1_aggregate_0']} of {total} votes.", 15)
line(x, 157, "Average precision for helpful aggregation", 15, teal, True)
for index, (group, label) in enumerate([("router", "Router"), ("disagreement", "Disagreement"), ("combined", "Combined")]):
    y = 132 - index*20
    value = held["calibration"][f"draw/helpful/{group}"]["auprc_average_precision"]
    line(x, y, label, 13)
    box(x+102, y, 225, 9, pale)
    box(x+102, y, 750*value, 9, teal if group == "combined" else muted)
    line(x+338, y, f"{value:.3f}", 13)

x = 860
for off, label in [(0, "Policy"), (204, "Accuracy"), (329, "Calls")]:
    line(x+off, 483, label, 15, muted, True)
y = 451
for key, label in [("always_aggregate", "Always aggregate"), ("always_vote", "Always vote"),
                   ("matched_random", "Matched random mean"), ("raw_disagreement", "Raw disagreement"),
                   ("calibrated", "Frozen calibrated")]:
    bold = key == "calibrated"
    if bold:
        box(x-5, y-6, 395, 23, pale)
    line(x, y, label, 15, bold=bold)
    line(x+204, y, f"{draw[key]['accuracy']:.2%}", 15, bold=bold)
    line(x+329, y, str(draw[key]["aggregator_calls"]), 15, bold=bold)
    y -= 27
y = paragraph(x, y-4, "Accuracy uncertainty",
              f"The frozen policy lost {abs(adaptive['accuracy_difference'])*100:.2f} points "
              f"(paired 95% interval {low*100:+.2f} to {high*100:+.2f}). "
              f"One vote per distinct expert lost {abs(distinct['accuracy_difference'])*100:.2f} points.")
strict = screen["stem_and_choices"]["held_out"]
broad = screen["stem_only"]["held_out"]
matches = supplement["cross_split_groups"]["stem_and_choices"]
conflicts = sum(group["different_keyed_text"] for group in matches)
y = paragraph(x, y, "Cross-split overlap",
              f"{len(matches)} pairs share stems and choices across splits. Conflicting answer keys occur in {conflicts} pair. "
              f"Removing held-out matches gave {strict['policies']['draw']['calibrated']['accuracy']:.2%} "
              f"on {strict['retained_paired']} questions. Matching on stems alone gave "
              f"{broad['policies']['draw']['calibrated']['accuracy']:.2%} on {broad['retained_paired']}, a {abs(broad['policies']['draw']['calibrated']['accuracy_difference'])*100:.2f}-point loss.")
if y < 50:
    raise ValueError("Right column extends into footer")

box(0, 0, 1296, 65, navy)
url = "https://github.com/Andrewinbio/Skill-MoE-for-INFO7/tree/info762-experiments"
line(42, 40, "github.com/Andrewinbio/Skill-MoE-for-INFO7", 15, white, True)
c.linkURL(url, (42, 36, 385, 57), relative=1)
line(42, 16, "Andrew DePass adapted Skill-MoE for Cheaha, ran the experiments, and developed the scoring and policy evaluation.", 14, white)
line(860, 40, "Adapted from Chen et al. (arXiv 2503.05641).", 14, white)
c.save()
