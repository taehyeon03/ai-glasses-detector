"""Replay fixed part fusion rules on matched Seedance scores without opening videos."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


CLASSES = ("ordinary_glasses", "camera_glasses")
CONDITIONS = ("original", "nano_spatial_proxy")


def load_scores(path, expected):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["clip"], row["condition"], row["frame"]
        probability = row["camera_probability"]
        if key in rows or (probability is not None and not 0 <= probability <= 1):
            raise ValueError(f"Duplicate or invalid score {key} in {path}")
        rows[key] = (row["source_time_s"], probability)
    if rows.keys() != expected:
        raise ValueError(f"Incomplete or mismatched frame keys in {path}")
    return rows


def rules(base, part, part_tau, tuned):
    # Missing scores supply no positive evidence, as in the original fusion evaluation.
    base_score = -1.0 if base is None else base
    part_positive = part is not None and part >= part_tau
    base_positive = base_score >= 0.5
    out = {"base": base_positive, "or": base_positive or part_positive,
           "and": base_positive and part_positive}
    if tuned is not None:
        threshold = tuned["theta_low"] if part_positive else tuned["theta_high"]
        out.update(shift=base_score >= threshold, fixed_tau=base_score >= tuned["fixed_tau"])
    return out


def measurements(matrix):
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    n = tn + fp + fn + tp
    per_class = {}
    for label, correct, false_positive, false_negative in (
        (CLASSES[0], tn, fn, fp),
        (CLASSES[1], tp, fp, fn),
    ):
        predicted = correct + false_positive
        actual = correct + false_negative
        f1 = 2 * correct / (predicted + actual) if predicted + actual else 0.0
        per_class[label] = dict(precision=correct / predicted if predicted else 0.0,
                                recall=correct / actual, f1=f1)
    return dict(n=n, accuracy=(tn + tp) / n,
                macro_f1=sum(value["f1"] for value in per_class.values()) / 2,
                camera_recall=tp / (tp + fn), false_positive_rate=fp / (tn + fp),
                confusion_matrix=matrix, per_class=per_class)


def summarize(outcomes):
    metrics = []
    for model, condition, rule in sorted({row[:3] for row in outcomes}):
        matched = [row for row in outcomes if row[:3] == (model, condition, rule)]
        for domain, per_class in (("all", 20), ("seen", 16), ("ood", 4)):
            subset = [row for row in matched if domain == "all" or row[3]["domain"] == domain]
            for unit in ("clip", "frame"):
                counts = Counter()
                for _, _, _, clip, votes in subset:
                    truth = CLASSES.index(clip["truth"])
                    if unit == "clip":
                        counts[truth, int(sum(votes) >= 7)] += 1
                    else:
                        counts[truth, 1] += sum(votes)
                        counts[truth, 0] += 10 - sum(votes)
                matrix = [[counts[i, j] for j in range(2)] for i in range(2)]
                expected = per_class if unit == "clip" else per_class * 10
                if [sum(row) for row in matrix] != [expected, expected]:
                    raise ValueError("Unexpected class support")
                metrics.append(dict(model=model, condition=condition, rule=rule, domain=domain,
                                    unit=unit, **measurements(matrix)))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--base", action="append", required=True, metavar="MODEL=LOG")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    clips = json.loads(args.manifest.read_text())["clips"]
    config = json.loads(args.config.read_text())
    expected = {(clip["id"], condition, index) for clip in clips
                for condition in CONDITIONS for index in range(10)}
    if len(expected) != 800:
        raise ValueError("Expected 40 distinct clips and their pairs of 10 frames")
    part = load_scores(args.part, expected)
    base = {key: load_scores(Path(value), expected) for key, value in
            (entry.split("=", 1) for entry in args.base)}
    outcomes = []
    for clip in clips:
        for condition in CONDITIONS:
            window = [(clip["id"], condition, index) for index in range(10)]
            part_votes = [part[key][1] is not None and part[key][1] >= config["part_tau"] for key in window]
            outcomes.append(("L1", condition, "part_only", clip, part_votes))
            for model, scores in base.items():
                if any(abs(part[key][0] - scores[key][0]) > 1e-6 for key in window):
                    raise ValueError(f"Timestamp alignment failed for {model}/{clip['id']}")
                decision = [rules(scores[key][1], part[key][1], config["part_tau"],
                                  config["tuned"].get(model)) for key in window]
                for rule in decision[0]:
                    outcomes.append((model, condition, rule, clip, [frame[rule] for frame in decision]))

    metrics = summarize(outcomes)
    sources = {"L1": part, **base}
    missing = {model: {condition: sum(value[1] is None for key, value in rows.items() if key[1] == condition)
                       for condition in CONDITIONS} for model, rows in sources.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(
        dict(class_order=CLASSES, prediction_order=CLASSES, metrics=metrics, no_score_frames=missing),
        ensure_ascii=False, indent=2) + "\n")
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        fields = [name for name in metrics[0] if name not in ("confusion_matrix", "per_class")]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    main()
