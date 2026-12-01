"""Summarize score separation and error tradeoffs on the validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from pipeline.records import write_json


def operating_point(labels, scores, threshold, false_alarm_limit=None):
    predicted_camera = scores >= threshold
    camera = labels == 1
    false_positives = int(np.count_nonzero(predicted_camera & ~camera))
    true_positives = int(np.count_nonzero(predicted_camera & camera))
    camera_total = int(np.count_nonzero(camera))
    ordinary_total = len(labels) - camera_total
    return {
        "threshold": float(threshold) if np.isfinite(threshold) else None,
        "false_alarm_limit": false_alarm_limit,
        "false_positives": false_positives,
        "true_positives": true_positives,
        "false_negatives": camera_total - true_positives,
        "ordinary_total": ordinary_total,
        "camera_total": camera_total,
        "false_positive_rate": false_positives / ordinary_total,
        "camera_recall": true_positives / camera_total,
    }


def write_diagnostics(run, labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 1 or scores.shape != labels.shape or set(labels) != {0, 1}:
        raise ValueError("Expected validation scores for both classes.")
    false_rates, recalls, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    points = [operating_point(labels, scores, threshold)]
    for limit in (0.01, 0.05, 0.10):
        eligible = np.flatnonzero(false_rates <= limit)
        best = max(eligible, key=lambda i: (recalls[i], -false_rates[i]))
        points.append(operating_point(labels, scores, cutoffs[best], limit))

    report = dict(split="validation", n=len(labels), roc_auc=roc_auc_score(labels, scores),
                  average_precision=average_precision_score(labels, scores), operating_points=points)
    plot_diagnostics(run / "validation-score-diagnostics.png", labels, scores, false_rates,
                     recalls, points, report["roc_auc"])
    write_json(run / "validation-score-diagnostics.json", report)
    return report


def plot_diagnostics(path, labels, scores, false_rates, recalls, points, auc):
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    distribution, tradeoff = fig.subplots(1, 2)
    fig.suptitle(f"MobileCLIP-S0 validation · {len(labels):,} images", ha="left", x=.02, fontweight="bold")
    bins = np.linspace(0, 1, 31)
    for label, name, color in [(0, "Ordinary glasses", "#275e89"), (1, "Camera glasses", "#a95016")]:
        distribution.hist(scores[labels == label], bins=bins, histtype="stepfilled",
                          color=color, alpha=.19)
        distribution.hist(scores[labels == label], bins=bins, histtype="step",
                          color=color, label=name, linewidth=1.6)
    threshold = points[0]["threshold"]
    distribution.axvline(threshold, color="#39434e", linestyle="--", label=f"Current threshold {threshold:g}")
    distribution.set(title="Camera score by actual class", xlim=(0, 1),
                     xlabel="Camera score", ylabel="Images per bin")
    distribution.legend(frameon=False, loc="upper right", fontsize=9)

    tradeoff.plot(false_rates, recalls, color="#275e89", linewidth=1.9)
    tradeoff.plot([0, .2], [0, .2], linestyle="--", color="#8b939b", linewidth=1, label="Random ranking")
    tradeoff.scatter([p["false_positive_rate"] for p in points[1:]],
                     [p["camera_recall"] for p in points[1:]], color="#275e89", s=29,
                     zorder=3, label="1%, 5%, 10% false-alarm limits")
    tradeoff.scatter(points[0]["false_positive_rate"], points[0]["camera_recall"],
                     marker="D", color="#a95016", s=43, zorder=4, label="Current threshold")
    tradeoff.set(title=f"Detection vs. false alarms  ·  AUC {auc:.3f}", xlim=(0, .20), ylim=(0, 1),
                 xlabel="Ordinary glasses flagged", ylabel="Camera glasses detected")
    tradeoff.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    tradeoff.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    tradeoff.legend(frameon=False, loc="upper left", fontsize=9)
    for axis in (distribution, tradeoff):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e5e9ed", linewidth=.7)
    fig.savefig(path, dpi=160, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    config = json.loads((run / "provenance.json").read_text(encoding="utf-8"))["config"]
    if status["state"] != "completed" or config["split"] != "validation":
        raise ValueError("Choose a completed validation run.")
    with (run / "validation-predictions.jsonl").open(encoding="utf-8") as stream:
        predictions = [json.loads(line) for line in stream]
    report = write_diagnostics(run, [p["actual"] for p in predictions],
                               [p["camera_score"] for p in predictions], config["threshold"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
