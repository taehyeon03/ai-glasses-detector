"""Render presentation figures from the four exported aggregate epoch logs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = {
    "M1-mobile-net": ("MobileNetV3-Small · glasses crop", 7),
    "M3-dinov2": ("DINOv2-Small · part max pooling", 7),
    "M4-yolo11n": ("YOLO11n · single-stage detector", 18),
    "M6-yoloe-clip": ("YOLOE + CLIP ViT-B/32", 3),
}


def plot(run_id, title, selected_epoch):
    rows = [json.loads(line) for line in (ROOT / "data" / f"{run_id}.jsonl").read_text().splitlines()]
    test = next(row for row in rows if row["split"] == "test")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), layout="constrained")
    fig.suptitle(f"{title}   |   Held-out image macro-F1 {test['macro_f1']:.3f}", weight="bold")
    for ax, (metric, label) in zip(axes, (("loss", "Recorded loss"), ("macro_f1", "Macro-F1"))):
        for split, color in (("train", "#1d56ab"), ("validation", "#07806f")):
            data = [row for row in rows if row["split"] == split]
            ax.plot([row["epoch"] for row in data], [row[metric] for row in data],
                    marker="o", markersize=3, color=color, label=split.capitalize())
        ax.axvline(selected_epoch, color="#7e8390", linestyle="--", label=f"Selected epoch {selected_epoch}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    if run_id == "M6-yoloe-clip":
        for ax in axes:
            ax.set_xticks([1, 2, 3], ["1 · pilot", "2 · jitter crop", "3 · motion blur"])
    fig.savefig(ROOT / "figures" / f"{run_id}-learning.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    for run_id, (title, selected_epoch) in RUNS.items():
        plot(run_id, title, selected_epoch)
