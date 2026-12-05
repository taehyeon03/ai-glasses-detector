"""Check that published metrics use the declared samples and replay decisions."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "experiments/efficient_part_evaluation/results"
SUPPORT = {
    "synthetic_test": {"frame": 1500},
    "direct": {"frame": 150, "clip": 10},
    "nano_ordinary": {"frame": 998},
    "seedance_original": {"frame": 400, "clip": 40},
    "seedance_nano_spatial_proxy": {"frame": 400, "clip": 40},
}


def main():
    for name in ("distill-video-results.json", "yolo-results.json", "yolo-416-results.json"):
        rows = json.loads((ROOT / name).read_text())
        for row in rows:
            expected = SUPPORT[row["dataset"]][row["unit"]]
            if sum(map(sum, row["matrix"])) != expected:
                raise ValueError(f"{name} has an incorrect evaluated sample count")
    replay = json.loads((ROOT / "replay-results.json").read_text())
    if sum(row["frames"] for row in replay["frames"]) != 17_240:
        raise ValueError("Missing replay frames")
    for key in ("direct_clips", "seedance_clips"):
        rules = {"always": {}, "exact": {}}
        for row in replay[key]:
            if row["rule"] in rules:
                group = tuple(row.get(k) for k in ("model", "condition", "domain", "unit"))
                rules[row["rule"]][group] = row["confusion_matrix"]
        if not rules["always"] or rules["always"] != rules["exact"]:
            raise ValueError(f"Conditional calls changed a decision in {key}")
    print("Replay parity and evaluated sample counts confirmed")


if __name__ == "__main__":
    main()
