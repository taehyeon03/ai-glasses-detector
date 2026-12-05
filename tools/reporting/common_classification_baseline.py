"""Build and validate the common presentation records for each completed seed."""
import argparse
import json
from pathlib import Path
import shutil

from camera_glasses.experiments.records import sha256, write_json
from camera_glasses.training.common_classification_baseline import MODELS, SPLIT_COUNTS
from camera_glasses.training.dino_classifier import plot_confusion, plot_history
from tools.experiments.validate_run import validate


def finalize(root):
    collection = json.loads((root / "summary.json").read_text())
    if set(collection) != set(MODELS) or any(model["state"] != "completed" for model in collection.values()):
        raise ValueError("The full model comparison has not completed")
    canonical_ids = {}
    for name, model in collection.items():
        for seed in model["seeds"]:
            run = root / name / f"seed-{seed['seed']}"
            for filename in ("pip-freeze.txt", "data-audit.json"):
                shutil.copy2(root / filename, run / filename)
            summary_path = run / "summary.json"
            summary = json.loads(summary_path.read_text())
            summary.update(checkpoint_sha256=sha256(run / "checkpoint.pt"), jetson_validation="pending",
                           selection="Validation macro-F1, lower false positive rate, then lower loss")
            write_json(summary_path, summary)
            for split, metrics in summary["final"].items():
                plot_confusion(metrics, run / f"{split}-confusion.png")
                rows = (run / f"{split}-predictions.jsonl").read_text().splitlines()
                ids = tuple(json.loads(row)["sample_id"] for row in rows)
                if len(set(ids)) != SPLIT_COUNTS[split] or len(ids) != metrics["n"]:
                    raise ValueError(f"Incomplete {split} predictions for {run.name}")
                if ids != canonical_ids.setdefault(split, ids):
                    raise ValueError(f"The {split} image IDs do not match for {name}/{run.name}")
            plot_history(run)
            write_json(run / "record-validation.json", validate(run))
    print(f"Validated the records for {len(collection)} models", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    finalize(parser.parse_args().root)


if __name__ == "__main__":
    main()
