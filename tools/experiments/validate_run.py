"""Check that a completed run satisfies the common presentation record contract."""
import argparse
import hashlib
import json
from pathlib import Path


def validate(root):
    root = Path(root)
    status = json.loads((root / "status.json").read_text())
    if status["state"] != "completed":
        raise ValueError("Run has not completed")
    summary = json.loads((root / "summary.json").read_text())
    provenance = json.loads((root / "provenance.json").read_text())
    for key in ["git_commit", "git_dirty", "command", "config", "started_at", "python"]:
        if key not in provenance:
            raise ValueError(f"Missing provenance: {key}")
    for key in ["dataset_id", "dataset_revision", "seed"]:
        if key not in provenance["config"]:
            raise ValueError(f"Missing data/config identity: {key}")
    config = provenance["config"]
    if config.get("method") == "seedance_part_rules_replay":
        rows = summary["metrics"]
        conditions = ("original", "nano_spatial_proxy")
        domains = {"all": 20, "seen": 16, "ood": 4}
        model_rules = {"L1": ["part_only"]}
        for model in config["base_models"]:
            model_rules[model] = ["base", "or", "and"]
            if model in config["tuned"]:
                model_rules[model].extend(("fixed_tau", "shift"))
        expected = {(model, condition, rule, domain, unit)
                    for model, rules in model_rules.items() for rule in rules
                    for condition in conditions for domain in domains for unit in ("clip", "frame")}
        actual = {(r["model"], r["condition"], r["rule"], r["domain"], r["unit"]) for r in rows}
        if actual != expected or len(rows) != len(expected):
            raise ValueError("Missing or repeated Seedance fusion metrics")
        if summary["class_order"] != ["ordinary_glasses", "camera_glasses"] or (
                summary["prediction_order"] != summary["class_order"]):
            raise ValueError("Unexpected Seedance class order")
        for row in rows:
            support = domains[row["domain"]] * (10 if row["unit"] == "frame" else 1)
            matrix = row["confusion_matrix"]
            if row["n"] != 2 * support or len(matrix) != 2 or any(
                    len(counts) != 2 or sum(counts) != support for counts in matrix):
                raise ValueError("Unexpected Seedance fusion confusion counts")
            for key in ("accuracy", "macro_f1", "camera_recall", "false_positive_rate"):
                if not 0 <= row[key] <= 1:
                    raise ValueError(f"Invalid metric: {key}")
        if set(summary["no_score_frames"]) != set(model_rules) or not (root / "metrics.csv").is_file():
            raise ValueError("Missing model coverage or aggregate CSV")
        return dict(valid=True, base_models=len(config["base_models"]), clips=40, metric_rows=len(rows))
    if config.get("method") == "paired_video_quality":
        metrics = summary["metrics"]
        models = set(config["models"])
        expected = {(model, condition, rule, domain) for model in models
                    for condition in ("original", "nano_spatial_proxy")
                    for rule in ("vote", "ema") for domain in ("all", "seen", "ood")}
        actual = {(r["model"], r["condition"], r["rule"], r["domain"]) for r in metrics}
        if actual != expected or len(metrics) != len(expected):
            raise ValueError("Expected one result for each model, condition, rule and domain")
        if summary["class_order"] != ["ordinary_glasses", "camera_glasses"] or (
                summary["prediction_order"] != summary["class_order"] + ["abstain"]):
            raise ValueError("Class or prediction order changed")
        for row in metrics:
            cm = row["confusion_matrix"]
            expected_n = {"all": 40, "seen": 32, "ood": 8}[row["domain"]]
            if row["n"] != expected_n or len(cm) != 2 or any(
                    len(counts) != 3 or sum(counts) != expected_n // 2 for counts in cm):
                raise ValueError("Invalid video confusion matrix")
            for key in ("accuracy", "macro_f1", "camera_recall", "false_positive_rate", "coverage"):
                if not 0 <= row[key] <= 1:
                    raise ValueError(f"Invalid video metric: {key}")
        for name in ("metrics.csv", "profile.json", "models.json"):
            if not (root / name).is_file():
                raise ValueError(f"Missing video run artifact: {name}")
        if set(json.loads((root / "models.json").read_text())) != models:
            raise ValueError("Missing model fingerprint metadata")
        return dict(valid=True, models=len(models), clips=40, metric_rows=len(metrics))
    if config.get("method") == "temporal_policy_replay":
        from tools.evaluation.compare_temporal_policies import validate_run
        return validate_run(root, summary, provenance)
    if config.get("method") == "product_disjoint_appearance":
        from tools.evaluation.product_disjoint_appearance import validate_feature_run
        return validate_feature_run(root, summary, provenance)
    if config.get("method") == "product_disjoint_regions":
        from camera_glasses.evaluation.product_disjoint import validate_probe_collection, validate_probe_run
        if (root / 'folds.json').is_file():
            return validate_probe_collection(root, summary, provenance)
        return validate_probe_run(root, summary, provenance)
    if config.get("method") == "prepared_appearance_analysis":
        from tools.evaluation.owned_appearance import validate_run
        return validate_run(root, summary, provenance)
    if config.get("method") == "detr_removal_analysis":
        from camera_glasses.evaluation.detr_validation import validate_detr_evidence
        return validate_detr_evidence(root, summary, provenance)
    if config.get("method") == "source_region_scan":
        from camera_glasses.evaluation.region_validation import validate_region_scan
        return validate_region_scan(root, summary, provenance)
    if config.get("method") == "lens_intervention_analysis":
        from camera_glasses.evaluation.lens_validation import validate_lens_run
        return validate_lens_run(root, summary, provenance)
    if config.get("method") == "zero_shot" and config.get("split") == "validation":
        if summary["class_order"] != ["ordinary_glasses", "camera_glasses"]:
            raise ValueError("Class order changed")
        cm = summary["confusion_matrix"]
        if len(cm) != 2 or any(len(row) != 2 for row in cm) or sum(map(sum, cm)) != 1500:
            raise ValueError("Expected a 2x2 confusion matrix covering 1,500 samples")
        if summary["n"] != 1500:
            raise ValueError("Expected 1,500 validation labels")
        for name in ("false_positive_rate", "camera_recall", "accuracy", "macro_f1"):
            if not 0 <= summary[name] <= 1:
                raise ValueError(f"Invalid metric: {name}")
        predictions = (root / "validation-predictions.jsonl").read_text().splitlines()
        if len(predictions) != summary["n"]:
            raise ValueError("Validation predictions are incomplete")
        for name in ("pip-freeze.txt", "validation-confusion.png", "data-audit.json"):
            if not (root / name).is_file():
                raise ValueError(f"Missing artifact: {name}")
        if config.get("roi_manifest"):
            comparison = json.loads((root / "validation-roi-comparison.json").read_text())
            found = sum(json.loads(line)["roi_found"] for line in predictions)
            if comparison["matched_n"] != found:
                raise ValueError("ROI comparison coverage disagrees with the prediction records")
        return dict(valid=True, validation_samples=summary["n"])
    rows = [json.loads(v) for v in (root / "metrics.jsonl").read_text().splitlines()]
    for row in rows:
        for key in ["loss", "accuracy", "macro_f1", "confusion_matrix", "class_order",
                    "false_positive_rate", "camera_recall", "epoch", "step", "split"]:
            if key not in row:
                raise ValueError(f"Missing metric: {key}")
        cm = row["confusion_matrix"]
        if len(cm) != 2 or any(len(v) != 2 for v in cm):
            raise ValueError("Expected a 2x2 confusion matrix")
        if row["class_order"] != ["ordinary_glasses", "camera_glasses"]:
            raise ValueError("Class order changed")
        if sum(map(sum, cm)) != row["n"]:
            raise ValueError("Confusion matrix support does not match sample count")
    evaluation_only = provenance["config"].get("evaluation_only",False)
    expected = {0} if evaluation_only else set(range(1, provenance["config"]["epochs"] + 1))
    for split in ["train", "validation"]:
        items = [v for v in rows if v["split"] == split]
        if {v["epoch"] for v in items} != expected or len(items) != len(expected):
            raise ValueError(f"Missing or repeated epochs: {split}")
    tests = [v for v in rows if v["split"] == "test"]
    if config.get("method") == "finetune_pilot":
        if tests or not summary["encoder_updated"]:
            raise ValueError("A pilot requires an updated encoder and no test evaluation.")
        by_split = {row["split"]: row["n"] for row in rows if row["epoch"] == 1}
        if by_split != {"train": 7000, "validation": 1500}:
            raise ValueError("Pilot did not process the full train and validation splits.")
        if hashlib.sha256((root / "checkpoint.pt").read_bytes()).hexdigest() != summary["checkpoint_sha256"]:
            raise ValueError("Checkpoint digest mismatch.")
        for name in ["pip-freeze.txt", "learning_curves.png", "data-audit.json",
                     "validation-confusion.png", "validation-score-diagnostics.json"]:
            if not (root / name).is_file():
                raise ValueError(f"Missing artifact: {name}")
        predictions = [json.loads(line) for line in (root / "validation-predictions.jsonl").read_text().splitlines()]
        if len(predictions) != 1500 or len({row["sample_id"] for row in predictions}) != 1500:
            raise ValueError("Validation predictions are incomplete or duplicated.")
        return dict(valid=True, epochs=len(expected), validation_samples=1500, test_evaluations=0,
                    jetson_validation=summary["jetson_validation"])
    if len(tests) != 1 or tests[0]["epoch"] != summary["best_epoch"]:
        raise ValueError("Expected one test evaluation for selected checkpoint")
    digest = hashlib.sha256((root / "checkpoint.pt").read_bytes()).hexdigest()
    if digest != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after evaluation")
    for split in ["train", "validation", "test"]:
        if not (root / f"{split}-predictions.jsonl").is_file():
            raise ValueError(f"Missing per-image predictions: {split}")
        if not (root / f"{split}-confusion.png").is_file():
            raise ValueError(f"Missing confusion figure: {split}")
    figure = "evaluation.png" if evaluation_only else "learning_curves.png"
    for file in ["pip-freeze.txt", figure, "data-audit.json"]:
        if not (root / file).is_file():
            raise ValueError(f"Missing artifact: {file}")
    return dict(valid=True, epochs=0 if evaluation_only else len(expected), test_evaluations=len(tests),
                jetson_validation=summary["jetson_validation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    args = parser.parse_args()
    print(json.dumps(validate(args.run), indent=2))
