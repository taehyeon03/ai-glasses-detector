"""Match detector crops and whole-image scores by validation sample ID."""

import json
from pathlib import Path

from sklearn.metrics import roc_auc_score


def crop_inputs(rows, manifest_path, config):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["config"]
    if any(source[key] != config[key] for key in ("split", "dataset_id", "dataset_revision")):
        raise ValueError("Crop manifest uses a different dataset release or split.")
    crops = manifest["entries"]
    if set(crops) != {row["sample_id"] for row in rows}:
        raise ValueError("Crop manifest must cover every validation sample.")
    inputs = []
    directory = (manifest_path.parent / "crops").resolve()
    for row in rows:
        crop = crops[row["sample_id"]]
        if crop["label"] != row["label"] or crop["source_sha256"] != row["image_sha256"]:
            raise ValueError("The crop does not match its original image.")
        if crop["found"]:
            path = Path(crop["path"]).resolve()
            if path.parent != directory or not path.is_file():
                raise ValueError("The crop file is missing or outside its run directory.")
            inputs.append({**row, "path": str(path)})
        else:
            inputs.append(row)
    return inputs, crops


def compare_paired_scores(rows, scores, crops, baseline, config):
    baseline = Path(baseline)
    status = json.loads((baseline / "status.json").read_text(encoding="utf-8"))
    original = json.loads((baseline / "provenance.json").read_text(encoding="utf-8"))["config"]
    keys = ("dataset_id", "dataset_revision", "split", "model", "prompts", "threshold", "checkpoint_sha256")
    if status["state"] != "completed" or original.get("roi_manifest") or any(
        original[key] != config[key] for key in keys
    ):
        raise ValueError("Choose a completed whole-image baseline with matching model inputs and settings.")
    with (baseline / "validation-predictions.jsonl").open(encoding="utf-8") as stream:
        previous = [json.loads(line) for line in stream]
    by_id = {item["sample_id"]: item for item in previous}
    if len(by_id) != len(previous) or set(by_id) != {row["sample_id"] for row in rows}:
        raise ValueError("Baseline predictions must cover each validation sample exactly once.")
    pairs = []
    coverage = {str(label): {"total": 0, "found": 0} for label in (0, 1)}
    for row, score in zip(rows, scores, strict=True):
        sample_id = row["sample_id"]
        label, prior = row["label"], by_id[sample_id]
        if label != prior["actual"]:
            raise ValueError("The baseline record disagrees with the validation labels.")
        coverage[str(label)]["total"] += 1
        if crops[sample_id]["found"]:
            coverage[str(label)]["found"] += 1
            pairs.append((label, prior["camera_score"], score))
    report = dict(baseline_run=baseline.name, crop_coverage=coverage, matched_n=len(pairs),
                  matched_whole_auc=None, matched_crop_auc=None)
    if {row[0] for row in pairs} == {0, 1}:
        labels, whole, roi = zip(*pairs)
        report.update(matched_whole_auc=roc_auc_score(labels, whole),
                      matched_crop_auc=roc_auc_score(labels, roi))
    return report
