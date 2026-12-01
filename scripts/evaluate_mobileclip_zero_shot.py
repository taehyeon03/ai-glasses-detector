"""Measure the untrained MobileCLIP-S0 baseline on the fixed validation split."""

import argparse
import json
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from pipeline.records import CLASSES, append_jsonl, metrics, provenance, sha256, write_json
from scripts.analyze_mobileclip_scores import write_diagnostics
from scripts.validate_run import validate

DATASET = "KTH03/camera-glasses-research-20261127"
REVISION = "0d8cef1decdbd80bcce5aacd6f36a093c71af3cc"
CHECKSUMS = "0713b85a9fd72c29f896866571c2b0068f3cb21e1414d2655c110d2e5803f244"
WEIGHTS = "809b408eff74f8058843e86a1f92967097d42ba782450e85b8f4867b7f0ca0b7"
PROMPTS = ["a photo of a person wearing ordinary glasses without a built-in camera",
           "a photo of a person wearing glasses with a built-in camera"]


def wandb_destination(value):
    parts = value.split("/")
    if len(parts) != 2 or any(not part or part != part.strip() for part in parts):
        raise argparse.ArgumentTypeError("Use ENTITY/PROJECT for the W&B destination.")
    return tuple(parts)


def tracking(offline, destination, run):
    if not offline and destination is None:
        return nullcontext()
    import wandb

    entity, project = destination or (None, "camera-glasses")
    settings = wandb.Settings(disable_git=True, console="off", x_disable_meta=True,
                              x_disable_stats=True)
    return wandb.init(entity=entity, project=project, name=run.name, dir=str(run),
                      mode="offline" if offline else "online", save_code=False, settings=settings)


def log_validation_result(tracker, result, diagnostics, run):
    import wandb

    table = wandb.Table(columns=["실제 안경", "예측 안경", "건수"], data=[
        [actual, predicted, result["confusion_matrix"][i][j]]
        for i, actual in enumerate(CLASSES)
        for j, predicted in enumerate(CLASSES)
    ])
    points = wandb.Table(columns=["rule", "threshold", "false_alarms", "detected", "missed",
                                  "ordinary_total", "camera_total", "false_alarm_pct", "recall_pct"], data=[
        ["current" if point["false_alarm_limit"] is None else f"FPR <= {point['false_alarm_limit']:.0%}",
         point["threshold"], point["false_positives"], point["true_positives"], point["false_negatives"],
         point["ordinary_total"], point["camera_total"], 100 * point["false_positive_rate"],
         100 * point["camera_recall"]]
        for point in diagnostics["operating_points"]
    ])
    tracker.log({"validation/confusion_matrix": table, "validation/operating_points": points,
                 "validation/score_diagnostics": wandb.Image(str(run / "validation-score-diagnostics.png")),
                 "validation/roc_auc": diagnostics["roc_auc"],
                 "validation/average_precision": diagnostics["average_precision"], **{
        key: result[key] for key in
        ("loss", "accuracy", "macro_f1", "false_positive_rate", "camera_recall")
    }})


def evaluate(root, run, config, tracker):
    import mobileclip
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    from pipeline.data import Images, prepare
    from pipeline.probe import plot_confusion

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluation requires a CUDA-capable PyTorch environment.")
    release = root / "datasets" / DATASET.split("/", 1)[1]
    checkpoint = root / "models" / "mobileclip_s0.pt"
    if sha256(release / "SHA256SUMS") != CHECKSUMS or sha256(checkpoint) != WEIGHTS:
        raise ValueError("Dataset or pretrained checkpoint does not match the pinned assets.")
    prepared = prepare(release, root / "cache" / "decoded")
    rows = prepared["rows"]["validation"]
    if len(rows) != 1500:
        raise ValueError("Expected 1,500 validation samples.")
    inputs, crops = rows, None
    if config["roi_manifest"]:
        from pipeline.roi_inputs import crop_inputs

        inputs, crops = crop_inputs(rows, config["roi_manifest"], config)
    write_json(run / "data-audit.json", prepared["audit"])
    write_json(run / "runtime.json", {"torch": torch.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()})

    torch.manual_seed(config["seed"])
    model, _, transform = mobileclip.create_model_and_transforms(
        "mobileclip_s0", pretrained=str(checkpoint), device="cuda")
    loader = DataLoader(Images(inputs, transform), batch_size=config["batch_size"])
    logits, labels, probabilities, predictions = [], [], [], []
    confusion = torch.zeros(4, dtype=torch.long)
    started = time.monotonic()
    processed = 0
    with torch.inference_mode():
        tokenizer = mobileclip.get_tokenizer("mobileclip_s0")
        text = model.encode_text(tokenizer(PROMPTS).cuda(), normalize=True)
        scale = model.logit_scale.exp().clamp(max=100)
        for images, targets in loader:
            features = model.encode_image(images.cuda(), normalize=True)
            batch_logits = (scale * (features @ text.T)).cpu()
            batch_scores = batch_logits.softmax(dim=1)[:, 1]
            batch_predictions = (batch_scores >= config["threshold"]).long()
            logits.append(batch_logits)
            labels.append(targets)
            probabilities.append(batch_scores)
            predictions.append(batch_predictions)
            confusion += torch.bincount(2 * targets + batch_predictions, minlength=4)
            processed += len(targets)
            progress = {"processed": processed, "total": len(rows),
                        "percent": round(100 * processed / len(rows), 2),
                        "elapsed_seconds": round(time.monotonic() - started, 2)}
            append_jsonl(run / "progress.jsonl", {
                **progress, "confusion_matrix": confusion.reshape(2, 2).tolist(),
            })
            print(f"{processed}/{len(rows)} ({progress['percent']:.1f}%)", flush=True)
            if tracker is not None:
                tn, fp, fn, tp = confusion.tolist()
                tracker.log({**progress, "confusion/true_negative": tn,
                             "confusion/false_positive": fp, "confusion/false_negative": fn,
                             "confusion/true_positive": tp})

    logits, labels = torch.cat(logits), torch.cat(labels)
    probabilities, predictions = torch.cat(probabilities), torch.cat(predictions)
    result = metrics(labels.tolist(), predictions.tolist(), F.cross_entropy(logits, labels).item())
    for row, score, prediction in zip(rows, probabilities.tolist(), predictions.tolist()):
        append_jsonl(run / "validation-predictions.jsonl", {
            "sample_id": row["sample_id"], "actual": row["label"],
            "predicted": prediction, "camera_score": score,
            **({"roi_found": crops[row["sample_id"]]["found"]} if crops is not None else {}),
        })
    plot_confusion(result, run / "validation-confusion.png")
    diagnostics = write_diagnostics(run, labels.tolist(), probabilities.tolist(), config["threshold"])
    write_json(run / "summary.json", result)
    if tracker is not None:
        log_validation_result(tracker, result, diagnostics, run)
    if crops is not None:
        from pipeline.roi_inputs import compare_paired_scores

        comparison = compare_paired_scores(rows, probabilities.tolist(), crops,
                                           config["whole_baseline"], config)
        write_json(run / "validation-roi-comparison.json", comparison)
        if tracker is not None:
            tracker.log({"validation/roi_coverage": comparison["matched_n"] / len(rows), **{
                f"validation/{key}": comparison[key]
                for key in ("matched_whole_auc", "matched_crop_auc") if comparison[key] is not None
            }})
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--wandb-offline", action="store_true")
    options.add_argument("--wandb-project", type=wandb_destination, metavar="ENTITY/PROJECT")
    parser.add_argument("--roi-manifest", type=Path)
    parser.add_argument("--whole-baseline", type=Path)
    args = parser.parse_args()
    if bool(args.roi_manifest) != bool(args.whole_baseline):
        parser.error("--roi-manifest and --whole-baseline must be supplied together.")
    manifest_sha256 = sha256(args.roi_manifest) if args.roi_manifest else None
    root = args.root.resolve()
    prefix = "mobileclip-zero-shot-roi-" if args.roi_manifest else "mobileclip-zero-shot-"
    run = root / "runs" / (prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True)
    config = dict(dataset_id=DATASET, dataset_revision=REVISION, seed=42, split="validation",
                  model="MobileCLIP-S0", prompts=PROMPTS, threshold=.5, batch_size=16,
                  checkpoint_sha256=WEIGHTS, method="zero_shot", wandb_offline=args.wandb_offline,
                  wandb_project=args.wandb_project,
                  roi_manifest=str(args.roi_manifest.resolve()) if args.roi_manifest else None,
                  roi_manifest_sha256=manifest_sha256,
                  whole_baseline=str(args.whole_baseline.resolve()) if args.whole_baseline else None)
    started = datetime.now(timezone.utc).isoformat()
    write_json(run / "status.json", {"state": "running", "started_at": started})
    print(f"Results: {run}", flush=True)
    try:
        write_json(run / "provenance.json", provenance(config))
        with (run / "pip-freeze.txt").open("wb") as stream:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
        with tracking(args.wandb_offline, args.wandb_project, run) as tracker:
            evaluate(root, run, config, tracker)
        write_json(run / "status.json", {"state": "completed", "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat()})
        write_json(run / "record-validation.json", validate(run))
    except BaseException:
        write_json(run / "status.json", {"state": "failed", "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat(), "error": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
