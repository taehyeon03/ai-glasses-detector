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

from pipeline.records import append_jsonl, metrics, provenance, sha256, write_json
from scripts.validate_run import validate

DATASET = "KTH03/camera-glasses-research-20261127"
REVISION = "0d8cef1decdbd80bcce5aacd6f36a093c71af3cc"
CHECKSUMS = "0713b85a9fd72c29f896866571c2b0068f3cb21e1414d2655c110d2e5803f244"
WEIGHTS = "809b408eff74f8058843e86a1f92967097d42ba782450e85b8f4867b7f0ca0b7"
PROMPTS = ["a photo of a person wearing ordinary glasses without a built-in camera",
           "a photo of a person wearing glasses with a built-in camera"]


def tracking(enabled, run):
    if not enabled:
        return nullcontext()
    import wandb

    return wandb.init(project="camera-glasses", name=run.name, dir=str(run),
                      mode="offline", save_code=False)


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
    write_json(run / "data-audit.json", prepared["audit"])
    write_json(run / "runtime.json", {"torch": torch.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()})

    torch.manual_seed(config["seed"])
    model, _, transform = mobileclip.create_model_and_transforms(
        "mobileclip_s0", pretrained=str(checkpoint), device="cuda")
    loader = DataLoader(Images(rows, transform), batch_size=config["batch_size"])
    logits, labels = [], []
    started = time.monotonic()
    processed = 0
    with torch.inference_mode():
        tokenizer = mobileclip.get_tokenizer("mobileclip_s0")
        text = model.encode_text(tokenizer(PROMPTS).cuda(), normalize=True)
        scale = model.logit_scale.exp().clamp(max=100)
        for images, targets in loader:
            features = model.encode_image(images.cuda(), normalize=True)
            logits.append((scale * (features @ text.T)).cpu())
            labels.append(targets)
            processed += len(targets)
            progress = {"processed": processed, "total": len(rows),
                        "percent": round(100 * processed / len(rows), 2),
                        "elapsed_seconds": round(time.monotonic() - started, 2)}
            append_jsonl(run / "progress.jsonl", progress)
            print(f"{processed}/{len(rows)} ({progress['percent']:.1f}%)", flush=True)
            if tracker is not None:
                tracker.log(progress)

    logits, labels = torch.cat(logits), torch.cat(labels)
    probabilities = logits.softmax(dim=1)[:, 1]
    predictions = (probabilities >= config["threshold"]).long()
    result = metrics(labels.tolist(), predictions.tolist(), F.cross_entropy(logits, labels).item())
    for row, score, prediction in zip(rows, probabilities.tolist(), predictions.tolist()):
        append_jsonl(run / "validation-predictions.jsonl", {
            "sample_id": row["sample_id"], "actual": row["label"],
            "predicted": prediction, "camera_score": score,
        })
    plot_confusion(result, run / "validation-confusion.png")
    write_json(run / "summary.json", result)
    if tracker is not None:
        tracker.log({key: result[key] for key in
                     ("loss", "accuracy", "macro_f1", "false_positive_rate", "camera_recall")})
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    run = root / "runs" / ("mobileclip-zero-shot-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True)
    config = dict(dataset_id=DATASET, dataset_revision=REVISION, seed=42, split="validation",
                  model="MobileCLIP-S0", prompts=PROMPTS, threshold=.5, batch_size=16,
                  checkpoint_sha256=WEIGHTS, method="zero_shot", wandb_offline=args.wandb_offline)
    started = datetime.now(timezone.utc).isoformat()
    write_json(run / "status.json", {"state": "running", "started_at": started})
    print(f"Results: {run}", flush=True)
    try:
        write_json(run / "provenance.json", provenance(config))
        with (run / "pip-freeze.txt").open("wb") as stream:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
        with tracking(args.wandb_offline, run) as tracker:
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
