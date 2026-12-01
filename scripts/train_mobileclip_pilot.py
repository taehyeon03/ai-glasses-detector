"""Fine-tune the MobileCLIP-S0 image encoder and validate a single-epoch pilot."""

import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


def run_epoch(model, loader, text, scale, run, optimizer=None, tracker=None):
    import torch
    from torch.nn import functional as F

    from pipeline.records import append_jsonl, metrics

    training = optimizer is not None
    model.train(training)
    split = "train" if training else "validation"
    started = time.monotonic()
    labels, probabilities = [], []
    processed, total_loss = 0, 0.0
    with torch.set_grad_enabled(training):
        for index, (images, targets) in enumerate(loader, start=1):
            images = images.cuda(non_blocking=True)
            gpu_targets = targets.cuda(non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                features = model.encode_image(images, normalize=True)
            logits = scale * (features.float() @ text.T)
            loss = F.cross_entropy(logits, gpu_targets)
            if training:
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Training loss is not finite.")
                loss.backward()
                optimizer.step()
            batch_loss = loss.detach().item()
            probabilities.extend(logits.detach().softmax(dim=1)[:, 1].tolist())
            labels.extend(targets.tolist())
            processed += len(targets)
            total_loss += batch_loss * len(targets)
            if index % 10 == 0 or index == len(loader):
                progress = dict(epoch=1, split=split, step=index, processed=processed,
                                total=len(loader.dataset), loss=batch_loss,
                                elapsed_seconds=round(time.monotonic() - started, 2))
                append_jsonl(run / "progress.jsonl", progress)
                print(f"{split} {processed}/{len(loader.dataset)} loss={batch_loss:.4f}", flush=True)
                if tracker is not None:
                    tracker.log({f"{split}/{key}": progress[key] for key in ("processed", "total", "loss")})
    predictions = [int(score >= .5) for score in probabilities]
    result = metrics(labels, predictions, total_loss / processed)
    append_jsonl(run / "metrics.jsonl", {**result, "epoch": 1, "split": split, "step": len(loader)})
    return result, probabilities, predictions


def train(root, run, config, tracker):
    import mobileclip
    import torch
    from torch.utils.data import DataLoader

    from pipeline.data import Images, prepare
    from pipeline.probe import plot_confusion, plot_history
    from pipeline.records import append_jsonl, sha256, write_json
    from scripts.analyze_mobileclip_scores import write_diagnostics
    from scripts.evaluate_mobileclip_zero_shot import CHECKSUMS, DATASET, PROMPTS, WEIGHTS, log_validation_result

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pilot requires a CUDA device with bfloat16 support.")
    release = root / "datasets" / DATASET.split("/", 1)[1]
    weights = root / "models" / "mobileclip_s0.pt"
    if sha256(release / "SHA256SUMS") != CHECKSUMS or sha256(weights) != WEIGHTS:
        raise ValueError("Dataset or checkpoint does not match the pinned experiment assets.")
    data = prepare(release, root / "cache" / "decoded")
    train_rows, validation_rows = (data["rows"][split] for split in ("train", "validation"))
    write_json(run / "data-audit.json", data["audit"])
    write_json(run / "runtime.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name()})

    torch.manual_seed(config["seed"])
    model, _, transform = mobileclip.create_model_and_transforms(
        "mobileclip_s0", pretrained=str(weights), reparameterize=False, device="cuda")
    model.requires_grad_(False)
    model.image_encoder.requires_grad_(True)
    with torch.no_grad():
        tokenizer = mobileclip.get_tokenizer("mobileclip_s0")
        text = model.encode_text(tokenizer(PROMPTS).cuda(), normalize=True).float()
        scale = model.logit_scale.exp().clamp(max=100).detach()
    optimizer = torch.optim.AdamW(model.image_encoder.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    loader_options = dict(batch_size=config["batch_size"], num_workers=config["workers"], pin_memory=True)
    training = DataLoader(Images(train_rows, transform), shuffle=True,
                          generator=torch.Generator().manual_seed(config["seed"]), **loader_options)
    validation = DataLoader(Images(validation_rows, transform), **loader_options)

    started = time.monotonic()
    parameter = next(p for p in model.image_encoder.parameters() if p.requires_grad)
    initial_weight = parameter.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    run_epoch(model, training, text, scale, run, optimizer=optimizer, tracker=tracker)
    if torch.equal(initial_weight, parameter):
        raise RuntimeError("The image encoder did not update.")
    result, scores, predictions = run_epoch(model, validation, text, scale, run, tracker=tracker)
    for row, score, prediction in zip(validation_rows, scores, predictions, strict=True):
        append_jsonl(run / "validation-predictions.jsonl", {"sample_id": row["sample_id"],
                     "actual": row["label"], "predicted": prediction, "camera_score": score})

    checkpoint = run / "checkpoint.pt"
    torch.save({"image_encoder": model.image_encoder.state_dict(), "config": config}, checkpoint)
    plot_history(run)
    plot_confusion(result, run / "validation-confusion.png")
    diagnostics = write_diagnostics(run, [row["label"] for row in validation_rows], scores, .5)
    resources = dict(elapsed_seconds=round(time.monotonic() - started, 2),
                     gpu_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                     gpu_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2))
    summary = {**result, **resources, "checkpoint_sha256": sha256(checkpoint), "best_epoch": 1,
               "jetson_validation": "pending", "encoder_updated": True}
    write_json(run / "summary.json", summary)
    if tracker is not None:
        log_validation_result(tracker, result, diagnostics, run)
        tracker.log(resources)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    from pipeline.records import provenance, write_json
    from scripts.evaluate_mobileclip_zero_shot import DATASET, PROMPTS, REVISION, WEIGHTS, tracking, wandb_destination
    from scripts.validate_run import validate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--wandb-offline", action="store_true")
    options.add_argument("--wandb-project", type=wandb_destination, metavar="ENTITY/PROJECT")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    root = args.root.resolve()
    run = root / "runs" / f"mobileclip-finetune-pilot-{started:%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    config = dict(method="finetune_pilot", model="MobileCLIP-S0", input_view="whole_image",
                  dataset_id=DATASET, dataset_revision=REVISION, seed=42, epochs=1,
                  threshold=.5, checkpoint_sha256=WEIGHTS, prompts=PROMPTS, batch_size=24,
                  workers=args.workers, learning_rate=3e-5, weight_decay=.01,
                  train_precision="bfloat16", wandb_project=args.wandb_project)
    status = {"state": "running", "started_at": started.isoformat()}
    write_json(run / "status.json", status)
    print(f"Results: {run}", flush=True)
    try:
        write_json(run / "provenance.json", provenance(config))
        with (run / "pip-freeze.txt").open("wb") as stream:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
        with tracking(args.wandb_offline, args.wandb_project, run) as tracker:
            train(root, run, config, tracker)
        write_json(run / "status.json", {**status, "state": "completed",
                                        "ended_at": datetime.now(timezone.utc).isoformat()})
        write_json(run / "record-validation.json", validate(run))
    except BaseException:
        write_json(run / "status.json", {**status, "state": "failed",
                   "ended_at": datetime.now(timezone.utc).isoformat(), "error": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
