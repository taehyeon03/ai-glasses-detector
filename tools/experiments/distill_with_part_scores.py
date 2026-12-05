"""Compare hard-label fine-tuning against part-aware soft-target distillation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from camera_glasses.experiments.records import append_jsonl, provenance, sha256, write_json
from camera_glasses.training.dino_classifier import plot_confusion, plot_history
from tools.experiments.validate_run import validate
from camera_glasses.inference.camera_parts import CameraPartYoloRuntime
from camera_glasses.training.mobilenet import evaluate, model, normalize
from hw.comparison_onnx_runtimes import ClipCropRuntime


def logit(probability):
    p = np.clip(probability, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "checkpoint", "teacher", "part", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=384)
    parser.add_argument("--teacher-cache", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = json.loads((args.cache / "metadata.json").read_text())["rows"]
    split = {name: np.array([i for i, row in enumerate(rows) if row["split"] == name])
             for name in ("train", "validation", "test")}
    rng = np.random.default_rng(42)
    selected = rng.choice(split["train"], args.count, replace=False)
    thread = threading.local()

    def score(index):
        if not hasattr(thread, "teacher"):
            thread.teacher = ClipCropRuntime(args.teacher, threads=2)
            thread.part = CameraPartYoloRuntime(args.part, args.cache / "face_detection_yunet_2023mar.onnx")
        row = rows[index]
        image = cv2.cvtColor(cv2.imread(row["path"]), cv2.COLOR_BGR2RGB)
        base = thread.teacher.predict(image)["camera_probability"]
        part = None
        if base is not None:
            part = thread.part.predict(image)["camera_probability"]
        tau = .05 if part is not None and part >= .014170020818710329 else .20
        target = 0. if base is None else 1 / (1 + np.exp(logit(tau) - logit(base)))
        return dict(index=int(index), base=base, part=part, target=float(target))

    args.out.mkdir(parents=True, exist_ok=False)
    if args.teacher_cache:
        teacher = json.loads(args.teacher_cache.read_text())
        if [row["index"] for row in teacher] != selected.tolist():
            raise ValueError("Teacher cache does not contain the declared training indices")
    else:
        with ThreadPoolExecutor(max_workers=2) as executor:
            teacher = []
            for n, record in enumerate(executor.map(score, selected), 1):
                teacher.append(record)
                if n % 32 == 0:
                    print(f"Scored {n}/{len(selected)} training images", flush=True)
    write_json(args.out / "teacher-train.json", teacher)

    images = torch.from_numpy(np.load(args.cache / "roi_crop.npy")).cuda()
    labels = torch.as_tensor([row["label"] for row in rows], device="cuda")
    indices = {name: torch.as_tensor(ids, device="cuda") for name, ids in split.items()}
    indices["train"] = torch.as_tensor(selected, device="cuda")
    targets = torch.zeros(len(rows), device="cuda")
    targets[indices["train"]] = torch.tensor([row["target"] for row in teacher], device="cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]

    report = dict(parameters=sum(p.numel() for p in model(False).parameters()),
                  train_images=len(selected), teacher_part_scores=sum(r["part"] is not None for r in teacher))
    training_config = json.loads((args.checkpoint.parent / "config.json").read_text())
    pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    for mode in ("initial", "hard_labels", "distilled"):
        frozen = mode == "initial"
        epochs = [0] if frozen else [1, 2]
        run = args.out / mode
        run.mkdir()
        config = dict(dataset_id=training_config["dataset_id"], dataset_revision=training_config["dataset_revision"],
                      seed=42, epochs=len(epochs), evaluation_only=frozen,
                      mode=mode, teacher_part_threshold=.014170020818710329)
        write_json(run / "provenance.json", dict(provenance(config), script_sha256=sha256(Path(__file__)),
                  initial_checkpoint_sha256=sha256(args.checkpoint)))
        write_json(run / "status.json", dict(state="running"))
        (run / "pip-freeze.txt").write_text(pip_freeze)
        write_json(run / "data-audit.json", {name: len(ids) for name, ids in indices.items()})
        torch.manual_seed(42)
        network = model(False).cuda()
        network.load_state_dict(state)
        optimizer = torch.optim.AdamW(network.parameters(), lr=2e-5)
        report[mode] = []
        step = 0
        for epoch in epochs:
            if not frozen:
                network.train()
                ids = indices["train"][torch.randperm(len(selected), device="cuda")]
                for batch in ids.split(48):
                    optimizer.zero_grad(set_to_none=True)
                    logits = network(normalize(images[batch]))
                    loss = F.cross_entropy(logits, labels[batch])
                    if mode == "distilled":
                        soft_loss = F.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], targets[batch])
                        loss = .5 * (loss + soft_loss)
                    loss.backward()
                    optimizer.step()
                    step += 1
                    append_jsonl(run / "steps.jsonl", dict(epoch=epoch, step=step, objective=float(loss.detach())))
            names = ("train", "validation", "test") if epoch == epochs[-1] else ("train", "validation")
            entry = {}
            for name in names:
                ids = indices[name]
                metrics, scores, predictions = evaluate(network, images, labels, ids, 128)
                entry[name] = metrics
                append_jsonl(run / "metrics.jsonl", dict(metrics, split=name, epoch=epoch, step=step))
                if epoch == epochs[-1]:
                    for index, score, prediction in zip(ids.tolist(), scores, predictions):
                        append_jsonl(run / (name + "-predictions.jsonl"),
                                     dict(index=index, label=rows[index]["label"], score=score, prediction=prediction))
                    plot_confusion(metrics, run / (name + "-confusion.png"))
            report[mode].append(entry)
        torch.save(dict(model=network.cpu().state_dict()), run / "checkpoint.pt")
        plot_history(run)
        if frozen:
            (run / "learning_curves.png").rename(run / "evaluation.png")
        write_json(run / "summary.json", dict(best_epoch=epochs[-1], selection="predeclared final epoch",
                   checkpoint_sha256=sha256(run / "checkpoint.pt"), jetson_validation="pending"))
        write_json(run / "status.json", dict(state="completed"))
        write_json(run / "record-validation.json", validate(run))
        write_json(args.out / "metrics.json", report)


if __name__ == "__main__":
    main()
