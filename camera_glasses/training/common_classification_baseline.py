"""Compare pretrained image representations with a fixed binary training protocol."""
import argparse
from collections import Counter
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from camera_glasses.experiments.records import append_jsonl, audit_splits, metrics, provenance, sha256, write_json
from camera_glasses.training.input_regions import now

SPLIT_COUNTS = {"train": 7000, "validation": 1500, "test": 1500}
MODELS = ("mobilenet-v3-small", "detr-resnet50", "dinov2-small", "yolo11n-cls", "mobileclip-s0", "clip-vit-b32")
IMAGENET = ((.485, .456, .406), (.229, .224, .225))
CLIP = ((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))


class Pictures(Dataset):
    def __init__(self, rows, size):
        self.rows = rows
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import hashlib
        row = self.rows[index]
        blob = Path(row["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row["image_sha256"]:
            raise ValueError("Image changed: " + row["sample_id"])
        image = ImageOps.contain(Image.open(io.BytesIO(blob)).convert("RGB"),
                                 (self.size, self.size), Image.Resampling.BILINEAR)
        x = (self.size - image.width) // 2
        y = (self.size - image.height) // 2
        pixels = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        pixels.paste(image, (x, y))
        mask = np.zeros((self.size, self.size), np.bool_)
        mask[y:y+image.height, x:x+image.width] = True
        return np.asarray(pixels).transpose(2, 0, 1).copy(), mask


def prepare(rows, config, cache, split):
    pixels_path = cache / f"{split}-pixels.npy"
    masks_path = cache / f"{split}-masks.npy"
    ready = cache / f"{split}-ready.json"
    if not ready.is_file():
        size = config["image_size"]
        all_pixels = np.lib.format.open_memmap(pixels_path, mode="w+", dtype=np.uint8,
                                               shape=(len(rows), 3, size, size))
        all_masks = np.lib.format.open_memmap(masks_path, mode="w+", dtype=np.bool_,
                                              shape=(len(rows), size, size))
        i = 0
        loader = DataLoader(Pictures(rows, size), batch_size=config["encode_batch"],
                            num_workers=config["workers"], shuffle=False)
        for pixels, mask in loader:
            end = i + len(pixels)
            all_pixels[i:end], all_masks[i:end] = pixels.numpy(), mask.numpy()
            i = end
        if i != len(rows):
            raise ValueError("Input cache is incomplete")
        all_pixels.flush()
        all_masks.flush()
        write_json(ready, {"frames": i})
    return np.load(pixels_path, mmap_mode="r"), np.load(masks_path, mmap_mode="r")


def normalized(pixels, recipe):
    mean, std = (torch.as_tensor(x, device=pixels.device)[None, :, None, None] for x in recipe)
    return (pixels - mean) / std


def build(name, path):
    """Build a feature extractor and return the checkpoint files that identify it."""
    if name == "mobilenet-v3-small":
        from torchvision.models import mobilenet_v3_small
        model = mobilenet_v3_small()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))

        def encode(pixels, _):
            return model.classifier[:-1](model.avgpool(model.features(normalized(pixels, IMAGENET))).flatten(1))

    elif name == "detr-resnet50":
        from transformers import DetrForObjectDetection
        model = DetrForObjectDetection.from_pretrained(path, local_files_only=True).model

        def encode(pixels, mask):
            values = model(pixel_values=normalized(pixels, IMAGENET), pixel_mask=mask.long()).encoder_last_hidden_state
            side = math.isqrt(values.shape[1])
            if side * side != values.shape[1]:
                raise ValueError("Expected a square DETR encoder grid")
            valid = F.interpolate(mask[:, None].float(), (side, side), mode="nearest").flatten(2).transpose(1, 2)
            return (values * valid).sum(1) / valid.sum(1).clamp_min(1)

    elif name == "dinov2-small":
        from transformers import Dinov2Model
        model = Dinov2Model.from_pretrained(path, local_files_only=True)

        def encode(pixels, _):
            return model(pixel_values=normalized(pixels, IMAGENET)).last_hidden_state[:, 0]

    elif name == "yolo11n-cls":
        from ultralytics import YOLO
        model = YOLO(str(path), task="classify").model
        model.model[-1].linear = nn.Identity()

        def encode(pixels, _):
            output = model(pixels)
            if not isinstance(output, (tuple, list)):
                raise ValueError("Expected YOLO classification features and logits")
            return output[1]

    elif name == "mobileclip-s0":
        import mobileclip
        model, _, _ = mobileclip.create_model_and_transforms("mobileclip_s0", pretrained=str(path),
                                                             reparameterize=False)

        def encode(pixels, _):
            return model.encode_image(pixels, normalize=True)

    elif name == "clip-vit-b32":
        from transformers import CLIPModel
        model = CLIPModel.from_pretrained(path, local_files_only=True)

        def encode(pixels, _):
            return F.normalize(model.visual_projection(model.vision_model(
                pixel_values=normalized(pixels, CLIP)).pooler_output), dim=-1)

    else:
        raise ValueError(name)
    model = model.cuda().eval().requires_grad_(False)
    files = [path] if path.is_file() else [f for f in sorted(path.iterdir()) if f.suffix in (".safetensors", ".bin") and f.is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected a single source checkpoint for {name}")
    return encode, files[0]


@torch.inference_mode()
def features(encode, cache, rows, config, split):
    pixels, masks = prepare(rows, config, cache, split)
    result = []
    for i in range(0, len(rows), config["encode_batch"]):
        part = slice(i, i + config["encode_batch"])
        images = torch.from_numpy(np.array(pixels[part], copy=True)).cuda().float() / 255
        visible = torch.from_numpy(np.array(masks[part], copy=True)).cuda()
        vector = encode(images, visible).float()
        if vector.ndim != 2 or not torch.isfinite(vector).all():
            raise ValueError(f"Invalid features for {split}")
        result.append(vector.cpu())
    return torch.cat(result)


@torch.no_grad()
def evaluate(head, x, y):
    logits = head(x)
    score = logits.softmax(1)[:, 1]
    prediction = (score >= .5).long()
    return metrics(y.tolist(), prediction.tolist(), F.cross_entropy(logits, y).item()), score.tolist(), prediction.tolist()


def train_head(x, y, seed, config, path):
    torch.manual_seed(seed)
    head = nn.Linear(x["train"].shape[1], 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best = None
    step = 0
    for epoch in range(1, config["epochs"] + 1):
        for batch in torch.randperm(len(y["train"]), generator=generator).split(config["train_batch"]):
            loss = F.cross_entropy(head(x["train"][batch]), y["train"][batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            append_jsonl(path / "steps.jsonl", {"epoch": epoch, "step": step, "loss": loss.item(), "lr": config["lr"]})
        append_jsonl(path / "weight_norms.jsonl", {"epoch": epoch, "layers": {
            name: value.detach().norm().item() for name, value in head.named_parameters()}})
        for split in ("train", "validation"):
            values, _, _ = evaluate(head, x[split], y[split])
            append_jsonl(path / "metrics.jsonl", dict(epoch=epoch, split=split, step=step, **values))
        key = (values["macro_f1"], -values["false_positive_rate"], -values["loss"])
        if best is None or key > best[0]:
            best = key, epoch, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best[2])
    return head, best[1], step


def run_model(name, config, rows, output, cache):
    model_root = output / name
    model_root.mkdir(exist_ok=False)
    encode, checkpoint = build(name, Path(config["weights"][name]))
    checkpoint_hash = sha256(checkpoint)
    print(f"{name}: extracting train and validation features", flush=True)
    x = {s: features(encode, cache, rows[s], config, s) for s in ("train", "validation")}
    y = {s: torch.tensor([r["label"] for r in group]) for s, group in rows.items()}
    width = x["train"].shape[1]
    mean = x["train"].mean(0)
    std = x["train"].std(0).clamp_min(1e-6)
    x = {s: (values - mean) / std for s, values in x.items()}
    jobs = []
    for seed in config["seeds"]:
        job = model_root / f"seed-{seed}"
        job.mkdir()
        settings = dict(config, model=name, seed=seed, feature_width=width, checkpoint_sha256=checkpoint_hash)
        write_json(job / "config.json", settings)
        write_json(job / "provenance.json", dict(provenance(settings), encoder_device=torch.cuda.get_device_name(),
                                                head_device="CPU", torch_version=torch.__version__))
        write_json(job / "status.json", {"state": "running", "started_at": now()})
        head, epoch, step = train_head(x, y, seed, config, job)
        torch.save({"head": head.state_dict(), "mean": mean, "std": std, "epoch": epoch}, job / "checkpoint.pt")
        jobs.append((job, head, epoch, step))
        val, _, _ = evaluate(head, x["validation"], y["validation"])
        print(f"{name} seed {seed}: selected epoch {epoch}, validation F1={val['macro_f1']:.4f}", flush=True)

    # Chosen heads are frozen before any test pixels are processed for this model.
    print(f"{name}: evaluating selected heads on the test split", flush=True)
    x["test"] = (features(encode, cache, rows["test"], config, "test") - mean) / std
    del encode
    values = []
    for job, head, epoch, step in jobs:
        final = {}
        for split in SPLIT_COUNTS:
            result, scores, predicted = evaluate(head, x[split], y[split])
            final[split] = result
            write_json(job / f"{split}-final.json", result)
            with (job / f"{split}-predictions.jsonl").open("w") as stream:
                for row, score, prediction in zip(rows[split], scores, predicted):
                    stream.write(json.dumps(dict(sample_id=row["sample_id"], truth=row["label"],
                                                 camera_probability=score, prediction=prediction)) + "\n")
        append_jsonl(job / "metrics.jsonl", dict(epoch=epoch, split="test", step=step,
                                                evaluation="selected_validation_checkpoint", **final["test"]))
        write_json(job / "summary.json", {"best_epoch": epoch, "final": final, "threshold": .5})
        write_json(job / "status.json", {"state": "completed", "finished_at": now()})
        values.append(dict(seed=int(job.name.split("-")[-1]), best_epoch=epoch, **final))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    dataset = json.loads(Path(config["metadata"]).read_text())
    if dataset["source_manifest_sha256"] != config["dataset_manifest_sha256"]:
        raise ValueError("Unexpected source manifest hash")
    rows = {split: [r for r in dataset["rows"] if r["split"] == split] for split in SPLIT_COUNTS}
    for split, n in SPLIT_COUNTS.items():
        if Counter(r["label"] for r in rows[split]) != {0: n // 2, 1: n // 2}:
            raise ValueError(f"Expected a balanced {n}-image {split} split")
    if set(config["weights"]) != set(MODELS):
        raise ValueError("Checkpoint configuration must specify all six baselines")
    args.out.mkdir(parents=True)
    cache = args.out / "input-cache"
    cache.mkdir()
    write_json(args.out / "data-audit.json", audit_splits(rows))
    write_json(args.out / "config.json", config)
    write_json(args.out / "provenance.json", provenance(config))
    (args.out / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    all_models = {}
    for model in MODELS:
        print(f"{model}: starting", flush=True)
        summary = all_models[model] = {"state": "running", "started_at": now()}
        write_json(args.out / "summary.json", all_models)
        try:
            results = run_model(model, config, rows, args.out, cache)
            macro = [row["test"]["macro_f1"] for row in results]
            summary.update(state="completed", seeds=results, mean_test_macro_f1=statistics.mean(macro),
                           std_test_macro_f1=statistics.stdev(macro), finished_at=now())
            print(f"{model}: test Macro-F1 {summary['mean_test_macro_f1']:.4f}", flush=True)
        except Exception:
            summary.update(state="failed", traceback=traceback.format_exc(), finished_at=now())
            print(summary["traceback"], flush=True)
        write_json(args.out / "summary.json", all_models)
        torch.cuda.empty_cache()
    if any(row["state"] != "completed" for row in all_models.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
