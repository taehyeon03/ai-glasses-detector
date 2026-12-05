"""Score pilot checkpoints on the existing image and approved video splits."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from camera_glasses.data.source_permissions import assert_source
from camera_glasses.training.mobilenet import model, normalize
from camera_glasses.training.single_stage_yolo import letterbox_blob
from hw.nano_runtime import NanoRuntime
from tools.evaluation.paired_video_quality import face_measurement, sample_video, spatial_frames
from tools.evaluation.score_comparison_frames import clip_frames
from tools.evaluation.score_seedance_part_rules import measurements


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class YoloPilot:
    def __init__(self, baseline, joint, control, size):
        self.size = size
        paths = dict(baseline_yolo=baseline, joint_yolo=joint)
        if control is not None:
            paths["matched_two_class"] = control
        self.models = {name: YOLO(str(path)).model.cuda().eval() for name, path in paths.items()}

    @torch.inference_mode()
    def predict(self, rgb):
        batch = torch.as_tensor(letterbox_blob(rgb, self.size), device="cuda")
        scores = {}
        for name, net in self.models.items():
            output = net(batch)[0][0].float().cpu().numpy()
            classes = output[4:6]
            best = int(classes.max(0).argmax())
            score = float(classes[1, best] / max(float(classes[:, best].sum()), 1e-9))
            scores[name] = score
            if name == "joint_yolo":
                cx, cy, w, h = output[:4, best]
                x, y, pw, ph = output[:4]
                inside = (np.abs(x - cx) + pw / 2 <= w / 2) & (np.abs(y - cy) + ph / 2 <= h / 2)
                part_score = float(output[6, inside].max()) if inside.any() else 0.0
                scores["joint_part_gated"] = score if part_score >= .10 else 0.
        return scores


class MobilePilot:
    def __init__(self, bundle, initial, out):
        self.runtime = NanoRuntime(bundle, providers=("cpu",), ort_threads=2, target_policy="largest_face")
        self.models = {}
        paths = dict(initial=initial, hard_labels=out / "hard_labels" / "checkpoint.pt", distilled=out / "distilled" / "checkpoint.pt")
        for name, path in paths.items():
            network = model(False).cuda().eval()
            network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            self.models[name] = network
        self.runtime.session = self
        self.scores = {}

    @torch.inference_mode()
    def run(self, _, feed):
        image = normalize(torch.as_tensor(feed["global_image"], device="cuda"))
        logits = {name: network(image) for name, network in self.models.items()}
        self.scores = {name: float(values.softmax(1)[0, 1]) for name, values in logits.items()}
        return [logits["initial"].cpu().numpy()]

    def predict(self, rgb):
        self.scores = {}
        self.runtime.predict(rgb)
        return {name: self.scores.get(name) for name in self.models}


def source_frames(args, include_images):
    if include_images:
        view = load(args.cache / "metadata.json")
        for row in view["rows"]:
            if row["split"] == "test":
                yield "synthetic_test", row["sample_id"], row["label"], cv2.imread(row["path"])
    approved = load(args.approved)["approved_source_sha256"]
    entries = list(csv.DictReader((args.direct / "clip_manifest.csv").open(encoding="utf-8-sig")))
    for row in entries:
        key = Path(row["clip"]).stem
        if key in approved:
            if approved[key] != row["source_sha256"]:
                raise ValueError(f"Unapproved source for {key}")
            assert_source({"source_sha256": row["source_sha256"]})
    # Filter the list before any media is read.
    selected = args.out.parent / (args.out.stem + "-approved-clips")
    selected.mkdir(exist_ok=True)
    link = selected / "clips"
    if not link.exists():
        link.symlink_to((args.direct / "clips").resolve())
    with (selected / "clip_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(row for row in entries if Path(row["clip"]).stem in approved)
    for _, clip, _, _, truth, frame in clip_frames(selected):
        yield "direct", clip, truth, frame

    nano = load(args.nano_manifest)
    assert_source({"source_sha256": nano["fingerprint"]["listing_sha256"]})
    for i, row in enumerate(nano["frames"]):
        path = args.nano_frames / row["name"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Unapproved Nano frame {path.name}")
        yield "nano_ordinary", f"nano-{i}", 0, cv2.imread(str(path))

    manifest = load(args.seedance_manifest)
    detector = cv2.FaceDetectorYN.create(str(args.cache / "face_detection_yunet_2023mar.onnx"),
                                         "", (640, 480), .6, .3, 5000)
    settings = load(args.spatial_profile)
    for clip in manifest["clips"]:
        path = args.seedance / (str(clip["source_index"]) + ".mp4")
        if sha256(path) != clip["sha256"]:
            raise ValueError(f"Unexpected Seedance media {clip['id']}")
        assert_source({"source_sha256": clip["sha256"]}, manifest["permission_records"])
        sampled = sample_video(path, clip["start_s"])
        truth = int(clip["truth"] == "camera_glasses")
        profile = [face_measurement(frame, detector) for frame, _ in sampled]
        proxy, _ = spatial_frames(sampled, profile, settings)
        for (frame, _), small in zip(sampled, proxy):
            yield "seedance_original", clip["id"], truth, frame
            yield "seedance_nano_spatial_proxy", clip["id"], truth, small


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "direct", "approved", "nano-frames", "nano-manifest", "seedance",
                 "seedance-manifest", "spatial-profile", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("baseline", "joint", "control", "mobile-bundle", "mobile-initial", "mobile-output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--yolo-size", type=int, default=640)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    is_yolo = args.joint is not None
    runtime = YoloPilot(args.baseline, args.joint, args.control, args.yolo_size) if is_yolo else MobilePilot(
        args.mobile_bundle, args.mobile_initial, args.mobile_output)
    frames, windows, missing = defaultdict(Counter), defaultdict(list), Counter()
    with args.out.with_suffix(".jsonl").open("w", buffering=1) as raw:
        for dataset, clip, truth, bgr in source_frames(args, is_yolo):
            if bgr is None:
                raise ValueError(f"Failed to decode {dataset}/{clip}")
            scores = runtime.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            raw.write(json.dumps(dict(dataset=dataset, clip=clip, truth=truth, scores=scores)) + "\n")
            for method, score in scores.items():
                for tau in ((.2, .5) if is_yolo else (.4, .5)):
                    pred = score is not None and score >= tau
                    frames[dataset, method, tau][truth, int(pred)] += 1
                    missing[dataset, method] += score is None and tau == .5
                    if dataset == "direct" or dataset.startswith("seedance"):
                        windows[dataset, method, tau, clip, truth].append(pred)
    clips = defaultdict(Counter)
    for (dataset, method, tau, _, truth), votes in windows.items():
        if dataset == "direct":
            positive = any(sum(votes[i:i + 10]) >= 7 for i in range(len(votes) - 9))
        else:
            if len(votes) != 10:
                raise ValueError(f"Expected ten frames, got {len(votes)}")
            positive = sum(votes) >= 7
        clips[dataset, method, tau][truth, int(positive)] += 1
    summary = []
    for unit, counts in (("frame", frames), ("clip", clips)):
        for (dataset, method, tau), c in sorted(counts.items()):
            matrix = [[c[i, j] for j in range(2)] for i in range(2)]
            row = dict(dataset=dataset, method=method, tau=tau, unit=unit, matrix=matrix)
            if unit == "frame":
                row["missing"] = missing[dataset, method]
            if all(map(sum, matrix)):
                row.update(measurements(matrix))
            summary.append(row)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
