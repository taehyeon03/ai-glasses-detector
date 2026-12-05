"""Compare exact and heuristic calls to the part detector on frozen scores."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from tools.evaluation.score_seedance_part_rules import load_scores, measurements, rules, summarize


def add(groups, model, dataset, truth, base, part, config):
    tuned = config["tuned"][model]
    always = rules(base, part, config["part_tau"], tuned)["shift"]
    exact = base is not None and tuned["theta_low"] <= base < tuned["theta_high"]
    heuristic = base is not None and .2 <= base < .8
    exact_decision = rules(base, part if exact else None, config["part_tau"], tuned)["shift"]
    heuristic_decision = rules(base, part if heuristic else None, config["part_tau"], tuned)["shift"]
    if always != exact_decision:
        raise AssertionError("Exact gate changed a shift decision")
    group = groups[model, dataset]
    group["frames"] += 1
    group["exact_calls"] += exact
    group["heuristic_calls"] += heuristic
    group["heuristic_disagreements"] += always != heuristic_decision
    group["always_matrix"][truth][int(always)] += 1
    group["heuristic_matrix"][truth][int(heuristic_decision)] += 1
    return always, exact_decision, heuristic_decision


def read_csv(path, keep):
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if keep(r)]
    keyed = {(r["set"], r["clip_id"], int(r["frame_idx"])): r for r in rows}
    if len(rows) != len(keyed):
        raise ValueError(f"Duplicate frame in {path}")
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--seedance", type=Path)
    parser.add_argument("--video-quality", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(Path("experiments/seedance_part_evaluation/config.json").read_text())
    groups = defaultdict(lambda: dict(frames=0, exact_calls=0, heuristic_calls=0,
                                     heuristic_disagreements=0, always_matrix=[[0, 0], [0, 0]],
                                     heuristic_matrix=[[0, 0], [0, 0]]))
    outcomes = []
    direct_windows = defaultdict(list)
    if args.csv:
        approval = json.loads(Path("docs/presentation/data/approved-real-replay.json").read_text())
        approved = approval["approved_source_sha256"]
        nano_manifest = json.loads(Path("data_manifests/video/nano_live_ordinary_20261203.json").read_text())
        nano_count = nano_manifest["fingerprint"]["frame_count"]
        for model in config["tuned"]:
            prefix = model.split("-")[0]
            for name, keep in (
                ("synthetic-test.csv", lambda r: r["set"] == "test"),
                ("comparison.csv", lambda r: r["clip_id"] in approved and r["set"] in ("P1", "N0")),
                ("comparison.csv", lambda r: r["set"] == "N1"),
            ):
                base = read_csv(args.csv / "base" / prefix / name, keep)
                part = read_csv(args.csv / "L1" / name, keep)
                if not base or base.keys() != part.keys():
                    raise ValueError(f"Mismatched frames for {prefix}/{name}")
                if any(key[0] == "N1" for key in base) and {key[2] for key in base} != set(range(nano_count)):
                    raise ValueError(f"Unexpected Nano frames for {prefix}")
                for key, row in base.items():
                    paired = part[key]
                    if row["label"] != paired["label"] or abs(float(row["t"]) - float(paired["t"])) > 1e-6:
                        raise ValueError(f"Mismatched label/timestamp for {key}")
                    scores = [float(item["score"]) if item["score"] else None for item in (row, paired)]
                    truth = int(row["label"])
                    votes = add(groups, model, key[0], truth, *scores, config)
                    if key[0] in ("P1", "N0"):
                        direct_windows[model, key[1], truth].append((key[2], votes))
    if args.seedance:
        clips = json.loads(Path("experiments/video_quality_evaluation/clip-manifest.json").read_text())["clips"]
        conditions = ("original", "nano_spatial_proxy")
        keys = {(clip["id"], condition, i) for clip in clips for condition in conditions for i in range(10)}
        part = load_scores(args.seedance / "L1.raw.jsonl", keys)
        for model in config["tuned"]:
            path = {"M0r-mobileclip": "M0r-complete.raw.jsonl",
                    "A1-mobilenet-aug": "A1.raw.jsonl"}.get(model)
            base = load_scores(args.seedance / path if path else args.video_quality / (model + ".frames.jsonl"), keys)
            for clip in clips:
                truth = int(clip["truth"] == "camera_glasses")
                for condition in conditions:
                    votes = []
                    for idx in range(10):
                        key = clip["id"], condition, idx
                        if abs(base[key][0] - part[key][0]) > 1e-6:
                            raise ValueError(f"Mismatched timestamp for {key}")
                        votes.append(add(groups, model, "seedance_" + condition, truth,
                                         base[key][1], part[key][1], config))
                    for rule, decisions in zip(("always", "exact", "heuristic"), zip(*votes)):
                        outcomes.append((model, condition, rule, clip, decisions))
    direct = defaultdict(lambda: [[0, 0], [0, 0]])
    for (model, _, truth), window in direct_windows.items():
        for rule, votes in zip(("always", "exact", "heuristic"), zip(*(v for _, v in sorted(window)))):
            positive = any(sum(votes[i:i + 10]) >= 7 for i in range(len(votes) - 9))
            direct[model, rule][truth][int(positive)] += 1
    args.out.write_text(json.dumps(dict(
        threshold_band=config["tuned"], part_threshold=config["part_tau"],
        frames=[dict(model=m, dataset=d, **row) for (m, d), row in sorted(groups.items())],
        direct_clips=[dict(model=m, rule=r, **measurements(cm)) for (m, r), cm in sorted(direct.items())],
        seedance_clips=[row for row in summarize(outcomes) if row["unit"] == "clip"],
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
