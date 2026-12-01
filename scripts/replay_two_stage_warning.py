"""Replay the two-stage warning on labelled, timestamped per-frame scores."""

import argparse
import json
from pathlib import Path
from statistics import median

from pipeline.two_stage_warning import TwoStageWarning


def replay(frames, threshold):
    policy = TwoStageWarning(threshold)
    events = []
    for row in frames:
        event = policy.update(row["score"], row["seconds"])
        if event is not None:
            events.append(event)
    return dict(events=[vars(event) for event in events], end_state=policy.state,
                first_suspicion=next((e.seconds for e in events if e.state == "suspected"), None),
                first_warning=next((e.seconds for e in events if e.state == "warning"), None))


def aggregate(rows, timestamp_key):
    cameras = [row for row in rows if row["label"] == "camera_glasses"]
    ordinary = [row for row in rows if row["label"] == "ordinary_glasses"]
    hits = [row[timestamp_key] for row in cameras if row[timestamp_key] is not None]
    alarms = sum(row[timestamp_key] is not None for row in ordinary)
    return dict(camera_detected=len(hits), camera_total=len(cameras),
                false_alarms=alarms, ordinary_total=len(ordinary),
                median_seconds=median(hits) if hits else None)


def evaluate(data):
    threshold = data["threshold"]
    results = {}
    for key, videos in data["conditions"].items():
        rows = []
        for video in videos:
            result = replay(video["frames"], threshold)
            rows.append({**result, "id": video["id"], "label": video["label"]})
        delays = [row["first_warning"] - row["first_suspicion"] for row in rows
                  if row["first_warning"] is not None]
        results[key] = dict(one_stage=aggregate(rows, "first_suspicion"),
                            two_stage=aggregate(rows, "first_warning"),
                            median_delay_from_first_suspicion_seconds=median(delays) if delays else None,
                            videos=rows)
    return dict(threshold=threshold, fps=data["fps"], results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8"))
    args.output.write_text(json.dumps(evaluate(data), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
