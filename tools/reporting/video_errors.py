"""Separate geometry failures from classification errors in a frozen video run."""
import argparse
import json
from collections import Counter
from pathlib import Path

from camera_glasses.experiments.records import write_json
from tools.evaluation.compare_video_models import statistics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True)
    args=parser.parse_args()
    root=Path(args.run)
    result=json.loads((root/"report.json").read_text())
    reasons={name:Counter() for name in result["models"]}
    widths={name:[] for name in result["models"]}
    cases=[]
    for path in root.glob("*.json"):
        value=json.loads(path.read_text())
        if "run_id" in value and "case_id" in value:
            cases.append(value)
    for case in cases:
        frames=root/"runs"/case["run_id"]/"frame-predictions.jsonl"
        for line in frames.read_text().splitlines():
            row=json.loads(line)
            for name,prediction in row["compared_models"].items():
                reasons[name][prediction["reason"]]+=1
                box=prediction.get("estimated_glasses_box")
                if box is not None:
                    widths[name].append(box[2]-box[0])
    analysis={}
    for name,entry in result["models"].items():
        segments=entry["segments"]
        channels={case["case_id"]:case["video"].get("channel","unknown") for case in cases}
        by_view={view:statistics([s for s in segments if s["view"]==view])
                 for view in sorted({s["view"] for s in segments})}
        by_channel={channel:statistics([s for s in segments if channels[s["case_id"]]==channel])
                    for channel in sorted(set(channels.values()))}
        analysis[name]=dict(by_view=by_view,by_channel=by_channel,frame_geometry_reasons=dict(reasons[name]),
            n_scored_frames=len(widths[name]),
            mean_estimated_roi_width_px=sum(widths[name])/len(widths[name]) if widths[name] else None,
            small_roi_frames_below_80px=sum(w<80 for w in widths[name]),
            note="ROI widths describe estimated crops; they are not camera-aperture annotations")
    write_json(root/"error-analysis.json",analysis)
    print(json.dumps(analysis,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
