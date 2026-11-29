"""Decode each segment once and evaluate frozen models on identical frames."""
import argparse
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2

from camera_glasses.inference.onnx import Runtime
from camera_glasses.experiments.records import metrics, sha256, write_json
from camera_glasses.evaluation.video import git_state, run_test, summarize_segment
from tools.evaluation.video_dataset import load_set, timeline


class ComparedRuntime:
    def __init__(self, bundles, policies=("stretch",),ort_threads=4):
        self.models = {(Path(p).name if len(policies)==1 and policies[0]=="stretch" else f"{Path(p).name}__{policy}"):
                       Runtime(p,geometry_policy=policy,ort_threads=ort_threads) for p in bundles for policy in policies}
        self.first = next(iter(self.models))
        self.metadata = self.models[self.first].metadata
        detectors = {sha256(Path(p)/"face_detection_yunet_2023mar.onnx") for p in bundles}
        if len(detectors) != 1:
            raise ValueError("Models must share the same geometry detector")

    def predict(self, rgb):
        comparisons = {name: model.predict(rgb) for name, model in self.models.items()}
        return dict(**comparisons[self.first], compared_models=comparisons)


def statistics(segments):
    binary = [s for s in segments if s["label"] in {"ordinary_glasses", "camera_glasses"}]
    decided = [s for s in binary if s["prediction"] is not None]
    negative = [s for s in decided if s["label"] == "ordinary_glasses"]
    positive = [s for s in decided if s["label"] == "camera_glasses"]
    result = dict(n_segments=len(segments), n_binary=len(binary), n_decided=len(decided),
        n_held=sum(s["prediction"] is None for s in binary),
        false_positive_rate=sum(s["prediction"]=="camera_glasses" for s in negative)/len(negative) if negative else None,
        camera_recall=sum(s["prediction"]=="camera_glasses" for s in positive)/len(positive) if positive else None,
        coverage=len(decided)/len(binary) if binary else None,
        macro_f1=None, accuracy=None, loss=None, confusion_matrix=None)
    if decided:
        labels = [int(s["label"]=="camera_glasses") for s in decided]
        predictions = [int(s["prediction"]=="camera_glasses") for s in decided]
        loss = sum(-math.log(max(min(s["mean_score"] if y else 1-s["mean_score"],1-1e-12),1e-12))
                   for s,y in zip(decided,labels))/len(decided)
        calculated = metrics(labels,predictions,loss)
        result["confusion_matrix"] = calculated["confusion_matrix"]
        if positive and negative:
            for key in ["macro_f1","accuracy","loss"]:
                result[key] = calculated[key]
    return result


def report(root, cases, model_names):
    result = dict(domain="youtube_video", unit="segment; repeated segments within a video are correlated",
                  label_status="provisional; confirmed labels are reported separately", models={})
    for name in model_names:
        segments = [s for case in cases for s in case["models"][name]]
        video_ids = sorted({s["case_id"] for s in segments})
        per_video = {video: statistics([s for s in segments if s["case_id"]==video]) for video in video_ids}
        result["models"][name] = dict(overall=statistics(segments),
            confirmed_only=statistics([s for s in segments if s["review"]=="confirmed"]),
            by_video=per_video,
            by_training_overlap={key:statistics([s for s in segments if s["training_overlap"]==key])
                                 for key in sorted({s["training_overlap"] for s in segments})},
            segments=segments)
    write_json(root/"report.json",result)
    lines = ["# 동일한 유튜브 프레임에서 비교한 잠정 결과", "",
             "정답은 아직 사람이 확인하지 않았다. 확정 성능으로 사용하지 않는다.", "",
             "| 모델 | Macro-F1 | 오탐률 | 카메라 재현율 | 혼동행렬 | 판정/이진 구간 |",
             "|---|---:|---:|---:|---|---:|"]
    def pct(value):
        return "미측정" if value is None else f"{value:.2%}"
    for name, entry in result["models"].items():
        value=entry["overall"]
        lines.append(f"| {name} | {pct(value['macro_f1'])} | {pct(value['false_positive_rate'])} | "
                     f"{pct(value['camera_recall'])} | {value['confusion_matrix']} | {value['n_decided']}/{value['n_binary']} |")
    lines += ["", "행은 실제 일반/카메라이고 열은 예측 일반/카메라다.",
              "안경이 없는 구간은 이진 F1에서 제외한다.",
              "판정 보류는 혼동행렬에서 제외하고 coverage로 별도 기록한다.",
              "같은 영상의 구간은 독립적인 표본으로 간주하지 않는다.",
              "이 결과를 본 뒤 개선한 모델에는 별도의 새 영상을 사용해야 한다."]
    (root/"report.md").write_text("\n".join(lines)+"\n")
    return result


def verify_resume(root, previous, current):
    """Allow reporting/orchestration updates only when scoring remains identical."""
    import ast
    import subprocess
    settings=lambda value:{key:item for key,item in value.items() if not key.startswith("git_")}
    if settings(previous)!=settings(current):
        raise ValueError("Resume requires the identical evaluation settings and models")
    repository=Path(__file__).resolve().parents[2]
    checked=[]
    files=["camera_glasses/inference/onnx.py","camera_glasses/data/aspect_ratio.py","camera_glasses/data/image_transforms.py",
           "camera_glasses/evaluation/video.py","camera_glasses/experiments/records.py","tools/evaluation/video_dataset.py"]
    for name in files:
        before=subprocess.check_output(["git","show",f"{previous['git_commit']}:{name}"],cwd=repository)
        if before!=(repository/name).read_bytes():
            raise ValueError(f"Scoring source changed: {name}")
        checked.append(name)
    name="tools/evaluation/compare_video_models.py"
    before=subprocess.check_output(["git","show",f"{previous['git_commit']}:{name}"],cwd=repository,text=True)
    def scoring_nodes(source):
        tree=ast.parse(source)
        return [ast.dump(node,include_attributes=False) for node in tree.body
                if not (isinstance(node,ast.FunctionDef) and node.name in {"main","verify_resume"})]
    if scoring_nodes(before)!=scoring_nodes(Path(__file__).read_text()):
        raise ValueError("Comparison logic changed")
    write_json(root/f"resume-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json",
        dict(previous_config=previous,current_execution=current,identical_scoring_files=checked,
             comparison_scoring_ast_identical=True,previous_status=json.loads((root/"status.json").read_text())))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--set",required=True)
    parser.add_argument("--bundles",nargs="+",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--geometry-policies",nargs="+",choices=["stretch","letterbox"],default=["stretch"])
    parser.add_argument("--workers",type=int,choices=[1,2],default=1)
    parser.add_argument("--opencv-threads",type=int,choices=[1,2,4])
    parser.add_argument("--ort-threads",type=int,choices=[1,2,4],default=4)
    args=parser.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=args.resume)
    data=load_set(args.set)
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    runtime=ComparedRuntime(args.bundles,args.geometry_policies,args.ort_threads)
    identity=dict(set_sha256=sha256(args.set),fps=data["defaults"]["fps"],limit=args.limit,
                  geometry_policies=args.geometry_policies,
                  workers=args.workers,opencv_threads=cv2.getNumThreads(),ort_threads=args.ort_threads,
                  ort_spinning=False,
                  models={name:network.metadata for name,network in runtime.models.items()},**git_state())
    if (root/"config.json").exists():
        previous=json.loads((root/"config.json").read_text())
        if previous!=identity:
            verify_resume(root,previous,identity)
    else:
        write_json(root/"config.json",identity)
    write_json(root/"status.json",dict(state="running",started_at=datetime.now(timezone.utc).isoformat()))
    selected=data["cases"][:args.limit] if args.limit else data["cases"]
    completed=[]
    failed=[]
    local=threading.local()
    def execute(case):
        saved=root/(case["id"]+".json")
        if saved.exists():
            return json.loads(saved.read_text()),None
        if args.workers==1:
            network=runtime
        else:
            if not hasattr(local,"runtime"):
                local.runtime=ComparedRuntime(args.bundles,args.geometry_policies,args.ort_threads)
            network=local.runtime
        record=run_test(args.bundles[0],case["url"],", ".join(timeline(case)),fps=identity["fps"],
                        runtime=network,output_root=root/"runs",save_frames=False,
                        note="paired comparison; identical decoded frames; threshold frozen")
        if record["status"]!="completed":
            return None,dict(case=case["id"],error=record["error"])
        rows=[json.loads(line) for line in (root/"runs"/record["run_id"]/"frame-predictions.jsonl").read_text().splitlines()]
        models={name:[] for name in network.models}
        for segment, meta in zip(record["segments"],case["segments"]):
            for name in models:
                frames=[row["compared_models"][name] for row in rows if row["segment_index"]==segment["index"]]
                result=summarize_segment(segment,frames,network.models[name].metadata["threshold"])
                result.update(case_id=case["id"],review=case["review"]["status"],
                              training_overlap=case["training_overlap"],view=meta.get("view","mixed"))
                models[name].append(result)
        item=dict(case_id=case["id"],run_id=record["run_id"],video=record["video"],models=models)
        write_json(saved,item)
        return item,None
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for item,error in executor.map(execute,selected):
            if error:
                failed.append(error)
            else:
                completed.append(item)
                report(root,completed,list(runtime.models))
                print(f"Completed {len(completed)}/{len(selected)} videos",flush=True)
    result=report(root,completed,list(runtime.models))
    write_json(root/"status.json",dict(state="completed" if not failed else "completed_with_failures",
        n_completed=len(completed),n_expected=len(selected),failed=failed,finished_at=datetime.now(timezone.utc).isoformat()))
    print(json.dumps({name:entry["overall"] for name,entry in result["models"].items()},indent=2),flush=True)


if __name__=="__main__":
    main()
