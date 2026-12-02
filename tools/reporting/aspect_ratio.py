"""Report paired results without hiding losses of coverage."""
import argparse
import json
from pathlib import Path

from camera_glasses.experiments.records import write_json
from tools.evaluation.compare_video_models import statistics


def summarize(data):
    result={}
    models=data["models"]
    names=sorted(name.removesuffix("__stretch") for name in models if name.endswith("__stretch"))
    for name in names:
        a=models[name+"__stretch"]["segments"]
        b=models[name+"__letterbox"]["segments"]
        left={(s["case_id"],s["index"]):s for s in a}
        right={(s["case_id"],s["index"]):s for s in b}
        if left.keys()!=right.keys() or any(left[k]["label"]!=right[k]["label"] for k in left):
            raise ValueError("Pairing requires identical labeled segments")
        common=[key for key in left if left[key]["prediction"] is not None and right[key]["prediction"] is not None]
        common_a=[left[k] for k in common]
        common_b=[right[k] for k in common]
        def alarm_fraction(items):
            positive=[s for s in items if s["label"]=="camera_glasses"]
            return sum(s["prediction"]=="camera_glasses" for s in positive)/len(positive) if positive else None
        result[name]=dict(stretch=statistics(a),letterbox=statistics(b),
            common_stretch=statistics(common_a),common_letterbox=statistics(common_b),
            camera_alarm_fraction_all_stretch=alarm_fraction(a),camera_alarm_fraction_all_letterbox=alarm_fraction(b),
            n_improved=sum(left[k]["correct"] is False and right[k]["correct"] is True for k in common),
            n_worsened=sum(left[k]["correct"] is True and right[k]["correct"] is False for k in common))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True)
    args=parser.parse_args()
    root=Path(args.run)
    status=json.loads((root/"status.json").read_text())
    if status["state"]!="completed":
        raise ValueError("Wait for all videos to complete")
    data=json.loads((root/"report.json").read_text())
    result=summarize(data)
    write_json(root/"paired-report.json",result)
    lines=["# 비율을 보존하는 전처리를 비교한다","",
           "이 자료는 개발용이다. 정답은 사람이 검수하기 전이므로 수치는 잠정값이다.","",
           "| 모델 | 기존 F1 | 비율 보존 F1 | 판정한 구간: 기존/수정 | 전체 카메라 구간 중 경보: 기존/수정 |",
           "|---|---:|---:|---:|---:|"]
    def pct(value):
        return "미측정" if value is None else f"{value:.2%}"
    for name,entry in result.items():
        a,b=entry["stretch"],entry["letterbox"]
        lines.append(f"| {name} | {pct(a['macro_f1'])} | {pct(b['macro_f1'])} | "
                     f"{a['n_decided']}/{b['n_decided']} (전체 {a['n_binary']}) | "
                     f"{pct(entry['camera_alarm_fraction_all_stretch'])}/{pct(entry['camera_alarm_fraction_all_letterbox'])} |")
    lines += ["","## 두 조건에서 모두 판정한 구간", "",
              "| 모델 | 공통 구간 수 | 기존 F1 | 비율 보존 F1 | 정답으로 바뀜 | 오답으로 바뀜 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name,entry in result.items():
        a,b=entry["common_stretch"],entry["common_letterbox"]
        lines.append(f"| {name} | {a['n_decided']} | {pct(a['macro_f1'])} | {pct(b['macro_f1'])} | {entry['n_improved']} | {entry['n_worsened']} |")
    lines += ["", "같은 영상의 여러 구간은 서로 연관된다. 위 개수를 독립 표본의 통계 검정으로 해석하지 않는다.",
              "판정 보류를 일반 안경으로 바꾸지 않았다. 전체 양성 중 경보 비율에는 판정 보류도 분모에 남긴다."]
    (root/"paired-report.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":main()
