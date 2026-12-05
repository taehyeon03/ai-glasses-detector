"""Render publication-style figures from the fixed model-comparison records."""
import argparse
import hashlib
import re
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/presentation"
DATA = DOC / "data"
BLUE, TEAL, AMBER, INK, LIGHT = "#254f9c", "#087d77", "#bc6219", "#15283c", "#e1e8f0"
FAMILIES = ["MobileNet", "DETR", "DINOv2"]
BASE = {
    "M0": "Original YOLOE + MobileCLIP",
    "M0r": "Retrained YOLOE + MobileCLIP",
    "M1": "Glasses crop MobileNet",
    "M2": "Wide crop DETR",
    "M3": "Three-region DINOv2",
    "M4": "Full-frame YOLO11n",
    "M5": "Full-frame MobileCLIP",
    "M6": "YOLOE + CLIP ViT-B/32",
    "M6z": "Zero-shot YOLOE + CLIP",
}
VARIANTS = {
    f"{prefix}{i}": f"{label} {family}"
    for prefix, label in (("A", "Motion-augmented"), ("Y", "YOLOE crop"), ("C", "YOLOE crop + motion-augmented"))
    for i, family in enumerate(FAMILIES, 1)
}
NAMES = {**BASE, **VARIANTS, "L1": "Camera-part YOLO11n", "PartsGate": "Global + local MobileNet"}
KO_NAMES = dict(zip(NAMES, [
    "대필의 YOLOE + MobileCLIP", "재학습한 YOLOE + MobileCLIP", "안경 영역 MobileNet",
    "넓은 안경 영역 DETR", "세 부위 DINOv2", "전체 화면 YOLO11n", "전체 화면 MobileCLIP",
    "YOLOE + CLIP ViT-B/32", "YOLOE + CLIP (제로샷)",
    *[f"{prefix} {model}" for prefix in ("흔들림 증강", "YOLOE 영역", "YOLOE 영역과 증강") for model in FAMILIES],
    "안경 부품 YOLO11n", "전체 안경과 부위를 결합한 MobileNet",
]))
LOCALE = "en"
KO = {
    "Synthetic image benchmark": "합성 이미지 test에서 모델별 성능",
    "Fixed test set  |  1,500 images. L1 has 1,498 scored images. Original team model is diagnostic (*).": "고정 test 1,500장 · L1은 1,498장 채점 · 대필의 기존 모델(*)은 참고용",
    "* Training overlap for the original team model was not verified. Scores are shown on a zero-based axis.": "* 대필의 기존 모델과 학습 자료의 중복 여부는 확인되지 않았습니다.",
    "Real camera footage": "직접 촬영한 영상에서 정탐과 오탐",
    "Frame-level results at a fixed threshold of 0.5  |  Approved sources only": "프레임 단위 · 같은 문턱 0.5 · 출처와 사용 허가를 확인한 자료",
    "Camera glasses": "카메라 안경", "Ordinary glasses": "일반 안경", "Nano ordinary glasses": "Nano로 찍은 일반 안경",
    "Recall (%)": "재현율 (%)", "False positives (%)": "오탐률 (%)",
    "Frames within a clip are correlated. The Nano set shown here contains only ordinary glasses.": "한 영상의 프레임은 서로 독립적이지 않습니다. 실제 Nano 자료에는 일반 안경만 들어 있습니다.",
    "Seedance videos before and after spatial matching": "Seedance 원본과 Nano 공간 재현의 성능 차이",
    "Same 40 videos and time windows. Each condition uses ten frames and a 7-of-10 vote.": "동일한 영상 40편과 같은 시점 · 초당 5장 · 10장 중 7장 투표",
    "Seedance original": "Seedance 원본", "Nano spatial proxy": "Nano 공간 재현",
    "Video Macro-F1": "영상 단위 Macro-F1",
    "The proxy matches face scale and position. Real sensor noise and blur were not added.": "같은 영상의 얼굴 크기와 위치를 Nano에 맞췄습니다. 실제 센서 노이즈와 흐림은 추가하지 않았습니다.",
    "Adding part evidence changes recall and false alarms": "안경 부품 점수로 문턱을 바꾸면 무엇이 달라질까",
    "Seedance Nano spatial proxy  |  20 camera-glasses and 20 ordinary-glasses videos": "Seedance의 Nano 공간 재현 · 카메라 안경과 일반 안경 각 20편",
    "Camera-glasses videos found": "카메라 안경 정탐", "Ordinary-glasses false alarms": "일반 안경 오탐",
    "Base only, fixed threshold": "기본 모델의 고정 문턱", "Threshold adjusted by L1": "L1 근거로 문턱 조정", "Videos out of 20": "20편 중 해당 영상 수",
    "Thresholds were selected using synthetic validation and an independent Nano ordinary-glasses calibration recording.": "문턱은 합성 검증 이미지와 별도로 촬영한 Nano 일반 안경 검증 자료에서 선택했습니다.",
    "Jetson Nano processing budget": "Jetson Nano에서 모델별 추론 속도",
    "CPU pipeline benchmark using recorded frames  |  Target 5 frames/s": "저장한 프레임을 재생한 CPU 벤치마크 · 목표 초당 5장",
    "Processed frames per second": "초당 처리한 프레임 수",
    "Teal = 05 Dec support benchmark. Blue = 04 Dec comparison. Capture and display are outside this measurement.": "청록색은 12월 5일 L1 포함 비교 · 파란색은 12월 4일 공통 비교 · 촬영과 웹 표시는 제외",
    "Learning curves for representative models": "대표 모델의 학습과 검증 곡선",
    "Epoch logs are shown separately. YOLO11n train metrics use a monitoring subset.": "모델별 epoch 기록 · YOLO11n의 학습 지표는 모니터링 표본에서 집계",
    "Train": "학습", "Validation": "검증", "Epoch / training stage": "Epoch 또는 학습 단계",
    "Simplified project pipeline. Boxes denote implemented stages rather than parameter counts.": "프로젝트에서 실행한 주요 단계만 표시했습니다.",
    "Hardware export and retry checkpoints retain the same architecture unless the input or decision path changes.": "내보내기와 체크포인트 재시도는 입력이나 판정 경로가 달라질 때만 구조도에서 구분합니다.",
    "Related comparison versions": "비교를 위해 만든 파생 버전",
    "These variants share stages with the corresponding model diagrams.": "앞선 모델의 단계 중 변경된 부분을 중심으로 표시했습니다.",
    "Inference": "추론", "Detail": "내부 구조", "Training": "학습", "Text path": "텍스트 경로", "Training labels": "학습용 라벨", "Input paths": "입력 경로",
    "Frame decision": "프레임 판정", "Camera-equipped vs ordinary": "카메라 안경과 일반 안경", "(or defer if geometry is missing)": "(영역이 없으면 보류)",
    "YOLOE glasses box": "YOLOE 안경 박스", "Estimated eye geometry": "박스로 눈 위치 추정",
    "YuNet face landmarks": "YuNet 얼굴 기준점", "Estimated glasses geometry": "안경 영역 추정",
    "Glasses crop": "안경 영역 자르기", "Inverted residual blocks": "역잔차 블록", "Lightweight CNN": "경량 CNN",
    "Classification head": "분류 헤드", "Pooled features → two scores": "특징 집계 후 두 점수",
    "Inverted residual": "역잔차 블록", "Pointwise expansion": "1×1 합성곱으로 채널 확장", "Depthwise convolution": "깊이별 합성곱", "Spatial filtering": "공간 정보 추출",
    "Projection + pooling": "투영과 풀링", "Channel features": "채널 특징", "Classifier": "분류기", "Two logits": "두 클래스 로짓",
    "Wide glasses crop": "넓은 안경 영역", "2× ROI → 320 × 320": "영역을 2배 넓혀 320 × 320", "Pixel mask": "패딩 픽셀 마스크",
    "ResNet-50 + encoder": "ResNet-50과 인코더", "CNN feature grid": "CNN 특징 격자", "Transformer encoder": "트랜스포머 인코더",
    "Transformer decoder": "트랜스포머 디코더", "Object queries → box": "객체 쿼리에서 박스 생성", "and three-way scores": "세 클래스 점수 출력",
    "CNN features": "CNN 특징", "Spatial grid and position": "특징 격자와 위치 정보", "Encoder self-attention": "인코더 자기 어텐션", "Context across image tokens": "이미지 토큰 간 정보 결합",
    "Decoder cross-attention": "디코더 교차 어텐션", "Queries reference the grid": "쿼리가 특징 격자를 참조", "Selected query": "선택된 객체 쿼리", "Two-class camera score": "두 클래스의 카메라 점수",
    "Global + 3 local crops": "전체 안경과 세 부위", "224 × 224 global": "전체 안경 224 × 224", "112 × 112 per local crop": "부위마다 112 × 112",
    "Frozen DINOv2-S": "고정한 DINOv2-S", "ViT-S/14 shared across crops": "모든 입력에 ViT-S/14 공유", "Patch tokens": "패치 토큰",
    "PartMIL max head": "PartMIL 최대값 헤드", "Projection → cosine prototypes": "투영 후 원형과 코사인 유사도", "Local maxima · global fallback": "부위 최대값 · 실패 시 전체 안경",
    "Patch embedding": "패치 임베딩", "14 × 14 patch tokens": "14 × 14 픽셀 크기의 패치", "ViT encoder block": "ViT 인코더 블록", "Attention → residual": "어텐션과 잔차 연결", "MLP → residual": "MLP와 잔차 연결",
    "Region prototypes": "부위의 클래스 원형", "128-D projection · cosine": "128차원 투영 · 코사인 유사도",
    "Score aggregation": "점수 결합", "Per-class maximum": "클래스마다 최대값", "Global fallback": "필요할 때 전체 안경 사용",
    "Crop jitter + motion blur": "자르는 위치 흔들기와 블러", "Training views only": "학습에만 적용", "Base training views": "기본 학습 입력", "No added motion augmentation": "추가 흔들림 증강 없음",
    "Validation selection": "검증에서 선택", "Fixed checkpoint": "체크포인트를 고정",
    "Full frame": "전체 화면", "Centered 256 × 256": "중앙을 256 × 256으로 자름", "YOLOE + crop": "YOLOE로 영역 추출", "Best glasses box": "최고 점수 안경 박스", "Whole-frame fallback": "박스가 없으면 전체 화면",
    "Image encoder · 256 input": "이미지 인코더 · 256 입력", "Image encoder · 224 input": "이미지 인코더 · 224 입력",
    "Cosine similarity": "코사인 유사도", "Compare with the two": "두 클래스의", "class text embeddings": "텍스트 특징과 비교",
    "Two class prompts": "두 클래스 프롬프트", "Ordinary / camera glasses": "일반 안경 / 카메라 안경", "Text encoder": "텍스트 인코더", "Fixed text features": "텍스트 특징 고정",
    "Shared embedding space": "공유 특징 공간", "Similarity scores": "유사도 점수",
    "Zero-shot": "제로샷", "No project fine-tuning": "프로젝트 데이터로 재학습 없음",
    "Fine-tuned image encoder": "미세 조정한 이미지 인코더", "Original team weights": "대필의 기존 가중치", "Project training split": "프로젝트 학습 분할",
    "Vision inputs": "영상 모델 입력", "Whole image": "전체 이미지", "Decision": "판정", "Class score and temporal vote": "클래스 점수와 프레임 투표",
    "640 × 640 letterbox": "비율을 유지해 640 × 640", "YOLO11n backbone": "YOLO11n 특징 추출", "Convolution and downsampling": "합성곱과 다운샘플링",
    "Feature pyramid + head": "멀티스케일 특징과 헤드", "Multiscale boxes + two classes": "여러 크기의 박스와 두 클래스",
    "Best detection": "최고 점수 검출", "Box + camera score": "안경 박스와 카메라 점수", "Fine-tuning": "미세 조정", "Synthetic images and": "합성 이미지와", "glasses boxes": "안경 박스",
    "Checkpoint": "체크포인트", "Validation detection fitness": "검증 검출 점수", "Temporal vote on frame scores": "프레임 점수의 다수결",
    "Clean glasses crop": "안경 영역 이미지", "Same pixels for both models": "수정본은 두 모델에 같은 픽셀",
    "Two independent proposals": "두 검출기가 따로 제안", "Agreement and filters": "합의와 후보 필터", "CLIP and geometry checks": "CLIP과 위치 및 모양 검사",
    "Part annotations": "부품 라벨", "Camera opening and LED": "촬영용 개구부와 표시등", "share one class": "한 클래스에 포함",
    "YuNet glasses crop": "YuNet의 안경 영역", "Pad and resize to 416": "주변을 포함해 416으로 입력",
    "One part class": "하나의 부품 클래스", "Top part confidence": "최고 부품 점수", "Used as supporting evidence": "분류의 보조 근거로 사용",
    "YuNet geometry": "YuNet 기준점", "Global glasses ROI and": "전체 안경 영역과", "three local windows": "세 부위에 해당하는 영역",
    "Shared MobileNet": "공유 MobileNet", "Global + local features": "전체와 국소 특징", "Feature projection": "특징 투영", "128-D representations": "128차원 특징",
    "Quality-aware gate": "품질을 반영한 결합", "Combine valid local features": "유효한 부위 특징만 결합",
    "Global features": "전체 안경 특징", "Always available when ROI exists": "안경 영역이 있으면 사용", "Local + quality": "부위 특징과 품질", "Invalid regions excluded": "유효하지 않은 부위를 제외", "Two frame scores": "프레임의 두 클래스 점수",
    "Using part evidence with a base classifier": "기본 모델에 부품 근거 추가", "Parallel evidence from the same frame": "같은 프레임에서 두 경로를 병렬로 실행",
    "Base classifier": "기본 분류기", "Camera-glasses score": "카메라 안경 점수", "L1 part detector": "L1 부품 검출기",
    "Part confidence": "부품 점수", "Validation thresholds": "검증에서 정한 문턱", "Chosen before final test": "최종 시험 전에 확정",
    "One frame vote": "프레임 판정", "Either / both threshold tests": "하나 또는 둘 다 문턱 이상",
    "Threshold shift": "부품 근거로 문턱 조정", "Low if part evidence is strong": "부품 근거가 강할 때 낮춤", "Temporal vote": "시간에 따른 투표", "7 positive frames out of 10": "10장 중 양성 7장",
    "DINOv2 pooling and geometry variants": "DINOv2의 풀링과 입력 영역 변형", "Shared features": "공유 특징",
    "Glasses windows": "안경 영역", "Anatomical / uniform / random": "안경 부위 / 균등 / 무작위",
    "Frozen ViT-S/14": "고정한 ViT-S/14", "Global and local token features": "전체와 부위의 토큰 특징",
    "Pooling": "특징 집계", "Max prototypes / mean / top-k": "원형 최대값 / 평균 / 상위 k개",
    "Comparison": "비교", "Maximum local similarity": "부위 유사도의 최대값",
    "Mean linear": "평균 특징 선형 분류", "Linear head on averaged tokens": "토큰 평균을 선형 헤드로 분류",
    "Top-k pooling": "상위 k개 점수", "Average strongest scores": "가장 큰 점수들의 평균",
    "DETR input-area alternatives": "DETR에서 입력 영역을 바꾼 실험", "Input alternatives": "입력 대안",
    "Whole portrait": "사진 전체", "Glasses ROI": "안경 영역", "Narrow glasses crop": "안경 주변을 좁게 자름", "Wide ROI": "넓은 안경 영역", "2× glasses crop": "안경 영역을 두 배 넓힘",
    "Common model": "공통 모델", "Letterbox": "비율 유지와 여백", "320 × 320 and pixel mask": "320 × 320과 픽셀 마스크",
    "Encoder / decoder / queries": "인코더와 디코더 및 쿼리", "Object selection": "객체 쿼리 선택", "Box and camera-glasses score": "박스와 카메라 안경 점수",
    "Controls for the global and local model": "전체 안경과 부위를 결합한 모델의 대조", "Matched controls": "같은 구조에서 비교",
    "Matched global": "전체 안경만 사용", "Shared global backbone only": "공유 특징 추출기", "Parts mean": "부위를 평균", "Equal local combination": "부위마다 같은 비중", "Parts gate": "품질을 반영한 결합", "Quality-dependent combination": "품질에 따라 부위 비중을 변경",
    "Local handling": "국소 입력 처리", "Local patches": "세 부위", "Left / bridge / right": "왼쪽 / 눈 사이 / 오른쪽", "Validity mask": "유효성 마스크", "Exclude missing parts": "보이지 않는 부위를 제외", "Return global path": "전체 안경 경로를 사용",
    "Compression and deployment variants": "경량화와 배포 변형", "Original ONNX": "원래 ONNX", "Floating-point parameters": "부동소수점 가중치", "Dynamic UINT8": "동적 UINT8 양자화", "Selected constant-weight MatMul": "상수 가중치 MatMul 중심",
    "Nano runtime": "Nano 실행", "Post-export score parity checked": "변환 전후 점수를 비교", "YOLOE variant": "YOLOE 변형", "Original YOLOE": "원래 YOLOE", "Boxes and mask coefficients": "박스와 마스크 계수", "Box-only export": "박스만 내보내기", "Remove the mask branch": "마스크 경로 제거", "Uses the same image classifier": "같은 이미지 분류기 사용",
    "Teacher and student alternatives": "교사와 경량 학생을 비교한 실험", "Training comparisons": "학습 조건 비교", "ImageNet CNN": "ImageNet CNN", "Frozen / fine-tuned with augmentation": "고정 또는 증강하며 미세 조정",
    "Frozen DINOv2 teacher": "고정한 DINOv2 교사", "Train PartMIL on its features": "교사 특징으로 PartMIL 학습",
    "Distilled student": "증류한 학생", "Transfer features, then freeze": "표현을 옮긴 뒤 특징 추출기를 고정",
    "Classifier phase": "분류기 학습", "Shared views": "같은 안경 영역들", "Global + three local crops": "전체 안경과 세 부위", "Prototype head": "원형 기반 헤드", "PartMIL class scores": "PartMIL 클래스 점수",
    "Independent branches": "서로 독립적인 추론 경로", "Shared frame": "같은 프레임", "Both branches get the same image": "두 경로에 같은 프레임 전달",
    "Inputs": "입력", "Output": "출력", "Flow arrow": "연결 화살표",
    "OR / AND / threshold shift": "OR / AND / 문턱 조정",
}


def tr(value):
    return "\n".join(KO.get(line, line) for line in value.split("\n")) if LOCALE == "ko" else value


def model_name(key):
    return (KO_NAMES if LOCALE == "ko" else NAMES).get(key, "")



def read(path):
    return json.loads(path.read_text())


def export(fig, folder, name, vector=True):
    fig.savefig(folder / f"{name}.png", dpi=180, facecolor="white")
    if vector:
        fig.savefig(folder / f"{name}.svg", facecolor="white")


def banner(fig, title, sub):
    fig.text(.07, .946, tr(title), color=INK, weight="bold", size=22)
    fig.text(.072, .895, tr(sub), color="#465d73", size=11)


def format_axis(ax, xlabel):
    ax.set_xlabel(tr(xlabel), labelpad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT)
    ax.spines["bottom"].set_color("#b4c4d1")


def model_id(name):
    return name.split("-")[0]


def read_records():
    common = read(ROOT / "experiments/model_comparison_plan/results/common-standard-20261204.json")["models"]
    real = read(DATA / "approved-model-variants-20261205.json")
    additional = read(DATA / "additional-evaluation-20261205.json")
    gate = additional["synthetic_and_real"]["parts-gate"]
    test = {key: model["synthetic_test"]["macro_f1"] for key, model in common.items() if model["synthetic_test"]}
    test.update(
        M0=additional["synthetic_and_real"]["M0"]["synthetic_test"]["macro_f1"],
        L1=.9893,
        PartsGate=gate["synthetic_test"]["macro_f1"],
    )
    truth = {"P1":gate["real"]["matrix"][1][1], "N0":gate["real"]["matrix"][0][1],
             "N1":gate["nano_ordinary"]["matrix"][0][1]}
    real["PartsGate"] = {"frame_counts":{k:dict(positive=v, n=n)
                                    for (k,v), n in zip(truth.items(),(45,105,998))}}
    fusion = read(ROOT / "experiments/seedance_part_evaluation/results/summary.json")
    clip_metrics = [v for v in fusion["metrics"] if v["unit"]=="clip" and v["domain"]=="all"]
    clip_metrics.extend(v for v in additional["additional_seedance_metrics"]
                        if v["unit"]=="clip" and v["domain"]=="all")
    clip = {(model_id(v["model"]),v["condition"],v["rule"]):v for v in clip_metrics}
    paired = {
        (key,condition):clip[(key,condition,"part_only" if key=="L1" else "base")]
        for key in NAMES for condition in ("original","nano_spatial_proxy")
        if (key,condition,"part_only" if key=="L1" else "base") in clip
    }
    for r in additional["parts_gate_seedance"]:
        if r["domain"]=="all" and r["rule"]=="vote":
            paired["PartsGate",r["condition"]]=r
    return test,real,clip,paired,common


def figure_results(folder):
    test,real,clip,paired,common = read_records()
    fig = plt.figure(figsize=(13, 9))
    banner(fig,"Synthetic image benchmark","Fixed test set  |  1,500 images. L1 has 1,498 scored images. Original team model is diagnostic (*).")
    ax = fig.add_axes((.30,.12,.63,.72))
    order=sorted(test,key=test.get)
    for y,key in enumerate(order):
        color=AMBER if key=="M0" else TEAL if key in ("L1","PartsGate") else BLUE
        ax.hlines(y,0,test[key],color=LIGHT,lw=2)
        ax.scatter(test[key],y,s=44,color=color,zorder=3)
        ax.text(1.014,y,f"{test[key]:.3f}",va="center",size=9,color=INK)
    ax.set(yticks=range(len(order)),yticklabels=[f"{k}  {model_name(k)}"+(" *" if k=="M0" else "") for k in order],
           xlim=(0,1.085),xticks=np.arange(0,1.01,.2))
    format_axis(ax,"Macro-F1")
    fig.text(.07,.035,tr("* Training overlap for the original team model was not verified. Scores are shown on a zero-based axis."),size=10,color=INK)
    export(fig,folder,"01-synthetic-image-test")
    plt.close(fig)

    fig = plt.figure(figsize=(14,9))
    banner(fig,"Real camera footage","Frame-level results at a fixed threshold of 0.5  |  Approved sources only")
    order=list(real)
    layout=[(.29,.26,"Camera glasses","Recall (%)",45,TEAL),
            (.56,.15,"Ordinary glasses","False positives (%)",105,BLUE),
            (.75,.19,"Nano ordinary glasses","False positives (%)",998,AMBER)]
    for i,(x,w,title,xlabel,n,color) in enumerate(layout):
        ax=fig.add_axes((x,.12,w,.71))
        k=("P1","N0","N1")[i]
        heights=[100*real[key]["frame_counts"][k]["positive"]/n for key in order]
        ax.barh(range(len(order)),heights,color=color,height=.6)
        ax.set_title(f"{tr(title)}  ·  n={n}",fontsize=12,weight="bold",pad=13)
        ax.set(xlim=(0,104),yticks=range(len(order)),ylim=(len(order)-.4,-.6))
        ax.set_yticklabels([f"{key}  {model_name(key)}" for key in order] if i==0 else [])
        format_axis(ax,xlabel)
    fig.text(.07,.035,tr("Frames within a clip are correlated. The Nano set shown here contains only ordinary glasses."),size=10,color=INK)
    export(fig,folder,"02-direct-footage")
    plt.close(fig)

    fig=plt.figure(figsize=(12.5,6.6))
    banner(fig,"Seedance videos before and after spatial matching","Same 40 videos and time windows. Each condition uses ten frames and a 7-of-10 vote.")
    ax=fig.add_axes((.29,.15,.64,.65))
    original,spatial="original","nano_spatial_proxy"
    order=[k for k in NAMES if (k, original) in paired]
    for i,key in enumerate(order):
        x0=paired[key,original]["macro_f1"]
        x1=paired[key,spatial]["macro_f1"]
        ax.hlines(i,min(x0,x1),max(x0,x1),color="#a4b5c2",lw=2)
        ax.scatter(x0,i,color=BLUE,s=55,zorder=3,label=tr("Seedance original") if i==0 else None)
        ax.scatter(x1,i,color=TEAL,marker="D",s=50,zorder=3,label=tr("Nano spatial proxy") if i==0 else None)
    ax.set(xlim=(0,1.04),yticks=range(len(order)),yticklabels=[f"{k}  {model_name(k)}" for k in order])
    ax.invert_yaxis()
    format_axis(ax,"Video Macro-F1")
    ax.legend(loc="upper left",frameon=False,fontsize=10)
    fig.text(.07,.035,tr("The proxy matches face scale and position. Real sensor noise and blur were not added."),size=10,color=INK)
    export(fig,folder,"03-seedance-before-after")
    plt.close(fig)

    fig=plt.figure(figsize=(14,7.4))
    banner(fig,"Adding part evidence changes recall and false alarms","Seedance Nano spatial proxy  |  20 camera-glasses and 20 ordinary-glasses videos")
    order=[k for k in NAMES if (k,spatial,"fixed_tau") in clip]
    for part, label in ((1,"Camera-glasses videos found"),(0,"Ordinary-glasses false alarms")):
        left=.25 if part else .66
        ax=fig.add_axes((left,.15,.27,.64))
        for i,key in enumerate(order):
            a=clip[key,spatial,"fixed_tau"]["confusion_matrix"][part][1]
            b=clip[key,spatial,"shift"]["confusion_matrix"][part][1]
            ax.plot([a,b],[i,i],color="#afbdcb",lw=2)
            ax.scatter(a,i,facecolor="white",edgecolor=BLUE,s=58,lw=1.7,
                       label=tr("Base only, fixed threshold") if i==0 else None,zorder=3)
            ax.scatter(b,i,marker="x",color=TEAL,s=55,lw=2,
                       label=tr("Threshold adjusted by L1") if i==0 else None,zorder=4)
        ax.set(yticks=range(len(order)),yticklabels=[f"{key}  {model_name(key)}" for key in order] if part else [],
               ylim=(len(order)-.4,-.6),xlim=(-.5,20.5),xticks=range(0,21,4),title=tr(label))
        format_axis(ax,"Videos out of 20")
        if part:ax.legend(loc="lower right",frameon=False,fontsize=9)
    fig.text(.07,.04,tr("Thresholds were selected using synthetic validation and an independent Nano ordinary-glasses calibration recording."),size=10,color=INK)
    export(fig,folder,"04-part-evidence-tradeoff")
    plt.close(fig)

    fig=plt.figure(figsize=(13,7.2))
    banner(fig,"Jetson Nano processing budget","CPU pipeline benchmark using recorded frames  |  Target 5 frames/s")
    old={key:r["nano"]["throughput_fps"] for key,r in common.items() if r["nano"]["state"]=="completed"}
    recent=read(DATA / "nano-part-timings-20261205.json")["models"]
    result=old.copy()
    measured={}
    for key,value in recent.items():
        mid=model_id(key).replace("M4r4","M4")
        shown=mid+" + L1" if "+L1" in key else mid
        result[shown] = measured[shown] = value["throughput_fps"]
    order=sorted(result,key=result.get,reverse=True)
    ax=fig.add_axes((.34,.14,.60,.67))
    for i,key in enumerate(order):
        val=result[key]
        ax.barh(i,val,color=TEAL if key in measured else BLUE,height=.62)
        ax.text(val+.15,i,f"{val:.2f}",va="center",color=INK,fontsize=10)
    ax.axvline(5,color=AMBER,ls="--",lw=1.8)
    ax.set(yticks=range(len(order)),yticklabels=[f"{k}  {model_name(k)}" for k in order],
           ylim=(len(order)-.4,-.6),xlim=(0,15))
    format_axis(ax,"Processed frames per second")
    fig.text(.07,.04,tr("Teal = 05 Dec support benchmark. Blue = 04 Dec comparison. Capture and display are outside this measurement."),size=10,color=INK)
    export(fig,folder,"05-nano-throughput")
    plt.close(fig)


def learning_curves(folder):
    sources = read(DATA / "training-sources.json")
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    banner(fig,"Learning curves for representative models",
           "Epoch logs are shown separately. YOLO11n train metrics use a monitoring subset.")
    fig.subplots_adjust(left=.10,right=.94,bottom=.12,top=.83,wspace=.23,hspace=.56)
    for ax, (name, source) in zip(axes.flat,sources.items()):
        records=[json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines()]
        for split,label,color in (("train","Train",TEAL),("validation","Validation",BLUE)):
            rows=[r for r in records if r["split"]==split and r.get("epoch") is not None]
            if rows:
                ax.plot([r["epoch"] for r in rows],[r["macro_f1"] for r in rows],
                        color=color,marker="o",markersize=2.7,linewidth=1.6,label=tr(label))
        selection=source["selected_epoch"]
        ax.axvline(selection,color=AMBER,ls="--",lw=1.5)
        ax.set_title(model_name(model_id(name)),loc="left",fontsize=13,weight="bold",pad=9)
        ax.set_ylabel("Macro-F1",size=10)
        ax.set_ylim(0,1.03)
        ax.legend(loc="lower right",frameon=False,fontsize=9)
        format_axis(ax,"Epoch / training stage")
    export(fig,folder,"06-representative-learning-curves")
    plt.close(fig)


def draw_box(axis, x, y, w, h, node, color_index, title_size=13.4):
    colors=[("#e6eefc","#365e9b"),("#e2f2ee","#17766d"),("#fff0db","#9b5a21"),("#e8edf1","#52677a")]
    fill,line=colors[color_index % len(colors)]
    label,subtext=node
    name=tr(label)
    axis.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.01,rounding_size=.014",
                                 facecolor=fill,edgecolor=line,linewidth=1.2))
    axis.text(x+w/2,y+.73*h,name,ha="center",va="center",size=min(title_size,340/max(len(name),1)),
              weight="bold",color=INK)
    axis.text(x+w/2,y+.34*h,tr(subtext),ha="center",va="center",size=10,color=line,linespacing=1.25)


def save_components(folder, rows, manifest):
    for heading,nodes in rows:
        entries=[]
        for i,node in enumerate(nodes):
            label,desc=node
            slug=re.sub(r"[^a-z0-9]+","-",label.lower()).strip("-")
            token=hashlib.sha256(repr((node,i)).encode()).hexdigest()[:8]
            filename=f"{slug}-{token}.svg"
            path=folder / filename
            if not path.exists():
                fig=plt.figure(figsize=(3.6,1.15))
                axis=fig.add_axes((0,0,1,1))
                axis.set(xlim=(0,1),ylim=(0,1))
                axis.axis("off")
                draw_box(axis,.03,.08,.94,.84,node,i)
                fig.savefig(path,transparent=True)
                plt.close(fig)
            entries.append(dict(file=filename,label=tr(label),description=tr(desc)))
        manifest.append(dict(row=tr(heading),blocks=entries))


def arrow(axis, start, end):
    axis.annotate("",end,start,arrowprops=dict(arrowstyle="-|>",color="#4d687f",lw=1.3))


def render_diagram(key,title,rows,sub,footer):
    fig = plt.figure(figsize=(13.33,7.5))
    banner(fig,f"{model_name(key) or tr(title)}   [{key}]",sub)
    axis=fig.add_axes((.065,.15,.87,.70))
    axis.set(xlim=(0,1),ylim=(0,1))
    axis.axis("off")
    if key=="L1-FUSION":
        shared=rows[0][1][0]
        base,part=rows[1][1]
        fusion,vote=rows[2][1]
        draw_box(axis,.37,.78,.26,.15,shared,0)
        draw_box(axis,.10,.48,.27,.17,base,0)
        draw_box(axis,.63,.48,.27,.17,part,1)
        draw_box(axis,.35,.21,.30,.16,fusion,2)
        draw_box(axis,.35,.015,.30,.12,vote,3)
        arrow(axis,(.43,.77),(.235,.66))
        arrow(axis,(.57,.77),(.765,.66))
        arrow(axis,(.235,.47),(.43,.38))
        arrow(axis,(.765,.47),(.57,.38))
        arrow(axis,(.50,.20),(.50,.142))
    else:
        alternatives={"Input alternatives", "Matched controls", "Training comparisons", "Comparison"}
        for i,(heading,nodes) in enumerate(rows):
            y=.84-i*(.62/max(1,len(rows)-1)) if len(rows)>1 else .60
            width=.20 if len(nodes)==4 else .26
            xs=np.linspace(.01,.99-width,len(nodes))
            axis.text(.01,y+.077,tr(heading),va="bottom",size=11,weight="bold",color=INK)
            for j,(x,node) in enumerate(zip(xs,nodes)):
                draw_box(axis,x,y-.131,width,.175,node,j)
                if j+1<len(nodes) and heading not in alternatives:
                    arrow(axis,(x+width+.006,y-.045),(xs[j+1]-.006,y-.045))
    fig.text(.072,.04,tr(footer),color="#465d73",size=10.5)
    return fig


def architecture(key):
    output=("Frame decision","Camera-equipped vs ordinary\n(or defer if geometry is missing)")
    if key in ["M1","M2","M3",*VARIANTS]:
        family=FAMILIES[int(key[-1])-1]
        augmentation=key in {"A1","A2","A3","C1","C2","C3"}
        yolo=key[0] in "YC"
        detector=("YOLOE glasses box","Estimated eye geometry") if yolo else ("YuNet face landmarks","Estimated glasses geometry")
        if family=="MobileNet":
            crop=("Glasses crop","224 × 224")
            backbone=("MobileNetV3-Small","Inverted residual blocks\nLightweight CNN")
            head=("Classification head","Pooled features → two scores")
            details=[("Inverted residual","Pointwise expansion"),("Depthwise convolution","Spatial filtering"),("Projection + pooling","Channel features"),("Classifier","Two logits")]
        elif family=="DETR":
            crop=("Wide glasses crop","2× ROI → 320 × 320\nPixel mask")
            backbone=("ResNet-50 + encoder","CNN feature grid\nTransformer encoder")
            head=("Transformer decoder","Object queries → box\nand three-way scores")
            details=[("CNN features","Spatial grid and position"),("Encoder self-attention","Context across image tokens"),
                     ("Decoder cross-attention","Queries reference the grid"),("Selected query","Two-class camera score")]
        else:
            crop=("Global + 3 local crops","224 × 224 global\n112 × 112 per local crop")
            backbone=("Frozen DINOv2-S","ViT-S/14 shared across crops\nPatch tokens")
            head=("PartMIL max head","Projection → cosine prototypes\nLocal maxima · global fallback")
            details=[("Patch embedding","14 × 14 patch tokens"),("ViT encoder block","Attention → residual\nMLP → residual"),
                     ("Region prototypes","128-D projection · cosine"),("Score aggregation","Per-class maximum\nGlobal fallback")]
        regime=("Crop jitter + motion blur", "Training views only") if augmentation else ("Base training views","No added motion augmentation")
        return [("Inference", [detector,crop,backbone,head]),("Detail",details),("Training", [regime,("Validation selection","Fixed checkpoint"),output])]
    if key in {"M0","M0r","M5","M6","M6z"}:
        full=key=="M5"
        mobile=key in {"M0","M0r","M5"}
        crop=("Full frame","Centered 256 × 256") if full else ("YOLOE + crop","Best glasses box\nWhole-frame fallback")
        encoder=("MobileCLIP-S0","Image encoder · 256 input") if mobile else ("CLIP ViT-B/32","Image encoder · 224 input")
        regime=("Zero-shot","No project fine-tuning") if key=="M6z" else ("Fine-tuned image encoder","Original team weights" if key=="M0" else "Project training split")
        return [("Inference",[crop,encoder,("Cosine similarity","Compare with the two\nclass text embeddings"),output]),
                ("Text path",[("Two class prompts","Ordinary / camera glasses"),("Text encoder","Fixed text features"),("Shared embedding space","Similarity scores")]),
                ("Training", [regime,("Vision inputs","Whole image" if full else "Glasses crop"),("Decision","Class score and temporal vote")])]
    if key=="M4":
        return [("Inference",[("Full frame","640 × 640 letterbox"),("YOLO11n backbone","Convolution and downsampling"),
                 ("Feature pyramid + head","Multiscale boxes + two classes"),("Best detection","Box + camera score")]),
                ("Training",[("Fine-tuning","Synthetic images and\nglasses boxes"),("Checkpoint","Validation detection fitness"),("Decision","Temporal vote on frame scores")])]
    if key=="L1":
        return [("Training labels",[("Clean glasses crop","Same pixels for both models"),("OWLv2 + Grounding DINO","Two independent proposals"),
                 ("Agreement and filters","CLIP and geometry checks"),("Part annotations","Camera opening and LED\nshare one class")]),
                ("Inference",[("YuNet glasses crop","Pad and resize to 416"),("YOLO11n","One part class"),("Top part confidence","Used as supporting evidence")])]
    return [("Input paths",[("YuNet geometry","Global glasses ROI and\nthree local windows"),("Shared MobileNet","Global + local features"),
             ("Feature projection","128-D representations"),("Quality-aware gate","Combine valid local features")]),
            ("Decision",[("Global features","Always available when ROI exists"),("Local + quality","Invalid regions excluded"),("Classifier","Two frame scores")])]


def render_atlas(folder):
    architectures=folder/"architectures"
    architectures.mkdir(exist_ok=True)
    components=folder/"components"
    components.mkdir(exist_ok=True)
    manifest={}
    shape=plt.figure(figsize=(1.65,.48))
    axis=shape.add_axes((0,0,1,1));axis.axis("off")
    arrow(axis,(.08,.5),(.94,.5))
    shape.savefig(components/"flow-arrow.svg",transparent=True)
    plt.close(shape)
    with PdfPages(folder/"model-architecture-atlas.pdf") as pdf:
        for key,title in NAMES.items():
            sub="Simplified project pipeline. Boxes denote implemented stages rather than parameter counts."
            rows=architecture(key)
            manifest[key]=[]
            save_components(components,rows,manifest[key])
            fig=render_diagram(key,title,rows,sub,"Hardware export and retry checkpoints retain the same architecture unless the input or decision path changes.")
            export(fig,architectures,key.lower())
            pdf.savefig(fig)
            plt.close(fig)
        variants=[
            ("L1-FUSION","Using part evidence with a base classifier",[
                ("Inputs",[("Shared frame","Both branches get the same image")]),
                ("Independent branches",[("Base classifier","Camera-glasses score"),("L1 part detector","Part confidence")]),
                ("Output",[("OR / AND / threshold shift","Validation thresholds"),("Temporal vote","7 positive frames out of 10")])]),
            ("DINO-POOL","DINOv2 pooling and geometry variants",[
                ("Shared features",[("Glasses windows","Anatomical / uniform / random"),("Frozen ViT-S/14","Global and local token features"),("Pooling","Max prototypes / mean / top-k")]),
                ("Comparison",[("PartMIL","Maximum local similarity"),("Mean linear","Linear head on averaged tokens"),("Top-k pooling","Average strongest scores")])]),
            ("DETR-ROI","DETR input-area alternatives",[
                ("Input alternatives",[("Full frame","Whole portrait"),("Glasses ROI","Narrow glasses crop"),("Wide ROI","2× glasses crop")]),
                ("Common model",[("Letterbox","320 × 320 and pixel mask"),("DETR ResNet-50","Encoder / decoder / queries"),("Object selection","Box and camera-glasses score")])]),
            ("LOCAL-ABLATION","Controls for the global and local model",[
                ("Matched controls",[("Matched global","Shared global backbone only"),("Parts mean","Equal local combination"),("Parts gate","Quality-dependent combination")]),
                ("Local handling",[("Local patches","Left / bridge / right"),("Validity mask","Exclude missing parts"),("Global fallback","Return global path")])]),
            ("DISTILL","Teacher and student alternatives",[
                ("Training comparisons",[("ImageNet CNN","Frozen / fine-tuned with augmentation"),
                    ("Frozen DINOv2 teacher","Train PartMIL on its features"),("Distilled student","Transfer features, then freeze")]),
                ("Classifier phase",[("Shared views","Global + three local crops"),("Prototype head","PartMIL class scores"),("Frame decision","Camera-equipped vs ordinary")])]),
            ("EDGE","Compression and deployment variants",[
                ("DINOv2 / DETR",[("Original ONNX","Floating-point parameters"),("Dynamic UINT8","Selected constant-weight MatMul"),("Nano runtime","Post-export score parity checked")]),
                ("YOLOE variant",[("Original YOLOE","Boxes and mask coefficients"),("Box-only export","Remove the mask branch"),("MobileCLIP","Uses the same image classifier")])]),
        ]
        for key,title,rows in variants:
            manifest[key]=[]
            save_components(components,rows,manifest[key])
            fig=render_diagram(key,title,rows,"Related comparison versions","These variants share stages with the corresponding model diagrams.")
            export(fig,architectures,key.lower())
            pdf.savefig(fig)
            plt.close(fig)

    (components/"index.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--language",choices=("en","ko","both"),default="both")
    parser.add_argument("--korean-font",type=Path,default=Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.unicode_minus":False,
                         "svg.fonttype":"path","pdf.fonttype":42})
    global LOCALE
    for LOCALE in (("en","ko") if args.language=="both" else (args.language,)):
        font = "DejaVu Sans"
        if LOCALE=="ko":
            fontManager.addfont(args.korean_font)
            font = FontProperties(fname=args.korean_font).get_name()
        plt.rcParams["font.family"] = font
        folder = args.out / LOCALE
        folder.mkdir(exist_ok=True)
        figure_results(folder)
        learning_curves(folder)
        render_atlas(folder)


if __name__=="__main__":
    main()
