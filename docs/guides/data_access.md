# 학습과 평가에 쓰인 자료 받기

| 순서 | 자료 | 받는 곳 |
| --- | --- | --- |
| 1 | 합성 이미지 10,000장 | [Hugging Face 데이터셋](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127) |
| 2 | 팀이 직접 촬영한 평가 클립 10편 | [Drive에서 클립 받기](https://drive.google.com/drive/folders/1Plj9lPceN05GQtlEDTI7om83HBwg1v-E) |
| 3 | Seedance 평가 영상 40편 | [Drive에서 영상 받기](https://drive.google.com/drive/folders/1q3ZXEfJEQK9D4wWr_JgepBigA4ovgnru) |

영상은 [제한된 Drive 폴더](https://drive.google.com/drive/folders/1d_GpbCzyAy0AxzkmavF0k-C9vWgIUvZv)에 보관한다. 팀 Google 계정으로 열고 권한이 없으면 해당 화면에서 액세스를 요청한다. 사용 범위는 프로젝트의 연구 평가다.

## 1. 합성 이미지

Hugging Face에 로그인하고 데이터 사용 조건에 동의한다. 실험이 사용한 버전은 `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`다. 학습에 7,000장, 검증에 1,500장, 테스트에 1,500장을 사용했다. [고정 버전의 파일 목록](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127/tree/0d8cef1decdbd80bcce5aacd6f36a093c71af3cc) · [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)

```bash
hf auth login
hf download KTH03/camera-glasses-research-20261127 --repo-type dataset \
  --revision 0d8cef1decdbd80bcce5aacd6f36a093c71af3cc \
  --local-dir data-local/hf-20261127
```

## 2. 직접 촬영한 영상

카메라 안경 3편과 일반 안경 7편이다. 각 파일은 원본에서 잘라낸 3초 구간이다. [클립 목록](../../data_manifests/video/direct_recording_clips_20261203.csv)에 시작 시각과 정답 및 두 파일의 SHA-256을 적었다. 기존 기록의 `clip-11`은 사용 허가가 확인되지 않아 이 목록에서 제외했다. [승인 기준](../research/authorized_video_sources.md) · [10편 재생 결과](../presentation/data/approved-real-replay.json)

## 3. Seedance 평가 영상

카메라 안경 20편과 일반 안경 20편이다. 팀이 학습 제품으로 지정한 영상은 32편이며 OOD로 지정한 영상은 8편이다. 모델별 학습 목록에서 OOD 제품이 빠졌는지에 대한 검증 상태는 실험 문서에 적었다. [실험 설정과 재현 방법](../../experiments/video_quality_evaluation/README.md)

Drive에는 영상이 `v01.mp4`부터 `v40.mp4`까지 있다. 파일명과 SHA-256을 [체크섬 목록](../../experiments/video_quality_evaluation/seedance-40.sha256)과 대조할 수 있다. 기존 평가 코드의 `--clips`에는 [클립 목록](../../experiments/video_quality_evaluation/clip-manifest.json)의 `source_index`에 맞춰 이름을 붙인 복사본을 넘긴다. 예를 들어 `v01.mp4`의 복사본 이름은 `0.mp4`다.

## Nano에서 수집한 참고 프레임

12월 3일 N1은 일반 안경에서 발생하는 오탐을 별도로 확인한 998장이다. [Drive에서 N1 받기](https://drive.google.com/drive/folders/1ccZcStt8j4I-PEZWybDqgETDRwQPdN5g) · [N1 프레임 목록](../../data_manifests/video/nano_live_ordinary_20261203.json)

12월 4일 NV는 임계값을 정하는 데 쓴 검증용 1,000장이다. Seedance 실험은 NV의 일부를 뽑아 안경이 화면에서 차지하는 크기를 맞췄다. [Drive에서 NV 받기](https://drive.google.com/drive/folders/1m6KzRILAseMTeH0sND8baxUhQj0b1cgY) · [NV 프레임 목록](../../data_manifests/video/nano_live_ordinary_nv_20261204.json)

각 Drive 폴더에서 `part-00`부터 `part-04`까지 모두 받는다. 두 묶음은 각기 다른 폴더에 푼다. [압축 파일 체크섬](../../data_manifests/video/nano-frame-archives.sha256)

```bash
cat nano-test-998.tar.part-{00,01,02,03,04} > nano-test-998.tar
cat nano-validation-1000.tar.part-{00,01,02,03,04} > nano-validation-1000.tar
sha256sum -c /path/to/ai-glasses-detector/data_manifests/video/nano-frame-archives.sha256
mkdir -p nano-test nano-validation
tar -xf nano-test-998.tar -C nano-test
tar -xf nano-validation-1000.tar -C nano-validation
```

세 평가의 결과와 사용한 단위는 [발표용 결과표](../presentation/evaluation.md)에 있다.
