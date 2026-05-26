# Tongue Diagnosis Image Classification

혀 사진 기반 한의학 설진 AI 프로젝트입니다. 계획서의 방향을 실제 실험 가능한 형태로 구체화해, 공개 TMC-Tongue/Intelligent Tongue Diagnosis Detection Dataset의 YOLO 라벨을 이미지 분류 문제로 변환하고 Baseline CNN, ResNet50, MobileNetV2를 비교합니다.

> 주의: 이 프로젝트는 교육/연구용 분류 실험입니다. 의료 진단 또는 치료 판단에 사용하면 안 됩니다.

## 실험 설계

- 데이터: TMC-Tongue / Intelligent Tongue Diagnosis Detection Dataset
- 원본 라벨: 20개 설진 증상 객체 탐지 라벨
- 분류 목표: `healthy`, `red`, `purple` 3-class tongue color task
- 라벨 매핑: `jiankangshe -> healthy`, `hongshe -> red`, `zishe -> purple`
- 모델: `baseline_cnn`, `resnet50`, `mobilenet_v2`
- 비교 조건: 증강 없음/있음
- 지표: accuracy, macro F1, weighted F1, confusion matrix

## 빠른 실행

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 파이프라인 검증용 toy dataset 생성
.venv/bin/python scripts/make_toy_dataset.py --output data/sample --images-per-class 36

# baseline smoke experiment
.venv/bin/python scripts/train.py \
  --data-dir data/sample \
  --model baseline_cnn \
  --epochs 3 \
  --batch-size 16 \
  --image-size 128 \
  --output-dir reports/smoke_baseline
```

## 실제 데이터셋 준비

Dryad 페이지의 `shezhen_datasets1.zip` 또는 Baidu Cloud 배포본을 내려받아 `data/raw/`에 압축 해제합니다.

- Dryad DOI: <https://doi.org/10.5061/dryad.1c59zw48r>
- GitHub 안내 저장소: <https://github.com/m28805746-max/Intelligent-tongue-diagnosis-detection-dataset>

압축 해제 후 YOLO TXT 구조가 아래처럼 있으면 됩니다.

```text
data/raw/
  shezhenv3 txt/
    train/images
    train/labels
    val/images
    val/labels
    test/images
    test/labels
```

그 다음 3-class 분류 데이터셋으로 변환합니다.

```bash
.venv/bin/python scripts/prepare_classification_dataset.py \
  --source data/raw \
  --output data/processed/tongue_color_3class \
  --classes 0 2 3
```

## 전체 실험

```bash
.venv/bin/python scripts/run_experiments.py \
  --data-dir data/processed/tongue_color_3class \
  --epochs 15 \
  --batch-size 32 \
  --image-size 224
```

결과는 `reports/`에 JSON/CSV, `figures/`에 confusion matrix PNG로 저장됩니다.

## 데모

```bash
.venv/bin/python app/gradio_app.py \
  --checkpoint checkpoints/best.pt \
  --labels reports/labels.json
```

## 산출물

- `scripts/prepare_classification_dataset.py`: YOLO 탐지 데이터셋을 이미지 분류 폴더 구조로 변환
- `scripts/train.py`: 단일 모델 학습/평가
- `scripts/run_experiments.py`: baseline/transfer learning/augmentation 비교 실험
- `app/gradio_app.py`: 이미지 업로드 데모
- `reports/project_plan.pdf`: 원본 프로젝트 계획서

