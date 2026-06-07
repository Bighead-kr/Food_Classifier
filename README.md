# 🍽️ FoodVision — Food-101 CNN Classifier

**Transfer Learning 없이 처음부터 학습하는 음식 이미지 분류기**

| 항목 | 내용 |
|------|------|
| 데이터셋 | Food-101 (101 classes, 101,000 images) |
| 모델 | Custom ResNet-inspired CNN (~11M parameters) |
| 프레임워크 | PyTorch |
| UI | Streamlit |
| 목표 정확도 | Top-1: 55~65%, Top-5: 80~90% |

---

## 📂 프로젝트 구조

```
project/
├── notebooks/
│   └── train.ipynb        ← Colab 학습 노트북 (여기서 시작)
├── src/
│   ├── model.py           ← FoodCNN 아키텍처 정의
│   ├── dataset.py         ← Food-101 데이터셋 & 전처리
│   └── train.py           ← CLI 학습 스크립트
├── app/
│   └── streamlit_app.py   ← 웹 UI
├── models/                ← 학습 후 best_model.pt 여기에 저장
├── requirements.txt
└── README.md
```

---

## 🚀 실행 순서 (Step-by-Step)

### Step 1 — Colab 환경 설정

1. [Google Colab](https://colab.research.google.com) 접속
2. `notebooks/train.ipynb` 업로드 또는 열기
3. **Runtime → Change runtime type → T4 GPU** 선택
4. 노트북 상단부터 순서대로 실행

### Step 2 — 데이터셋 다운로드

노트북 섹션 2 실행 (자동):

```bash
# Colab 내에서 자동 실행됨
wget http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz
tar -xzf food-101.tar.gz
```

- 파일 크기: ~5GB
- 다운로드 시간: 약 5~10분

### Step 3 — 모델 학습

노트북 섹션 6~8 실행:

- batch_size: 64 (OOM 시 32로 변경)
- num_epochs: 50 (T4 기준 약 3~4시간)
- Early stopping patience: 10

학습 완료 후 `best_model.pt` 자동 저장

### Step 4 — 모델 파일 다운로드

노트북 섹션 11 실행:

```python
from google.colab import files
files.download('/content/project/models/best_model.pt')
```

다운로드한 `best_model.pt`를 **프로젝트의 `models/` 폴더**에 복사

### Step 5 — 로컬 환경 설정

```bash
# 의존성 설치
pip install -r requirements.txt
```

### Step 6 — Streamlit 웹앱 실행

```bash
# 프로젝트 루트에서 실행
streamlit run app/streamlit_app.py
```

브라우저에서 `http://localhost:8501` 접속

---

## 🧠 모델 아키텍처

```
Input (3×224×224)
    ↓
Stem (Conv 7×7, stride=2 → MaxPool)        [64, 56×56]
    ↓
Stage 1: ResidualBlock ×2 (stride=1)        [64, 56×56]
    ↓
Stage 2: ResidualBlock ×2 (stride=2)        [128, 28×28]
    ↓
Stage 3: ResidualBlock ×2 (stride=2)        [256, 14×14]
    ↓
Stage 4: ResidualBlock ×2 (stride=2)        [512, 7×7]
    ↓
Global Average Pooling                       [512]
    ↓
Dropout (p=0.4)
    ↓
FC Layer → 101 classes
```

**ResidualBlock 구조:**
```
Input → Conv3×3 → BN → ReLU → Dropout(0.05) → Conv3×3 → BN → (+skip) → ReLU
```

---

## ⚙️ 학습 전략

| 기법 | 설정 |
|------|------|
| Optimizer | SGD (Nesterov momentum=0.9) |
| LR Scheduler | Warmup(5 epoch) + CosineAnnealing |
| Initial LR | 0.1 |
| Weight Decay | 1e-4 |
| Label Smoothing | 0.1 |
| Mixup | α=0.2 |
| Random Erasing | p=0.2 |
| Random Crop/Flip | RandomResizedCrop + H-Flip |
| Mixed Precision | AMP (autocast + GradScaler) |
| Grad Clip | max_norm=1.0 |

---

## 📊 예상 성능

| Epoch | Val Top-1 | Val Top-5 |
|-------|-----------|-----------|
| 10    | ~25%      | ~55%      |
| 25    | ~45%      | ~75%      |
| 50    | ~58~65%   | ~83~88%   |

> From scratch 기준 현실적인 수치입니다.

---

## ❓ 자주 묻는 문제

**Q. Colab에서 OOM(Out of Memory) 에러가 발생해요**
- `batch_size`를 64 → 32로 줄이세요
- `img_size`를 224 → 160으로 줄이면 더 빠릅니다 (정확도 소폭 하락)

**Q. 학습이 너무 느려요**
- `num_workers`를 2로 설정하세요 (Colab 기본값)
- T4 GPU 할당 확인: Runtime → Change runtime type

**Q. 정확도가 목표보다 낮아요**
- `num_epochs`를 70~100으로 늘리세요
- `batch_size`를 32로 줄이고 `lr`을 0.05로 낮춰보세요

**Q. Streamlit에서 모델을 찾을 수 없다고 해요**
- `models/best_model.pt` 경로를 확인하세요
- 사이드바의 "모델 파일 경로" 텍스트박스에서 경로 수정 가능
