"""
Food-101 분류기 - Streamlit 웹앱
업로드한 음식 이미지를 분류하고 확률을 시각화
"""

import os
import sys
import json
from pathlib import Path
from io import BytesIO

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import streamlit as st
import numpy as np

# 프로젝트 src 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.model import get_model
from src.dataset import FOOD101_CLASSES

# ─────────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🍔 FoodVision - AI Food Classifier",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS 스타일
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF6B35, #F7C59F, #FF6B35);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #FF6B35;
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .pred-label {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #FF6B35;
    }
    .conf-badge {
        background: #FF6B35;
        color: white;
        padding: 0.2rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1rem;
    }
    .bar-container {
        background: #2a2a3e;
        border-radius: 8px;
        height: 24px;
        overflow: hidden;
        margin: 4px 0;
    }
    .bar-fill {
        height: 100%;
        border-radius: 8px;
        background: linear-gradient(90deg, #FF6B35, #F7C59F);
        transition: width 0.5s ease;
    }
    .upload-area {
        border: 2px dashed #FF6B35;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        background: rgba(255,107,53,0.05);
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #FF6B35, #F7C59F);
    }
    .info-box {
        background: #1a1a2e;
        border-left: 4px solid #FF6B35;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 모델 로드 (캐싱)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    """모델을 한 번만 로드하고 캐시"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        # config 추출
        config = checkpoint.get('config', {})
        num_classes = config.get('num_classes', 101)
        dropout = config.get('dropout', 0.4)

        model = get_model(num_classes=num_classes, dropout_rate=dropout)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        meta = {
            'epoch': checkpoint.get('epoch', 'N/A'),
            'val_acc': checkpoint.get('val_acc', 0.0),
            'device': str(device),
            'class_names': checkpoint.get('class_names', FOOD101_CLASSES),
        }
        return model, meta, device

    except Exception as e:
        st.error(f"모델 로드 실패: {e}")
        return None, None, None


# ─────────────────────────────────────────────
# 전처리 transform
# ─────────────────────────────────────────────
def get_inference_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ─────────────────────────────────────────────
# 추론 함수
# ─────────────────────────────────────────────
@torch.no_grad()
def predict(model, image: Image.Image, device, class_names, top_k=5):
    """
    Returns:
        predictions: [(class_name, probability), ...]  top_k개
    """
    transform = get_inference_transform()
    tensor = transform(image).unsqueeze(0).to(device)

    outputs = model(tensor)
    probabilities = F.softmax(outputs, dim=1)[0]

    top_probs, top_indices = torch.topk(probabilities, top_k)

    results = []
    for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
        class_name = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        # snake_case → Title Case 변환
        display_name = class_name.replace('_', ' ').title()
        results.append((display_name, float(prob)))

    return results


# ─────────────────────────────────────────────
# 음식 이모지 매핑
# ─────────────────────────────────────────────
FOOD_EMOJI = {
    'Pizza': '🍕', 'Hamburger': '🍔', 'Sushi': '🍣', 'Ramen': '🍜',
    'Tacos': '🌮', 'Ice Cream': '🍦', 'Donuts': '🍩', 'Pancakes': '🥞',
    'Waffles': '🧇', 'Steak': '🥩', 'Fried Rice': '🍚', 'Dumplings': '🥟',
    'Pad Thai': '🍝', 'Pho': '🍲', 'Bibimbap': '🍱', 'Paella': '🥘',
    'Lasagna': '🫕', 'Gyoza': '🥟', 'Nachos': '🧀', 'French Fries': '🍟',
    'Hot Dog': '🌭', 'Macarons': '🍬', 'Cheesecake': '🍰', 'Tiramisu': '🎂',
    'Apple Pie': '🥧', 'Chocolate Cake': '🍫', 'Churros': '🍡',
}

def get_emoji(food_name):
    return FOOD_EMOJI.get(food_name, '🍽️')


# ─────────────────────────────────────────────
# 메인 UI
# ─────────────────────────────────────────────
def main():
    # 헤더
    st.markdown('<div class="main-title">🍽️ FoodVision</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-powered Food Recognition · 101 Categories · From Scratch CNN</div>',
                unsafe_allow_html=True)

    # 사이드바
    with st.sidebar:
        st.markdown("### ⚙️ 설정")

        # 모델 경로
        model_path = st.text_input(
            "모델 파일 경로",
            value="models/best_model.pt",
            help="학습된 best_model.pt 파일 경로"
        )

        top_k = st.slider("상위 예측 개수", min_value=3, max_value=10, value=5)
        img_size = st.selectbox("추론 이미지 크기", [224, 256, 320], index=0)

        st.markdown("---")
        st.markdown("### 📊 모델 정보")

        if Path(model_path).exists():
            try:
                _, meta, _ = load_model(model_path)
                if meta:
                    st.success("✅ 모델 로드됨")
                    st.metric("검증 정확도", f"{meta['val_acc']:.2f}%")
                    st.metric("학습 에폭", meta['epoch'])
                    st.metric("디바이스", meta['device'].upper())
            except:
                st.error("모델 로드 실패")
        else:
            st.warning("⚠️ 모델 파일을 찾을 수 없습니다.\n\nColab에서 학습 후 best_model.pt를 models/ 폴더에 넣어주세요.")

        st.markdown("---")
        st.markdown("### 🏷️ 지원 카테고리")
        with st.expander("101가지 음식 보기"):
            categories_display = [c.replace('_', ' ').title() for c in FOOD101_CLASSES]
            for cat in sorted(categories_display):
                st.text(f"• {cat}")

    # 메인 컨텐츠
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 📸 이미지 업로드")

        # 파일 업로더
        uploaded_file = st.file_uploader(
            "음식 사진을 업로드하세요",
            type=['jpg', 'jpeg', 'png', 'webp'],
            help="지원 형식: JPG, PNG, WEBP"
        )

        # 샘플 이미지 버튼
        st.markdown("또는 데모 URL 입력:")
        img_url = st.text_input("이미지 URL (선택사항)", placeholder="https://example.com/food.jpg")

        # 이미지 로드
        image = None
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="업로드된 이미지", use_column_width=True)

        elif img_url:
            try:
                import requests
                response = requests.get(img_url, timeout=5)
                image = Image.open(BytesIO(response.content)).convert('RGB')
                st.image(image, caption="URL 이미지", use_column_width=True)
            except Exception as e:
                st.error(f"이미지 로드 실패: {e}")

        # 이미지 정보
        if image:
            w, h = image.size
            st.markdown(f'<div class="info-box">📐 해상도: {w} × {h}px</div>',
                       unsafe_allow_html=True)

    with col2:
        st.markdown("### 🔍 분류 결과")

        if image is not None:
            if not Path(model_path).exists():
                st.error("❌ 모델 파일이 없습니다. 먼저 Colab에서 학습을 완료하세요.")
                st.info("📌 학습 후 `models/best_model.pt`를 프로젝트 폴더에 복사하세요.")
            else:
                model, meta, device = load_model(model_path)

                if model is not None:
                    with st.spinner("🧠 AI가 분석 중..."):
                        class_names = meta['class_names']
                        predictions = predict(model, image, device, class_names, top_k=top_k)

                    # 1위 결과
                    top_name, top_prob = predictions[0]
                    emoji = get_emoji(top_name)
                    conf_pct = top_prob * 100

                    st.markdown(f"""
                    <div class="result-card">
                        <div style="display:flex; align-items:center; gap:1rem; margin-bottom:0.5rem">
                            <span style="font-size:3rem">{emoji}</span>
                            <div>
                                <div class="pred-label">{top_name}</div>
                                <span class="conf-badge">{conf_pct:.1f}% confidence</span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # 신뢰도 바
                    if conf_pct >= 70:
                        conf_color = "🟢"
                        conf_msg = "높은 신뢰도"
                    elif conf_pct >= 40:
                        conf_color = "🟡"
                        conf_msg = "중간 신뢰도"
                    else:
                        conf_color = "🔴"
                        conf_msg = "낮은 신뢰도"

                    st.caption(f"{conf_color} {conf_msg}")

                    st.markdown("---")
                    st.markdown(f"#### 📊 Top-{top_k} 예측")

                    # 확률 바 차트
                    for i, (name, prob) in enumerate(predictions):
                        pct = prob * 100
                        bar_width = int(pct)
                        emoji_i = get_emoji(name)
                        rank_emoji = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣",
                                      "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"][i]

                        st.markdown(f"""
                        <div style="display:flex; align-items:center; gap:8px; margin:6px 0">
                            <span>{rank_emoji}</span>
                            <span style="min-width:180px; font-size:0.9rem">{emoji_i} {name}</span>
                            <div class="bar-container" style="flex:1">
                                <div class="bar-fill" style="width:{bar_width}%"></div>
                            </div>
                            <span style="min-width:50px; text-align:right; font-weight:600;
                                         color:#FF6B35">{pct:.1f}%</span>
                        </div>
                        """, unsafe_allow_html=True)

                    # 전체 확률 합계 체크
                    total_prob = sum(p for _, p in predictions) * 100
                    st.caption(f"Top-{top_k} 합계: {total_prob:.1f}%")

        else:
            # 빈 상태
            st.markdown("""
            <div style="text-align:center; padding:3rem; color:#666">
                <div style="font-size:4rem">🍽️</div>
                <div style="margin-top:1rem; font-size:1.1rem">
                    왼쪽에서 음식 이미지를 업로드하면<br>AI가 음식 종류를 분류합니다
                </div>
                <div style="margin-top:1rem; color:#444; font-size:0.9rem">
                    지원 카테고리: 101가지 음식
                </div>
            </div>
            """, unsafe_allow_html=True)

    # 하단 정보
    st.markdown("---")
    with st.expander("ℹ️ 모델 및 프로젝트 정보"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown("""
            **🧠 모델**
            - Custom CNN (ResNet-inspired)
            - From scratch (pretrained 없음)
            - ~11M 파라미터
            - ResidualBlock × 8층
            """)
        with col_b:
            st.markdown("""
            **📦 학습**
            - Dataset: Food-101 (101 classes, 75,750 train)
            - Optimizer: SGD + Nesterov
            - Scheduler: Warmup + CosineAnnealing
            - Augmentation: Mixup, RandomErasing
            """)
        with col_c:
            st.markdown("""
            **🎯 성능 목표**
            - Top-1 Acc: 55~65%
            - Top-5 Acc: 80~90%
            - 환경: Google Colab T4 GPU
            - 학습 시간: ~3~4시간
            """)


if __name__ == "__main__":
    main()
