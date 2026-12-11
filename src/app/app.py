from collections import Counter, deque
from datetime import datetime
import io
import json
import os
import sys
import time
import cv2
from gtts import gTTS
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.normalize import normalize_single_hand, normalize_two_hands

MEDIAPIPE_MODEL_PATH = os.path.join("models", "mediapipe", "hand_landmarker.task")
STATIC_MODEL_PATH = os.path.join("models", "trained", "static_model.pkl")
STATIC_META_PATH = os.path.join("models", "trained", "static_metadata.json")
DYNAMIC_MODEL_PATH = os.path.join("models", "trained", "dynamic_gru.pth")
DYNAMIC_META_PATH = os.path.join("models", "trained", "dynamic_metadata.json")
EXPERIMENTAL_DIR = os.path.join("data", "raw", "experimental")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]


class DynamicSignGRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, num_classes: int, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 96),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.classifier(out[:, -1, :])


@st.cache_resource
def load_all_models():
    resources = {"static_model": None, "static_meta": None, "dynamic_model": None, "dynamic_meta": None}

    if os.path.isfile(STATIC_MODEL_PATH) and os.path.isfile(STATIC_META_PATH):
        resources["static_model"] = joblib.load(STATIC_MODEL_PATH)
        with open(STATIC_META_PATH, "r", encoding="utf-8") as f:
            resources["static_meta"] = json.load(f)

    if os.path.isfile(DYNAMIC_MODEL_PATH) and os.path.isfile(DYNAMIC_META_PATH):
        with open(DYNAMIC_META_PATH, "r", encoding="utf-8") as f:
            dyn_meta = json.load(f)
        checkpoint = torch.load(DYNAMIC_MODEL_PATH, map_location="cpu", weights_only=True)
        model = DynamicSignGRU(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
            num_classes=checkpoint["num_classes"]
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        resources["dynamic_model"] = model
        resources["dynamic_meta"] = dyn_meta

    base_options = python.BaseOptions(model_asset_path=MEDIAPIPE_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )
    resources["detector"] = vision.HandLandmarker.create_from_options(options)
    return resources


def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

    html, body, [class*="css"], .stMarkdown, .stButton button, .stTextArea textarea, .stTextInput input {
        font-family: 'Cairo', sans-serif !important;
    }

    /* تقليل الهوامش العلوية لإعطاء مساحة أوسع للتطبيق */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1320px;
    }

    /* بانر العنوان الرئيسي */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #132A3A 55%, #0D9488 100%);
        border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 18px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.4rem;
        direction: rtl;
        text-align: right;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.18);
        color: #5EEAD4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        color: #F8FAFC;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.25;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }

    /* عناوين الأقسام */
    .section-header {
        direction: rtl;
        text-align: right;
        color: #F1F5F9;
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    /* بطاقة التنبؤ المباشر */
    .pred-card {
        background: linear-gradient(145deg, #111827, #1E293B);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        direction: rtl;
        text-align: center;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        margin-bottom: 0.75rem;
        transition: all 0.2s ease;
    }
    .pred-card.active {
        border-color: #14B8A6;
        background: linear-gradient(145deg, #0F292E, #111827);
        box-shadow: 0 0 22px rgba(20, 184, 166, 0.2);
    }
    .pred-status-pill {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    .pill-ready {
        background: rgba(20, 184, 166, 0.2);
        color: #5EEAD4;
    }
    .pill-wait {
        background: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
    }
    .pred-main-char {
        font-size: 2.7rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.15;
        margin: 0.15rem 0;
    }
    .pred-sub-info {
        font-size: 0.9rem;
        color: #94A3B8;
    }
    .conf-badge {
        color: #2DD4BF;
        font-weight: 700;
    }

    /* تنسيق مربع النص المجمع ليكون RTL وبخط كبير */
    .stTextArea textarea {
        direction: rtl !important;
        text-align: right !important;
        font-size: 1.35rem !important;
        font-weight: 600 !important;
        background-color: #0F172A !important;
        border: 1.5px solid #334155 !important;
        border-radius: 14px !important;
        color: #F8FAFC !important;
        padding: 0.85rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #14B8A6 !important;
        box-shadow: 0 0 0 2px rgba(20, 184, 166, 0.25) !important;
    }

    /* تنسيق الأزرار */
    .stButton > button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        transition: transform 0.12s ease, box-shadow 0.12s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }

    /* تنسيق التبويبات */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        direction: rtl;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.5rem 1.1rem;
        font-weight: 700;
    }

    /* بطاقات الإحصائيات في تبويب المعلومات */
    .stat-box {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        direction: rtl;
    }
    .stat-num {
        font-size: 1.65rem;
        font-weight: 800;
        color: #2DD4BF;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #94A3B8;
    }
    </style>
    """, unsafe_allow_html=True)


def render_prediction_card(arabic_text: str | None, code_label: str | None, conf: float):
    if arabic_text:
        return f"""
        <div class="pred-card active">
            <span class="pred-status-pill pill-ready">● تم التعرف على الإشارة</span>
            <div class="pred-main-char">{arabic_text}</div>
            <div class="pred-sub-info">
                الرمز: <code>{code_label}</code> &nbsp;|&nbsp; نسبة الثقة: <span class="conf-badge">{conf * 100:.1f}%</span>
            </div>
        </div>
        """
    return """
    <div class="pred-card">
        <span class="pred-status-pill pill-wait">● في انتظار وضوح اليد</span>
        <div class="pred-main-char" style="font-size: 1.5rem; color: #64748B; padding: 0.65rem 0;">ارفع يدك أمام الكاميرا</div>
        <div class="pred-sub-info">تأكد من إضاءة جيدة ووضوح الأصابع داخل الإطار</div>
    </div>
    """


def text_to_arabic_speech(text: str) -> bytes | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    tts = gTTS(text=cleaned, lang="ar", slow=False)
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return mp3_fp.read()


def init_session_state():
    if "committed_text" not in st.session_state:
        st.session_state["committed_text"] = ""
    if "text_version" not in st.session_state:
        st.session_state["text_version"] = 0
    if "audio_bytes" not in st.session_state:
        st.session_state["audio_bytes"] = None
    if "last_landmarks_vec" not in st.session_state:
        st.session_state["last_landmarks_vec"] = None


def sync_manual_text(widget_key: str):
    st.session_state["committed_text"] = st.session_state.get(widget_key, "")


def render_text_box(placeholder):
    v = st.session_state["text_version"]
    w_key = f"text_box_{v}"
    placeholder.text_area(
        "النص المترجم (يمكنك التعديل يدوياً):",
        value=st.session_state["committed_text"],
        key=w_key,
        height=125,
        label_visibility="collapsed",
        placeholder="ستظهر الحروف أو الكلمات المترجمة هنا تلقائياً...",
        on_change=sync_manual_text,
        args=(w_key,)
    )


def clear_text_cb():
    st.session_state["committed_text"] = ""
    st.session_state["text_version"] += 1
    st.session_state["audio_bytes"] = None


def add_space_cb():
    st.session_state["committed_text"] += " "
    st.session_state["text_version"] += 1


def backspace_cb():
    st.session_state["committed_text"] = st.session_state["committed_text"][:-1]
    st.session_state["text_version"] += 1


def append_quick_phrase_cb(phrase: str):
    current = st.session_state["committed_text"]
    sep = " " if current and not current.endswith(" ") else ""
    st.session_state["committed_text"] = f"{current}{sep}{phrase}"
    st.session_state["text_version"] += 1


def speak_text_cb():
    txt = st.session_state.get("committed_text", "").strip()
    if txt:
        try:
            st.session_state["audio_bytes"] = text_to_arabic_speech(txt)
        except Exception as e:
            st.error(f"تعذر توليد الصوت (تأكد من الاتصال بالإنترنت): {e}")


def draw_landmarks_on_frame(frame, detection_result):
    h, w, _ = frame.shape
    if not detection_result.hand_landmarks:
        return
    for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
        hand_label = detection_result.handedness[idx][0].category_name
        for start_idx, end_idx in HAND_CONNECTIONS:
            x1 = int((1.0 - hand_landmarks[start_idx].x) * w)
            y1 = int(hand_landmarks[start_idx].y * h)
            x2 = int((1.0 - hand_landmarks[end_idx].x) * w)
            y2 = int(hand_landmarks[end_idx].y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (20, 184, 166), 2)

        for lm in hand_landmarks:
            cx = int((1.0 - lm.x) * w)
            cy = int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (244, 63, 94), -1)
            cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1)

        wx = int((1.0 - hand_landmarks[0].x) * w)
        wy = int(hand_landmarks[0].y * h) - 12
        cv2.putText(frame, hand_label, (wx, wy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (94, 234, 212), 2)


def main():
    st.set_page_config(page_title="Ishara AI | مترجم لغة الإشارة", page_icon="🤟", layout="wide")
    inject_custom_css()
    init_session_state()
    resources = load_all_models()

    # البانر الرئيسي
    st.markdown("""
    <div class="hero-banner">
        <span class="hero-badge">AI Prototype • ESL & ArSL Vision</span>
        <h1 class="hero-title">🤟 Ishara AI — مترجم لغة الإشارة الذكي</h1>
        <p class="hero-subtitle">ترجمة فورية للحروف الثابتة والكلمات المصرية المتحركة عبر الكاميرا إلى نص عربي ونطق صوتي.</p>
    </div>
    """, unsafe_allow_html=True)

    # الشريط الجانبي للإعدادات
    with st.sidebar:
        st.markdown("### ⚙️ إعدادات الذكاء الاصطناعي")
        mode = st.radio(
            "وضع التعرف النشط:",
            options=["الحروف الثابتة (Static Letters)", "الكلمات المتحركة (Dynamic Words)"],
            index=0
        )
        is_static_selected = mode.startswith("الحروف")
        default_hold = 16 if is_static_selected else 8

        conf_threshold = st.slider("عتبة الثقة المطلوبة (%)", min_value=40, max_value=95, value=60, step=5) / 100.0
        hold_frames = st.slider("سرعة التقاط الإشارة (إطار)", min_value=5, max_value=28, value=default_hold, step=1)
        show_debug = st.toggle("إظهار هيكل نقاط اليد (21 نقطة)", value=True)
        mirror_input_x = st.toggle("عكس اتجاه اليد أفقياً (Mirror X)", value=False)

        st.divider()
        st.caption("💡 **نصيحة:** في وضع الكلمات المتحركة، اجعل سرعة الالتقاط بين `6` و `8` إطارات لاستجابة أسرع.")

    tab_live, tab_info, tab_contrib = st.tabs([
        "📷 الترجمة المباشرة والنطق",
        "📚 قاموس الإشارات والأداء",
        "🧪 المساهمة بعينة جديدة"
    ])

    # ==================== التبويب الأول: الترجمة المباشرة ====================
    with tab_live:
        col_cam, col_panel = st.columns([1.3, 1.0], gap="large")

        with col_cam:
            top_c1, top_c2 = st.columns([1.2, 1])
            with top_c1:
                run_camera = st.toggle("▶️ تشغيل / إيقاف الكاميرا", value=False)
            with top_c2:
                mode_badge = "النموذج النشط: SVM (31 حرف)" if is_static_selected else "النموذج النشط: GRU (56 كلمة مصرية)"
                st.markdown(f"<div style='text-align:right; color:#5EEAD4; font-weight:700; padding-top:4px;'>{mode_badge}</div>", unsafe_allow_html=True)

            frame_placeholder = st.empty()
            if not run_camera:
                frame_placeholder.markdown("""
                <div style="background:#111827; border:2px dashed #334155; border-radius:16px; padding:4.5rem 1.5rem; text-align:center; direction:rtl;">
                    <div style="font-size:3rem; margin-bottom:0.5rem;">📷</div>
                    <div style="font-size:1.15rem; font-weight:700; color:#E2E8F0;">الكاميرا متوقفة حالياً</div>
                    <div style="font-size:0.9rem; color:#94A3B8; margin-top:0.3rem;">فعّل زر <b>تشغيل / إيقاف الكاميرا</b> أعلاه لبدء التعرف الفوري</div>
                </div>
                """, unsafe_allow_html=True)

        with col_panel:
            st.markdown('<div class="section-header">🎯 نتيجة التعرف اللحظي</div>', unsafe_allow_html=True)
            pred_metric_box = st.empty()
            pred_metric_box.markdown(render_prediction_card(None, None, 0.0), unsafe_allow_html=True)
            progress_bar = st.progress(0.0, text="في انتظار ثبات الإشارة...")

            st.markdown('<div class="section-header" style="margin-top:1rem;">📝 النص المجمع (قابل للتعديل)</div>', unsafe_allow_html=True)
            text_box_placeholder = st.empty()
            render_text_box(text_box_placeholder)

            # أزرار التحكم بالنص
            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                st.button("␣ مسافة", on_click=add_space_cb, use_container_width=True)
            with btn_col2:
                st.button("⌫ حذف حرف", on_click=backspace_cb, use_container_width=True)
            with btn_col3:
                st.button("🗑️ مسح الكل", on_click=clear_text_cb, use_container_width=True)

            st.button("🔊 نطق النص بالعربية (TTS)", on_click=speak_text_cb, type="primary", use_container_width=True)

            if st.session_state["audio_bytes"] is not None:
                st.audio(st.session_state["audio_bytes"], format="audio/mp3", autoplay=True)

            # شريط التعبيرات السريعة
            st.markdown('<div class="section-header" style="margin-top:0.8rem; font-size:0.95rem; color:#94A3B8;">⚡ تعبيرات سريعة للإدراج الفوري</div>', unsafe_allow_html=True)
            q_cols = st.columns(4)
            quick_phrases = ["السلام عليكم", "شكراً", "عامل إيه", "بحب"]
            for idx, phrase in enumerate(quick_phrases):
                with q_cols[idx]:
                    st.button(phrase, key=f"qp_{idx}", on_click=append_quick_phrase_cb, args=(phrase,), use_container_width=True)

        # حلقة الكاميرا المباشرة
        if run_camera:
            is_static = is_static_selected
            if is_static and resources["static_model"] is None:
                st.error("نموذج الحروف الثابتة غير موجود. شغّل train_static.py أولاً.")
                return
            if not is_static and resources["dynamic_model"] is None:
                st.error("نموذج الكلمات المتحركة غير موجود. شغّل train_dynamic_esl.py أولاً.")
                return

            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("تعذر فتح كاميرا اللابتوب. تأكد من عدم استخدامها في برنامج آخر.")
                return

            pred_history = deque(maxlen=8)
            seq_buffer = deque(maxlen=10)
            stable_label = None
            stable_count = 0
            cooldown = 0

            try:
                while run_camera:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    detection_result = resources["detector"].detect(mp_image)

                    display_frame = cv2.flip(frame, 1)
                    if show_debug:
                        draw_landmarks_on_frame(display_frame, detection_result)

                    if cooldown > 0:
                        cooldown -= 1

                    raw_pred = None
                    conf = 0.0

                    if is_static and detection_result.hand_landmarks:
                        hand_lms = detection_result.hand_landmarks[0]
                        raw_2d = []
                        for lm in hand_lms:
                            xv = (1.0 - lm.x) if mirror_input_x else lm.x
                            raw_2d.extend([xv, lm.y])

                        norm_vec = normalize_single_hand(np.array(raw_2d, dtype=np.float32))
                        st.session_state["last_landmarks_vec"] = norm_vec.tolist()

                        probs = resources["static_model"].predict_proba(norm_vec.reshape(1, -1))[0]
                        best_idx = int(np.argmax(probs))
                        conf = float(probs[best_idx])

                        if conf >= conf_threshold:
                            idx_map = {int(k): v for k, v in resources["static_meta"]["idx_to_label"].items()}
                            raw_pred = idx_map[best_idx]

                    elif not is_static:
                        left_c = np.zeros(63, dtype=np.float32)
                        right_c = np.zeros(63, dtype=np.float32)
                        has_l, has_r = 0, 0

                        if detection_result.hand_landmarks:
                            for idx, hand_lms in enumerate(detection_result.hand_landmarks):
                                h_name = detection_result.handedness[idx][0].category_name
                                flat = []
                                for lm in hand_lms:
                                    xv = (1.0 - lm.x) if mirror_input_x else lm.x
                                    flat.extend([xv, lm.y, lm.z])
                                if h_name == "Left" and has_l == 0:
                                    left_c = np.array(flat, dtype=np.float32)
                                    has_l = 1
                                elif h_name == "Right" and has_r == 0:
                                    right_c = np.array(flat, dtype=np.float32)
                                    has_r = 1

                        frame_vec = normalize_two_hands(left_c, right_c, has_l, has_r)
                        seq_buffer.append(frame_vec)

                        if len(seq_buffer) == 10 and (has_l == 1 or has_r == 1):
                            seq_tensor = torch.tensor(np.array([seq_buffer], dtype=np.float32))
                            with torch.no_grad():
                                logits = resources["dynamic_model"](seq_tensor)
                                probs = torch.softmax(logits, dim=1)[0].numpy()
                            best_idx = int(np.argmax(probs))
                            conf = float(probs[best_idx])

                            idx_map = {int(k): v for k, v in resources["dynamic_meta"]["idx_to_label"].items()}
                            cand_label = idx_map[best_idx]

                            if conf >= conf_threshold and cand_label != "Idle":
                                raw_pred = cand_label

                    if raw_pred is not None:
                        pred_history.append(raw_pred)
                        smoothed_label, votes = Counter(pred_history).most_common(1)[0]
                        ar_map = (resources["static_meta"] if is_static else resources["dynamic_meta"]).get("label_to_arabic", {})
                        smoothed_ar = ar_map.get(smoothed_label, smoothed_label)

                        pred_metric_box.markdown(
                            render_prediction_card(smoothed_ar, smoothed_label, conf),
                            unsafe_allow_html=True
                        )

                        if cooldown > 0:
                            progress_bar.progress(0.0, text="تمت الإضافة بنجاح! استعد للإشارة التالية...")
                        elif votes >= 4:
                            if smoothed_label == stable_label:
                                stable_count += 1
                            else:
                                stable_label = smoothed_label
                                stable_count = 1

                            prog = min(1.0, stable_count / hold_frames)
                            progress_bar.progress(prog, text=f"تثبيت الإشارة: {int(prog * 100)}%")

                            if stable_count >= hold_frames:
                                if smoothed_label == "Space":
                                    st.session_state["committed_text"] += " "
                                elif smoothed_label == "Delete":
                                    st.session_state["committed_text"] = st.session_state["committed_text"][:-1]
                                elif smoothed_label != "Finish":
                                    if is_static:
                                        st.session_state["committed_text"] += smoothed_ar
                                    else:
                                        sep = " " if st.session_state["committed_text"] and not st.session_state["committed_text"].endswith(" ") else ""
                                        st.session_state["committed_text"] += f"{sep}{smoothed_ar}"

                                st.session_state["text_version"] += 1
                                render_text_box(text_box_placeholder)

                                stable_count = 0
                                pred_history.clear()
                                seq_buffer.clear()
                                cooldown = 18
                                progress_bar.progress(0.0, text="تمت إضافة الإشارة بنجاح!")
                    else:
                        pred_history.clear()
                        stable_count = 0
                        progress_bar.progress(0.0, text="ارفع يدك بوضوح أمام الكاميرا...")
                        pred_metric_box.markdown(render_prediction_card(None, None, 0.0), unsafe_allow_html=True)

                    frame_rgb_out = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb_out, channels="RGB", use_container_width=True)
                    time.sleep(0.02)
            finally:
                cap.release()

    # ==================== التبويب الثاني: الفئات المدعومة وحدود النموذج ====================
    with tab_info:
        st.markdown('<div class="section-header">📊 ملخص أداء النماذج المدربة</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown('<div class="stat-box"><div class="stat-num">31</div><div class="stat-label">حرف وإشارة تحكم ثابتة</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="stat-box"><div class="stat-num">99.86%</div><div class="stat-label">دقة نموذج SVM الثابت</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown('<div class="stat-box"><div class="stat-num">56</div><div class="stat-label">كلمة مصرية متحركة (ESL)</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown('<div class="stat-box"><div class="stat-num">GRU</div><div class="stat-label">شبكة التعلم العميق الزمني</div></div>', unsafe_allow_html=True)

        st.divider()
        info_c1, info_c2 = st.columns(2)
        with info_c1:
            st.markdown('<div class="section-header">🔤 قاموس الحروف الثابتة (31 فئة)</div>', unsafe_allow_html=True)
            if resources["static_meta"]:
                s_map = resources["static_meta"].get("label_to_arabic", {})
                df_static = pd.DataFrame([{"الرمز": k, "المقابل العربي": v} for k, v in s_map.items()])
                st.dataframe(df_static, use_container_width=True, height=340)

        with info_c2:
            st.markdown('<div class="section-header">🗣️ قاموس الكلمات المصرية المتحركة (56 كلمة)</div>', unsafe_allow_html=True)
            if resources["dynamic_meta"]:
                d_map = resources["dynamic_meta"].get("label_to_arabic", {})
                df_dyn = pd.DataFrame([{"الرمز (ESL)": k, "المعنى بالعربية": v} for k, v in d_map.items() if k != "Idle"])
                st.dataframe(df_dyn, use_container_width=True, height=340)

        st.divider()
        st.markdown('<div class="section-header">⚠️ قيود النموذج ونطاق الاستخدام (Known Limitations)</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="direction:rtl; text-align:right; background:#111827; padding:1rem 1.3rem; border-radius:12px; border-right:4px solid #F59E0B;">
            <ul style="margin:0; color:#CBD5E1; line-height:1.8;">
                <li><b>نموذج أولي تعليمي/بحثي:</b> النظام مصمم للتعرف على مجموعة محددة من الحروف والكلمات المنفصلة وليس مترجماً فورياً شاملاً لكامل قواعد لغة الإشارة المصرية.</li>
                <li><b>العوامل البيئية:</b> تعتمد دقة استخراج نقاط اليد على جودة الإضاءة ووضوح الخلفية وسرعة حركة اليد أمام الكاميرا.</li>
                <li><b>الاعتماد على اليدين:</b> يعتمد الإصدار الحالي على إحداثيات اليدين فقط، بينما تتطلب بعض الإشارات في التواصل الطبيعي تعبيرات الوجه وحركة الجسم.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # ==================== التبويب الثالث: الوضع التجريبي لحفظ عينة ====================
    with tab_contrib:
        st.markdown('<div class="section-header">🧪 حفظ عينة جديدة لتحسين البيانات مستقبلاً</div>', unsafe_allow_html=True)
        st.markdown("<p style='direction:rtl; text-align:right; color:#94A3B8;'>إذا قمت بتشغيل الكاميرا في التبويب الأول، يمكنك حفظ آخر لقطة لنقاط اليد بعد موافقتك لمراجعتها وإضافتها لقاعدة البيانات لاحقاً.</p>", unsafe_allow_html=True)

        exp_label = st.text_input("اسم الإشارة / الحرف (مثال: Alef أو Salam):")
        exp_consent = st.checkbox("أوافق صراحةً على حفظ إحداثيات هذه العينة لأغراض البحث وتطوير النموذج.")

        if st.button("💾 حفظ العينة التجريبية", type="primary"):
            if not exp_consent:
                st.warning("يجب تحديد خانة الموافقة أولاً قبل حفظ أي بيانات.")
            elif not exp_label.strip():
                st.warning("يرجى كتابة اسم الإشارة.")
            elif st.session_state["last_landmarks_vec"] is None:
                st.warning("لا توجد إحداثيات يد ملتقطة حالياً. شغّل الكاميرا في التبويب الأول أولاً.")
            else:
                os.makedirs(EXPERIMENTAL_DIR, exist_ok=True)
                out_file = os.path.join(EXPERIMENTAL_DIR, f"exp_{exp_label.strip()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
                payload = {
                    "timestamp": datetime.now().isoformat(),
                    "label": exp_label.strip(),
                    "consent_status": "approved",
                    "landmarks": st.session_state["last_landmarks_vec"]
                }
                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                st.success(f"تم حفظ العينة بنجاح في: `{out_file}`")


if __name__ == "__main__":
    main()