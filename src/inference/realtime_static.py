from collections import Counter, deque
import json
import os
import sys
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.normalize import normalize_single_hand

MEDIAPIPE_MODEL_PATH = os.path.join("models", "mediapipe", "hand_landmarker.task")
STATIC_MODEL_PATH = os.path.join("models", "trained", "static_model.pkl")
META_PATH = os.path.join("models", "trained", "static_metadata.json")

# إعدادات تثبيت التنبؤ ومنع التذبذب
CONFIDENCE_THRESHOLD = 0.65
SMOOTHING_WINDOW = 10
HOLD_FRAMES_TO_COMMIT = 18
COOLDOWN_FRAMES = 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]


def main():
    if not os.path.isfile(STATIC_MODEL_PATH) or not os.path.isfile(META_PATH):
        print("Error: Trained model or metadata not found. Run train_static.py first.")
        return

    model = joblib.load(STATIC_MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    idx_to_label = {int(k): v for k, v in metadata["idx_to_label"].items()}
    label_to_arabic = metadata.get("label_to_arabic", {})

    base_options = python.BaseOptions(model_asset_path=MEDIAPIPE_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    pred_history = deque(maxlen=SMOOTHING_WINDOW)
    stable_label = None
    stable_count = 0
    cooldown = 0
    mirror_input_x = False

    franco_buffer = []
    arabic_buffer = []

    print("=== Ishara AI - Real-Time Static Inference ===")
    print(f"Loaded Model: {metadata['best_model_name']} | Classes: {metadata['num_classes']}")
    print("Controls: [C] Clear Text | [Backspace] Delete Last | [M] Flip Hand X | [Q] Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        display_frame = cv2.flip(frame, 1)
        h, w, _ = display_frame.shape

        current_display = "No Hand"
        current_conf = 0.0
        box_color = (160, 160, 160)

        if cooldown > 0:
            cooldown -= 1

        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]

            # رسم نقاط اليد والروابط على شاشة العرض
            for start_idx, end_idx in HAND_CONNECTIONS:
                x1 = int((1.0 - hand_landmarks[start_idx].x) * w)
                y1 = int(hand_landmarks[start_idx].y * h)
                x2 = int((1.0 - hand_landmarks[end_idx].x) * w)
                y2 = int(hand_landmarks[end_idx].y * h)
                cv2.line(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            for lm in hand_landmarks:
                cx = int((1.0 - lm.x) * w)
                cy = int(lm.y * h)
                cv2.circle(display_frame, (cx, cy), 4, (0, 0, 255), -1)

            # استخراج 42 إحداثي (x, y) وتطبيق نفس التطبيع المستخدم في التدريب
            raw_2d = []
            for lm in hand_landmarks:
                x_val = (1.0 - lm.x) if mirror_input_x else lm.x
                raw_2d.extend([x_val, lm.y])

            norm_features = normalize_single_hand(np.array(raw_2d, dtype=np.float32)).reshape(1, -1)

            probs = model.predict_proba(norm_features)[0]
            best_idx = int(np.argmax(probs))
            current_conf = float(probs[best_idx])

            if current_conf >= CONFIDENCE_THRESHOLD:
                raw_label = idx_to_label[best_idx]
                pred_history.append(raw_label)

                # التصويت بالأغلبية داخل النافذة الزمنية
                smoothed_label, votes = Counter(pred_history).most_common(1)[0]
                current_display = f"{smoothed_label} ({current_conf * 100:.1f}%)"
                box_color = (0, 220, 0)

                if cooldown == 0 and votes >= (SMOOTHING_WINDOW // 2):
                    if smoothed_label == stable_label:
                        stable_count += 1
                    else:
                        stable_label = smoothed_label
                        stable_count = 1

                    # اعتماد الحرف عند ثبات الإشارة
                    if stable_count >= HOLD_FRAMES_TO_COMMIT:
                        if smoothed_label == "Space":
                            franco_buffer.append(" ")
                            arabic_buffer.append(" ")
                        elif smoothed_label == "Delete":
                            if franco_buffer:
                                franco_buffer.pop()
                            if arabic_buffer:
                                arabic_buffer.pop()
                        elif smoothed_label == "Finish":
                            print(f"Final Text: {''.join(arabic_buffer)}")
                        else:
                            franco_buffer.append(smoothed_label)
                            arabic_buffer.append(label_to_arabic.get(smoothed_label, smoothed_label))

                        print(f"Committed: {smoothed_label} -> Current Arabic: {''.join(arabic_buffer)}")
                        stable_count = 0
                        pred_history.clear()
                        cooldown = COOLDOWN_FRAMES
                else:
                    stable_count = max(0, stable_count - 1)
            else:
                pred_history.clear()
                stable_count = 0
                current_display = f"Uncertain ({current_conf * 100:.1f}%)"
                box_color = (0, 165, 255)
        else:
            pred_history.clear()
            stable_count = 0

        # رسم واجهة المعلومات وشريط التثبيت
        cv2.rectangle(display_frame, (0, 0), (w, 105), (25, 25, 25), -1)
        cv2.putText(display_frame, f"Prediction: {current_display}",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, box_color, 2)

        # شريط تقدم ثبات الإشارة
        progress = min(1.0, stable_count / HOLD_FRAMES_TO_COMMIT)
        bar_w = int(260 * progress)
        cv2.rectangle(display_frame, (15, 45), (275, 58), (80, 80, 80), -1)
        if bar_w > 0:
            cv2.rectangle(display_frame, (15, 45), (15 + bar_w, 58), (0, 220, 0), -1)

        assembled_text = "".join(franco_buffer)[-35:]
        cv2.putText(display_frame, f"Buffer: {assembled_text}",
                    (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("Ishara AI - Live Recognition", display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            franco_buffer.clear()
            arabic_buffer.clear()
            print("Text buffer cleared.")
        elif key == 8:  # Backspace
            if franco_buffer:
                franco_buffer.pop()
            if arabic_buffer:
                arabic_buffer.pop()
        elif key == ord("m"):
            mirror_input_x = not mirror_input_x
            print(f"Mirror Input X toggled: {mirror_input_x}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()