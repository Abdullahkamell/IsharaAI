import csv
import os
import time
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/mediapipe/hand_landmarker.task"
TARGET_SAMPLES = 150  # الهدف المبدئي (100 - 200 عينة لكل فئة)
CAPTURE_INTERVAL = 0.15  # فاصل زمني بالثواني لتجنب التقاط إطارات متطابقة تماماً

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]


def get_session_metadata():
    print("\n=== إعداد جلسة جمع البيانات (Ishara AI) ===")
    consent = input("هل تم الحصول على موافقة صريحة من المشارك للتسجيل؟ (y/n): ").strip().lower()
    if consent != "y":
        print("تم إلغاء الجلسة: لا يمكن التسجيل دون موافقة صريحة من المشارك.")
        return None

    while True:
        category = input("نوع الفئة (letters / numbers): ").strip().lower()
        if category in ("letters", "numbers"):
            break
        print("يرجى إدخال letters أو numbers فقط.")

    label = input("اسم الإشارة / الفئة (مثال: alef أو 1): ").strip()
    participant_id = input("المعرف المستعار للمشارك (مثال: P01): ").strip().upper()
    session_id = input("معرف الجلسة (مثال: S01): ").strip().upper()
    conditions = input("وصف مختصر لظروف التصوير (الإضاءة/الخلفية/المسافة): ").strip()
    if not conditions:
        conditions = "normal_indoor_lighting"

    return {
        "category": category,
        "label": label,
        "participant_id": participant_id,
        "session_id": session_id,
        "capture_date": datetime.now().strftime("%Y-%m-%d"),
        "recording_conditions": conditions,
        "consent_status": "approved",
        "source_license": "self_collected"
    }


def build_csv_headers():
    meta_cols = [
        "timestamp", "label", "participant_id", "session_id",
        "capture_date", "detected_handedness", "has_left", "has_right",
        "recording_conditions", "consent_status", "source_license"
    ]
    left_cols = [f"L_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    right_cols = [f"R_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    return meta_cols + left_cols + right_cols


def extract_hand_features(detection_result):
    left_coords = [0.0] * 63
    right_coords = [0.0] * 63
    has_left = 0
    has_right = 0

    if detection_result.hand_landmarks:
        for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
            hand_label = detection_result.handedness[idx][0].category_name
            flat_coords = []
            for lm in hand_landmarks:
                flat_coords.extend([round(lm.x, 6), round(lm.y, 6), round(lm.z, 6)])

            if hand_label == "Left" and has_left == 0:
                left_coords = flat_coords
                has_left = 1
            elif hand_label == "Right" and has_right == 0:
                right_coords = flat_coords
                has_right = 1

    if has_left and has_right:
        detected_handedness = "Both"
    elif has_right:
        detected_handedness = "Right"
    elif has_left:
        detected_handedness = "Left"
    else:
        detected_handedness = "None"

    return detected_handedness, has_left, has_right, left_coords, right_coords


def main():
    meta = get_session_metadata()
    if meta is None:
        return

    save_dir = os.path.join("data", "raw", meta["category"])
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{meta['label']}_{meta['participant_id']}_{meta['session_id']}.csv"
    filepath = os.path.join(save_dir, filename)

    file_exists = os.path.isfile(filepath)
    existing_count = 0
    if file_exists:
        with open(filepath, "r", encoding="utf-8") as f:
            existing_count = max(0, sum(1 for _ in f) - 1)

    csv_file = open(filepath, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(build_csv_headers())

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("خطأ: تعذر فتح كاميرا اللابتوب.")
        csv_file.close()
        return

    recording = False
    sample_count = existing_count
    last_capture_time = 0.0

    print(f"\nتم تجهيز الملف: {filepath}")
    print("التحكم: [R] بدء/إيقاف التسجيل التلقائي | [C] التقاط عينة واحدة | [Q] إنهاء وحفظ")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # تحليل الصورة الأصلية غير المعكوسة للحفاظ على دقة اليمين واليسار
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        # عكس صورة العرض فقط لتكون كمرآة
        display_frame = cv2.flip(frame, 1)
        h, w, _ = display_frame.shape

        detected_handedness, has_left, has_right, left_coords, right_coords = extract_hand_features(detection_result)
        hand_detected = (has_left == 1 or has_right == 1)

        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                hand_label = detection_result.handedness[idx][0].category_name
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

                wx = int((1.0 - hand_landmarks[0].x) * w)
                wy = int(hand_landmarks[0].y * h) - 10
                cv2.putText(display_frame, hand_label, (wx, wy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        key = cv2.waitKey(1) & 0xFF
        current_time = time.time()

        if key == ord("r"):
            recording = not recording
        elif key == ord("q"):
            break

        should_capture = False
        if key == ord("c") and hand_detected:
            should_capture = True
        elif recording and hand_detected and (current_time - last_capture_time >= CAPTURE_INTERVAL):
            should_capture = True

        if should_capture:
            row = [
                datetime.now().isoformat(timespec="milliseconds"),
                meta["label"],
                meta["participant_id"],
                meta["session_id"],
                meta["capture_date"],
                detected_handedness,
                has_left,
                has_right,
                meta["recording_conditions"],
                meta["consent_status"],
                meta["source_license"]
            ] + left_coords + right_coords

            writer.writerow(row)
            sample_count += 1
            last_capture_time = current_time

        # شريط معلومات الحالة أعلى الشاشة
        status_text = "REC: ON" if recording else "REC: PAUSED (Press R)"
        status_color = (0, 0, 255) if recording else (200, 200, 200)
        cv2.rectangle(display_frame, (0, 0), (w, 75), (30, 30, 30), -1)
        cv2.putText(display_frame, f"Label: {meta['label']} | ID: {meta['participant_id']}_{meta['session_id']}",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(display_frame, f"{status_text} | Samples: {sample_count}/{TARGET_SAMPLES}",
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        cv2.imshow("Ishara AI - Data Collection", display_frame)

    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nتم حفظ {sample_count} عينة بنجاح في: {filepath}")


if __name__ == "__main__":
    main()