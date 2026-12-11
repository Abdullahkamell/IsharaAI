import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/mediapipe/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

def main():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("خطأ: تعذر فتح كاميرا اللابتوب.")
        return

    print("الكاميرا تعمل بنجاح. اضغط على مفتاح 'q' للخروج.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. تمرير الصورة الأصلية (غير المعكوسة) إلى MediaPipe لقراءة اليد اليمنى واليسرى بدقة
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        # 2. عكس الصورة للعرض على الشاشة فقط لتكون مريحة لك كمرآة
        display_frame = cv2.flip(frame, 1)
        h, w, _ = display_frame.shape

        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                handedness = detection_result.handedness[idx][0].category_name

                # رسم الخطوط مع عكس إحداثي X ليتطابق مع شاشة العرض المعكوسة
                for start_idx, end_idx in HAND_CONNECTIONS:
                    x1 = int((1.0 - hand_landmarks[start_idx].x) * w)
                    y1 = int(hand_landmarks[start_idx].y * h)
                    x2 = int((1.0 - hand_landmarks[end_idx].x) * w)
                    y2 = int(hand_landmarks[end_idx].y * h)
                    cv2.line(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # رسم النقاط الـ 21
                for lm in hand_landmarks:
                    cx = int((1.0 - lm.x) * w)
                    cy = int(lm.y * h)
                    cv2.circle(display_frame, (cx, cy), 4, (0, 0, 255), -1)

                # عرض نوع اليد الصحيح (Right / Left) عند المعصم
                wrist_x = int((1.0 - hand_landmarks[0].x) * w)
                wrist_y = int(hand_landmarks[0].y * h) - 10
                cv2.putText(display_frame, handedness, (wrist_x, wrist_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Ishara AI - Hand Landmark Test", display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()