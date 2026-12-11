import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

CSV_PATH = os.path.join("data", "external", "AGGREGATED_DATA.csv")
MODEL_OUT_PATH = os.path.join("models", "trained", "dynamic_gru.pth")
META_OUT_PATH = os.path.join("models", "trained", "dynamic_metadata.json")
REPORT_OUT_PATH = os.path.join("docs", "dynamic_evaluation_report.txt")

NUM_FRAMES = 10
TRAIN_AUG_PER_CLASS = 40
TEST_AUG_PER_CLASS = 10

# قاموس ترجمة الكلمات المصرية الشائعة في الملف إلى العربية للعرض والنطق
ESL_ARABIC_MAP = {
    "3amel eh": "عامل إيه",
    "3ieb": "عيب",
    "3rabia": "عربية",
    "3waz": "عاوز",
    "akhoia": "أخويا",
    "alam": "قلم",
    "bhab": "بحب",
    "bkrh": "بكرة",
    "salam": "سلام",
    "shukran": "شكراً",
    "naam": "نعم",
    "la": "لا",
    "ahlan": "أهلاً",
    "asif": "آسف",
    "bab": "باب",
    "beit": "بيت",
    "felos": "فلوس",
    "gamed": "جامد",
    "gded": "جديد",
    "helw": "حلو",
    "kbeer": "كبير",
    "keda": "كده",
    "kolo": "كله",
    "kwayes": "كويس",
    "leh": "ليه",
    "mafish": "مفيش",
    "mama": "ماما",
    "mayah": "مية",
    "mesh": "مش",
    "momken": "ممكن",
    "naharda": "النهاردة",
    "okhty": "أختي",
    "sabah el kheir": "صباح الخير",
    "sa7": "صح",
    "soghayar": "صغير",
    "ta3ban": "تعبان",
    "walahi": "والله",
    "wehesh": "وحش",
    "yalla": "يلا",
    "Idle": ""
}


def normalize_hand_3d(coords_63: np.ndarray) -> tuple[np.ndarray, float]:
    """تطبيع 21 نقطة (63 قيمة) نسبة للمعصم وأقصى مسافة، وإرجاع مؤشر وجود اليد."""
    arr = np.asarray(coords_63, dtype=np.float32).flatten()
    if np.abs(arr).sum() < 1e-4:
        return np.zeros(63, dtype=np.float32), 0.0

    points = arr.reshape(21, 3)
    wrist = points[0].copy()
    relative = points - wrist
    max_dist = float(np.max(np.linalg.norm(relative, axis=1)))

    if max_dist > 1e-6:
        normed = relative / max_dist
    else:
        normed = relative

    return normed.flatten().astype(np.float32), 1.0


def extract_sequence_from_row(row: pd.Series) -> np.ndarray:
    """استخراج تسلسل (10, 128) لليدين اليمنى واليسرى من صف واحد في الملف."""
    seq = np.zeros((NUM_FRAMES, 128), dtype=np.float32)

    for t in range(1, NUM_FRAMES + 1):
        # اليد اليسرى: i34 إلى i54 (21 نقطة)
        left_raw = []
        for idx in range(34, 55):
            left_raw.extend([
                float(row.get(f"f{t}_i{idx}_x", 0.0)),
                float(row.get(f"f{t}_i{idx}_y", 0.0)),
                float(row.get(f"f{t}_i{idx}_z", 0.0)),
            ])

        # اليد اليمنى: i55 إلى i75 (21 نقطة)
        right_raw = []
        for idx in range(55, 76):
            right_raw.extend([
                float(row.get(f"f{t}_i{idx}_x", 0.0)),
                float(row.get(f"f{t}_i{idx}_y", 0.0)),
                float(row.get(f"f{t}_i{idx}_z", 0.0)),
            ])

        left_norm, has_left = normalize_hand_3d(np.array(left_raw, dtype=np.float32))
        right_norm, has_right = normalize_hand_3d(np.array(right_raw, dtype=np.float32))

        seq[t - 1] = np.concatenate([[has_left, has_right], left_norm, right_norm])

    return seq


def augment_sequence(base_seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """توليد تنويعة واقعية من التسلسل الأساسي لمحاكاة اختلاف الأداء أمام الكاميرا."""
    seq = base_seq.copy()

    # 1. تغيير طفيف في سرعة الحركة (إزاحة زمنية بسيطة)
    if rng.random() < 0.5:
        shift = int(rng.choice([-1, 1]))
        seq = np.roll(seq, shift, axis=0)
        if shift == 1:
            seq[0] = seq[1]
        else:
            seq[-1] = seq[-2]

    # 2. تغيير طفيف في حجم الإشارة وإضافة ضوضاء طبيعية للنقاط النشطة فقط
    scale = float(rng.uniform(0.92, 1.08))
    noise = rng.normal(0.0, 0.015, size=(NUM_FRAMES, 126)).astype(np.float32)

    for t in range(NUM_FRAMES):
        if seq[t, 0] > 0.5:  # اليد اليسرى نشطة
            seq[t, 2:65] = seq[t, 2:65] * scale + noise[t, :63]
        if seq[t, 1] > 0.5:  # اليد اليمنى نشطة
            seq[t, 65:128] = seq[t, 65:128] * scale + noise[t, 63:]

    return seq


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


def main():
    if not os.path.isfile(CSV_PATH):
        print(f"Error: File not found at {CSV_PATH}")
        return

    print("=== 1. Extracting & Normalizing ESL Word Sequences ===")
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    base_sequences = {}
    for _, row in df.iterrows():
        label = str(row["CLASS"]).strip()
        base_sequences[label] = extract_sequence_from_row(row)

    # إضافة فئة السكون Idle لتمييز وقت عدم الإشارة
    base_sequences["Idle"] = np.zeros((NUM_FRAMES, 128), dtype=np.float32)

    classes = sorted(base_sequences.keys())
    label_to_idx = {lbl: idx for idx, lbl in enumerate(classes)}
    idx_to_label = {idx: lbl for idx, lbl in enumerate(classes)}

    rng_train = np.random.default_rng(42)
    rng_test = np.random.default_rng(999)

    X_train, y_train = [], []
    X_test, y_test = [], []

    for lbl in classes:
        base_seq = base_sequences[lbl]
        cls_idx = label_to_idx[lbl]

        # إضافة النسخة الأصلية + 40 تنويعة للتدريب
        X_train.append(base_seq)
        y_train.append(cls_idx)
        for _ in range(TRAIN_AUG_PER_CLASS - 1):
            X_train.append(augment_sequence(base_seq, rng_train))
            y_train.append(cls_idx)

        # توليد 10 تنويعات مستقلة للاختبار
        for _ in range(TEST_AUG_PER_CLASS):
            X_test.append(augment_sequence(base_seq, rng_test))
            y_test.append(cls_idx)

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int64)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int64)

    print(f"Classes Loaded: {len(classes)} (56 ESL Words + Idle)")
    print(f"Train Sequences: {len(X_train)} | Test Sequences: {len(X_test)} | Shape: {X_train.shape[1:]}\n")

    print("=== 2. Training Dynamic Sign GRU (PyTorch) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=32,
        shuffle=True
    )

    hidden_size = 128
    num_layers = 2
    model = DynamicSignGRU(
        input_size=128,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=len(classes)
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 50
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs}] - Train Loss: {total_loss / len(X_train):.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test).to(device))
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    report_text = classification_report(y_test, y_pred, target_names=classes, digits=4, zero_division=0)

    print(f"\n>>> Test Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}% <<<")

    os.makedirs(os.path.dirname(MODEL_OUT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(REPORT_OUT_PATH), exist_ok=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": 128,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_classes": len(classes),
        "sequence_length": NUM_FRAMES
    }, MODEL_OUT_PATH)

    display_map = {lbl: ESL_ARABIC_MAP.get(lbl.lower(), ESL_ARABIC_MAP.get(lbl, lbl)) for lbl in classes}
    metadata = {
        "model_type": "DynamicSignGRU",
        "sequence_length": NUM_FRAMES,
        "num_features": 128,
        "num_classes": len(classes),
        "classes": classes,
        "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        "label_to_arabic": display_map,
        "test_accuracy": round(float(acc), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "dataset_note": "Trained on 56 ESL canonical sequences from AGGREGATED_DATA.csv with spatial-temporal augmentation."
    }
    with open(META_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    with open(REPORT_OUT_PATH, "w", encoding="utf-8") as f:
        f.write("Ishara AI - Dynamic ESL Words GRU Evaluation Report\n")
        f.write(f"Test Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%\n")
        f.write("Note: Augmented from 56 canonical ESL word prototypes.\n\n")
        f.write(report_text)

    print(f"Saved GRU model to: {MODEL_OUT_PATH}")
    print(f"Saved metadata to: {META_OUT_PATH}")
    print(f"Saved report to: {REPORT_OUT_PATH}")


if __name__ == "__main__":
    main()