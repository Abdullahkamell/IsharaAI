import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

DATA_PATH = os.path.join("data", "processed", "landmarks", "static_landmarks_clean.csv")
MODEL_OUT_PATH = os.path.join("models", "trained", "static_model.pkl")
META_OUT_PATH = os.path.join("models", "trained", "static_metadata.json")
REPORT_OUT_PATH = os.path.join("docs", "static_evaluation_report.txt")
CM_OUT_PATH = os.path.join("docs", "static_confusion_matrix.csv")

# خريطة تحويل أسماء الفئات إلى الحروف العربية للعرض والنطق لاحقاً
ARABIC_LABEL_MAP = {
    "Alef": "أ", "Alif": "أ",
    "Ba2": "ب", "Baa": "ب",
    "Ta2": "ت", "Taa": "ت",
    "Tha2": "ث", "Thaa": "ث",
    "Jeem": "ج", "Geem": "ج",
    "Ha2": "ح", "Haa": "ح",
    "Kha2": "خ", "Khaa": "خ",
    "Dal": "د",
    "Thal": "ذ", "Dhal": "ذ",
    "Ra2": "ر", "Raa": "ر",
    "Zay": "ز", "Zain": "ز",
    "Seen": "س",
    "Sheen": "ش",
    "Sad": "ص", "9ad": "ص",
    "Dad": "ض", "9'ad": "ض",
    "TTa2": "ط", "Ta": "ط",
    "Za2": "ظ", "Dha": "ظ",
    "3ayn": "ع", "Ayn": "ع",
    "Ghayn": "غ", "Ghain": "غ",
    "Fa2": "ف", "Faa": "ف",
    "9af": "ق", "Qaf": "ق",
    "Kaf": "ك",
    "Lam": "ل",
    "Meem": "م",
    "Noon": "ن",
    "Haa_end": "هـ", "Ha": "هـ",
    "Waw": "و",
    "Ya2": "ي", "Yaa": "ي",
    "Space": "[مسافة]",
    "Delete": "[مسح]",
    "Finish": "[إنهاء]"
}


def main():
    if not os.path.isfile(DATA_PATH):
        print(f"Error: Processed dataset not found at {DATA_PATH}")
        return

    print("=== 1. Loading Processed Dataset ===")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    feature_cols = [c for c in df.columns if c != "label"]

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y_raw = df["label"].astype(str).values

    classes = sorted(np.unique(y_raw).tolist())
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    idx_to_label = {idx: label for idx, label in enumerate(classes)}
    y = np.array([label_to_idx[lbl] for lbl in y_raw], dtype=np.int64)

    print(f"Total Samples: {len(X)} | Features: {X.shape[1]} | Classes: {len(classes)}")

    # تقسيم طبقي 80% تدريب و 20% اختبار لضمان تمثيل جميع الحروف
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train Set: {len(X_train)} samples | Test Set: {len(X_test)} samples\n")

    # تعريف النماذج الثلاثة للمقارنة
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "MLP_NeuralNet": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42
        ),
        "SVM_RBF": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    }

    print("=== 2. Training & Benchmarking Models ===")
    results = {}
    best_name = None
    best_f1 = -1.0
    best_model = None

    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        t1 = time.time()
        y_pred = model.predict(X_test)
        infer_ms = ((time.time() - t1) / len(X_test)) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        weighted_f1 = f1_score(y_test, y_pred, average="weighted")

        results[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "train_sec": round(train_time, 2),
            "infer_ms_per_sample": round(infer_ms, 4)
        }

        print(
            f"[{name:14s}] Accuracy: {acc*100:6.2f}% | "
            f"Macro F1: {macro_f1*100:6.2f}% | "
            f"Train: {train_time:5.2f}s | Latency: {infer_ms:.4f} ms/sample"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_model = model

    print(f"\n>>> Best Model Selected: {best_name} (Macro F1: {best_f1*100:.2f}%) <<<\n")

    # إنشاء تقرير التقييم التفصيلي ومصفوفة الالتباس للنموذج الأفضل
    y_best_pred = best_model.predict(X_test)
    report_text = classification_report(
        y_test, y_best_pred, target_names=classes, digits=4
    )
    cm = confusion_matrix(y_test, y_best_pred)

    os.makedirs(os.path.dirname(MODEL_OUT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(REPORT_OUT_PATH), exist_ok=True)

    # حفظ النموذج الأفضل
    joblib.dump(best_model, MODEL_OUT_PATH)

    # حفظ الإعدادات وترتيب الفئات وخريطة الحروف العربية
    display_map = {lbl: ARABIC_LABEL_MAP.get(lbl, lbl) for lbl in classes}
    metadata = {
        "best_model_name": best_name,
        "num_classes": len(classes),
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "normalization": "wrist_relative_max_distance_2d",
        "classes": classes,
        "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        "label_to_arabic": display_map,
        "benchmark_results": results
    }
    with open(META_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # حفظ تقرير التقييم ومصفوفة الالتباس للتوثيق
    with open(REPORT_OUT_PATH, "w", encoding="utf-8") as f:
        f.write(f"Ishara AI - Static Model Evaluation Report\n")
        f.write(f"Selected Model: {best_name}\n")
        f.write(f"Benchmark Summary:\n{json.dumps(results, indent=2)}\n\n")
        f.write("Per-Class Classification Report:\n")
        f.write(report_text)

    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(CM_OUT_PATH, encoding="utf-8-sig")

    print(f"Saved model to: {MODEL_OUT_PATH}")
    print(f"Saved metadata to: {META_OUT_PATH}")
    print(f"Saved report to: {REPORT_OUT_PATH}")
    print(f"Saved confusion matrix to: {CM_OUT_PATH}")


if __name__ == "__main__":
    main()