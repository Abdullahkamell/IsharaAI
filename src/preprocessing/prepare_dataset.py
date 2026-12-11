import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.normalize import normalize_single_hand

RAW_CSV_PATH = os.path.join("data", "external", "ArSL_dataset.csv")
OUTPUT_CSV_PATH = os.path.join("data", "processed", "landmarks", "static_landmarks_clean.csv")


def main():
    if not os.path.isfile(RAW_CSV_PATH):
        print(f"خطأ: لم يتم العثور على الملف في المسار: {RAW_CSV_PATH}")
        return

    print("=== 1. قراءة وفحص ملف البيانات ===")
    # اكتشاف الفاصل تلقائياً (؛ أو ،)
    df = pd.read_csv(RAW_CSV_PATH, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    print(f"عدد الصفوف الإجمالي: {len(df)} | عدد الأعمدة بعد فصل الفاصلة المنقوطة: {len(df.columns)}")

    # تحديد عمود الفئة (Sign)
    label_col = "Sign" if "Sign" in df.columns else df.columns[0]
    print(f"تم تحديد عمود الفئة: '{label_col}'")

    # تحديد أعمدة إحداثيات اليد الـ 21 (x0, y0 ... x20, y20) وتجاهل الأعمدة الإضافية
    expected_2d_cols = [f"{axis}{i}" for i in range(21) for axis in ("x", "y")]
    expected_3d_cols = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

    if all(col in df.columns for col in expected_3d_cols):
        coord_cols = expected_3d_cols
    elif all(col in df.columns for col in expected_2d_cols):
        coord_cols = expected_2d_cols
    else:
        missing = [c for c in expected_2d_cols if c not in df.columns]
        print(f"خطأ: أعمدة الإحداثيات المطلوبة غير مكتملة. الأعمدة الناقصة: {missing}")
        return

    print(f"عدد أعمدة الإحداثيات المختارة للتطبيع: {len(coord_cols)} عمود (21 نقطة × 2 إحداثي)")

    # تنظيف البيانات وتحويل الإحداثيات إلى أرقام
    clean_df = df[coord_cols].apply(pd.to_numeric, errors="coerce")
    clean_df["label"] = df[label_col].astype(str).str.strip()

    before_drop = len(clean_df)
    clean_df = clean_df.dropna()

    # استبعاد الصفوف الصفرية بالكامل
    non_zero_mask = (clean_df[coord_cols].abs().sum(axis=1) > 1e-5)
    clean_df = clean_df[non_zero_mask].reset_index(drop=True)
    print(f"الصفوف الصالحة بعد التنظيف: {len(clean_df)} (تم استبعاد {before_drop - len(clean_df)} صف)")

    print("\n=== 2. تطبيق التطبيع (Wrist-Relative & Scale Normalization) ===")
    raw_matrix = clean_df[coord_cols].to_numpy(dtype=np.float32)
    normalized_matrix = np.vstack([normalize_single_hand(row) for row in raw_matrix])

    out_df = pd.DataFrame(normalized_matrix, columns=coord_cols)
    out_df["label"] = clean_df["label"].values

    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
    out_df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")

    print(f"\nتم حفظ البيانات المعالجة بنجاح في: {OUTPUT_CSV_PATH}")
    print(f"عدد الفئات (Classes) الفريدة: {out_df['label'].nunique()}")
    print("\nتوزيع العينات لكل فئة (أول 10 فئات):")
    print(out_df["label"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()