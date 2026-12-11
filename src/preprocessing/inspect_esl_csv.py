import os
import pandas as pd

CSV_PATH = os.path.join("data", "external", "AGGREGATED_DATA.csv")


def main():
    if not os.path.isfile(CSV_PATH):
        print(f"Error: File not found at {CSV_PATH}")
        return

    print("=== Inspecting AGGREGATED_DATA.csv ===")
    df = pd.read_csv(CSV_PATH, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\nFirst 15 columns:\n{df.columns.tolist()[:15]}")
    print(f"\nLast 10 columns:\n{df.columns.tolist()[-10:]}")

    # فحص الأعمدة النصية أو التصنيفية
    non_numeric = df.select_dtypes(exclude=["number"]).columns.tolist()
    print(f"\nNon-numeric columns: {non_numeric}")
    for col in non_numeric:
        uniques = df[col].dropna().unique()
        print(f"  - '{col}': {len(uniques)} unique values | Sample: {uniques[:8].tolist()}")

    # فحص الأعمدة الرقمية التي قد تمثل رقم الفيديو أو رقم الإطار
    id_candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ("id", "video", "sample", "frame", "seq", "clip", "class", "label", "sign", "word"))
    ]
    print(f"\nPotential ID / Label / Frame columns: {id_candidates}")
    for col in id_candidates:
        if col not in non_numeric:
            uniques = df[col].dropna().unique()
            print(f"  - '{col}' (numeric): {len(uniques)} unique values | Min={df[col].min()}, Max={df[col].max()}")

    print("\nFirst 2 rows (first 10 columns):")
    print(df.iloc[:2, :10].to_string())


if __name__ == "__main__":
    main()