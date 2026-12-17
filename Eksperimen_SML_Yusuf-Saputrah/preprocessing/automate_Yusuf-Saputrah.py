import argparse
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
COLUMNS = ["age", "income", "target"]


def preprocess_data(df):
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak tersedia: {sorted(missing)}")

    cleaned = df[COLUMNS].apply(pd.to_numeric, errors="coerce").dropna()
    cleaned = cleaned.loc[
        cleaned["age"].between(1, 120)
        & cleaned["income"].ge(0)
        & cleaned["income"].lt(float("inf"))
        & cleaned["target"].isin([0, 1])
    ].drop_duplicates()
    if cleaned["target"].nunique() != 2:
        raise ValueError("Dataset bersih harus berisi kelas target 0 dan 1.")
    return cleaned.astype({"age": "float64", "income": "float64", "target": "int64"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bersihkan dataset untuk pelatihan.")
    parser.add_argument("--input", type=Path, default=BASE_DIR.parent / "dataset_raw/dataset_raw.csv")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "dataset_preprocessing/dataset_preprocessing.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    cleaned = preprocess_data(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    print(f"{len(cleaned)}/{len(raw)} baris disimpan ke {args.output}")
