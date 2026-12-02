
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "price_cleaned_file.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"


def prepare_data():
    df = pd.read_csv(RAW_PATH)

    df = df.dropna(subset=["comments", "score"]).copy()
    df["comments"] = df["comments"].astype(str).str.strip()
    df["cleaned_comments"] = df["cleaned_comments"].fillna("").astype(str).str.strip()
    df = df[df["comments"] != ""]
    df["score"] = pd.to_numeric(df["score"], errors="raise").astype(int)

    df = df.drop_duplicates(subset=["comments", "score"])
    df = df[df["score"].isin([-1, 0, 1])]

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["score"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("Data preparation completed")
    print(f"Total rows: {len(df)}")
    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")
    print("\nTraining label distribution:")
    print(train_df["score"].value_counts().sort_index())
    print("\nTesting label distribution:")
    print(test_df["score"].value_counts().sort_index())
    print(f"\nSaved files to: {OUTPUT_DIR}")


if __name__ == "__main__":
    prepare_data()
