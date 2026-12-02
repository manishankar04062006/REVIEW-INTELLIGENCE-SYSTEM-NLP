
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "raw" / "price_cleaned_file.csv"
REQUIRED_COLUMNS = {"comments", "cleaned_comments", "score"}
VALID_LABELS = {-1, 0, 1}


def validate_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Missing values found in required columns")

    if not set(df["score"].unique()).issubset(VALID_LABELS):
        raise ValueError("Unexpected sentiment labels found")

    if not df["score"].isin(VALID_LABELS).all():
        raise ValueError("Invalid sentiment labels found")

    print("Dataset validation passed")
    print(f"Rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("Sentiment distribution:")
    print(df["score"].value_counts().sort_index())


if __name__ == "__main__":
    validate_data()
