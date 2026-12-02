import re
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
raw_dir = ROOT_DIR / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)
csv_out = raw_dir / "price_cleaned_file.csv"

aspect_path = ROOT_DIR / "artifacts" / "aspect_analysis.csv"
if not aspect_path.exists():
    raise FileNotFoundError(f"Missing {aspect_path}")

aspect_df = pd.read_csv(aspect_path, encoding="utf-8")

# Extract unique reviews and sentiments
unique_df = aspect_df[["review", "true_review_sentiment"]].drop_duplicates().copy()
unique_df.columns = ["comments", "score"]

# Replace corrupted characters like replacement char \ufffd with standard quote
unique_df["comments"] = unique_df["comments"].astype(str).str.replace("\ufffd", "'").str.strip()

# Create clean comments
unique_df["cleaned_comments"] = (
    unique_df["comments"]
    .str.lower()
    .str.replace(r"[^a-zA-Z0-9\s']", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Filter out empty comments and ensure score is integer -1, 0, 1
unique_df = unique_df[unique_df["comments"] != ""]
unique_df = unique_df[unique_df["cleaned_comments"] != ""]
unique_df["score"] = unique_df["score"].astype(int)
unique_df = unique_df[unique_df["score"].isin([-1, 0, 1])]
unique_df = unique_df.drop_duplicates(subset=["comments", "score"])

unique_df.to_csv(csv_out, index=False, encoding="utf-8")
print(f"Created {csv_out} with {len(unique_df)} rows")
print("Score distribution:")
print(unique_df["score"].value_counts().sort_index())
