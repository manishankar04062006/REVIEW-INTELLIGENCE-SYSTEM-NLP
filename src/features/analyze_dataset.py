
from pathlib import Path
import pandas as pd

try:
    from src.features.aspect_extraction import analyze_review
except ModuleNotFoundError:
    from aspect_extraction import analyze_review

ROOT_DIR = Path(__file__).resolve().parents[2]
TEST_PATH = ROOT_DIR / "data" / "processed" / "test.csv"
OUTPUT_PATH = ROOT_DIR / "artifacts" / "aspect_analysis.csv"

df = pd.read_csv(TEST_PATH)
results = []

for _, row in df.iterrows():
    review = row.get("comments", "")

    for result in analyze_review(review):
        results.append({
            "review": review,
            "true_review_sentiment": int(row["score"]),
            "aspect": result["aspect"],
            "aspect_sentence": result["sentence"],
            "aspect_sentiment": result["sentiment"]
        })

results_df = pd.DataFrame(
    results,
    columns=[
        "review",
        "true_review_sentiment",
        "aspect",
        "aspect_sentence",
        "aspect_sentiment"
    ]
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)

print(f"Total reviews processed: {len(df)}")
print(f"Aspect records generated: {len(results_df)}")
print(f"Reviews with detected aspects: {results_df['review'].nunique() if not results_df.empty else 0}")

if not results_df.empty:
    print("\nAspect counts:")
    print(results_df["aspect"].value_counts().to_string())

    print("\nAspect sentiment counts:")
    print(results_df["aspect_sentiment"].value_counts().to_string())

print(f"\nOutput saved to: {OUTPUT_PATH}")
