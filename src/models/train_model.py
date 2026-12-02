
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def train_models():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df["cleaned_comments"].fillna("").astype(str)
    X_test = test_df["cleaned_comments"].fillna("").astype(str)
    y_train = train_df["score"].astype(int)
    y_test = test_df["score"].astype(int)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "multinomial_nb": MultinomialNB(),
        "linear_svc": LinearSVC(class_weight="balanced")
    }

    results = []

    for name, classifier in models.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=20000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        print(f"\nModel: {name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(classification_report(
            y_test,
            predictions,
            labels=[-1, 0, 1],
            zero_division=0
        ))

        joblib.dump(pipeline, ARTIFACT_DIR / f"{name}.joblib")

        results.append({
            "model": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

    results_df = pd.DataFrame(results).sort_values(
        "macro_f1",
        ascending=False
    )

    results_df.to_csv(
        ARTIFACT_DIR / "model_comparison.csv",
        index=False
    )

    best_model_name = results_df.iloc[0]["model"]

    best_model_info = {
        "model": best_model_name,
        "path": f"artifacts/{best_model_name}.joblib",
        "selection_metric": "macro_f1"
    }

    (ARTIFACT_DIR / "best_model.json").write_text(
        json.dumps(best_model_info, indent=4),
        encoding="utf-8"
    )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"\nArtifacts saved to: {ARTIFACT_DIR}")


if __name__ == "__main__":
    train_models()
