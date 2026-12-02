
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"


def evaluate_model():
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    with open(ARTIFACT_DIR / "best_model.json", encoding="utf-8") as file:
        model_info = json.load(file)

    model = joblib.load(ROOT_DIR / model_info["path"])

    X_test = test_df["cleaned_comments"].fillna("").astype(str)
    y_test = test_df["score"].astype(int)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[-1, 0, 1],
        target_names=["Negative", "Neutral", "Positive"],
        output_dict=True,
        zero_division=0
    )

    print("Best model:", model_info["model"])
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[-1, 0, 1],
        target_names=["Negative", "Neutral", "Positive"],
        zero_division=0
    ))

    with open(
        ARTIFACT_DIR / "evaluation_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                "model": model_info["model"],
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "classification_report": report
            },
            file,
            indent=4
        )

    matrix = confusion_matrix(y_test, predictions, labels=[-1, 0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Negative", "Neutral", "Positive"]
    )
    display.plot(values_format="d")
    plt.title("Linear SVM Confusion Matrix")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print("\nSaved evaluation report and confusion matrix.")
    print("Output folder:", ARTIFACT_DIR)


if __name__ == "__main__":
    evaluate_model()
