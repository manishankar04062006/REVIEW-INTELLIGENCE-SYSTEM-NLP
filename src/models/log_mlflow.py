
from pathlib import Path
import json
import joblib
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
TRACKING_DB = ROOT_DIR / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.as_posix()}")
mlflow.set_experiment("review-sentiment-model-comparison")


def log_experiments():
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    X_test = test_df["cleaned_comments"].fillna("").astype(str)
    y_test = test_df["score"].astype(int)

    model_names = [
        "logistic_regression",
        "multinomial_nb",
        "linear_svc"
    ]

    for model_name in model_names:
        model_path = ARTIFACT_DIR / f"{model_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model = joblib.load(model_path)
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

        report_path = ARTIFACT_DIR / f"{model_name}_report.json"
        report_path.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8"
        )

        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("model", model_name)
            mlflow.log_param("feature_extraction", "TF-IDF")
            mlflow.log_param("max_features", 20000)
            mlflow.log_param("ngram_range", "1,2")

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("macro_f1", macro_f1)

            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(report_path))

        print(
            f"{model_name}: "
            f"accuracy={accuracy:.4f}, "
            f"macro_f1={macro_f1:.4f}"
        )

    print("\nMLflow experiments logged successfully.")
    print(f"Tracking database: {TRACKING_DB}")


if __name__ == "__main__":
    log_experiments()
