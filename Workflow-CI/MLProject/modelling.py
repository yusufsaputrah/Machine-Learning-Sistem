import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATASET = Path(__file__).parent / "dataset_preprocessing/dataset_preprocessing.csv"


def train(n_estimators):
    df = pd.read_csv(DATASET)
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns="target").astype("float64"),
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )
    with mlflow.start_run(run_name="MLProject_RandomForest") as run:
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        mlflow.log_params({"n_estimators": n_estimators, "holdout_rows": len(y_test)})
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model", input_example=X_train.head(1))
        print(f"Holdout accuracy: {accuracy:.4f} (n={len(y_test)})")

    run_id_file = os.getenv("MODEL_RUN_ID_FILE")
    if run_id_file:
        Path(run_id_file).write_text(run.info.run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=100)
    train(parser.parse_args().n_estimators)
