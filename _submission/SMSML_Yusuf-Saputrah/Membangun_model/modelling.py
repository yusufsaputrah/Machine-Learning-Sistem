from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATASET = Path(__file__).with_name("dataset_preprocessing.csv")


def load_split():
    df = pd.read_csv(DATASET)
    return train_test_split(
        df.drop(columns="target").astype("float64"),
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )


def train():
    X_train, X_test, y_train, y_test = load_split()
    mlflow.sklearn.autolog()
    with mlflow.start_run(run_name="Basic_RandomForest"):
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        mlflow.log_metric("test_accuracy", accuracy)
        print(f"Holdout accuracy: {accuracy:.4f} (n={len(y_test)})")


if __name__ == "__main__":
    train()
