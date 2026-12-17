from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from modelling import load_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def training_metrics(model, X_train, y_train):
    predictions = model.predict(X_train)
    probabilities = model.predict_proba(X_train)
    accuracy = accuracy_score(y_train, predictions)
    return {
        "training_score": accuracy,
        "training_accuracy_score": accuracy,
        "training_precision_score": precision_score(y_train, predictions, average="weighted", zero_division=0),
        "training_recall_score": recall_score(y_train, predictions, average="weighted", zero_division=0),
        "training_f1_score": f1_score(y_train, predictions, average="weighted", zero_division=0),
        "training_log_loss": log_loss(y_train, probabilities, labels=model.classes_),
        "training_roc_auc": roc_auc_score(y_train, probabilities[:, 1]),
    }


def log_evaluation_artifacts(model, X_test, y_test, predictions):
    with TemporaryDirectory() as directory:
        path = Path(directory)

        fig, ax = plt.subplots()
        sns.heatmap(
            confusion_matrix(y_test, predictions, labels=model.classes_),
            annot=True,
            fmt="d",
            xticklabels=model.classes_,
            yticklabels=model.classes_,
            ax=ax,
        )
        ax.set(xlabel="Predicted", ylabel="Actual", title="Holdout confusion matrix")
        fig.savefig(path / "test_confusion_matrix.png", bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.barh(X_test.columns, model.feature_importances_)
        ax.set_title("Random Forest feature importance")
        fig.savefig(path / "feature_importance.png", bbox_inches="tight")
        plt.close(fig)

        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        pd.DataFrame(report).transpose().to_csv(path / "classification_report.csv")
        mlflow.log_artifacts(str(path))


def train_tuning():
    X_train, X_test, y_train, y_test = load_split()
    folds = min(5, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Setiap kelas harus memiliki minimal dua baris pada data latih untuk tuning.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    mlflow.set_experiment("Advance_Tuning_RandomForest")

    best_score = float("-inf")
    best_params = {}
    for n_estimators, max_depth in product([50, 100, 150], [None, 10, 20]):
        params = {"n_estimators": n_estimators, "max_depth": max_depth}
        model = RandomForestClassifier(**params, random_state=42)
        with mlflow.start_run(run_name=f"RF_n{n_estimators}_d{max_depth}"):
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", error_score="raise")
            score = float(scores.mean())
            mlflow.log_params({**params, "cv_folds": folds})
            mlflow.log_metrics({"cv_accuracy": score, "cv_accuracy_std": float(scores.std())})
            if score > best_score:
                best_score, best_params = score, params

    with mlflow.start_run(run_name="Best_Model_Artifacts") as run:
        model = RandomForestClassifier(**best_params, random_state=42).fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        mlflow.log_params({**model.get_params(), "holdout_rows": len(y_test)})
        mlflow.log_metrics({**training_metrics(model, X_train, y_train), "cv_accuracy": best_score, "test_accuracy": accuracy})
        mlflow.sklearn.log_model(model, "best_model", input_example=X_train.head(1))
        log_evaluation_artifacts(model, X_test, y_test, predictions)
        print(f"Run {run.info.run_id} | CV: {best_score:.4f} | holdout: {accuracy:.4f} (n={len(y_test)})")


if __name__ == "__main__":
    train_tuning()
