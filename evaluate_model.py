"""
evaluate_model.py

Automated model evaluation and cross-validation script for a tabular
classification dataset.

Dataset:
    Breast Cancer Wisconsin Diagnostic Dataset, available through
    scikit-learn's public datasets module.

Models evaluated:
    1. LogisticRegression
    2. RandomForestClassifier

The script:
    - Loads the dataset into a pandas DataFrame
    - Splits data into train and test sets using stratified sampling
    - Builds reusable preprocessing/model pipelines
    - Trains each model
    - Evaluates each model on the test set
    - Performs k-fold cross-validation on the training set
    - Prints metrics clearly
    - Returns a pandas DataFrame when imported and called from a notebook

Usage:
    python evaluate_model.py

Notebook usage:
    from evaluate_model import run_evaluation
    results_df = run_evaluation()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


@dataclass(frozen=True)
class DatasetBundle:
    """Container for features, target, and metadata."""

    X: pd.DataFrame
    y: pd.Series
    target_names: List[str]
    feature_names: List[str]


def load_dataset() -> DatasetBundle:
    """
    Load the Breast Cancer Wisconsin Diagnostic Dataset.

    Returns:
        DatasetBundle: Features, target, class names, and feature names.
    """
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target.rename("target")

    return DatasetBundle(
        X=X,
        y=y,
        target_names=[str(name) for name in dataset.target_names],
        feature_names=list(dataset.feature_names),
    )


def get_models() -> Dict[str, Pipeline]:
    """
    Define model pipelines.

    Logistic regression benefits from feature scaling, while random forest does
    not require scaling. Both are wrapped in Pipeline objects for consistency.

    Returns:
        Dict[str, Pipeline]: Mapping of model names to scikit-learn pipelines.
    """
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            steps=[
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=None,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                )
            ]
        ),
    }


def evaluate_on_test_set(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """
    Calculate classification metrics on the holdout test set.

    Args:
        model: Trained scikit-learn model or pipeline.
        X_test: Test feature matrix.
        y_test: Test labels.

    Returns:
        Dict[str, float]: Accuracy, precision, recall, and F1-score.
    """
    y_pred = model.predict(X_test)

    return {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred, zero_division=0),
        "test_recall": recall_score(y_test, y_pred, zero_division=0),
        "test_f1": f1_score(y_test, y_pred, zero_division=0),
    }


def evaluate_with_cross_validation(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
) -> Dict[str, float]:
    """
    Run stratified k-fold cross-validation on training data.

    Args:
        model: scikit-learn model or pipeline.
        X_train: Training feature matrix.
        y_train: Training labels.
        cv_folds: Number of cross-validation folds.

    Returns:
        Dict[str, float]: Mean and standard deviation for each CV metric.
    """
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )

    metrics: Dict[str, float] = {}
    for metric_name in scoring.keys():
        scores = cv_results[f"test_{metric_name}"]
        metrics[f"cv_{metric_name}_mean"] = float(np.mean(scores))
        metrics[f"cv_{metric_name}_std"] = float(np.std(scores))

    return metrics


def run_evaluation(print_output: bool = True) -> pd.DataFrame:
    """
    Execute the full automated model evaluation workflow.

    Args:
        print_output: Whether to print formatted output to the console.

    Returns:
        pd.DataFrame: One-row-per-model summary of test and CV metrics.
    """
    data = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        data.X,
        data.y,
        test_size=TEST_SIZE,
        stratify=data.y,
        random_state=RANDOM_STATE,
    )

    if print_output:
        print("Automated Model Evaluation and Cross-Validation")
        print("=" * 58)
        print("Dataset: Breast Cancer Wisconsin Diagnostic Dataset")
        print(f"Task type: Binary classification")
        print(f"Rows: {data.X.shape[0]}")
        print(f"Features: {data.X.shape[1]}")
        print(f"Target classes: {data.target_names}")
        print(f"Train size: {X_train.shape[0]}")
        print(f"Test size: {X_test.shape[0]}")
        print(f"Cross-validation folds: {CV_FOLDS}")
        print()

    rows = []
    models = get_models()

    for model_name, model in models.items():
        fitted_model = model.fit(X_train, y_train)

        test_metrics = evaluate_on_test_set(fitted_model, X_test, y_test)
        cv_metrics = evaluate_with_cross_validation(model, X_train, y_train, cv_folds=CV_FOLDS)

        row = {
            "model": model_name,
            **test_metrics,
            **cv_metrics,
        }
        rows.append(row)

        if print_output:
            print(model_name)
            print("-" * len(model_name))
            print("Holdout test metrics:")
            print(f"  Accuracy : {test_metrics['test_accuracy']:.4f}")
            print(f"  Precision: {test_metrics['test_precision']:.4f}")
            print(f"  Recall   : {test_metrics['test_recall']:.4f}")
            print(f"  F1-score : {test_metrics['test_f1']:.4f}")
            print("Cross-validation metrics, mean ± std:")
            print(
                f"  Accuracy : {cv_metrics['cv_accuracy_mean']:.4f} "
                f"± {cv_metrics['cv_accuracy_std']:.4f}"
            )
            print(
                f"  Precision: {cv_metrics['cv_precision_mean']:.4f} "
                f"± {cv_metrics['cv_precision_std']:.4f}"
            )
            print(
                f"  Recall   : {cv_metrics['cv_recall_mean']:.4f} "
                f"± {cv_metrics['cv_recall_std']:.4f}"
            )
            print(
                f"  F1-score : {cv_metrics['cv_f1_mean']:.4f} "
                f"± {cv_metrics['cv_f1_std']:.4f}"
            )
            print()

    results_df = pd.DataFrame(rows)

    if print_output:
        print("Summary table")
        print("-" * 58)
        print(results_df.round(4).to_string(index=False))

    return results_df


if __name__ == "__main__":
    run_evaluation(print_output=True)
