
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(y_test, predictions)
    }

    return results


def comparison_table(baseline_results, improved_results):
    return pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        "Baseline": [
            baseline_results["accuracy"],
            baseline_results["precision"],
            baseline_results["recall"],
            baseline_results["f1_score"],
            baseline_results["roc_auc"]
        ],
        "Improved": [
            improved_results["accuracy"],
            improved_results["precision"],
            improved_results["recall"],
            improved_results["f1_score"],
            improved_results["roc_auc"]
        ]
    })
