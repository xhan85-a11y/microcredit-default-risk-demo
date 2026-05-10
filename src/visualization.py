
import os
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay


def plot_feature_importance(model, feature_names, output_path):
    importance = model.feature_importances_

    plt.figure(figsize=(8, 4))
    plt.bar(feature_names, importance)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_roc_curve(model, X_test, y_test, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def ensure_output_dir():
    os.makedirs("outputs", exist_ok=True)
