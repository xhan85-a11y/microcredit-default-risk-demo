
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from sklearn.model_selection import train_test_split

from src.data_generator import generate_synthetic_credit_data
from src.model import get_baseline_model, get_improved_model
from src.evaluation import evaluate_model, comparison_table
from src.visualization import (
    plot_feature_importance,
    plot_roc_curve,
    ensure_output_dir
)


def main():
    ensure_output_dir()

    df = generate_synthetic_credit_data()

    X = df.drop(columns=["default"])
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    baseline = get_baseline_model()
    baseline.fit(X_train, y_train)

    improved = get_improved_model()
    improved.fit(X_train, y_train)

    baseline_results = evaluate_model(baseline, X_test, y_test)
    improved_results = evaluate_model(improved, X_test, y_test)

    table = comparison_table(baseline_results, improved_results)

    print("\n=== Model Comparison ===")
    print(table.round(4))

    plot_feature_importance(
        improved,
        X.columns,
        "outputs/feature_importance.png"
    )

    plot_roc_curve(
        improved,
        X_test,
        y_test,
        "outputs/roc_curve.png"
    )

    print("\nPlots saved to outputs/")


if __name__ == "__main__":
    main()
