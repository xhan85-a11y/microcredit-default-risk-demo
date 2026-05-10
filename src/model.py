
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def get_baseline_model():
    return LogisticRegression(max_iter=1000)


def get_improved_model():
    return RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        random_state=42
    )
