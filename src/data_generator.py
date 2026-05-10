
import numpy as np
import pandas as pd


def generate_synthetic_credit_data(n_samples=1200, random_state=42):
    rng = np.random.default_rng(random_state)

    income = rng.normal(3200, 900, n_samples).clip(800, 8000)
    debt_ratio = rng.uniform(0.05, 1.2, n_samples)
    missed_payments = rng.poisson(1.2, n_samples)
    savings = rng.normal(2500, 1500, n_samples).clip(0, 12000)
    employment_months = rng.integers(3, 120, n_samples)
    income_volatility = rng.uniform(0.01, 0.5, n_samples)

    risk_score = (
        1.8 * debt_ratio
        + 0.7 * missed_payments
        + 2.0 * income_volatility
        - 0.0004 * savings
        - 0.00015 * income
        - 0.008 * employment_months
    )

    probability_default = 1 / (1 + np.exp(-risk_score))

    default = rng.binomial(1, probability_default)

    df = pd.DataFrame({
        "income": income,
        "debt_ratio": debt_ratio,
        "missed_payments": missed_payments,
        "savings": savings,
        "employment_months": employment_months,
        "income_volatility": income_volatility,
        "default": default
    })

    return df
