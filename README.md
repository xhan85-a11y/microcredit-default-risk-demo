
# Microcredit Default Risk Demo

A lightweight research-style prototype for predicting microcredit loan default risk using synthetic financial behavior data.

## Project Angle
This repository focuses on a **single binary classification task**:

> Predict whether a small microcredit borrower is likely to default based on repayment behavior, income volatility, and debt burden indicators.

The project includes:
- A baseline logistic regression model
- An improved random forest classifier
- Synthetic data generation
- Evaluation metrics
- Visualization of model performance

The entire demo runs locally within a few minutes.

---

## Repository Structure

```text
microcredit-default-risk-demo/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_demo.py
  docs/
    methodology.md
  tests/
    test_basic.py
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run Demo

```bash
python experiments/run_demo.py
```

Outputs:
- Evaluation metrics
- Confusion matrices
- ROC curve
- Feature importance plot

Plots are saved in:

```text
outputs/
```

---

## Methods

### Baseline
- Logistic Regression

### Improved Method
- Random Forest Classifier

---

## Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

---

## License
MIT License
