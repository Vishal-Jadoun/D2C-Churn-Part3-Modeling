# Part 3 — Churn Prediction Model & Model Card

**Author:** Vishal Jadoun  
**Project:** D2C Customer Churn Intelligence & Retention  
**Snapshot Date:** 2025-09-30  

---

This repository contains the code, data, and documentation for **Part 3** of the D2C Customer Churn Intelligence & Retention Capstone. The goal of this part is to train, optimize, and document a machine learning classifier that can predict whether a customer will churn within the next 60 days.

## Repository Contents

1. **`churn_model.py`**: A complete, leakage-free Python pipeline that splits the dataset, imputes missing values, scales numerical features, encodes categoricals, trains a Baseline Logistic Regression and a manually configured XGBoost Classifier, performs cost-based threshold tuning, and saves trained models and metrics.
2. **`model.pkl`**: The saved trained XGBoost model pipeline, including optimal threshold metadata and column mapping parameters.
3. **`metrics.json`**: Model performance statistics on baseline validation, tuned validation, and test datasets, along with feature importance dictionaries.
4. **`error_analysis.md`**: A detailed deep-dive analyzing 5 False Positive and 5 False Negative cases directly from our hold-out test set, identifying root causes of model errors.
5. **`model_card.md`**: A comprehensive Model Card covering training data, model metadata, cost justification, ethical guidelines, responsible use instructions, and a monitoring/retraining strategy.
6. **`requirements.txt`**: List of dependencies for scikit-learn, xgboost, pandas, numpy.

## Installation & Setup

Ensure you have Python 3.8+ and pip installed. Run:

```bash
pip install -r requirements.txt
```

## Running the Pipeline

To execute the training script, perform threshold optimization, and export all metrics and model artifacts:

```bash
# Enable UTF-8 encoding in Windows PowerShell
$env:PYTHONIOENCODING="utf-8"

# Train the model
python churn_model.py
```

## Model Evaluation Highlights

Using the cost-tuned threshold of **`0.17`** (optimized for ₹1,000 FN and ₹200 FP costs), the XGBoost model achieved excellent results on the test set:
- **ROC-AUC**: `0.8705` (Excellent class separation)
- **Recall (Sensitivity)**: `94.64%` (Successfully caught 94.6% of all true churners)
- **Precision**: `63.86%`
- **F1-Score**: `0.7626`
- **Business Cost Savings**: Reduced overall churn leakage costs by **36.8%** on validation data compared to the standard 0.50 threshold.

---
*Developed by Vishal Jadoun — Churn Prediction Lead*
