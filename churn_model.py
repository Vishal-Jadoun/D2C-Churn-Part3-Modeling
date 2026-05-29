"""
============================================================================
Vishal-Jadoun | Part 3 — Churn Prediction Model & Model Card
D2C Customer Churn Intelligence & Retention Project
============================================================================
Author : Vishal Jadoun
Date   : 2025-10-01
Desc   : Train a churn prediction model using rfm_modeling_snapshot.csv.
         Implements a Logistic Regression baseline and a manually configured XGBoost
         model. Performs evaluation, business cost-based threshold tuning,
         and saves the final model pipeline and performance metrics.
============================================================================
"""

import os
import json
import pickle
import warnings
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

def main():
    print("=" * 72)
    print("VISHAL-JADOUN | PART 3 — CHURN PREDICTION PIPELINE")
    print("=" * 72)

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  1. LOAD DATA                                                         ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[1/7] Loading modeling snapshot data ...")
    df = pd.read_csv(os.path.join(DATA_DIR, "rfm_modeling_snapshot.csv"))
    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  2. PREVENT LEAKAGE & SPLIT DATA                                      ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[2/7] Splitting data by pre-defined splits ...")
    
    # Check data distribution
    print("  Split counts:")
    print(df["split"].value_counts().to_string())

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    # Define target and features
    target = "churn_next_60d"
    
    # ID and administrative columns to drop
    drop_cols = ["customer_id", "snapshot_date", "split", target]
    features = [col for col in df.columns if col not in drop_cols]

    X_train, y_train = train_df[features], train_df[target]
    X_val, y_val = val_df[features], val_df[target]
    X_test, y_test = test_df[features], test_df[target]

    print(f"  Train      size: {X_train.shape[0]:,} rows")
    print(f"  Validation size: {X_val.shape[0]:,} rows")
    print(f"  Test       size: {X_test.shape[0]:,} rows")

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  3. BUILD PIPELINE & FEATURE PREPROCESSING                            ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[3/7] Setting up feature engineering and imputation pipeline ...")

    # Group features by type
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()

    print(f"  Categorical features ({len(cat_cols)}): {cat_cols}")
    print(f"  Numerical features ({len(num_cols)}): {num_cols[:6]} ...")

    # Define pipeline components
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ])

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  4. TRAIN MODELS (BASELINE vs XGBOOST)                                ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[4/7] Training models ...")

    # ── Model A: Logistic Regression Baseline ──────────────────────────────
    print("  A. Training Logistic Regression Baseline ...")
    lr_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced"))
    ])
    lr_pipeline.fit(X_train, y_train)

    # ── Model B: Manually Configured XGBoost Classifier ──────────────────────────────────
    print("  B. Training Manually Configured XGBoost Classifier ...")
    
    # Scale positive class weight to handle imbalance
    scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()
    
    xgb_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            random_state=42,
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="logloss"
        ))
    ])
    xgb_pipeline.fit(X_train, y_train)

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  5. EVALUATION AND THRESHOLD TUNING                                   ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[5/7] Evaluating models on validation set ...")

    def get_metrics(y_true, y_pred, y_prob):
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "auc": roc_auc_score(y_true, y_prob),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        }

    # Evaluate baseline
    lr_prob_val = lr_pipeline.predict_proba(X_val)[:, 1]
    lr_pred_val = lr_pipeline.predict(X_val)
    lr_metrics = get_metrics(y_val, lr_pred_val, lr_prob_val)
    
    print(f"  Logistic Regression Validation:")
    print(f"    Accuracy : {lr_metrics['accuracy']:.4f}")
    print(f"    Precision: {lr_metrics['precision']:.4f}")
    print(f"    Recall   : {lr_metrics['recall']:.4f}")
    print(f"    F1-Score : {lr_metrics['f1']:.4f}")
    print(f"    ROC-AUC  : {lr_metrics['auc']:.4f}")

    # Evaluate XGBoost
    xgb_prob_val = xgb_pipeline.predict_proba(X_val)[:, 1]
    xgb_pred_val = (xgb_prob_val >= 0.5).astype(int)
    xgb_metrics = get_metrics(y_val, xgb_pred_val, xgb_prob_val)
    
    print(f"  XGBoost Validation (Default 0.5 threshold):")
    print(f"    Accuracy : {xgb_metrics['accuracy']:.4f}")
    print(f"    Precision: {xgb_metrics['precision']:.4f}")
    print(f"    Recall   : {xgb_metrics['recall']:.4f}")
    print(f"    F1-Score : {xgb_metrics['f1']:.4f}")
    print(f"    ROC-AUC  : {xgb_metrics['auc']:.4f}")

    # ── Threshold Tuning based on Business Costs ──────────────────────────
    # Cost Assumptions:
    # False Negative (Unidentified Churner) costs LTV loss = ₹1,000
    # False Positive (Unnecessary Incentive given) costs marketing cost = ₹200
    print("\n  Tuning threshold to minimize business costs on validation set ...")
    print("    Business Rules: Cost(FN) = INR 1,000 | Cost(FP) = INR 200")
    
    thresholds = np.linspace(0.1, 0.9, 81)
    best_thresh = 0.5
    min_cost = float("inf")
    best_metrics = None

    for thresh in thresholds:
        preds = (xgb_prob_val >= thresh).astype(int)
        cm = confusion_matrix(y_val, preds)
        tn, fp, fn, tp = cm.ravel()
        cost = fn * 1000 + fp * 200
        if cost < min_cost:
            min_cost = cost
            best_thresh = thresh
            best_metrics = get_metrics(y_val, preds, xgb_prob_val)
            best_metrics["business_cost"] = float(cost)

    print(f"    Optimal Threshold : **{best_thresh:.2f}**")
    print(f"    Minimum Business Cost: INR {min_cost:,.2f} (vs Default Threshold cost: INR {xgb_metrics['confusion_matrix']['fn']*1000 + xgb_metrics['confusion_matrix']['fp']*200:,.2f})")
    print(f"    Adjusted Recall   : {best_metrics['recall']:.4f} (increased to catch more churners)")
    print(f"    Adjusted F1-Score : {best_metrics['f1']:.4f}")

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  6. VERIFY ON TEST SET (FINAL EVALUATION)                             ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[6/7] Evaluating final model on hold-out Test Set ...")
    xgb_prob_test = xgb_pipeline.predict_proba(X_test)[:, 1]
    xgb_pred_test = (xgb_prob_test >= best_thresh).astype(int)
    test_metrics = get_metrics(y_test, xgb_pred_test, xgb_prob_test)
    test_metrics["business_cost"] = float(test_metrics["confusion_matrix"]["fn"] * 1000 + test_metrics["confusion_matrix"]["fp"] * 200)

    print(f"  XGBoost Final Test Metrics:")
    print(f"    Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"    Precision: {test_metrics['precision']:.4f}")
    print(f"    Recall   : {test_metrics['recall']:.4f}")
    print(f"    F1-Score : {test_metrics['f1']:.4f}")
    print(f"    ROC-AUC  : {test_metrics['auc']:.4f}")
    print(f"    Cost     : INR {test_metrics['business_cost']:,.2f}")

    # ╔═════════════════════════════════════════════════════════════════════════╗
    # ║  7. EXTRACT FEATURE IMPORTANCE & SAVE MODEL                             ║
    # ╚═════════════════════════════════════════════════════════════════════════╝
    print("\n[7/7] Extracting top features and saving assets ...")

    # Extract feature importance from XGBoost
    ohe_cols = (xgb_pipeline.named_steps["preprocessor"]
                .named_transformers_["cat"]
                .named_steps["onehot"]
                .get_feature_names_out(cat_cols).tolist())
    all_feature_names = num_cols + ohe_cols

    importances = xgb_pipeline.named_steps["classifier"].feature_importances_
    feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)
    
    print("  Top 10 Feature Importances:")
    print(feat_imp.head(10).to_string())

    # Save pipeline
    # Add metadata to model pipeline object
    xgb_pipeline.optimal_threshold = float(best_thresh)
    xgb_pipeline.feature_names = features
    xgb_pipeline.categorical_features = cat_cols
    xgb_pipeline.numerical_features = num_cols

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(xgb_pipeline, f)
    print(f"  Model saved to: {MODEL_PATH}")

    # Save metrics
    metrics_out = {
        "optimal_threshold": float(best_thresh),
        "baseline_validation": lr_metrics,
        "xgboost_validation_default": xgb_metrics,
        "xgboost_validation_tuned": best_metrics,
        "xgboost_test": test_metrics,
        "top_features": feat_imp.head(10).to_dict()
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=4)
    print(f"  Metrics saved to: {METRICS_PATH}")

    print("\n" + "=" * 72)
    print("Part 3 script completed successfully! — Vishal Jadoun")
    print("=" * 72)

if __name__ == "__main__":
    main()
