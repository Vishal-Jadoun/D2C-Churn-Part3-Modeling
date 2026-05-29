# Model Card — Vishal-Jadoun Churn Prediction Model

## 1. Model Details
* **Author**: Vishal Jadoun
* **Date**: 2025-10-01
* **Model Type**: XGBoost Binary Classifier Pipeline (with standard scaling, median imputation, and one-hot encoding)
* **Model Version**: `1.0.0`
* **Artifact**: `model.pkl`
* **Source Code**: `churn_model.py`

## 2. Intended Use
* **Primary Intended Use**: Predict whether a D2C customer will churn in the next 60 days (i.e. make zero transactions) based on their behavior as of a snapshot date.
* **Target Users**: Marketing CRM teams, Product managers, and Customer Service teams.
* **Out of Scope**: 
  - Real-time customer transaction tracking (this is a batch/snapshot model).
  - Predicting customer lifetime value (LTV) directly.
  - Automatically sending discount emails without administrative controls.

## 3. Data & Training Pipeline
* **Training Dataset**: `rfm_modeling_snapshot.csv` (1,728 train rows, 336 validation rows, 336 test rows).
* **Snapshot Reference Date**: `2025-09-30`.
* **Target Feature**: `churn_next_60d` (derived from transactions between `2025-10-01` and `2025-11-29`).
* **Input Features**:
  - *Demographics*: City tier, Age group, Preferred category, Skin type (implicitly via preprocessing).
  - *Acquisition*: Acquisition channel, Days since signup.
  - *RFM & Transactions (pre-snapshot)*: Recency, Frequency (180d), Monetary (180d), Return rate, Average rating, Average discount pct, Category diversity.
  - *Service & Support*: Support ticket count (90d), Negative ticket rate, Average resolution hours.
  - *Digital Engagement*: 30-day web/app sessions, Product views, Cart adds, Wishlist adds, Abandoned carts, Email opens, Campaign clicks, Days since last web visit.
* **Leakage Safeguards**: All features are strictly built using transaction and activity data recorded on or before `2025-09-30`. Post-snapshot orders are entirely excluded from feature construction.

## 4. Performance Metrics (Hold-out Test Set)
Evaluated on a completely independent test set of 336 customers using an optimal business-tuned decision threshold of **`0.17`**:

| Metric | Value | Interpretation |
|---|---|---|
| **ROC-AUC** | **0.8705** | Excellent discriminative power between churners and non-churners. |
| **Recall** | **94.64%** | Catches 94.6% of all true churners (159 out of 168). |
| **Precision** | **63.86%** | Out of all predicted churners, 63.8% actually churned. |
| **F1-Score** | **0.7626** | Strong harmonic balance between precision and recall. |
| **Accuracy** | **70.54%** | 70.5% correct overall (acceptable due to aggressive recall tuning). |

### Confusion Matrix (Test Set)
* **True Negatives (TN)**: 78
* **False Positives (FP)**: 90 (targeted but remained)
* **False Negatives (FN)**: 9 (missed churners)
* **True Positives (TP)**: 159 (correctly identified churners)

---

## 5. Quantitative Business Cost Impact

To justify the threshold tuning, we constructed a **Business Cost Model**:
* **Cost of False Negative (FN)**: ₹1,000 (Lost customer LTV)
* **Cost of False Positive (FP)**: ₹200 (Marketing outreach/incentive cost)

### Cost Comparison (Validation Set)

```mermaid
gantt
    title Business Cost Reduction (Lower is Better)
    dateFormat  X
    axisFormat %s
    
    section Default Threshold (0.50)
    Total Cost: INR 38,600 : active, 0, 38600
    
    section Cost-Tuned Threshold (0.17)
    Total Cost: INR 24,400 : done, 0, 24400
```

By shifting the threshold from `0.50` to `0.17`, we reduced the total validation set cost from **INR 38,600** to **INR 24,400** (a **36.8% cost savings**), demonstrating that catching churners proactively is far more profitable than avoiding small marketing incentive expenses.

---

## 6. Limitations & Technical Caveats
* **Static Snapshot**: The model relies on a 30-day/90-day aggregation window. If a customer behaves radically differently mid-week, it will not be reflected until the next batch snapshot update.
* **Missing Dynamic Feedback**: The model does not know if a customer has already been contacted this week (requires integration with campaign histories).
* **Data Bias**: The dataset represents a specific D2C personal care brand's customer behavior in 2024–2025. It will not transfer directly to other industries or product sectors.

## 7. Ethical Risks & Responsible Use
* **No Service Exclusion**: Churn scores must **never** be used to exclude customers from service, delay shipping, or decrease support priority.
* **Positive-Only Interventions**: Churn scores should only trigger positive customer experiences (e.g. VIP outreach, high-priority service recovery, custom reward vouchers).
* **Bias Awareness**: The model uses demographics (age, city). Ensure that marketing interventions do not lead to predatory pricing or discriminatory promotional structures across age groups or city tiers.

## 8. Monitoring & Maintenance Plan
* **Drift Tracking**: Monthly checks on data drift (specifically Kolmogorov-Smirnov test on `recency_days` and `last_visit_days_ago`).
* **Prediction Distribution Drift**: Monitor the average churn probability output. If the average predicted rate shifts by more than 10% month-over-month, investigate data pipeline changes.
* **Retraining Trigger**: Retrain the model quarterly or whenever the Test ROC-AUC drops below `0.80` due to changes in consumer behavior or product catalog updates.

---
*Model Card authorized by Vishal Jadoun — Churn Intelligence Architect*
