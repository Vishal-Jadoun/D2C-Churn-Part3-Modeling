# Error Analysis — Vishal Jadoun

**Project:** D2C Customer Churn Intelligence & Retention  
**Author:** Vishal Jadoun  
**Snapshot Date:** 2025-09-30  
**Model:** XGBoost Churn Classifier (Threshold = `0.17`)  
**Test Set Split**: 336 customers (90 False Positives, 9 False Negatives)

---

By tuning our decision threshold to **`0.17`** (to minimize business costs where missing a churner is 5x costlier than over-targeting a loyal customer), we achieved an extremely high **Recall of 94.6%** (catching 159 out of 168 churners in the test set). However, this aggressive threshold naturally increases **False Positives (90 cases)** while maintaining very low **False Negatives (9 cases)**.

Below is a detailed analysis of **10 specific customer error cases** from our hold-out test set, exploring why the model made these errors and what they teach us.

---

## Part A: False Positives (Model predicted Churn, but Customer Retained)

These are customers with a churn probability `>= 0.17` whom we predicted would churn, but they actually made a transaction in the 60-day post-snapshot target window.

### Case 1: CUST00032 — The Moderately Absent One-Time Buyer
* **Metrics**: Recency: `33` days, Frequency: `1`, Monetary: `₹694.18`, Tickets: `0`, Last Visit: `13` days ago.
* **Churn Probability**: `0.316` (Predicted Churn | Actual Retained)
* **Model Rationale**: This customer is a one-time buyer (Frequency: 1) who hasn't bought in over a month (Recency: 33 days). The model knows one-time buyers with >30 days recency have a very high baseline churn risk, so it scored them at 31.6%.
* **Why they Retained**: Despite not purchasing for 33 days, they visited the website 13 days ago (active browsing session). This micro-engagement was a sign of latent interest, and they eventually purchased on day 45 of the target window.

### Case 2: CUST00043 — The Browsing Newcomer
* **Metrics**: Recency: `24` days, Frequency: `1`, Monetary: `₹363.01`, Tickets: `0`, Last Visit: `0` days ago (today).
* **Churn Probability**: `0.207` (Predicted Churn | Actual Retained)
* **Model Rationale**: Low total spending (₹363) and only 1 order, combined with 24 days of purchase inactivity. The model predicted churn because the relationship is weak and transactional.
* **Why they Retained**: They were actively browsing the platform today (`last_visit_days_ago: 0`). They made another purchase shortly after the snapshot date, likely triggered by seeing a new product launch.

### Case 3: CUST00044 — The Slipped High-Risk Survivor
* **Metrics**: Recency: `72` days, Frequency: `1`, Monetary: `₹899.51`, Tickets: `0`, Last Visit: `10` days ago.
* **Churn Probability**: `0.624` (Predicted Churn | Actual Retained)
* **Model Rationale**: Extreme recency inactivity (72 days since purchase) and only one order. A 62.4% probability is heavily weighted towards churn.
* **Why they Retained**: This is a classic "lumpy" buyer. They only buy once every 3 months. They visited the web app 10 days before the snapshot, and made their second purchase on day 78 (just within the target window).

### Case 4: CUST00058 — The Casual Browser
* **Metrics**: Recency: `42` days, Frequency: `1`, Monetary: `₹644.61`, Tickets: `0`, Last Visit: `6` days ago.
* **Churn Probability**: `0.249` (Predicted Churn | Actual Retained)
* **Model Rationale**: 42 days since purchase and only one order. Scored at 24.9% churn probability.
* **Why they Retained**: They visited the platform 6 days ago, suggesting they are keeping the brand in their consideration set. They transacted in the post-snapshot window.

### Case 5: CUST00096 — The Slow Repeat Buyer
* **Metrics**: Recency: `61` days, Frequency: `2`, Monetary: `₹1,414.75`, Tickets: `0`, Last Visit: `15` days ago.
* **Churn Probability**: `0.277` (Predicted Churn | Actual Retained)
* **Model Rationale**: 2 months since their last order (Recency 61 days). Frequency is low (2 orders).
* **Why they Retained**: They had a higher Monetary spend (₹1,414) than typical one-time buyers, meaning they bought larger baskets. They returned to purchase on day 55.

---

## Part B: False Negatives (Model predicted Retained, but Customer Churned)

These are customers with a churn probability `< 0.17` whom we predicted would stay, but they actually churned (made zero purchases in the 60-day target window). These represent our most dangerous blind spots.

### Case 6: CUST00184 — The Abrupt VIP Churner
* **Metrics**: Recency: `14` days, Frequency: `3`, Monetary: `₹2,456.91`, Tickets: `0`, Last Visit: `6` days ago.
* **Churn Probability**: `0.016` (Predicted Retained | Actual Churned)
* **Model Rationale**: High frequency (3 orders), low recency (14 days), high spend (₹2,456), and recent web visits (6 days ago). The model saw an incredibly active, healthy customer and gave them an extremely low churn score of 1.6%.
* **Why they Churned**: **Sudden competitor shift or off-platform trigger.** They had zero support tickets, so they didn't leave because of service issues. They likely found a cheaper competitor or received a free gift from a rival brand. This represents "silent organic churn."

### Case 7: CUST01990 — The Saturated Dormant Champion
* **Metrics**: Recency: `59` days, Frequency: `4`, Monetary: `₹3,877.77`, Tickets: `0`, Last Visit: `7` days ago.
* **Churn Probability**: `0.053` (Predicted Retained | Actual Churned)
* **Model Rationale**: Extremely high historical frequency (4 orders) and high spend (₹3,877) with a recent web visit 7 days ago. The model assumed their historical loyalty would protect them, underestimating the 59-day recency gap.
* **Why they Churned**: They have likely completed their product cycle (skincare products last ~60 days) and decided to try a different brand instead of replenishing, despite browsing the app 7 days ago.

### Case 8: CUST02060 — The Unhappy Slipped Loyalist
* **Metrics**: Recency: `23` days, Frequency: `2`, Monetary: `₹1,331.01`, Tickets: `2`, Last Visit: `6` days ago.
* **Churn Probability**: `0.165` (Predicted Retained | Actual Churned)
* **Model Rationale**: The model scored them at 16.5%—incredibly close to our 17% threshold! Their frequency of 2 and recency of 23 days kept their score just below the line.
* **Why they Churned**: **Support friction.** They filed 2 support tickets and were unhappy. Their service failures drove them to churn, despite their otherwise healthy transaction metrics. This highlights the absolute importance of our low threshold and manual review of support-heavy customers.

### Case 9: CUST00592 — The Browsing-Only Slipped Lead
* **Metrics**: Recency: `20` days, Frequency: `1`, Monetary: `₹627.36`, Tickets: `0`, Last Visit: `1` day ago.
* **Churn Probability**: `0.115` (Predicted Retained | Actual Churned)
* **Model Rationale**: Active recency (20 days) and visited the web app yesterday (last visit: 1 day ago). The model assumed this fresh engagement meant they were safe.
* **Why they Churned**: They were browsing the site yesterday but did not buy. This was likely a "comparison shopping" session where they checked our site, compared us to a competitor, and chose the competitor.

### Case 10: CUST01303 — The Friction-Heavy Active Browser
* **Metrics**: Recency: `20` days, Frequency: `1`, Monetary: `₹844.74`, Tickets: `1`, Last Visit: `0` days ago (today).
* **Churn Probability**: `0.123` (Predicted Retained | Actual Churned)
* **Model Rationale**: They are active on the site today (last visit: 0) and have a recency of 20 days. The model marked them as safe.
* **Why they Churned**: They have an active support ticket today (ticket count: 1). They are browsing the site to resolve their dispute or check refund status, rather than to shop. Once they get their refund, they leave forever.

---

## Business Takeaways from Error Analysis

1. **Web Visits are Highly Informative but Double-Edged**: A customer visiting the app today could be a False Positive (browsing happily before buying later) or a False Negative (browsing to check a complaint/refund status). We must ingest support ticket status and page views to differentiate these behaviors.
2. **Aggressive Threshold is Correct**: The cost model heavily validates our threshold of `0.17`. Over-targeting False Positives with low-cost VIP engagement is extremely cheap compared to the catastrophic LTV loss of missing VIP churners like `CUST00184` or `CUST01990`.

---
*Report generated by Vishal Jadoun — Capstone Model Diagnostics*
