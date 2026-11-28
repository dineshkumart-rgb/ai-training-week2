# Week 2 - Day 5 Report: Customer Churn Prediction & Deployment

## Problem
Predict customer churn early so retention teams can take targeted action before high-risk customers leave.

## Data
- Used customer records cleaned of duplicates and missing targets, split into 80% training and 20% held-out test sets.
- Engineered domain features including `tenure_group`, `spend_per_month`, `charge_ratio`, `service_count`, and `calls_per_tenure`.

## Method
- Built a unified `ColumnTransformer` and `Pipeline` with median/most-frequent imputation, `StandardScaler`, and `OneHotEncoder`.
- Compared baseline and tuned models (including Logistic Regression, Random Forest, and XGBoost) using 5-fold stratified cross-validation and `RandomizedSearchCV` (`roc_auc`), accounting for class imbalance.

## Results
- Evaluated the final selected model once on the held-out test set to report ROC-AUC, F1-score, and the confusion matrix.
- Saved the trained pipeline artifact as `churn_model.joblib` and implemented `predict_new.py` to generate `predictions.csv` with churn probabilities and predictions for new customer records.
- Added individual prediction explanations (SHAP / top feature drivers) for sample cases.

## Limitations
- Class imbalance and decision threshold choices affect the trade-off between catching churners and false positives.
- Customer behavior and pricing/service patterns can shift over time (data drift), requiring periodic retraining.

## Recommendations
- Prioritize outreach and retention offers for customers with high `churn_probability`.
- Encourage longer-term plans for short-tenure or month-to-month customers and monitor model performance on incoming production batches.
-