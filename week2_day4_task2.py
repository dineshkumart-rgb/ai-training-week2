import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier

    xgb_model = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=4, eval_metric="logloss", random_state=42
    )
    xgb_name = "XGBoost"
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier

    xgb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    xgb_name = "GradientBoosting (XGB fallback)"

# 1. Imbalanced dataset & split
X, y = make_classification(
    n_samples=1500,
    n_features=12,
    n_informative=6,
    n_redundant=2,
    weights=[0.92, 0.08],
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# 2. Bonus Challenge: best_threshold function
def best_threshold(y_true, proba, min_recall=0.80):
    thresholds = np.linspace(0.01, 0.99, 200)
    chosen_thresh = 0.50
    best_prec = -1.0

    for t in thresholds:
        preds = (proba >= t).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        if rec >= min_recall and prec >= best_prec:
            best_prec = prec
            chosen_thresh = t

    return float(chosen_thresh), float(best_prec)

# 3. Train models & get predict_proba
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
    xgb_name: xgb_model,
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
rows = []

for name, clf in models.items():
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    default_preds = (probs >= 0.5).astype(int)

    auc_val = roc_auc_score(y_test, probs)
    f1_val = f1_score(y_test, default_preds, zero_division=0)

    fpr, tpr, _ = roc_curve(y_test, probs)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

    prec_curve, rec_curve, _ = precision_recall_curve(y_test, probs)
    pr_auc = auc(rec_curve, prec_curve)
    axes[1].plot(rec_curve, prec_curve, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    thresh_80, prec_80 = best_threshold(y_test, probs, min_recall=0.80)
    rec_at_thresh = recall_score(y_test, (probs >= thresh_80).astype(int), zero_division=0)

    rows.append({
        "Model": name,
        "AUC": round(auc_val, 4),
        "F1": round(f1_val, 4),
        "Thresh(>=80% Rec)": round(thresh_80, 3),
        "Recall_at_Thresh": round(rec_at_thresh, 3),
        "Precision_at_Thresh": round(prec_80, 3),
    })

# Finalize ROC plot
axes[0].plot([0, 1], [0, 1], "k--", label="Random Guess")
axes[0].set_title("ROC Curves Comparison")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (Recall)")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

# Finalize Precision-Recall plot
axes[1].set_title("Precision-Recall Curves Comparison")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend(loc="lower left")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
chart_file = "week2_day4_task2_roc_pr.png"
plt.savefig(chart_file, dpi=150)
plt.close()

# 4. Print table & threshold details
df_results = pd.DataFrame(rows)
print("\n--- Model | AUC | F1 Summary ---")
print(df_results[["Model", "AUC", "F1"]].to_string(index=False))

print("\n--- Threshold for >= 80% Recall ---")
print(df_results[["Model", "Thresh(>=80% Rec)", "Recall_at_Thresh", "Precision_at_Thresh"]].to_string(index=False))
print(f"\nSaved chart: {chart_file}")