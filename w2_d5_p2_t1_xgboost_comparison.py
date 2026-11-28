import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# 1. Load Churn / Attrition dataset (with offline fallback if URL/SSL fails)
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4c/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
try:
    df = pd.read_csv(url)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn_flag"] = df["Churn"].map({"Yes": 1, "No": 0})
    target_col = "Churn_flag"
except Exception:
    rng = np.random.default_rng(42)
    n = 2000
    tenure = rng.integers(1, 72, size=n)
    monthly_charges = np.round(rng.uniform(20, 120, size=n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20])
    support_calls = rng.poisson(1.5, size=n)

    logit = (
        -1.2
        - 0.035 * tenure
        + 0.015 * monthly_charges
        + np.where(contract == "Month-to-month", 0.9, np.where(contract == "Two year", -0.9, 0.0))
        + 0.25 * support_calls
    )
    prob = 1 / (1 + np.exp(-logit))
    churn_flag = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame({
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": np.round(tenure * monthly_charges + rng.normal(0, 30, size=n), 2),
        "Contract": contract,
        "InternetService": internet,
        "SupportCalls": support_calls,
        "Churn_flag": churn_flag,
    })
    target_col = "Churn_flag"

df = df.drop_duplicates().dropna(subset=[target_col]).copy()
drop_cols = [c for c in ["customerID", "Churn", target_col] if c in df.columns]
X = df.drop(columns=drop_cols)
y = df[target_col].astype(int)

# 2. Hold out 20% test set untouched until final step
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Feature engineering (consistent with Part 1 Task 2)
def add_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    tenure_col = next((c for c in ["tenure", "Tenure", "YearsAtCompany"] if c in out.columns), None)
    monthly_col = next((c for c in ["MonthlyCharges", "MonthlyIncome"] if c in out.columns), None)
    total_col = next((c for c in ["TotalCharges", "TotalWorkingYears"] if c in out.columns), None)

    if tenure_col is not None:
        out["tenure_group"] = pd.cut(
            out[tenure_col].fillna(0),
            bins=[-1, 12, 24, 48, 200],
            labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"],
        ).astype(str)

    if monthly_col is not None and total_col is not None:
        denom = out[tenure_col].replace(0, np.nan) if tenure_col is not None else 1
        out["spend_per_month"] = (out[total_col] / denom).fillna(out[monthly_col])
        out["charge_ratio"] = out[monthly_col] / (out["spend_per_month"].abs() + 1.0)
    elif monthly_col is not None:
        out["spend_per_month"] = out[monthly_col]
        out["charge_ratio"] = out[monthly_col] / 100.0

    service_candidates = [
        c for c in [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        if c in out.columns
    ]
    if service_candidates:
        out["service_count"] = (
            (out[service_candidates] != "No") & (out[service_candidates].notna())
        ).sum(axis=1)
    else:
        num_c = out.select_dtypes(include=[np.number]).columns
        out["service_count"] = (out[num_c] > out[num_c].median()).sum(axis=1) if len(num_c) > 0 else 0

    if "SupportCalls" in out.columns and tenure_col is not None:
        out["calls_per_tenure"] = out["SupportCalls"] / (out[tenure_col].clip(lower=1))
    else:
        out["high_value_flag"] = (
            (out["spend_per_month"] > out["spend_per_month"].median())
            if "spend_per_month" in out.columns
            else 0
        ).astype(int)

    return out

X_train_fe = add_features(X_train)
X_test_fe = add_features(X_test)

num_features = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X_train_fe.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_features),
])

# Handle class imbalance
pos_count = max(int((y_train == 1).sum()), 1)
neg_count = max(int((y_train == 0).sum()), 1)
scale_pos_weight = neg_count / pos_count

try:
    from xgboost import XGBClassifier

    xgb_clf = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_dist = {
        "model__n_estimators": [80, 120, 180],
        "model__max_depth": [3, 4, 6],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__subsample": [0.8, 1.0],
    }
    xgb_label = "XGBoost"
except Exception:
    sample_weights = np.where(y_train == 1, scale_pos_weight, 1.0)
    xgb_clf = GradientBoostingClassifier(random_state=42)
    xgb_dist = {
        "model__n_estimators": [80, 120, 160],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.06, 0.1],
    }
    xgb_label = "GradientBoosting (XGB fallback)"

# 3. Define 3 models (Logistic Regression, Random Forest, XGBoost)
base_pipelines = {
    "Logistic Regression": Pipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    xgb_label: Pipeline([
        ("prep", preprocessor),
        ("model", xgb_clf),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Tune top 2 models (Random Forest & XGBoost) with RandomizedSearchCV (scoring='roc_auc')
tuning_grids = {
    "Random Forest": {
        "model__n_estimators": [100, 150, 250],
        "model__max_depth": [None, 6, 10, 14],
        "model__min_samples_leaf": [1, 2, 4],
    },
    xgb_label: xgb_dist,
}

final_models = {}
for name, pipe in base_pipelines.items():
    if name in tuning_grids:
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=tuning_grids[name],
            n_iter=12,
            cv=cv,
            scoring="roc_auc",
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train_fe, y_train)
        final_models[name] = search.best_estimator_
        print(f"Tuned {name} | Best CV ROC-AUC: {search.best_score_:.4f} | Params: {search.best_params_}")
    else:
        pipe.fit(X_train_fe, y_train)
        final_models[name] = pipe

# 4. Compare all 3 models on ROC-AUC and F1 in one table + one ROC chart
comparison_rows = []
oof_probs = {}

plt.figure(figsize=(8, 6))
for name, model in final_models.items():
    probs = cross_val_predict(model, X_train_fe, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    preds = (probs >= 0.5).astype(int)
    oof_probs[name] = probs

    auc_val = roc_auc_score(y_train, probs)
    f1_val = f1_score(y_train, preds)

    comparison_rows.append({
        "Model": name,
        "ROC-AUC": round(float(auc_val), 4),
        "F1": round(float(f1_val), 4),
    })

    fpr, tpr, _ = roc_curve(y_train, probs)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.3f})")

plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Guess")
plt.title("ROC Curve Comparison (3 Models)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
roc_path = "w2_d5_p2_t1_roc.png"
plt.savefig(roc_path, dpi=150)
plt.close()

comp_df = pd.DataFrame(comparison_rows)
print("\n--- Model Comparison Table (ROC-AUC & F1) ---")
print(comp_df.to_string(index=False))
print(f"Saved ROC chart: {roc_path}")

# 5. Choose threshold targeting ~75% recall (catching 75% of churners)
best_model_name = comp_df.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
best_probs = oof_probs[best_model_name]
precisions, recalls, thresholds = precision_recall_curve(y_train, best_probs)

target_recall = 0.75
valid_idx = np.where(recalls[:-1] >= target_recall)[0]
if len(valid_idx) > 0:
    # Pick threshold closest to target recall with highest precision
    chosen_idx = valid_idx[np.argmax(precisions[valid_idx])]
    chosen_threshold = float(thresholds[chosen_idx])
else:
    chosen_threshold = 0.5

chosen_preds = (best_probs >= chosen_threshold).astype(int)
achieved_recall = float(((chosen_preds == 1) & (y_train == 1)).sum() / max(int((y_train == 1).sum()), 1))
achieved_f1 = float(f1_score(y_train, chosen_preds))

print("\n--- Threshold Selection (Target ~75% Churners Caught) ---")
print(f"Best Model for Thresholding: {best_model_name}")
print(f"Chosen Threshold: {chosen_threshold:.4f}")
print(f"Churners Caught (Recall): {achieved_recall:.2%} | F1 at Threshold: {achieved_f1:.4f}")

# 6. Visualise Feature Importances of the best model
fitted_best = final_models[best_model_name]
prep_step = fitted_best.named_steps["prep"]
model_step = fitted_best.named_steps["model"]
feature_names = prep_step.get_feature_names_out()

if hasattr(model_step, "feature_importances_"):
    importances = model_step.feature_importances_
elif hasattr(model_step, "coef_"):
    importances = np.abs(model_step.coef_[0])
else:
    importances = np.ones(len(feature_names))

fi_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(10)
)

plt.figure(figsize=(9, 5))
plt.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1], color="#2B5C8F")
plt.title(f"Top 10 Feature Importances - {best_model_name}")
plt.xlabel("Importance")
plt.tight_layout()
fi_path = "w2_d5_p2_t1_fi.png"
plt.savefig(fi_path, dpi=150)
plt.close()

print("\n--- Top 5 Features ---")
print(fi_df.head(5).to_string(index=False))
print(f"Saved Feature Importance chart: {fi_path}")