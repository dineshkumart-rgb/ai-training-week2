import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# 1. Load dataset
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
        "customerID": [f"CUST-{i:04d}" for i in range(n)],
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
id_col = "customerID" if "customerID" in df.columns else None
drop_cols = [c for c in ["customerID", "Churn", target_col] if c in df.columns]

X = df.drop(columns=drop_cols)
y = df[target_col].astype(int)

# 2. Held-out 20% test set (evaluated once at the end)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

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

pos_count = max(int((y_train == 1).sum()), 1)
neg_count = max(int((y_train == 0).sum()), 1)
scale_pos_weight = neg_count / pos_count

try:
    from xgboost import XGBClassifier
    clf = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    param_dist = {
        "model__n_estimators": [100, 150, 200],
        "model__max_depth": [3, 4, 6],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__subsample": [0.8, 1.0],
    }
except Exception:
    clf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)
    param_dist = {
        "model__n_estimators": [100, 150, 250],
        "model__max_depth": [None, 6, 10],
    }

pipe = Pipeline([
    ("prep", preprocessor),
    ("model", clf),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    pipe,
    param_distributions=param_dist,
    n_iter=10,
    cv=cv,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train_fe, y_train)
best_model = search.best_estimator_

# 3. Evaluate once on held-out test set
test_probs = best_model.predict_proba(X_test_fe)[:, 1]
test_preds = (test_probs >= 0.5).astype(int)

test_auc = roc_auc_score(y_test, test_probs)
test_f1 = f1_score(y_test, test_preds)
cm = confusion_matrix(y_test, test_preds)

print("--- Held-Out Test Set Evaluation ---")
print(f"Test ROC-AUC : {test_auc:.4f}")
print(f"Test F1-Score: {test_f1:.4f}")
print("Confusion Matrix (rows=Actual [0, 1], cols=Predicted [0, 1]):")
print(cm)

# 4. Save model bundle with joblib
artifact = {
    "model": best_model,
    "feature_fn": add_features,
    "threshold": 0.5,
}
model_path = "churn_model.joblib"
joblib.dump(artifact, model_path)
print(f"\nSaved model artifact to: {model_path}")

# 5. Create sample new_customers.csv for testing predict_new.py
sample_new = X_test.head(10).copy()
if id_col is not None:
    sample_new.insert(0, id_col, df.loc[sample_new.index, id_col].values)
sample_new.to_csv("new_customers.csv", index=False)
print("Saved sample input file: new_customers.csv")

# 6. Bonus: SHAP values (if installed) or top feature contributions for 3 predictions
sample_3_fe = add_features(X_test.head(3))
sample_3_probs = best_model.predict_proba(sample_3_fe)[:, 1]

print("\n--- 3 Individual Predictions & Feature Drivers ---")
try:
    import shap
    X_trans = best_model.named_steps["prep"].transform(sample_3_fe)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    feat_names = best_model.named_steps["prep"].get_feature_names_out()
    explainer = shap.Explainer(best_model.named_steps["model"])
    shap_vals = explainer(X_trans)
    vals = shap_vals.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    for i in range(3):
        top_idx = np.argsort(np.abs(vals[i]))[::-1][:3]
        drivers = ", ".join([f"{feat_names[j]} ({vals[i][j]:+.3f})" for j in top_idx])
        print(f"Row {i+1}: churn_prob={sample_3_probs[i]:.4f} | Top drivers: {drivers}")
except Exception:
    for i in range(3):
        row_info = sample_3_fe.iloc[i][["tenure_group", "spend_per_month", "service_count"]].to_dict() if "tenure_group" in sample_3_fe.columns else {}
        print(f"Row {i+1}: churn_prob={sample_3_probs[i]:.4f} | Key attributes: {row_info}")