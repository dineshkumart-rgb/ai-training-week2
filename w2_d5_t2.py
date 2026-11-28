import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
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

# Hold out 20% test set untouched for later final evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. Feature Engineering (create at least 4 new features cleanly)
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

# 3. ColumnTransformer + Pipeline preprocessing
num_features = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X_train_fe.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, num_features),
    ("cat", categorical_transformer, cat_features),
])

# 4. Models + 5-fold Stratified Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Dummy Classifier (Baseline)": DummyClassifier(strategy="most_frequent", random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
}

results = []
for name, clf in models.items():
    pipe = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", clf),
    ])
    scores = cross_validate(
        pipe,
        X_train_fe,
        y_train,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "f1": "f1"},
        n_jobs=-1,
    )
    results.append({
        "Model": name,
        "CV ROC-AUC": round(float(np.mean(scores["test_roc_auc"])), 4),
        "CV F1": round(float(np.mean(scores["test_f1"])), 4),
    })

results_df = pd.DataFrame(results)
print("\nEngineered features added:", [c for c in X_train_fe.columns if c not in X_train.columns])
print("\n--- Results Table (5-Fold CV) ---")
print(results_df.to_string(index=False))