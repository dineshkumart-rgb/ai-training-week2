import time
import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split

warnings.filterwarnings("ignore")

# 1. Load classification dataset (fallback to local synthetic if SSL fails)
try:
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
except Exception:
    X_arr, y_arr = make_classification(
        n_samples=2500,
        n_features=12,
        n_informative=8,
        weights=[0.85, 0.15],
        random_state=42,
    )
    X = pd.DataFrame(X_arr, columns=[f"feat_{i}" for i in range(X_arr.shape[1])])
    y = y_arr

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. GridSearchCV (cv=5, scoring='f1')
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

t0 = time.time()
grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
)
grid.fit(X_train, y_train)
grid_time = time.time() - t0

# 3. RandomizedSearchCV (n_iter=20 on a wider range)
param_dist = {
    "n_estimators": [50, 100, 150, 200, 300],
    "max_depth": [None, 3, 5, 8, 12, 16],
    "min_samples_leaf": [1, 2, 4, 6, 8],
    "max_features": ["sqrt", "log2", None],
}

t0 = time.time()
rand_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
)
rand_search.fit(X_train, y_train)
rand_time = time.time() - t0

print(
    f"\nGrid search: best F1 {grid.best_score_:.4f} in {grid_time:.2f} s | "
    f"Randomized: best F1 {rand_search.best_score_:.4f} in {rand_time:.2f} s"
)

print("\n--- GridSearchCV Best ---")
print("best_params_:", grid.best_params_)
print("best_score_:", round(grid.best_score_, 4))

print("\n--- RandomizedSearchCV Best ---")
print("best_params_:", rand_search.best_params_)
print("best_score_:", round(rand_search.best_score_, 4))

cv_df = pd.DataFrame(rand_search.cv_results_)[
    [
        "param_n_estimators",
        "param_max_depth",
        "param_min_samples_leaf",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
    ]
].sort_values("rank_test_score")

print("\n--- CV Results DataFrame (Top 10) ---")
print(cv_df.head(10).to_string(index=False))

# 4. Evaluate best model once on the test set
best_model = (
    rand_search.best_estimator_
    if rand_search.best_score_ >= grid.best_score_
    else grid.best_estimator_
)
y_test_pred = best_model.predict(X_test)
test_f1 = f1_score(y_test, y_test_pred)

print("\n--- Final Test Set Evaluation (Once) ---")
print("Selected Best Params:", best_model.get_params())
print("Test F1 Score:", round(test_f1, 4))
print(classification_report(y_test, y_test_pred, digits=4))

# 5. Bonus Challenge: Tune XGBoost (or GradientBoosting fallback) with RandomizedSearchCV
try:
    from xgboost import XGBClassifier

    xgb_est = XGBClassifier(
        eval_metric="logloss", random_state=42, n_jobs=-1
    )
    xgb_dist = {
        "n_estimators": [50, 100, 150, 200],
        "max_depth": [3, 4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.85, 1.0],
    }
    xgb_name = "XGBoost"
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier

    xgb_est = GradientBoostingClassifier(random_state=42)
    xgb_dist = {
        "n_estimators": [50, 100, 150],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1, 0.2],
    }
    xgb_name = "GradientBoosting (XGB fallback)"

t0 = time.time()
xgb_rand = RandomizedSearchCV(
    estimator=xgb_est,
    param_distributions=xgb_dist,
    n_iter=15,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
)
xgb_rand.fit(X_train, y_train)
xgb_time = time.time() - t0
xgb_test_f1 = f1_score(y_test, xgb_rand.best_estimator_.predict(X_test))

print(f"\n--- Bonus Challenge: {xgb_name} vs Random Forest ---")
print(
    f"{xgb_name} -> Best CV F1: {xgb_rand.best_score_:.4f} | "
    f"Test F1: {xgb_test_f1:.4f} | Time: {xgb_time:.2f} s"
)
print(
    f"Random Forest -> Best CV F1: {max(grid.best_score_, rand_search.best_score_):.4f} | "
    f"Test F1: {test_f1:.4f}"
)