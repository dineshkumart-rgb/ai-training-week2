import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load California housing dataset; fallback to local synthetic regression if SSL fails
try:
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
except Exception:
    X_arr, y_arr = make_regression(
        n_samples=3000,
        n_features=8,
        n_informative=6,
        noise=18.0,
        random_state=42,
    )
    feature_names = [f"feature_{i}" for i in range(X_arr.shape[1])]
    X = pd.DataFrame(X_arr, columns=feature_names)
    y = y_arr

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 2. Models (Baseline mean + LinearRegression + RandomForestRegressor)
models = {
    "Baseline (Mean)": DummyRegressor(strategy="mean"),
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}

rows = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    rows.append({
        "Model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    })

df_metrics = pd.DataFrame(rows)
print("\n--- Model | MAE | RMSE | R2 ---")
print(df_metrics.to_string(index=False))

# 3. Plot Predicted vs Actual & Residuals (RandomForestRegressor)
rf_pred = predictions["RandomForestRegressor"]
residuals = y_test - rf_pred

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, rf_pred, alpha=0.35, s=12)
min_val = min(y_test.min(), rf_pred.min())
max_val = max(y_test.max(), rf_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
axes[0].set_title("Predicted vs Actual (Random Forest)")
axes[0].set_xlabel("Actual Values")
axes[0].set_ylabel("Predicted Values")
axes[0].grid(True, alpha=0.3)

axes[1].scatter(rf_pred, residuals, alpha=0.35, s=12)
axes[1].axhline(0, color="r", linestyle="--", linewidth=1.5)
axes[1].set_title("Residuals vs Predicted (Random Forest)")
axes[1].set_xlabel("Predicted Values")
axes[1].set_ylabel("Residuals (Actual - Predicted)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
chart_path = "task1_regression_plots.png"
plt.savefig(chart_path, dpi=150)
plt.close()
print(f"\nSaved chart: {chart_path}")