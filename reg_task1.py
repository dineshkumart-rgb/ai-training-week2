import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import root_mean_squared_error

data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 1. Split 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. LinearRegression and 5 largest coefficients (by absolute value)
lin = LinearRegression()
lin.fit(X_train, y_train)
lin_pred = lin.predict(X_test)
lin_rmse = root_mean_squared_error(y_test, lin_pred)

coef_df = pd.DataFrame({"feature": X.columns, "coef": lin.coef_})
coef_df["abs_coef"] = coef_df["coef"].abs()
top5 = coef_df.sort_values("abs_coef", ascending=False).head(5)

print("Top 5 largest coefficients (LinearRegression):")
for _, row in top5.iterrows():
    print(f"  {row['feature']}: {row['coef']:.4f}")

print("-" * 55)

# 3. Ridge (alpha=1.0) and Lasso (alpha=0.1)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
ridge_pred = ridge.predict(X_test)
ridge_rmse = root_mean_squared_error(y_test, ridge_pred)

lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
lasso_pred = lasso.predict(X_test)
lasso_rmse = root_mean_squared_error(y_test, lasso_pred)

lasso_zero_count = int(np.sum(lasso.coef_ == 0))
ridge_zero_count = int(np.sum(ridge.coef_ == 0))
lin_zero_count = int(np.sum(lin.coef_ == 0))

print(f"LinearRegression Test RMSE: {lin_rmse:.4f} | Zero coefs: {lin_zero_count}")
print(f"Ridge (alpha=1.0) Test RMSE: {ridge_rmse:.4f} | Zero coefs: {ridge_zero_count}")
print(f"Lasso (alpha=0.1) Test RMSE: {lasso_rmse:.4f} | Zero coefs: {lasso_zero_count}")
print("-" * 55)

print("Comparison of coefficients (Linear vs Ridge vs Lasso):")
comp_df = pd.DataFrame({
    "Feature": X.columns,
    "Linear": np.round(lin.coef_, 2),
    "Ridge": np.round(ridge.coef_, 2),
    "Lasso": np.round(lasso.coef_, 2),
})
print(comp_df.to_string(index=False))