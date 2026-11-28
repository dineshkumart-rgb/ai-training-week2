import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
n = 200

signup_start = pd.Timestamp("2024-01-01")
signup_days = np.random.randint(0, 365, size=n)
signup_date = signup_start + pd.to_timedelta(signup_days, unit="D")

purchase_offset = np.random.randint(1, 300, size=n)
last_purchase_date = signup_date + pd.to_timedelta(purchase_offset, unit="D")

total_spend = np.random.exponential(scale=5000, size=n) + 200
visits = np.random.randint(1, 30, size=n)

ref_date = pd.Timestamp("2025-01-01")
days_since_last_purchase = (ref_date - last_purchase_date).days
spend_per_visit = total_spend / visits

churn_prob = np.clip(0.2 + 0.002 * days_since_last_purchase - 0.00005 * total_spend, 0.05, 0.9)
churned = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "signup_date": signup_date,
    "last_purchase_date": last_purchase_date,
    "total_spend": total_spend,
    "visits": visits,
    "churned": churned
})

df["signup_year"] = df["signup_date"].dt.year
df["signup_month"] = df["signup_date"].dt.month
df["signup_weekday"] = df["signup_date"].dt.dayofweek
df["days_since_last_purchase"] = (ref_date - df["last_purchase_date"]).dt.days
df["spend_per_visit"] = df["total_spend"] / df["visits"]
df["total_spend_log1p"] = np.log1p(df["total_spend"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["total_spend"], bins=25, color="skyblue", edgecolor="black")
axes[0].set_title("Before np.log1p: total_spend")
axes[0].set_xlabel("total_spend")
axes[0].set_ylabel("Count")

axes[1].hist(df["total_spend_log1p"], bins=25, color="lightgreen", edgecolor="black")
axes[1].set_title("After np.log1p: total_spend_log1p")
axes[1].set_xlabel("log1p(total_spend)")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig("week2_day3_task1_histograms.png", dpi=150)
plt.close()

new_features = [
    "signup_year",
    "signup_month",
    "signup_weekday",
    "days_since_last_purchase",
    "spend_per_visit",
    "total_spend_log1p"
]

corr_df = df[new_features + ["churned"]].corr()[["churned"]].drop("churned")
corr_df.columns = ["correlation_with_churned"]
corr_df["abs_corr"] = corr_df["correlation_with_churned"].abs()
corr_df = corr_df.sort_values("abs_corr", ascending=False).drop(columns=["abs_corr"])

print("--- Correlation with churned ---")
print(corr_df.round(4))
print("\n--- Sample of Engineered DataFrame ---")
print(df[["signup_year", "signup_month", "signup_weekday", "days_since_last_purchase", "spend_per_visit", "total_spend_log1p", "churned"]].head())