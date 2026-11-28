import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load Churn / Attrition dataset (with offline fallback if URL/SSL fails)
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4c/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
try:
    df = pd.read_csv(url)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn_flag"] = df["Churn"].map({"Yes": 1, "No": 0})
    target_col = "Churn_flag"
    print("Loaded Telco Customer Churn dataset.")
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
    # Introduce a few missing & duplicate rows to inspect cleanly
    df.loc[rng.choice(n, size=10, replace=False), "MonthlyCharges"] = np.nan
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    target_col = "Churn_flag"
    print("Using local synthetic Churn dataset (offline fallback).")

# 2. Inspect shape, types, missing values, duplicates, and class balance
print("\n--- Dataset Overview ---")
print("Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isna().sum()[df.isna().sum() >= 0])
print("\nDuplicate Rows:", int(df.duplicated().sum()))
print("\nTarget Class Balance (count):\n", df[target_col].value_counts(dropna=False))
print("\nTarget Class Balance (proportion):\n", df[target_col].value_counts(normalize=True).round(4))

# Clean basic missing/duplicates for EDA & split
df_clean = df.drop_duplicates().copy()
for col in df_clean.select_dtypes(include=[np.number]).columns:
    if col != target_col:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
for col in df_clean.select_dtypes(exclude=[np.number]).columns:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
df_clean = df_clean.dropna(subset=[target_col])

# 3. Hold out a 20% test set immediately and do NOT touch until final evaluation
X = df_clean.drop(columns=[target_col])
y = df_clean[target_col].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"\nHeld-out split -> Train: {X_train.shape[0]} rows | Test (untouched): {X_test.shape[0]} rows")

# 4. Perform EDA: 5 charts showing how target relates to key features
eda_df = X_train.copy()
eda_df["Target"] = y_train.values

num_cols = [c for c in eda_df.select_dtypes(include=[np.number]).columns if c != "Target"]
cat_cols = [c for c in eda_df.select_dtypes(exclude=[np.number]).columns if c != "Target"]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

# Chart 1: Target distribution
eda_df["Target"].value_counts().plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"])
axes[0].set_title("1. Target Class Distribution (0=Stay, 1=Churn)")
axes[0].set_xlabel("Target")
axes[0].set_ylabel("Count")

# Chart 2: First numeric feature vs Target (boxplot)
if len(num_cols) >= 1:
    eda_df.boxplot(column=num_cols[0], by="Target", ax=axes[1])
    axes[1].set_title(f"2. {num_cols[0]} by Target")
    plt.suptitle("")
    axes[1].set_xlabel("Target")

# Chart 3: Second numeric feature vs Target (boxplot)
if len(num_cols) >= 2:
    eda_df.boxplot(column=num_cols[1], by="Target", ax=axes[2])
    axes[2].set_title(f"3. {num_cols[1]} by Target")
    plt.suptitle("")
    axes[2].set_xlabel("Target")

# Chart 4: First categorical feature churn rate
if len(cat_cols) >= 1:
    cat1_rate = eda_df.groupby(cat_cols[0])["Target"].mean().sort_values(ascending=False)
    cat1_rate.plot(kind="bar", ax=axes[3], color="#55A868")
    axes[3].set_title(f"4. Churn Rate by {cat_cols[0]}")
    axes[3].set_ylabel("Mean Churn Rate")
    axes[3].tick_params(axis="x", rotation=20)
else:
    axes[3].axis("off")

# Chart 5: Third numeric feature or second categorical feature vs Target
if len(num_cols) >= 3:
    eda_df.boxplot(column=num_cols[2], by="Target", ax=axes[4])
    axes[4].set_title(f"5. {num_cols[2]} by Target")
    plt.suptitle("")
    axes[4].set_xlabel("Target")
elif len(cat_cols) >= 2:
    cat2_rate = eda_df.groupby(cat_cols[1])["Target"].mean().sort_values(ascending=False)
    cat2_rate.plot(kind="bar", ax=axes[4], color="#8172B3")
    axes[4].set_title(f"5. Churn Rate by {cat_cols[1]}")
    axes[4].set_ylabel("Mean Churn Rate")
    axes[4].tick_params(axis="x", rotation=20)
else:
    axes[4].axis("off")

# Hide extra 6th subplot
axes[5].axis("off")

plt.tight_layout()
eda_chart_path = "w2_d5_t1_eda.png"
plt.savefig(eda_chart_path, dpi=150)
plt.close()
print(f"\nSaved 5 EDA charts to: {eda_chart_path}")