import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

# 1. Sample dataset with missing values, numeric & categorical columns
np.random.seed(42)
n = 200

df = pd.DataFrame({
    "age": np.random.randint(20, 60, size=n).astype(float),
    "monthly_spend": np.random.exponential(scale=1200, size=n) + 200,
    "visits_per_month": np.random.randint(1, 25, size=n).astype(float),
    "city": np.random.choice(["Chennai", "Bengaluru", "Hyderabad", "Pune"], size=n),
    "plan_type": np.random.choice(["Basic", "Standard", "Premium"], size=n),
})

# Inject realistic missing values & target
df.loc[::9, "age"] = np.nan
df.loc[::11, "monthly_spend"] = np.nan
df.loc[::13, "city"] = np.nan
df.loc[::17, "plan_type"] = np.nan

score = (
    0.03 * df["age"].fillna(35)
    + 0.0012 * df["monthly_spend"].fillna(1200)
    + 0.05 * df["visits_per_month"]
    - 1.8
)
prob = 1 / (1 + np.exp(-score))
y = (prob > 0.5).astype(int)

X = df[["age", "monthly_spend", "visits_per_month", "city", "plan_type"]]
numeric_cols = ["age", "monthly_spend", "visits_per_month"]
categorical_cols = ["city", "plan_type"]

# 2. ColumnTransformer (imputer + scaler for numeric, imputer + OneHotEncoder for categorical)
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols,
        ),
    ]
)

# 3. Full Pipeline with LogisticRegression (no data leakage inside CV folds)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])

# 4. 5-fold cross-validation
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
print(f"Pipeline CV accuracy: {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")
print("Data leakage prevented: Imputation, scaling, and encoding fit strictly inside each CV fold.")

# 5. Fit pipeline & predict on 3 new raw rows (including unseen category & missing values)
pipeline.fit(X, y)

new_raw_rows = pd.DataFrame([
    {"age": 28.0, "monthly_spend": 2400.0, "visits_per_month": 12.0, "city": "Chennai", "plan_type": "Premium"},
    {"age": np.nan, "monthly_spend": 450.0, "visits_per_month": 2.0, "city": "Madurai", "plan_type": "Basic"},
    {"age": 46.0, "monthly_spend": np.nan, "visits_per_month": 15.0, "city": "Bengaluru", "plan_type": np.nan},
])

predictions = pipeline.predict(new_raw_rows)
print("Predictions for new rows:", predictions)

# 6. Save with joblib.dump and reload
model_path = "week2_day3_task2_pipeline.joblib"
joblib.dump(pipeline, model_path)
loaded_pipeline = joblib.load(model_path)
reloaded_preds = loaded_pipeline.predict(new_raw_rows)
print("Reloaded pipeline predictions:", reloaded_preds)

# 7. Bonus Challenge: PolynomialFeatures on numeric branch
bonus_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols,
        ),
    ]
)

bonus_pipeline = Pipeline([
    ("preprocessor", bonus_preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])

bonus_scores = cross_val_score(bonus_pipeline, X, y, cv=5, scoring="accuracy")
print(f"Bonus (PolynomialFeatures) CV accuracy: {bonus_scores.mean():.2f} +/- {bonus_scores.std():.2f}")