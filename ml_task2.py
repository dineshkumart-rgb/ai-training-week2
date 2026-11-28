import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

data = load_breast_cancer()
X, y = data.data, data.target

# 1. 5-fold CV on LogisticRegression (with scaling inside pipeline so there is no leakage)
cv_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
scores = cross_val_score(cv_model, X, y, cv=5)
print("CV scores:", np.round(scores, 2))
print("mean:", round(scores.mean(), 2), "std:", round(scores.std(), 2))
print("-" * 50)

# 2. Leakage: scale whole dataset BEFORE splitting
scaler_leak = StandardScaler()
X_scaled_leak = scaler_leak.fit_transform(X)
X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(X_scaled_leak, y, test_size=0.2, random_state=42)
clf_leak = LogisticRegression(max_iter=5000, random_state=42)
clf_leak.fit(X_tr_l, y_tr_l)
leak_score = clf_leak.score(X_te_l, y_te_l)

# Correct way: fit scaler on TRAIN only
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X, y, test_size=0.2, random_state=42)
scaler_clean = StandardScaler()
X_tr_c_scaled = scaler_clean.fit_transform(X_tr_c)
X_te_c_scaled = scaler_clean.transform(X_te_c)
clf_clean = LogisticRegression(max_iter=5000, random_state=42)
clf_clean.fit(X_tr_c_scaled, y_tr_c)
clean_score = clf_clean.score(X_te_c_scaled, y_te_c)

print("Test score (Leakage - scaled before split):", round(leak_score, 4))
print("Test score (Correct - fit scaler on train only):", round(clean_score, 4))