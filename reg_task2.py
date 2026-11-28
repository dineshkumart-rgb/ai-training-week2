import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# 1. Binary LogisticRegression on breast cancer dataset
bc = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(
    bc.data, bc.target, test_size=0.2, random_state=42, stratify=bc.target
)

model_bc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
model_bc.fit(X_tr, y_tr)

y_pred = model_bc.predict(X_te)
y_proba = model_bc.predict_proba(X_te)[:, 1]
acc = accuracy_score(y_te, y_pred)

print(f"Breast Cancer Test Accuracy: {acc:.4f}")
print("\nFirst 5 test rows (prob_class_1 vs predict):")
for i in range(5):
    print(f"  Row {i}: prob={y_proba[i]:.4f} | pred_0.5={y_pred[i]} | actual={y_te[i]}")

# 2. Change threshold from 0.5 to 0.3
pred_03 = (y_proba >= 0.3).astype(int)
changed_count = int(np.sum(y_pred != pred_03))
print(f"\nThreshold 0.3 positive count: {int(np.sum(pred_03))} (vs 0.5: {int(np.sum(y_pred))}) | Changed rows: {changed_count}")
for i in range(5):
    print(f"  Row {i}: prob={y_proba[i]:.4f} | pred_0.5={y_pred[i]} -> pred_0.3={pred_03[i]}")

# 3. Multi-class LogisticRegression on iris dataset
iris = load_iris()
X_i_tr, X_i_te, y_i_tr, y_i_te = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)

model_iris = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))
model_iris.fit(X_i_tr, y_i_tr)

iris_proba = model_iris.predict_proba(X_i_te[:3])
iris_pred = model_iris.predict(X_i_te[:3])
prob_df = pd.DataFrame(iris_proba, columns=iris.target_names)
prob_df["predicted_class"] = [iris.target_names[c] for c in iris_pred]
prob_df["actual_class"] = [iris.target_names[c] for c in y_i_te[:3]]

print("\nIris probability table for 3 flowers:")
print(prob_df.round(4).to_string(index=False))

# 4. Bonus Challenge: Plot positive predictions for thresholds 0.1 to 0.9
thresholds = np.round(np.linspace(0.1, 0.9, 9), 1)
pos_counts = [int(np.sum(y_proba >= t)) for t in thresholds]

plt.figure(figsize=(7, 4))
plt.plot(thresholds, pos_counts, marker="o")
plt.title("Positive Predictions vs Decision Threshold (0.1 to 0.9)")
plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")
plt.grid(True)
plt.tight_layout()
plt.show()