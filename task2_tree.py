import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Single Decision Tree for comparison
dt = DecisionTreeClassifier(criterion="gini", random_state=42)
dt.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt.predict(X_test))

# Random Forest with n_estimators=200 and oob_score=True
rf = RandomForestClassifier(
    n_estimators=200, oob_score=True, random_state=42
)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

print("=== Model Comparison ===")
print(f"Single Tree Test Accuracy   : {dt_acc:.4f}")
print(f"Random Forest Test Accuracy : {rf_acc:.4f}")
print(f"Random Forest OOB Score     : {rf.oob_score_:.4f}\n")

# Bonus Challenge: ExtraTreesClassifier comparison
et = ExtraTreesClassifier(n_estimators=200, random_state=42)
et.fit(X_train, y_train)
et_acc = accuracy_score(y_test, et.predict(X_test))
print(f"Extra Trees Test Accuracy   : {et_acc:.4f}\n")

# Try n_estimators of 10, 50, 100, 300 and plot accuracy
n_list = [10, 50, 100, 300]
acc_list = []
for n in n_list:
  m = RandomForestClassifier(n_estimators=n, random_state=42)
  m.fit(X_train, y_train)
  acc_list.append(accuracy_score(y_test, m.predict(X_test)))

plt.figure(figsize=(7, 4))
plt.plot(n_list, acc_list, marker="o")
plt.title("Random Forest Test Accuracy vs n_estimators")
plt.xlabel("n_estimators")
plt.ylabel("Test Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig("rf_n_estimators_accuracy.png", dpi=300)
plt.show()

# Plot feature importances as a bar chart
imp = pd.Series(rf.feature_importances_, index=wine.feature_names).sort_values(
    ascending=True
)
plt.figure(figsize=(8, 5))
imp.plot(kind="barh")
plt.title("Random Forest Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("rf_feature_importances.png", dpi=300)
plt.show()