import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load wine dataset and split into train & test sets
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Train DecisionTreeClassifier with 'gini' and 'entropy' and compare test accuracy
dt_gini = DecisionTreeClassifier(criterion="gini", random_state=42)
dt_gini.fit(X_train, y_train)
gini_acc = accuracy_score(y_test, dt_gini.predict(X_test))

dt_entropy = DecisionTreeClassifier(criterion="entropy", random_state=42)
dt_entropy.fit(X_train, y_train)
entropy_acc = accuracy_score(y_test, dt_entropy.predict(X_test))

print("=== Test Accuracy Comparison ===")
print(f"Gini Test Accuracy    : {gini_acc:.4f}")
print(f"Entropy Test Accuracy : {entropy_acc:.4f}\n")

# 3. Tune max_depth and min_samples_leaf and find the best combination
best_score = -1
best_params = None
results = []

for max_d in [None, 2, 3, 4, 5, 6, 8]:
  for min_leaf in [1, 2, 3, 5, 10]:
    clf = DecisionTreeClassifier(
        criterion="gini", max_depth=max_d, min_samples_leaf=min_leaf, random_state=42
    )
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    results.append({"max_depth": max_d, "min_samples_leaf": min_leaf, "test_acc": acc})
    if acc > best_score:
      best_score = acc
      best_params = (max_d, min_leaf)

print("=== Best Hyperparameters ===")
print(
    f"Best max_depth: {best_params[0]}, Best min_samples_leaf:"
    f" {best_params[1]}, Best Test Accuracy: {best_score:.4f}\n"
)

# 4. Plot tree with max_depth=3 and save image for submission
dt_plot = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
dt_plot.fit(X_train, y_train)

plt.figure(figsize=(18, 9))
plot_tree(
    dt_plot,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    fontsize=10,
)
plt.title("Decision Tree (max_depth=3) - Wine Dataset")
plt.tight_layout()
plt.savefig("decision_tree_max_depth_3.png", dpi=300)
plt.show()

# 5. Print top 5 most important features and create feature importance table
importances = pd.DataFrame({
    "Feature": wine.feature_names,
    "Importance": dt_gini.feature_importances_,
}).sort_values(by="Importance", ascending=False)

top_5_features = importances.head(5).reset_index(drop=True)
print("=== Top 5 Most Important Features ===")
print(top_5_features.to_string(index=False))

# Save full/top feature importance table as CSV for easy submission
importances.to_csv("feature_importance_table.csv", index=False)
top_5_features.to_csv("top_5_feature_importance.csv", index=False)