
# Task 1: Splits and the Overfitting Experiment

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# -----------------------------------
# 1. Load the Breast Cancer dataset
# -----------------------------------

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("\nClass Balance:")
print(pd.Series(y).value_counts().rename(index={
    0: "Malignant",
    1: "Benign"
}))

# -----------------------------------
# 2. Split into Train, Validation, Test
# -----------------------------------

# First split: 80% train + validation, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: 60% train, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nSplit Shapes:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# -----------------------------------
# 3. Train Decision Tree Models
# -----------------------------------

depths = [1, 3, 5, 10, None]

results = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Calculate accuracy
    train_accuracy = accuracy_score(
        y_train, model.predict(X_train)
    )

    val_accuracy = accuracy_score(
        y_val, model.predict(X_val)
    )

    results.append({
        "Depth": str(depth),
        "Train accuracy": train_accuracy,
        "Validation accuracy": val_accuracy
    })

# -----------------------------------
# 4. Display Accuracy Table
# -----------------------------------

results_df = pd.DataFrame(results)

print("\nAccuracy Results:")
print(results_df.to_string(
    index=False,
    formatters={
        "Train accuracy": "{:.4f}".format,
        "Validation accuracy": "{:.4f}".format
    }
))

# -----------------------------------
# 5. Identify Overfitting
# -----------------------------------

train_scores = results_df["Train accuracy"].values
val_scores = results_df["Validation accuracy"].values

overfit_index = None

for i in range(1, len(depths)):
    if val_scores[i] < val_scores[i-1] and train_scores[i] > train_scores[i-1]:
        overfit_index = i
        break

# -----------------------------------
# 6. Plot Depth vs Accuracy
# -----------------------------------

x_labels = ["1", "3", "5", "10", "None"]
x = np.arange(len(x_labels))

plt.figure(figsize=(10, 6))

plt.plot(
    x, train_scores,
    marker="o",
    linewidth=2,
    label="Training Accuracy"
)

plt.plot(
    x, val_scores,
    marker="s",
    linewidth=2,
    label="Validation Accuracy"
)

if overfit_index is not None:
    plt.axvline(
        x=overfit_index,
        color="red",
        linestyle="--",
        label="Overfitting begins (validation decline)"
    )

    plt.annotate(
        "Possible overfitting",
        xy=(overfit_index, val_scores[overfit_index]),
        xytext=(overfit_index, val_scores[overfit_index] - 0.08),
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red"
    )

plt.xticks(x, x_labels)
plt.xlabel("Decision Tree Maximum Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Training vs Validation Accuracy")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
