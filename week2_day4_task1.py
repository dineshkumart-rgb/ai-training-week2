from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# 1. Imbalanced dataset (95% class 0: Legitimate, 5% class 1: Fraud)
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    weights=[0.95, 0.05],
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Majority-class baseline model (always predicts 0)
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
y_pred_dummy = dummy.predict(X_test)

acc_d = accuracy_score(y_test, y_pred_dummy)
prec_d = precision_score(y_test, y_pred_dummy, zero_division=0)
rec_d = recall_score(y_test, y_pred_dummy, zero_division=0)
f1_d = f1_score(y_test, y_pred_dummy, zero_division=0)

print(
    f"Majority-class model: accuracy {acc_d:.2f}, precision {prec_d:.2f}, recall {rec_d:.2f}, F1 {f1_d:.2f}"
)

# 3. Default LogisticRegression
lr = LogisticRegression(random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\n--- LogisticRegression (Default) ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print("Classification Report:\n", classification_report(y_test, y_pred_lr, zero_division=0))

# 4. Balanced LogisticRegression (class_weight='balanced')
lr_bal = LogisticRegression(class_weight="balanced", random_state=42)
lr_bal.fit(X_train, y_train)
y_pred_bal = lr_bal.predict(X_test)

print("--- LogisticRegression (class_weight='balanced') ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_bal))
print("Classification Report:\n", classification_report(y_test, y_pred_bal, zero_division=0))