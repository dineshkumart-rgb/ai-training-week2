import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. StandardScaler & MinMaxScaler on age and income
df_num = pd.DataFrame({
    'age': [25.0, 37.5, 40.0, 35.0, 37.5],
    'income': [30000.0, 45000.0, 66000.0, 80000.0, 52000.0]
})

std_scaler = StandardScaler()
df_std = pd.DataFrame(std_scaler.fit_transform(df_num), columns=['age', 'income'])

print("--- StandardScaler Output ---")
print(df_std)
print("Mean (~0):", df_std.mean().round(4).to_dict())
print("Std (~1):", df_std.std(ddof=0).round(4).to_dict(), "\n")

minmax_scaler = MinMaxScaler()
df_minmax = pd.DataFrame(minmax_scaler.fit_transform(df_num), columns=['age', 'income'])

print("--- MinMaxScaler Output (Range 0 to 1) ---")
print(df_minmax)
print("Min:", df_minmax.min().round(4).to_dict())
print("Max:", df_minmax.max().round(4).to_dict(), "\n")

# 2. Breast Cancer dataset: KNN & Decision Tree (fit scaler on train data ONLY)
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

# Without scaling
knn_raw = KNeighborsClassifier(n_neighbors=5)
knn_raw.fit(X_train, y_train)
knn_raw_acc = accuracy_score(y_test, knn_raw.predict(X_test))

dt_raw = DecisionTreeClassifier(random_state=42)
dt_raw.fit(X_train, y_train)
dt_raw_acc = accuracy_score(y_test, dt_raw.predict(X_test))

# With scaling (fit ONLY on X_train to prevent data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
knn_scaled_acc = accuracy_score(y_test, knn_scaled.predict(X_test_scaled))

dt_scaled = DecisionTreeClassifier(random_state=42)
dt_scaled.fit(X_train_scaled, y_train)
dt_scaled_acc = accuracy_score(y_test, dt_scaled.predict(X_test_scaled))

print("--- Breast Cancer Model Comparison ---")
print(f"KNN without scaling : {knn_raw_acc:.4f}")
print(f"KNN with scaling    : {knn_scaled_acc:.4f}")
print(f"DT without scaling  : {dt_raw_acc:.4f}")
print(f"DT with scaling     : {dt_scaled_acc:.4f}\n")

# 3. Bonus Challenge: RobustScaler on data with outliers
df_outliers = pd.DataFrame({
    'age': [25.0, 35.0, 40.0, 38.0, 120.0],
    'income': [30000.0, 45000.0, 50000.0, 52000.0, 950000.0]
})

robust_scaler = RobustScaler()
df_robust = pd.DataFrame(robust_scaler.fit_transform(df_outliers), columns=['age', 'income'])

print("--- Bonus: RobustScaler on Data with Outliers ---")
print(df_robust)