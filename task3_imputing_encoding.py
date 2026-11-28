import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

# 1. DataFrame உருவாக்குதல்
df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
    'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
    'size': ['S', 'L', 'M', 'S', 'L']
})

print("--- Original DataFrame ---")
print(df, "\n")

# 2. SimpleImputer (age -> median, city -> most_frequent)
df_simple = df.copy()
age_imputer = SimpleImputer(strategy='median')
city_imputer = SimpleImputer(strategy='most_frequent')

df_simple[['age']] = age_imputer.fit_transform(df_simple[['age']])
df_simple[['city']] = city_imputer.fit_transform(df_simple[['city']])

print("--- After SimpleImputer (age=median, city=most_frequent) ---")
print(df_simple, "\n")

# 3. KNNImputer on numeric columns (age, income) & comparison
knn_imputer = KNNImputer(n_neighbors=2)
knn_numeric = knn_imputer.fit_transform(df[['age', 'income']])

df_knn = df_simple.copy()
df_knn[['age', 'income']] = knn_numeric

print("--- Numeric Comparison: SimpleImputer (median) vs KNNImputer ---")
comparison = pd.DataFrame({
    'age_simple_median': df_simple['age'],
    'age_knn': df_knn['age'],
    'income_original': df['income'],
    'income_knn': df_knn['income']
})
print(comparison, "\n")

# 4. OneHotEncoder on 'city' and OrdinalEncoder on 'size' (order: S < M < L)
df_encoded = df_knn.copy()

ohe = OneHotEncoder(sparse_output=False)
city_encoded = ohe.fit_transform(df_encoded[['city']])
city_cols = ohe.get_feature_names_out(['city'])
city_df = pd.DataFrame(city_encoded, columns=city_cols, index=df_encoded.index)

oe = OrdinalEncoder(categories=[['S', 'M', 'L']])
df_encoded['size_encoded'] = oe.fit_transform(df_encoded[['size']])

df_encoded = pd.concat([df_encoded.drop(columns=['city', 'size']), city_df], axis=1)

print("--- After OneHotEncoder (city) & OrdinalEncoder (size) ---")
print(df_encoded, "\n")

# 5. LabelEncoder on target column (example target: 'size_encoded' or a target column)
le = LabelEncoder()
df_encoded['target_encoded'] = le.fit_transform(df_encoded['size_encoded'])

print("--- Final Encoded DataFrame ---")
print(df_encoded)