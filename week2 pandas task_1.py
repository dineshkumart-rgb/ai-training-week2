
import pandas as pd
import numpy as np

df = pd.read_csv("employees.csv")

print("EMPLOYEE DATA")
print(df)

print("\nHEAD:")
print(df.head())

print("\nINFO:")
df.info()

print("\nDESCRIBE:")
print(df.describe())

print("\nNAME COLUMN:")
print(df["name"])

print("\nNAME AND SALARY:")
print(df[["name", "salary"]])

print("\nCHENNAI EMPLOYEES:")
chennai = df.loc[df["city"] == "Chennai", "name"]
print(", ".join(chennai.tolist()))

print("\nILOC SLICE:")
print(df.iloc[0:3, 1:3])

print("\nSALARY ABOVE 50000:")
high_salary = df[df["salary"] > 50000]
print(high_salary)

print("Salary above 50000:", len(high_salary), "employees")

print("\nIT DEPARTMENT:")
it_employees = df[df["department"] == "IT"]
print(", ".join(it_employees["name"].tolist()))

print("IT department:", len(it_employees), "employees")

print("\nBONUS CHALLENGE:")

arr = np.arange(24)

reshaped = arr.reshape(2, 3, 4)

print("Reshaped array:")
print(reshaped)

print("Overall shape:", reshaped.shape)

for i in range(reshaped.shape[0]):
    print("Slice", i + 1, "shape:", reshaped[i].shape)

print("\nProgram completed successfully!")
