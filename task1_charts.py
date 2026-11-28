
import pandas as pd
import matplotlib.pyplot as plt

# Read employees.csv
df = pd.read_csv("employees.csv")

# --------------------------------
# 1. BAR CHART: Average Salary
#    per Department
# --------------------------------

avg_salary = df.groupby("department")["salary"].mean()

plt.figure(figsize=(8, 5))

bars = plt.bar(
    avg_salary.index,
    avg_salary.values,
    color="skyblue",
    edgecolor="black"
)

plt.title("Average Salary per Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")

# Display values on bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("average_salary_by_department.png")
plt.show()


# --------------------------------
# 2. HISTOGRAM: Salary Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

plt.hist(
    df["salary"],
    bins=5,
    color="orange",
    edgecolor="black"
)

plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")

plt.tight_layout()
plt.savefig("salary_histogram.png")
plt.show()


# --------------------------------
# 3. SCATTER PLOT: Employee age
#    vs Salary by Department
# --------------------------------

plt.figure(figsize=(8, 5))

departments = df["department"].unique()

for department in departments:
    department_data = df[df["department"] == department]

    plt.scatter(
        department_data["age"],
        department_data["salary"],
        label=department
    )

plt.title("Employee age vs Salary by Department")
plt.xlabel("Employee age")
plt.ylabel("Salary")
plt.legend(title="Department")

plt.tight_layout()
plt.savefig("employee_scatter_plot.png")
plt.show()


# --------------------------------
# 4. LINE CHART: Monthly Sales
# --------------------------------

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
sales = [12, 15, 14, 18, 22, 25]

plt.figure(figsize=(8, 5))

plt.plot(
    months,
    sales,
    marker="o",
    color="green",
    linestyle="-",
    label="Monthly Sales"
)

plt.title("Monthly Sales (January to June)")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()

plt.tight_layout()
plt.savefig("monthly_sales_line_chart.png")
plt.show()

print("All 4 charts have been created and saved successfully!")
