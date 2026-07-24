import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
df = pd.read_csv("cleaned_data.csv")

print(df.head())
print(df.info())
print(df.describe(include="all"))
# Numeric columns
print(df.select_dtypes(include=np.number).columns)
arr = df["id"].to_numpy()
print(arr)
updated_arr = arr * 1.10
print(updated_arr[:10])
filtered = df[(df["id"] >= 100) & (df["id"] <= 500)]
print(filtered.head())
# New numeric column
df["double_id"] = df["id"] * 2

# Statistics using NumPy
for col in ["id", "double_id"]:

    data = df[col].to_numpy()

    print(f"\n----- {col} -----")
    print("Mean:", np.mean(data))
    print("Median:", np.median(data))
    print("Standard Deviation:", np.std(data))
    print("90th Percentile:", np.percentile(data, 90))
    # Feature Engineering
df["id_square"] = df["id"] ** 2
print(df.head())
# Pivot Table 1
pivot1 = pd.pivot_table(
    df,
    index="gender",
    values="id",
    aggfunc="mean"
)

print("\nPivot Table 1")
print(pivot1)
# Pivot Table 2
pivot2 = pd.pivot_table(
    df,
    index="gender",
    values="id_square",
    aggfunc="max"
)

print("\nPivot Table 2")
print(pivot2)
# GroupBy Aggregation
group = df.groupby("gender").agg({
    "id": ["mean", "max"],
    "id_square": ["min", "sum"]
})

print("\nGroupBy Result")
print(group)
# Bucket Segmentation Function
def id_bucket(x):
    if x <= 300:
        return "Low"
    elif x <= 700:
        return "Medium"
    else:
        return "High"
    
    # Apply Bucket Function
df["id_bucket"] = df["id"].apply(id_bucket)

print(df[["id", "id_bucket"]].head(10))

# Correlation Matrix
corr = df.select_dtypes(include=np.number).corr()

print("\nCorrelation Matrix")
print(corr)

corr_pairs = corr.unstack()
corr_pairs = corr_pairs[corr_pairs.index.get_level_values(0) != corr_pairs.index.get_level_values(1)]

print("\nHighest Correlations")
print(corr_pairs.sort_values(ascending=False).head())

print("\nLowest Correlations")
print(corr_pairs.sort_values().head())

# Hypothesis Testing

male = df[df["gender"] == "Male"]["id"]
female = df[df["gender"] == "Female"]["id"]

t_stat, p_value = stats.ttest_ind(male, female, equal_var=False)

print("T-Statistic:", t_stat)
print("P-Value:", p_value)
alpha = 0.05

if p_value < alpha:
    print("Reject H0")
    print("There is a significant difference between Male and Female average IDs.")
else:
    print("Fail to Reject H0")
    print("There is no significant difference between Male and Female average IDs.")

    plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(df["id"], df["id_square"])
plt.title("Scatter Plot")
plt.xlabel("ID")
plt.ylabel("ID Square")
plt.savefig("scatter_plot.png")
plt.show()

plt.figure(figsize=(8,6))
sns.barplot(data=df, x="gender", y="id")
plt.title("Average ID by Gender")
plt.savefig("bar_plot.png")
plt.show()

plt.figure(figsize=(8,6))
plt.hist(df["id"], bins=20)
plt.title("ID Distribution")
plt.xlabel("ID")
plt.ylabel("Frequency")
plt.savefig("histogram.png")
plt.show()

df.to_csv("final_eda_dataset.csv", index=False)

print("EDA Completed Successfully!")