from sklearn import datasets
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools

iris = datasets.load_iris(as_frame=True)
df = iris.frame

plant_growth_data = {
    "weight": [
        4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14,
        4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69,
        6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26
    ],
    "group": ["ctrl"] * 10 + ["trt1"] * 10 + ["trt2"] * 10
}
plant_df = pd.DataFrame(plant_growth_data)


# Question 1a
plt.figure(figsize=(8, 6))
plt.hist(df["sepal width (cm)"], edgecolor="black")
plt.xlabel("Sepal Width in cm")
plt.ylabel("Frequency")
plt.title("Histogram of Sepal Width")
plt.show()


# Question 1b
# Based on the histogram, mean or median?
print("Question 1b:")
print("I think the mean is a little higher than the median.")
print("It looks a little right sided because the tail goes more to the right.")
print()


# Question 1c
# Confirm mean and median
sw = df["sepal width (cm)"]

print("Question 1c:")
print("Mean:", round(sw.mean(), 3))
print("Median:", sw.median())
print()


# Question 1d
# Only 27% of flowers have Sepal.Width higher than _____ cm
percentile_73 = sw.quantile(0.73)
print("Question 1d:")
print(f"Only about 27% of flowers have a sepal width greater than {round(percentile_73, 3)} cm.")
print()

# Question 1e
# Scatterplots of each pair of numerical iris variables
numeric_columns = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

plot_num = 1
for x, y in itertools.combinations(numeric_columns, 2):
    plt.figure(figsize=(8, 6))
    plt.scatter(df[x], df[y], alpha=0.6, edgecolor="black")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(x + " vs " + y)
    plt.show()
    plot_num += 1

# Question 1f
# Strongest and weakest relationship
print("Question 1f:")
print("I think sepal length and sepal width have the weakest relationship.")
print()

# Question 2a
# Histogram of PlantGrowth weight with breakpoints every 0.3 starting at 3.3
bins = np.arange(3.3, plant_df["weight"].max() + 0.3, 0.3)

plt.figure(figsize=(8, 6))
plt.hist(plant_df["weight"], bins=bins, edgecolor="black")
plt.xlabel("Weight")
plt.ylabel("Frequency")
plt.title("Histogram of PlantGrowth Weights")
plt.show()

# Question 2b
ctrl = plant_df.loc[plant_df["group"] == "ctrl", "weight"]
trt1 = plant_df.loc[plant_df["group"] == "trt1", "weight"]
trt2 = plant_df.loc[plant_df["group"] == "trt2", "weight"]

plt.figure(figsize=(8, 6))
plt.boxplot([ctrl, trt1, trt2], tick_labels=["ctrl", "trt1", "trt2"])
plt.xlabel("Group")
plt.ylabel("Weight")
plt.title("PlantGrowth Weight by Group")
plt.show()

# Question 2c
print("Question 2c:")
print("It looks like most of the trt1 weights are below the smallest trt2 weight.")
print()

# Question 2d
min_trt2 = trt2.min()
below_min_trt2 = trt1[trt1 < min_trt2]
exact_percentage = len(below_min_trt2) / len(trt1) * 100

print("Question 2d:")
print("Minimum trt2 weight:", min_trt2)
print("Number of trt1 weights below that:", len(below_min_trt2))
print("Exact percentage of trt1 below min(trt2):", round(exact_percentage, 1), "%")
print()

# Question 2e

above_55 = plant_df.loc[plant_df["weight"] > 5.5]
group_counts = above_55["group"].value_counts()

plt.figure(figsize=(8, 6))
plt.bar(group_counts.index, group_counts.values)

plt.xlabel("Group")
plt.ylabel("Count")
plt.title("Groups with Plant Weight Above 5.5")
plt.show()
