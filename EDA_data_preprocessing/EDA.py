import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")

# ==========================================
# 1. LOAD DATASETS (+ normalise column names to lowercase)
# ==========================================
print("Loading datasets...")
tips = pd.read_csv("tips.csv")
try:
    titanic = pd.read_csv("titanic.csv")      # full Titanic data (see curl command)
except FileNotFoundError:
    titanic = sns.load_dataset("titanic")          # fallback: downloads it (needs internet)
flights = pd.read_csv("flights.csv")
iris = pd.read_csv("iris.csv")

for df in (tips, titanic, flights, iris):
    df.columns = df.columns.str.strip().str.lower()   # 'Pclass' -> 'pclass', etc.

print("titanic columns:", titanic.columns.tolist())   # check names once

# ==========================================
# 2. GRID FOR THE LIGHT PLOTS (2 x 3)
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Exploratory Data Analysis (EDA) - All Plots", fontsize=20)

# 1. Scatterplot (numerical - numerical)
sns.scatterplot(data=tips, x="total_bill", y="tip", hue="sex",
                style="smoker", size="size", ax=axes[0, 0])
axes[0, 0].set_title("1. Scatterplot: Total Bill vs Tip")

# 2. Bar plot (numerical - categorical)
sns.barplot(data=titanic, x="pclass", y="age", hue="sex",
            errorbar=None, ax=axes[0, 1])
axes[0, 1].set_title("2. Bar Plot: Age by Pclass and Sex")

# 3. Box plot (numerical - categorical)
sns.boxplot(data=titanic, x="sex", y="age", hue="survived", ax=axes[0, 2])
axes[0, 2].set_title("3. Box Plot: Age by Sex and Survival")

# 4. Density plot (numerical - categorical)
sns.kdeplot(data=titanic[titanic["survived"] == 0], x="age",
            label="Died", fill=True, alpha=0.5, ax=axes[1, 0])
sns.kdeplot(data=titanic[titanic["survived"] == 1], x="age",
            label="Survived", fill=True, alpha=0.5, ax=axes[1, 0])
axes[1, 0].set_title("4. Density Plot: Age by Survival")
axes[1, 0].legend()

# 5. Heatmap (categorical - categorical)
sns.heatmap(pd.crosstab(titanic["pclass"], titanic["survived"]),
            annot=True, fmt="d", cmap="Blues", ax=axes[1, 1])
axes[1, 1].set_title("5. Heatmap: Pclass vs Survival")

# 6. Line plot (numerical - numerical)
new_flights = flights.groupby("year")["passengers"].sum().reset_index()
sns.lineplot(data=new_flights, x="year", y="passengers", marker="o", ax=axes[1, 2])
axes[1, 2].set_title("6. Lineplot: Total Passengers by Year")

fig.tight_layout(rect=[0, 0, 1, 0.95])      # leave room for the suptitle
fig.savefig("eda_grid.png", dpi=150)
plt.show()

# ==========================================
# 3. HEAVY PLOTS (cannot live inside a subplot grid)
# ==========================================
print("Showing Pairplot and Clustermaps (close each window to continue)...")

# 7. Pairplot (Iris)
g = sns.pairplot(iris, hue="species")
g.figure.suptitle("7. Pairplot: Iris Dataset", y=1.02)
plt.show()

# 8. Clustermap (Titanic)
g = sns.clustermap(pd.crosstab(titanic["parch"], titanic["survived"]), cmap="viridis")
g.figure.suptitle("8. Clustermap: Parch vs Survival (Titanic)", y=1.02)
plt.show()

# 9. Clustermap (Flights) - months in calendar order
flights_pivot = flights.pivot_table(values="passengers", index="month", columns="year")
month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
if set(month_order) == set(flights_pivot.index):
    flights_pivot = flights_pivot.reindex(month_order)
g = sns.clustermap(flights_pivot, cmap="mako")
g.figure.suptitle("9. Clustermap: Flights Passengers", y=1.02)
plt.show()

print("\nAll code executed successfully!")