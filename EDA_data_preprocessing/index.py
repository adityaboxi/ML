import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Set a nice visual theme for all plots
sns.set_theme(style="whitegrid")


# =========================================================
# PART 1: DATA INSPECTION (Text Output)
# =========================================================
print("=========================================")
print("PART 1: DATA INSPECTION")
print("=========================================\n")

# Load the dataset locally
df = pd.read_csv('titanic.csv')

# 1. How big is the data?
print("--- 1. Data Size (Shape) ---")
print("Shape of the dataset:", df.shape)
print("\n")

# 2. How does the data look like?
print("--- 2. Data Preview ---")
print("First 5 rows:")
print(df.head())
print("\n")
print("Random 5 rows (sample):")
print(df.sample(5))
print("\n")

# 3. Checking column data types and memory usage
print("--- 3. Data Info (Types & Memory) ---")
df.info()
print("\n")

# 4. Checking for missing values
print("--- 4. Missing Values ---")
print(df.isnull().sum())
print("\n")

# 5. Getting mathematical insights
print("--- 5. Mathematical Insights (Describe) ---")
print(df.describe())
print("\n")

# 6. Checking for duplicate values
print("--- 6. Duplicate Rows ---")
print("Total duplicate rows:", df.duplicated().sum())
print("\n")

# 7. Analyzing correlation between numerical columns
print("--- 7. Correlation Matrix ---")
print(df.corr(numeric_only=True))
print("\n\n")


# =========================================================
# PART 2: DATA VISUALIZATION (Plots)
# =========================================================
print("=========================================")
print("PART 2: DATA VISUALIZATION")
print("=========================================\n")

# Load the rest of the datasets locally (using pandas instead of sns.load_dataset)
print("Loading datasets...")
tips = pd.read_csv('tips.csv')
flights = pd.read_csv('flights.csv')
iris = pd.read_csv('iris.csv')
titanic = df.copy() # We already loaded this above

# --- 1. Scatterplot (Numerical - Numerical) ---
print("Plotting 1: Scatterplot")
plt.figure(figsize=(8, 6))
sns.scatterplot(data=tips, x='total_bill', y='tip', hue='sex', style='smoker', size='size')
plt.title("1. Scatterplot: Total Bill vs Tip")
plt.tight_layout()
plt.show()

# --- 2. Bar Plot (Numerical - Categorical) ---
print("Plotting 2: Bar Plot")
plt.figure(figsize=(8, 6))
sns.barplot(data=titanic, x='Pclass', y='Age', hue='Sex', errorbar=None)
plt.title("2. Bar Plot: Average Age by Pclass and Sex")
plt.tight_layout()
plt.show()

# --- 3. Box Plot (Numerical - Categorical) ---
print("Plotting 3: Box Plot")
plt.figure(figsize=(8, 6))
sns.boxplot(data=titanic, x='Sex', y='Age', hue='Survived')
plt.title("3. Box Plot: Age Distribution by Sex and Survival")
plt.tight_layout()
plt.show()

# --- 4. Density Plot (Numerical - Categorical) ---
print("Plotting 4: Density Plot")
plt.figure(figsize=(8, 6))
sns.kdeplot(data=titanic[titanic['Survived']==0]['Age'], label='Died', fill=True, alpha=0.3)
sns.kdeplot(data=titanic[titanic['Survived']==1]['Age'], label='Survived', fill=True, alpha=0.3)
plt.title("4. Density Plot: Age Distribution by Survival")
plt.legend()
plt.tight_layout()
plt.show()

# --- 5. Heatmap (Categorical - Categorical) ---
print("Plotting 5: Heatmap")
plt.figure(figsize=(6, 4))
sns.heatmap(pd.crosstab(titanic['Pclass'], titanic['Survived']), annot=True, fmt='d', cmap='Blues')
plt.title("5. Heatmap: Pclass vs Survival Counts")
plt.tight_layout()
plt.show()

# --- 6. Clustermap (Titanic) ---
print("Plotting 6: Clustermap (Titanic)")
sns.clustermap(pd.crosstab(titanic['Parch'], titanic['Survived']), cmap='viridis')
plt.show()

# --- 7. Pairplot (Iris Dataset) ---
print("Plotting 7: Pairplot (Iris)")
sns.pairplot(iris, hue='species')
plt.show()

# --- 8. Lineplot (Flights Dataset) ---
print("Plotting 8: Lineplot (Flights)")
new_flights = flights.groupby('year')['passengers'].sum().reset_index()
plt.figure(figsize=(8, 6))
sns.lineplot(data=new_flights, x='year', y='passengers', marker='o')
plt.title("8. Lineplot: Total Passengers by Year")
plt.tight_layout()
plt.show()

# --- 9. Clustermap (Flights Dataset) ---
print("Plotting 9: Clustermap (Flights)")
flights_pivot = flights.pivot_table(values='passengers', index='month', columns='year')
sns.clustermap(flights_pivot, cmap='mako')
plt.show()

print("\nAll tasks and plots generated successfully!")