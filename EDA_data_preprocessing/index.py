import pandas as pd

# ---------------------------------------------------------
# Load the dataset
# (Make sure 'titanic.csv' is in the same folder as this script)
# ---------------------------------------------------------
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
# Note: By default, df.corr() only looks at numeric columns.
print(df.corr(numeric_only=True)) 











