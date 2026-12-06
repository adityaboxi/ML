# ============================================================
# DAY 24 — FEATURE SCALING (Standardization / Z-score)
# ============================================================

# ---------- 1. Imports ----------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt          # fixed: mathplotlib -> matplotlib
import seaborn as sns                    # fixed: seaboarn -> seaborn

# ---------- 2. Load Data ----------
df = pd.read_csv('Social_Network_Ads.csv')   # fixed: pdf -> pd; Scocial -> Social

df = df.iloc[:, 2:]   # keep Age, EstimatedSalary, Purchased
print(df.sample(5))

# ---------- 3. Train-Test Split (original data) ----------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df.drop('Purchased', axis=1),
    df['Purchased'],
    test_size=0.3,
    random_state=0
)

print(X_train.shape, X_test.shape)

# ---------- 4. StandardScaler ----------
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)                              # learn mean & std from train only
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("Learned mean:", scaler.mean_)
print(X_train.head())
print(X_train_scaled[:5])

# Convert back to DataFrame for easy plotting
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=X_test.columns)

print(np.round(X_train.describe(), 1))
print(np.round(X_train_scaled.describe(), 1))

# ---------- 5. Scatter: Before vs After Scaling ----------
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))
ax1.scatter(X_train['Age'], X_train['EstimatedSalary'])
ax1.set_title("Before Scaling")
ax2.scatter(X_train_scaled['Age'], X_train_scaled['EstimatedSalary'], color='red')
ax2.set_title("After Scaling")
plt.show()

# ---------- 6. KDE: Both features before vs after ----------
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

ax1.set_title('Before Scaling')
sns.kdeplot(X_train['Age'], ax=ax1)
sns.kdeplot(X_train['EstimatedSalary'], ax=ax1)

ax2.set_title('After Standard Scaling')
sns.kdeplot(X_train_scaled['Age'], ax=ax2)
sns.kdeplot(X_train_scaled['EstimatedSalary'], ax=ax2)
plt.show()

# ---------- 7. KDE: Age only ----------
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))
ax1.set_title('Age Distribution Before Scaling')
sns.kdeplot(X_train['Age'], ax=ax1)
ax2.set_title('Age Distribution After Standard Scaling')
sns.kdeplot(X_train_scaled['Age'], ax=ax2)
plt.show()

# ---------- 8. KDE: Salary only ----------
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))
ax1.set_title('Salary Distribution Before Scaling')
sns.kdeplot(X_train['EstimatedSalary'], ax=ax1)
ax2.set_title('Salary Distribution After Standard Scaling')
sns.kdeplot(X_train_scaled['EstimatedSalary'], ax=ax2)
plt.show()

# ---------- 9. Logistic Regression: with vs without scaling ----------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

lr        = LogisticRegression()
lr_scaled = LogisticRegression()

lr.fit(X_train, y_train)
lr_scaled.fit(X_train_scaled, y_train)

y_pred        = lr.predict(X_test)
y_pred_scaled = lr_scaled.predict(X_test_scaled)

print("Logistic Regression (Actual):", accuracy_score(y_test, y_pred))
print("Logistic Regression (Scaled):", accuracy_score(y_test, y_pred_scaled))

# ---------- 10. Decision Tree: with vs without scaling ----------
from sklearn.tree import DecisionTreeClassifier

dt        = DecisionTreeClassifier()
dt_scaled = DecisionTreeClassifier()

dt.fit(X_train, y_train)
dt_scaled.fit(X_train_scaled, y_train)

y_pred        = dt.predict(X_test)
y_pred_scaled = dt_scaled.predict(X_test_scaled)

print("Decision Tree (Actual):", accuracy_score(y_test, y_pred))
print("Decision Tree (Scaled):", accuracy_score(y_test, y_pred_scaled))

# ---------- 11. Effect of Outliers ----------
print(df.describe())

# ⚠️ FIXED: df.append() is REMOVED in pandas 2.0+
# Use pd.concat instead
outliers = pd.DataFrame({
    'Age': [5, 90, 95],
    'EstimatedSalary': [1000, 250000, 350000],
    'Purchased': [0, 1, 1]
})
df = pd.concat([df, outliers], ignore_index=True)
print(df)

# ---------- 12. Visualize outliers ----------
plt.scatter(df['Age'], df['EstimatedSalary'])
plt.xlabel('Age')
plt.ylabel('EstimatedSalary')
plt.title('Data with Outliers')
plt.show()

# ---------- 13. Re-split with outliers ----------
X_train, X_test, y_train, y_test = train_test_split(
    df.drop('Purchased', axis=1),
    df['Purchased'],
    test_size=0.3,
    random_state=0
)
print(X_train.shape, X_test.shape)

# ---------- 14. Re-scale ----------
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=X_test.columns)

# ---------- 15. Scatter: outliers before vs after scaling ----------
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))
ax1.scatter(X_train['Age'], X_train['EstimatedSalary'])
ax1.set_title("Before Scaling (with outliers)")
ax2.scatter(X_train_scaled['Age'], X_train_scaled['EstimatedSalary'], color='red')
ax2.set_title("After Scaling (with outliers)")
plt.show()



#/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////




