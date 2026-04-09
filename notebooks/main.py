import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# -----------------------------
# LOAD DATASET
# -----------------------------
housing = fetch_california_housing()

df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['PRICE'] = housing.target

print(df.head())

# -----------------------------
# BASIC EDA
# -----------------------------
print("\nDataset Info:")
print(df.info())

print("\nSummary Stats:")
print(df.describe())

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Distribution of target
plt.figure(figsize=(6,4))
sns.histplot(df['PRICE'], bins=30, kde=True)
plt.title("House Price Distribution")
plt.show()

# -----------------------------
# FEATURES & TARGET
# -----------------------------
X = df.drop('PRICE', axis=1)
y = df['PRICE']

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# MODEL (Random Forest)
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -----------------------------
# EVALUATION
# -----------------------------
y_pred = model.predict(X_test)

print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(8,5))
sns.barplot(x=importances, y=features)
plt.title("Feature Importance")
plt.show()

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, 'model.pkl')

print("\nModel saved as model.pkl")