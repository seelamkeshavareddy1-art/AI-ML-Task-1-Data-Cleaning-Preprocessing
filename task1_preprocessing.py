import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# 1. Import Dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

print("========== DATASET EXPLORATION ==========")
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# 2. Handle Missing Values
print("\n========== HANDLING MISSING VALUES ==========")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("\nMissing Values After Handling:")
print(df.isnull().sum())


# 3. Remove Unnecessary Columns
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])


# 4. Encode Categorical Features
print("\n========== CATEGORICAL ENCODING ==========")

df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

# Convert Boolean values to integers
for column in df.select_dtypes(include="bool").columns:
    df[column] = df[column].astype(int)

print("\nDataset After Encoding:")
print(df.head())


# 5. Detect Outliers Using Boxplot
print("\n========== OUTLIER DETECTION ==========")

# Only continuous numerical features
outlier_columns = ["Age", "Fare", "SibSp", "Parch"]

plt.figure(figsize=(12, 6))
sns.boxplot(data=df[outlier_columns])
plt.title("Boxplot Before Outlier Removal")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("screenshots/outliers_before.png")
plt.show()


# 6. Remove Outliers Using IQR
print("\nRemoving outliers using IQR method...")

for column in outlier_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower_bound) &
        (df[column] <= upper_bound)
    ]

print("Outliers removed successfully.")


# 7. Feature Scaling
print("\n========== FEATURE SCALING ==========")

numeric_columns = df.select_dtypes(include=np.number).columns

# Do not scale target variable
if "Survived" in numeric_columns:
    feature_columns = numeric_columns.drop("Survived")
else:
    feature_columns = numeric_columns

scaler = StandardScaler()

df[feature_columns] = scaler.fit_transform(df[feature_columns])

print("\nDataset After Scaling:")
print(df.head())


# 8. Final Dataset
print("\n========== FINAL DATASET ==========")

print("\nFinal Shape:")
print(df.shape)

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nFinal Data Types:")
print(df.dtypes)


# 9. Save Cleaned Dataset
df.to_csv("data/Titanic-Cleaned.csv", index=False)

print("\n========================================")
print("Cleaned dataset saved successfully!")
print("========================================")