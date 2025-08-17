# Task 2 - Data Cleaning & Exploratory Data Analysis on Titanic Dataset

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset (download Titanic CSV from Kaggle and place in same folder as script)
df = pd.read_csv("train.csv")

# ----- Data Cleaning -----
print("\n🔹 First 5 rows of dataset:")
print(df.head())

print("\n🔹 Dataset info before cleaning:")
print(df.info())

# Handling missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)  # too many missing

print("\n🔹 Missing values after cleaning:")
print(df.isnull().sum())

# ----- Exploratory Data Analysis (EDA) -----

# Survival count
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count (0 = Died, 1 = Survived)")
plt.show()

# Survival by Gender
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

# Survival by Passenger Class
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.show()

# Age distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# Fare distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

print("\n✅ Data Cleaning + EDA completed successfully!")