# Task 3 - Decision Tree Classifier on Bank Marketing Dataset

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# ----- Step 1: Load Dataset -----
df = pd.read_csv("bank.csv", sep=';')  # Replace with full path if needed
print("\n🔹 First 5 rows of dataset:")
print(df.head())

print("\n🔹 Dataset info:")
print(df.info())

# ----- Step 2: Data Cleaning & Encoding -----
# Convert categorical variables to numeric
df_encoded = pd.get_dummies(df, drop_first=True)

# Separate features and target
X = df_encoded.drop('y_yes', axis=1)  # 'y_yes' = 1 if customer subscribed
y = df_encoded['y_yes']

# ----- Step 3: Split Data -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ----- Step 4: Build Decision Tree -----
clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# ----- Step 5: Make Predictions -----
y_pred = clf.predict(X_test)

# ----- Step 6: Evaluate Model -----
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n🔹 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n🔹 Classification Report:\n", classification_report(y_test, y_pred))

# ----- Step 7: Visualize Decision Tree -----
plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=X.columns, class_names=['No','Yes'], filled=True)
plt.title("Decision Tree for Bank Marketing Dataset")
plt.show()