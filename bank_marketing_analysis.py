import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

csv_file_path = "C:/Users/sasti/Downloads/bank_data/bank-full.csv"  
df = pd.read_csv(csv_file_path, delimiter=";")  

print("Dataset Overview:")
print(df.info())
print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values in Each Column:")
print(df.isnull().sum())

df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop(columns=["y_yes"])
y = df_encoded["y_yes"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X_train, y_train)
print("\nDecision Tree Model Trained Successfully! ")

y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

from sklearn.tree import plot_tree

plt.figure(figsize=(15, 10))
plot_tree(clf, feature_names=X.columns, class_names=["No", "Yes"], filled=True, rounded=True)
plt.title("Decision Tree Visualization")
plt.show()
