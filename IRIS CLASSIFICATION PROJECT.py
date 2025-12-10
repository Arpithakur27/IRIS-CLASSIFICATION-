# IRIS CLASSIFICATION PROJECT USING CSV DATASET

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset from CSV File
df = pd.read_csv("IRIS.csv")  
#print(df.head())
#print(df["species"].value_counts())
print(df[45:55])

# 2. Separate Features and Target
X = df.drop("species", axis=1)   # features
y = df["species"]                # target

# Encode text labels → numeric (Setosa=0, Versicolor=1, Virginica=2)
label = LabelEncoder()
y = label.fit_transform(y)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 4. Train Model (SVM)
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
