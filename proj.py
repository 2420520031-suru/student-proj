import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
data = pd.read_csv("student_dropout.csv")

print("First Five Records")
print(data.head())

# Features
X = data[['Attendance',
          'Previous_Grade',
          'Assignments',
          'Study_Hours']]

# Target
y = data['Dropout']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression()

model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("\nAccuracy:", accuracy)

# Classification Report
print("\nClassification Report")
print(classification_report(y_test, prediction))

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, prediction))

# Predict New Student
new_student = pd.DataFrame({
    "Attendance":[65],
    "Previous_Grade":[60],
    "Assignments":[6],
    "Study_Hours":[2]
})

result = model.predict(new_student)

if result[0] == 1:
    print("\nPrediction: Student is likely to Drop Out")
else:
    print("\nPrediction: Student is likely to Continue")