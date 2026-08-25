import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_FILE = "messy_student_pass_fail_1000 (1).csv"

df = pd.read_csv(DATA_FILE)

# Remove duplicate rows
df = df.drop_duplicates().copy()

# Replace impossible values with missing values
df.loc[(df["study_hours"] < 0) | (df["study_hours"] > 24), "study_hours"] = np.nan
df.loc[(df["attendance"] < 0) | (df["attendance"] > 100), "attendance"] = np.nan
df.loc[(df["assignments_completed"] < 0) | (df["assignments_completed"] > 10), "assignments_completed"] = np.nan
df.loc[(df["previous_score"] < 0) | (df["previous_score"] > 100), "previous_score"] = np.nan

features = ["study_hours", "attendance", "assignments_completed", "previous_score"]
X = df[features]
y = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=["Fail", "Pass"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Basic visualization
plt.figure(figsize=(7, 5))
df["pass"].value_counts().sort_index().plot(kind="bar")
plt.title("Pass/Fail Distribution")
plt.xlabel("Result (0 = Fail, 1 = Pass)")
plt.ylabel("Number of Students")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
