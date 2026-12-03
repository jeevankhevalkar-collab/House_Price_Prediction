
import os
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 1. Load Dataset
data = pd.read_csv(r"D:\tops\python env\ML\House_price_prediction\house_price_regression_dataset.csv")

# 2. Features and Target
X = data[
    [
        "Square_Footage",
        "Num_Bedrooms",
        "Num_Bathrooms",
        "Year_Built",
        "Lot_Size",
        "Garage_Size",
        "Neighborhood_Quality"
    ]
]

# Convert House Price into Classification Categories
y = pd.qcut(
    data["House_Price"].rank(method="first"),
    q=3,
    labels=["Low", "Medium", "High"]
)

# 3. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 5. Train and Evaluate Models
results = []
best_model = None
best_model_name = None
best_score = -1

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    if f1 > best_score:
        best_score = f1
        best_model = model
        best_model_name = name


# 6. Save Model
os.makedirs("models", exist_ok=True)

with open("models/best_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

# 7. Save Model Information
model_info = {
    "best_model": best_model_name,
    "best_f1_score": float(best_score),
    "classes": ["Low", "Medium", "High"]
}

with open("models/model_info.json", "w") as file:
    json.dump(model_info, file, indent=4)

# 8. Save Model Comparison
comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="F1 Score",
    ascending=False
)

comparison.to_csv(
    "models/model_comparison.csv",
    index=False
)

# 9. Final Output
print("\n========== BEST CLASSIFICATION MODEL ==========")
print("Best Model:", best_model_name)
print("Best F1 Score:", best_score)

print("\nModel Comparison:")
print(comparison)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, best_model.predict(X_test)))

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_model.predict(X_test)
))

print("\nBest Model Saved Successfully!")
