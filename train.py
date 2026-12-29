
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("startup data.csv")

print("Dataset loaded:", data.shape)

# 2. Remove rows without target
data = data.dropna(subset=["status"])

# 3. Define input columns
numeric_features = [
    "age_first_funding_year",
    "age_last_funding_year",
    "relationships",
    "funding_rounds",
    "funding_total_usd",
    "milestones",
    "avg_participants",
    "is_top500",
    "has_VC",
    "has_angel",
    "has_roundA",
    "has_roundB",
    "has_roundC",
    "has_roundD"
]

categorical_features = [
    "category_code",
    "state_code"
]

features = numeric_features + categorical_features

# Check required columns
missing = [col for col in features + ["status"]
           if col not in data.columns]

if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

X = data[features]
y = data["status"].astype(str).str.strip().str.lower()

print("\nTarget distribution:")
print(y.value_counts())

# 4. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 5. Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# 8. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel training completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 9. Save model and feature information
joblib.dump({
    "model": model,
    "features": features,
    "classes": list(model.classes_)
}, "startup-model.joblib")

print("\nModel saved as startup-model.joblib")
