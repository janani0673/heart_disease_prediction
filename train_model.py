import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Load dataset
DATA_PATH = r"D:\heart disease prediction\dataset\heart_disease_processed_yes_no_10000.csv"
df = pd.read_csv(DATA_PATH)

TARGET = "Heart_Disease"

# Convert Yes/No to 1/0
df["Fasting_Blood_Sugar"] = df["Fasting_Blood_Sugar"].map({"Yes": 1, "No": 0})
df["Exercise_Induced_Angina"] = df["Exercise_Induced_Angina"].map({"Yes": 1, "No": 0})

# Features & target
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# Column types
numeric_cols = ["Age", "Resting_BP", "Cholesterol", "Max_Heart_Rate", "Fasting_Blood_Sugar", "Exercise_Induced_Angina"]
categorical_cols = ["Sex", "Chest_Pain_Type", "Resting_ECG", "ST_Slope"]

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# Pipeline
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42, class_weight="balanced"))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit pipeline
pipeline.fit(X_train, y_train)

# Save pipeline
os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/heart_pipeline.pkl")

print("✅ Model trained and saved successfully")
