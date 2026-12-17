#Stage 3: Transaction Fraud Risk Intelligence Model.
"""Stage 3: Transaction Fraud Risk Intelligence Model."""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/raw/02_transactions.csv"
MODEL_PATH = "models/fraud_risk_model.pkl"

NUMERIC_FEATURES = ["amount_inr", "hour_of_day"]
CATEGORICAL_FEATURES = [
    "merchant_category",
    "transaction_type",
    "day_of_week",
    "is_international",
    "velocity_flag",
    "geo_anomaly_flag",
    "high_amount_flag",
]
TARGET = "fraud_label"


def train_risk_model() -> Pipeline:
  """Train, evaluate, and save a Random Forest fraud risk classifier."""
  df = pd.read_csv(DATA_PATH)

  # Select only real input features (exclude IDs, timestamps, and fraud_reason)
  X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
  y = df[TARGET]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  preprocessor = ColumnTransformer(
      transformers=[
          ("num", StandardScaler(), NUMERIC_FEATURES),
          (
              "cat",
              OneHotEncoder(handle_unknown="ignore"),
              CATEGORICAL_FEATURES,
          ),
      ]
  )

  pipeline = Pipeline([
      ("preprocessor", preprocessor),
      (
          "clf",
          RandomForestClassifier(
              n_estimators=200,
              class_weight="balanced",
              random_state=42,
          ),
      ),
  ])

  pipeline.fit(X_train, y_train)
  y_pred = pipeline.predict(X_test)
  y_proba = pipeline.predict_proba(X_test)[:, 1]

  print("\n=== Fraud Risk Model Classification Report ===")
  print(classification_report(y_test, y_pred, zero_division=0))
  print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

  joblib.dump(pipeline, MODEL_PATH)
  print(f"Saved fraud risk model to: {MODEL_PATH}")
  return pipeline


if __name__ == "__main__":
  train_risk_model()