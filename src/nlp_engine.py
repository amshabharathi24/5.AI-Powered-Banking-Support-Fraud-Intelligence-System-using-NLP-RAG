## Stage 1 : NLP for intent and sentiment classification
import joblib 
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

def train_text_classifier(
    texts: pd.Series, labels: pd.Series, model_path: str, task_name: str
) -> Pipeline:
  """Train, evaluate, and save a TF-IDF + Logistic Regression pipeline."""
  X_train, X_test, y_train, y_test = train_test_split(
      texts, labels, test_size=0.2, random_state=42, stratify=labels
  )

  pipeline = Pipeline([
      ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
      ("clf", LogisticRegression(max_iter=1000, random_state=42)),
  ])

  pipeline.fit(X_train, y_train)
  y_pred = pipeline.predict(X_test)

  print(f"\n=== {task_name} Classification Report ===")
  print(classification_report(y_test, y_pred, zero_division=0))

  joblib.dump(pipeline, model_path)
  print(f"Saved {task_name} model to: {model_path}")
  return pipeline


def predict_query(query: str) -> dict:
  """Load saved models and predict intent + sentiment for a single query."""
  intent_model = joblib.load("models/intent_model.pkl")
  sentiment_model = joblib.load("models/sentiment_model.pkl")

  return {
      "query": query,
      "intent": intent_model.predict([query])[0],
      "sentiment": sentiment_model.predict([query])[0],
  }


if __name__ == "__main__":
  tickets = pd.read_csv("data/raw/01_support_tickets.csv")

  train_text_classifier(
      texts=tickets["query_text"].astype(str),
      labels=tickets["category"],
      model_path="models/intent_model.pkl",
      task_name="Intent",
  )

  train_text_classifier(
      texts=tickets["query_text"].astype(str),
      labels=tickets["sentiment"],
      model_path="models/sentiment_model.pkl",
      task_name="Sentiment",
  )

  sample = (
      "I see a transaction of ₹10,000 I didn't make! Please block my card."
  )
  print("\n=== Sample Prediction ===")
  print(predict_query(sample))