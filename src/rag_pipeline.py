import glob
import os
import sys
import pickle
import faiss 
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_PATH = "data/processed/banking_faiss.index"
METADATA_PATH = "data/processed/chunks_metadata.pkl"

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
  """Split text into overlapping character chunks."""
  chunks = []
  start = 0
  text = text.strip()
  while start < len(text):
    end = start + chunk_size
    chunks.append(text[start:end].strip())
    start += chunk_size - overlap
  return [c for c in chunks if len(c) > 20]


def load_knowledge_base() -> list[dict]:
  """Load policy .txt files and resolved support tickets into chunk dictionaries."""
  documents = []

  # 1. Load all 4 policy text files
  for filepath in sorted(glob.glob("data/raw/*_policy.txt")):
    filename = os.path.basename(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
      content = f.read()
    for chunk in chunk_text(content):
      documents.append({"source": filename, "type": "policy", "text": chunk})

  # 2. Load past resolved tickets
  tickets = pd.read_csv("data/raw/01_support_tickets.csv")
  for _, row in tickets.iterrows():
    ticket_text = (
        f"Category: {row['category']} | Query: {row['query_text']} | "
        f"Resolution: {row['resolution_text']}"
    )
    documents.append({
        "source": f"Ticket {row['ticket_id']}",
        "type": "ticket",
        "text": ticket_text,
    })

  return documents


def build_faiss_index() -> None:
  """Embed all knowledge base chunks and save a FAISS index to disk."""
  print("Loading knowledge base documents...")
  documents = load_knowledge_base()
  texts = [doc["text"] for doc in documents]
  print(f"Total chunks created: {len(texts)}")

  print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
  model = SentenceTransformer(EMBEDDING_MODEL_NAME)
  embeddings = model.encode(texts, show_progress_bar=True)
  embeddings = np.array(embeddings, dtype="float32")

  # Normalize vectors for cosine similarity via inner product
  faiss.normalize_L2(embeddings)
  dimension = embeddings.shape[1]
  index = faiss.IndexFlatIP(dimension)
  index.add(embeddings)  # pylint: disable=no-value-for-parameter

  os.makedirs("data/processed", exist_ok=True)
  faiss.write_index(index, INDEX_PATH)
  with open(METADATA_PATH, "wb") as f:
    pickle.dump(documents, f)

  print(f"Saved FAISS index to {INDEX_PATH}")
  print(f"Saved chunk metadata to {METADATA_PATH}")


def retrieve(query: str, top_k: int = 3) -> list[dict]:
  """Retrieve top_k most relevant policy/ticket chunks for a query."""
  model = SentenceTransformer(EMBEDDING_MODEL_NAME)
  index = faiss.read_index(INDEX_PATH)
  with open(METADATA_PATH, "rb") as f:
    documents = pickle.load(f)

  query_vec = np.array(model.encode([query]), dtype="float32")
  faiss.normalize_L2(query_vec)

  scores, indices = index.search(query_vec, top_k)
  results = []
  for score, idx in zip(scores[0], indices[0]):
    if idx != -1:
      doc = documents[idx].copy()
      doc["score"] = round(float(score), 4)
      results.append(doc)
  return results


if __name__ == "__main__":
  build_faiss_index()

  sample_query = (
      "I see a transaction of ₹10,000 I didn't make. What should I do?"
  )
  print(f"\n=== Test Retrieval for: '{sample_query}' ===")
  for i, match in enumerate(retrieve(sample_query, top_k=3), 1):
    print(f"\n[{i}] Source: {match['source']} (Score: {match['score']})")
    print(f"Text: {match['text'][:250]}...")