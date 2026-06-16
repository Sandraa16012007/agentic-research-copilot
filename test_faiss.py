import numpy as np
from backend.retrieval.faiss_index import build_faiss_index, save_index, load_index, retrieve_faiss
from backend.embeddings.embedding_model import get_embedding
import json

embeddings = np.load("data/processed/embeddings.npy", allow_pickle=True)
with open("data/processed/chunk_texts.json", "r", encoding="utf-8") as f:
    chunk_texts = json.load(f)
with open("data/processed/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)
print("Embeddings, chunk_texts, and metadata loaded successfully")

index = build_faiss_index(embeddings)

query = "What is distributed database management system?"
query_embedding = get_embedding(query)

results = retrieve_faiss(query_embedding, index, chunk_texts, metadata, k=5)

for result in results:
    print(result["source_document"])
    print(result["page_number"])
    print(result["text"])