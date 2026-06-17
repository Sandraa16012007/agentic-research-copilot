import numpy as np
from backend.retrieval.faiss_index import build_faiss_index, save_index, load_index, retrieve_faiss

embeddings = np.load("data/processed/embeddings.npy", allow_pickle=True)
print("Embeddings loaded successfully")

index = build_faiss_index(embeddings)

save_index(index, "data/indexes/faiss_index.index")
print("Index saved successfully")