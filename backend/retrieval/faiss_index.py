import faiss
import numpy as np


def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(
        embeddings.astype(np.float32)
    )
    return index


def save_index(index, path):
    faiss.write_index(
        index,
        path
    )
    
    
def load_index(path):
    return faiss.read_index(path)


def search_index(index, query_embedding, k=5):
    distances, indices = index.search(
        query_embedding.reshape(1, -1).astype(np.float32), k
    )
    return distances, indices


def retrieve_faiss(query_embedding, index, chunk_texts, metadata, k=5):
    distances, indices = search_index(
        index,
        query_embedding,
        k
    )
    
    results = []
    for idx in indices[0]:
        results.append({
            "text": chunk_texts[idx]["text"],
            "source_document":
                metadata[idx]["source_document"],
            "page_number":
                metadata[idx]["page_number"]
        })
        
    return results