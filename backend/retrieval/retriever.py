import numpy as np
from backend.retrieval.similarity import cosine_similarity


def retrieve_top_k(query_embedding, embedded_chunks, k=3):
    results = []
    for chunk in embedded_chunks:
        similarity = cosine_similarity(
            query_embedding,
            np.array(chunk["embedding"])
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source_document": chunk["source_document"],
            "text": chunk["text"],
            "score": similarity
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:k]