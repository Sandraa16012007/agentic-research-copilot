import numpy as np
from backend.retrieval.similarity import cosine_similarity


def retrieve_top_k(query_embedding, embeddings, chunk_texts, metadata, k=3):
    results = []
    for i in embeddings:
        similarity = cosine_similarity(
            query_embedding,
            embeddings[i]
        )

        results.append({
            "chunk_id": chunk_texts[i]["chunk_id"],
            "text": chunk_texts[i]["text"],
            "source_document": metadata[i]["source_document"],
            "page_number": metadata[i]["page_number"],
            "score": similarity
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:k]