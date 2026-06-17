from rank_bm25 import BM25Okapi
import numpy as np

def build_bm25(chunk_texts):
    corpus = []
    for chunk in chunk_texts:
        corpus.append(
            chunk["text"].lower().split()
        )
    bm25 = BM25Okapi(corpus)
    return bm25


def bm25_search(query, bm25, chunk_texts, metadata, k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]
    results = []

    for idx in top_indices:
        results.append({
            "text":
                chunk_texts[idx]["text"],
            "source_document":
                metadata[idx]["source_document"],
            "page_number":
                metadata[idx]["page_number"],
            "score":
                float(scores[idx])
        })
    return results