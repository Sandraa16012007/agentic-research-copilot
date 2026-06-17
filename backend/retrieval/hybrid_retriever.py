from backend.retrieval.bm25_retriever import bm25_search
from backend.retrieval.faiss_index import retrieve_faiss


def hybrid_retrieve(
    query,
    query_embedding,
    bm25,
    faiss_index,
    chunk_texts,
    metadata,
    k=5
):
    bm25_results = bm25_search(
        query,
        bm25,
        chunk_texts,
        metadata,
        k=k
    )

    faiss_results = retrieve_faiss(
        query_embedding,
        faiss_index,
        chunk_texts,
        metadata,
        k=k
    )

    combined_scores = {}
    rrf_k = 60

    for rank, result in enumerate(bm25_results, start=1):
        key = (result["source_document"], result["page_number"], result["text"])
        if key not in combined_scores:
            combined_scores[key] = result.copy()
            combined_scores[key]["hybrid_score"] = 0
        combined_scores[key]["hybrid_score"] += 1 / (rrf_k + rank)

    for rank, result in enumerate(faiss_results, start=1):
        key = (result["source_document"], result["page_number"], result["text"])
        if key not in combined_scores:
            combined_scores[key] = result.copy()
            combined_scores[key]["hybrid_score"] = 0
        combined_scores[key]["hybrid_score"] += 1 / (rrf_k + rank)

    sorted_results = sorted(
        combined_scores.values(),
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    return sorted_results[:k]