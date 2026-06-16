from backend.embeddings.embedding_model import get_embedding


def embed_chunks(chunks):

    embedded_chunks = []

    for idx, chunk in enumerate(chunks):
        embedded_chunks.append({
            "chunk_id": idx,
            "source_document": chunk["source_document"],
            "page_number": chunk["page_number"],
            "text": chunk["text"],
            "embedding": get_embedding(chunk["text"]).tolist()
        })

    return embedded_chunks

