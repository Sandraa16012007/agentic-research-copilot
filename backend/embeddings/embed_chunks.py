from backend.embeddings.embedding_model import get_embedding
import numpy as np

def embed_chunks(chunks):

    embeddings = []
    chunk_texts = []
    metadata = []

    for chunk in chunks:
        embedding = get_embedding(chunk["text"])
        embeddings.append(embedding)
        
        chunk_texts.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"]
        })

        metadata.append({
            "chunk_id": chunk["chunk_id"],
            "source_document": chunk["source_document"],
            "page_number": chunk["page_number"]
        })

    return (
        np.array(embeddings),
        chunk_texts,
        metadata
    )