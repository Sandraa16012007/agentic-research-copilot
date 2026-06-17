import json
from backend.retrieval.bm25_retriever import build_bm25, bm25_search
from backend.retrieval.faiss_index import build_faiss_index, save_index, load_index, retrieve_faiss
from backend.embeddings.embedding_model import get_embedding
import numpy as np

with open("data/processed/chunk_texts.json", "r", encoding="utf-8") as f:
    chunk_texts = json.load(f)
    print("Chunk texts loaded successfully")
    
with open("data/processed/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)
    print("Metadata loaded successfully")
    
bm25 = build_bm25(chunk_texts)
print("BM25 index built successfully")
    
    
faiss_index = load_index("data/indexes/faiss_index.index")
print("FAISS index loaded successfully")

    
queries = [
    "What is SHA?",
    "How do clients communicate with servers?",
    "Explain cryptographic hashing",
    "What is a socket?",
    "What are GANs?",
    "Explain object oriented databases"
]

for query in queries:
    query_embedding = get_embedding(query)
    bm25_retrieved_chunks = bm25_search(query, bm25, chunk_texts, metadata, k=3)
    faiss_retrieved_chunks = retrieve_faiss(query_embedding, faiss_index, chunk_texts, metadata, k=3)

    print("\n========================")
    print("\nBM25 Retrieved:")
    print("Query:", query)
    print("\nRetrieved:")
    for idx, chunk in enumerate(bm25_retrieved_chunks):
        print(
            f"{idx+1}. "
            f"{chunk['source_document']} "
            f"(Page {chunk['page_number']}) "
            f"Score: {chunk['score']:.4f}"
            f"\nText: {chunk['text'][:100]}..."  # Print first 100 characters of the text
        )
        
    print("\n\nFAISS Retrieved:")
    for idx, chunk in enumerate(faiss_retrieved_chunks):    
        print(
            f"{idx+1}. "
            f"{chunk['source_document']} "
            f"(Page {chunk['page_number']})"
            f"\nText: {chunk['text'][:100]}..."  # Print first 100 characters of the text
        )