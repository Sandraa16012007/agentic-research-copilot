from backend.embeddings.embedding_model import get_embedding
from backend.embeddings.embed_chunks import embed_chunks
from backend.retrieval.retriever import retrieve_top_k
from backend.chunking.chunking import chunk_pages  
from backend.ingestion.process_document import process_document
import json

dbms_chunks = process_document("data/raw/sample_docs/DBMS_notes.pdf")
java_chunks = process_document("data/raw/sample_docs/java_notes.pdf")
research_chunks = process_document("data/raw/sample_docs/research_paper.pdf")

all_chunks = []

all_chunks.extend(dbms_chunks)

all_chunks.extend(java_chunks)

all_chunks.extend(research_chunks)

with open("data/processed/chunks.json", "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, indent=4, ensure_ascii=False)   
print("Chunks saved successfully")

query = "What is a socket?"
query_embedding = get_embedding(query)

embedded_chunks = embed_chunks(all_chunks);

with open("data/processed/chunk_embeddings.json", "w", encoding="utf-8") as file:
    json.dump(embedded_chunks, file, indent=4, ensure_ascii=False)
print("Embeddings saved successfully")

results = retrieve_top_k(query_embedding, embedded_chunks, k=5)

for result in results:
    print(result["score"])
    print(result["source_document"])
    print(result["text"])