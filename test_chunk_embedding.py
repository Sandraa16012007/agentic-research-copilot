from backend.embeddings.embedding_model import get_embedding
from backend.embeddings.embed_chunks import embed_chunks
from backend.retrieval.retriever import retrieve_top_k
from backend.ingestion.process_document import process_document
import json
import numpy as np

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

embeddings, chunk_texts, metadata = embed_chunks(all_chunks)

np.save("data/processed/embeddings.npy", embeddings)
print("Embeddings saved successfully")

with open("data/processed/chunk_texts.json","w",encoding="utf-8") as file:
    json.dump(chunk_texts, file, indent=4, ensure_ascii=False)
    print("Chunk texts saved successfully")
    
with open("data/processed/metadata.json","w",encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)
    print("Metadata saved successfully")

