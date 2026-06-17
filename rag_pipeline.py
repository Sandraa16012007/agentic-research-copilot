from backend.embeddings.embedding_model import get_embedding
from backend.generation.prompt_builder import build_prompt
from backend.generation.llm import generate_answer
from backend.retrieval.faiss_index import retrieve_faiss, load_index
import json

question = "What is the main topic of the research paper?"

with open("data/processed/chunk_texts.json", "r", encoding="utf-8") as f:
    chunk_texts = json.load(f)
with open("data/processed/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)
print("Chunk texts and metadata loaded successfully")

index = load_index("data/indexes/faiss_index.index")
print("Index loaded successfully")

query_embedding = get_embedding(question)
retrieved_chunks = retrieve_faiss(query_embedding, index, chunk_texts, metadata, k=6)

citations = []
for chunk in retrieved_chunks:
    citation = (
        f"{chunk['source_document']} "
        f"(Page {chunk['page_number']})"
    )
    if citation not in citations:
        citations.append(citation)
        
prompt = build_prompt(question, retrieved_chunks)
answer = generate_answer(prompt)

final_answer = answer
final_answer += "\n\nSources:\n"
for citation in citations:
    final_answer += f"- {citation}\n"

print(final_answer)