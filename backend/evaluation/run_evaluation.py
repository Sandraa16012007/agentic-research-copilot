import json
from backend.retrieval.faiss_index import load_index, retrieve_faiss
from backend.embeddings.embedding_model import get_embedding
from backend.evaluation.evaluator import hit_rate, reciprocal_rank
from backend.retrieval.bm25_retriever import build_bm25, bm25_search
from backend.retrieval.hybrid_retriever import hybrid_retrieve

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

with open("backend/evaluation/evaluation_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)
print("Questions loaded successfully")

# FAISS Evaluation

total_hits = 0
total_mrr = 0
failed_queries = []

for item in questions:
    question = item["question"]
    expected_document = item["expected_document"]

    query_embedding = get_embedding(question)

    retrieved_chunks = retrieve_faiss(query_embedding, faiss_index, chunk_texts, metadata, k=3)

    hit = hit_rate(expected_document, retrieved_chunks)

    rr = reciprocal_rank(expected_document, retrieved_chunks)

    if hit:
        total_hits += 1
    total_mrr += rr
    
    
    if not hit:
        print("Question:", question)
        print("Expected:", expected_document)
        print("\nRetrieved:")
        for idx, chunk in enumerate(retrieved_chunks):
            print(
                f"{idx+1}. "
                f"{chunk['source_document']}"
            )
        print("\nHit:", hit)
        print("RR:", rr)
        print("\n---------------------------\n")
        
total_questions = len(questions)
final_hit_rate = (total_hits / total_questions)
final_mrr = (total_mrr / total_questions)

print("\n========================")
print("FAISS RESULTS")
print("========================")
print(f"Questions: {total_questions}")
print(f"Hit Rate@3: {final_hit_rate:.2f}")
print(f"MRR: {final_mrr:.2f}")


# BM25 Evaluation

total_hits = 0
total_mrr = 0
failed_queries = []

for item in questions:
    query = item["question"]
    expected_document = item["expected_document"]

    retrieved_chunks = bm25_search(query, bm25, chunk_texts, metadata, k=3)

    hit = hit_rate(expected_document, retrieved_chunks)

    rr = reciprocal_rank(expected_document, retrieved_chunks)

    if hit:
        total_hits += 1
    total_mrr += rr
    
    
    if not hit:
        print("Question:", query)
        print("Expected:", expected_document)
        print("\nRetrieved:")
        for idx, chunk in enumerate(retrieved_chunks):
            print(
                f"{idx+1}. "
                f"{chunk['source_document']}"
            )
        print("\nHit:", hit)
        print("RR:", rr)
        print("\n---------------------------\n")
        
total_questions = len(questions)
final_hit_rate = (total_hits / total_questions)
final_mrr = (total_mrr / total_questions)

print("\n========================")
print("BM25 RESULTS")
print("========================")
print(f"Questions: {total_questions}")
print(f"Hit Rate@3: {final_hit_rate:.2f}")
print(f"MRR: {final_mrr:.2f}")


# Hybrid Evaluation

total_hits = 0
total_mrr = 0
failed_queries = []

for item in questions:
    query = item["question"]
    query_embedding = get_embedding(query)
    expected_document = item["expected_document"]

    retrieved_chunks = hybrid_retrieve(query, query_embedding, bm25, faiss_index, chunk_texts, metadata, k=3)

    hit = hit_rate(expected_document, retrieved_chunks)

    rr = reciprocal_rank(expected_document, retrieved_chunks)

    if hit:
        total_hits += 1
    total_mrr += rr
    
    
    if not hit:
        print("Question:", query)
        print("Expected:", expected_document)
        print("\nRetrieved:")
        for idx, chunk in enumerate(retrieved_chunks):
            print(
                f"{idx+1}. "
                f"{chunk['source_document']}"
            )
        print("\nHit:", hit)
        print("RR:", rr)
        print("\n---------------------------\n")
        
total_questions = len(questions)
final_hit_rate = (total_hits / total_questions)
final_mrr = (total_mrr / total_questions)

print("\n========================")
print("Hybrid Evaluation RESULTS")
print("========================")
print(f"Questions: {total_questions}")
print(f"Hit Rate@3: {final_hit_rate:.2f}")
print(f"MRR: {final_mrr:.2f}")
