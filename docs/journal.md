# Learning Journal

## Day 1: Document Ingestion and Chunking

### What I Built

Created a document ingestion pipeline capable of processing PDF files and extracting text page-by-page using PyMuPDF.

Implemented a chunking system that divides extracted text into smaller pieces suitable for embedding and retrieval.

### Concepts Learned

* Why LLMs cannot process entire large documents directly
* Context window limitations
* Chunking as a preprocessing step for RAG
* Tradeoffs between chunk size and retrieval quality
* Importance of chunk overlap for preserving context

### Key Takeaways

Smaller chunks improve retrieval precision but may lose context. Larger chunks preserve context but can reduce retrieval accuracy.

---

## Day 2: Embeddings and Semantic Search

### What I Built

Used Sentence Transformers (all-MiniLM-L6-v2) to generate embeddings for document chunks.

Stored embeddings and metadata separately to mimic real-world vector database architectures.

Implemented cosine similarity manually before moving to FAISS.

### Concepts Learned

* Vector representations of text
* Semantic similarity
* Embedding spaces
* Dense retrieval
* Cosine similarity

### Key Takeaways

Embeddings allow semantically similar text to be located even when exact keywords are absent.

---

## Day 2: FAISS Vector Search

### What I Built

Integrated FAISS for efficient nearest-neighbor retrieval.

Replaced brute-force cosine similarity search with indexed vector retrieval.

### Concepts Learned

* Approximate vs exact nearest neighbor search
* Vector indexing
* Similarity search at scale
* Embedding matrices

### Key Takeaways

FAISS dramatically improves retrieval efficiency and forms the foundation of modern vector databases.

---

## Day 3: Retrieval-Augmented Generation (RAG)

### What I Built

Created a complete RAG pipeline:

Document → Chunk → Embed → Retrieve → Generate

Integrated Ollama and Mistral for local answer generation.

Added source citations and retrieval transparency.

### Concepts Learned

* Grounded generation
* Prompt construction
* Context injection
* Hallucination reduction
* Citation-based responses

### Key Takeaways

The quality of generated answers depends heavily on retrieval quality.

---

## Day 3: Retrieval Evaluation

### What I Built

Created a benchmark dataset containing document-specific questions.

Implemented retrieval evaluation metrics:

* Hit Rate@K
* Mean Reciprocal Rank (MRR)

Added automated evaluation and failure logging.

### Results

Hit Rate@3: 95%

MRR: 0.95

### Concepts Learned

* Ground truth datasets
* Retrieval benchmarking
* Failure analysis
* Retrieval quality measurement

### Key Takeaways

Evaluation revealed that chunk-level factual questions perform very well, while document-level questions remain challenging and require more advanced retrieval strategies.

## Day 3: Retriever Comparison

FAISS
- Hit Rate@3: 0.95
- MRR: 0.95

BM25
- Hit Rate@3: 0.80
- MRR: 0.63

Hybrid (RRF)
- Hit Rate@3: 0.95
- MRR: 0.80

Key Learning:
Dense retrieval (FAISS) performed best on this dataset.
BM25 helped on exact keyword queries but struggled on semantic questions.
Hybrid retrieval maintained recall but did not improve ranking quality.
This motivated the need for reranking using a cross-encoder.
