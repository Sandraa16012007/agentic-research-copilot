USER
 |
 | Upload Document
 v

DOCUMENT INGESTION
 |
 | Extract Text
 v

CHUNKING
 |
 | Split Into Chunks
 v

EMBEDDING MODEL
 |
 | Convert To Vectors
 v

FAISS VECTOR STORE
 |
 | Store Embeddings
 v

--------------------------------

QUESTION
 |
 | Embed Question
 v

VECTOR SEARCH
 |
 | Top K Relevant Chunks
 v

PROMPT BUILDER
 |
 | Context + Question
 v

LLM
 |
 | Generate Answer
 v

USER