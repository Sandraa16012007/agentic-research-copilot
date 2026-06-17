def hit_rate(expected_document, retrieved_chunks):
    retrieved_docs = [
        chunk["source_document"]
        for chunk in retrieved_chunks
    ]
    return expected_document in retrieved_docs

def reciprocal_rank(expected_document, retrieved_chunks):
    for idx, chunk in enumerate(retrieved_chunks):
        if (
            chunk["source_document"]
            == expected_document
        ):
            return 1 / (idx + 1)
    return 0