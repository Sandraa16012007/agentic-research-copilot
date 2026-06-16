def fixed_chunk(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks
    

def chunk_pages(pages, source_document, chunk_size=500):
    all_chunks = []
    chunk_id = 0

    for page in pages:
        chunks = fixed_chunk(page["text"], chunk_size)
        for chunk in chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "source_document": source_document,
                "page_number": page["page_number"],
                "text": chunk
            })
            chunk_id += 1
    
    return all_chunks



