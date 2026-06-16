from backend.ingestion.pdf_loader import extract_pdf
from backend.chunking.chunking import chunk_pages

def process_document(pdf_path):

    pages = extract_pdf(pdf_path)
    filename = pdf_path.split("/")[-1]
    chunks = chunk_pages(
        pages,
        source_document=filename
    )

    return chunks