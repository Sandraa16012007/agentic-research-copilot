# test_pdf.py

from backend.ingestion.pdf_loader import extract_pdf
from backend.utils.file_utils import save_json

pdf_path = "data/raw/sample_docs/research_paper.pdf"

pages = extract_pdf(pdf_path)

save_json(
    pages,
    "data/processed/extracted_pages.json"
)

print("Saved successfully")