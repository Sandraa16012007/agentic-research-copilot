import fitz


def extract_pdf(pdf_path):

    document = fitz.open(pdf_path)

    pages = []

    for page_num in range(len(document)):

        page = document.load_page(page_num)

        page_text = page.get_text()

        pages.append(
            {
                "page_number": page_num + 1,
                "text": page_text
            }
        )

    document.close()

    return pages