from pathlib import Path
import pymupdf


# Project data directory
DATA_DIR = Path(__file__).parent.parent / "data"


def load_pdf(pdf_path: Path):
    """
    Extract text from every page of a PDF.

    Returns:
        List of dictionaries containing page number and extracted text.
    """

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text()

        pages.append({
            "page": page_number,
            "text": text
        })

    document.close()

    return pages


def main():

    # Find all PDF files inside data/
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in:", DATA_DIR)
        return

    print("=" * 70)
    print("PDF DOCUMENTS")
    print("=" * 70)

    for pdf_path in pdf_files:

        print(f"\n{'=' * 70}")
        print(f"FILE: {pdf_path.name}")
        print(f"{'=' * 70}")

        pages = load_pdf(pdf_path)

        for page in pages:

            print(f"\n--- Page {page['page']} ---")
            print(page["text"])


if __name__ == "__main__":
    main()