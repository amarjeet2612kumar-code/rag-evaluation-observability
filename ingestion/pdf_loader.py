# Import Path from Python's pathlib module.
#
# Path gives us a clean way to work with
# files and directories.
from pathlib import Path


# Import PyMuPDF.
#
# PyMuPDF is the library we use to open PDF files
# and extract text from them.
#
# We use:
#
# import pymupdf
#
# instead of the deprecated:
#
# import fitz
import pymupdf


# Define the project's data directory.
#
# __file__
#     = ingestion/pdf_loader.py
#
# Path(__file__).parent
#     = ingestion/
#
# Path(__file__).parent.parent
#     = project root/
#
# / "data"
#     = project root/data/
#
# So DATA_DIR points to:
#
# rag-evaluation-observability/data/
DATA_DIR = Path(__file__).parent.parent / "data"


# Define a function that loads and extracts
# text from one PDF file.
#
# Input:
#
#     pdf_path
#
# Example:
#
#     data/home_loan_policy.pdf
#
# Output:
#
#     List of dictionaries containing
#     page number and page text.
def load_pdf(pdf_path: Path):


    # Documentation string for the function.
    #
    # It explains what the function does
    # and what it returns.
    """
    Extract text from every page of a PDF.

    Returns:
        List of dictionaries containing page number and extracted text.
    """


    # Open the PDF document.
    #
    # pymupdf.open() reads the PDF file and
    # gives us a document object.
    #
    # We can then access individual pages
    # from this document.
    document = pymupdf.open(pdf_path)


    # Create an empty list.
    #
    # We will store the extracted information
    # for every page in this list.
    pages = []


    # Loop through every page in the PDF.
    #
    # enumerate() gives us:
    #
    # page_number
    #     = page number
    #
    # page
    #     = actual PyMuPDF page object
    #
    # start=1 means our page numbering starts
    # from 1 instead of 0.
    #
    # Example:
    #
    # Page 1 → page_number = 1
    # Page 2 → page_number = 2
    # Page 3 → page_number = 3
    for page_number, page in enumerate(
        document,
        start=1
    ):


        # Extract text from the current page.
        #
        # page.get_text()
        #     ↓
        # returns the text contained
        # in that PDF page.
        #
        # Example:
        #
        # "Home Loan Policy
        #
        # 1. Overview
        # Home loan approval depends on..."
        text = page.get_text()


        # Add the page information to our pages list.
        #
        # We store both:
        #
        # page number
        #     +
        # extracted text
        #
        # This information will later be used
        # by the chunking stage.
        pages.append({


            # Store the page number.
            #
            # Example:
            #
            # 1
            "page": page_number,


            # Store the extracted text.
            #
            # Example:
            #
            # "Home Loan Policy
            # 1. Overview
            # ..."
            "text": text
        })


    # Close the PDF document.
    #
    # This releases the file/resource that
    # PyMuPDF opened.
    #
    # It is good practice to close resources
    # after we finish using them.
    document.close()


    # Return the complete list of pages.
    #
    # Example:
    #
    # [
    #     {
    #         "page": 1,
    #         "text": "Home Loan Policy..."
    #     }
    # ]
    return pages


# Define the main function.
#
# This function is mainly used when we want
# to test the PDF loader directly.
#
# Example:
#
# python pdf_loader.py
def main():


    # Find all PDF files inside the data directory.
    #
    # "*.pdf" means:
    #
    # Find files ending with .pdf
    #
    # Example:
    #
    # home_loan_documents.pdf
    # home_loan_policy.pdf
    # loan_faq.pdf
    pdf_files = sorted(
        DATA_DIR.glob("*.pdf")
    )


    # Check whether any PDF files were found.
    #
    # If the list is empty:
    #
    # []
    #
    # then there are no PDFs to process.
    if not pdf_files:


        # Tell the user that no PDFs were found
        # and show the directory being checked.
        print(
            "No PDF files found in:",
            DATA_DIR
        )


        # Stop the function.
        #
        # There is nothing more to process.
        return


    # Print a separator to make the terminal
    # output easier to read.
    print("=" * 70)


    # Print the title.
    print("PDF DOCUMENTS")


    # Print another separator.
    print("=" * 70)


    # Process each PDF file one by one.
    for pdf_path in pdf_files:


        # Print a separator before each document.
        print(
            f"\n{'=' * 70}"
        )


        # Print the PDF filename.
        #
        # Example:
        #
        # FILE: home_loan_policy.pdf
        print(
            f"FILE: {pdf_path.name}"
        )


        # Print another separator.
        print(
            f"{'=' * 70}"
        )


        # Load and extract the PDF.
        #
        # This calls the load_pdf() function
        # defined above.
        #
        # Result:
        #
        # pages = [
        #     {
        #         "page": 1,
        #         "text": "..."
        #     }
        # ]
        pages = load_pdf(pdf_path)


        # Process each extracted page.
        for page in pages:


            # Print the page number.
            #
            # Example:
            #
            # --- Page 1 ---
            print(
                f"\n--- Page {page['page']} ---"
            )


            # Print the extracted text for that page.
            print(
                page["text"]
            )


# This condition checks whether this Python file
# is being executed directly.
#
# If we run:
#
# python pdf_loader.py
#
# then __name__ becomes "__main__"
# and main() will execute.
#
# If another file imports:
#
# from pdf_loader import load_pdf
#
# then main() will NOT automatically execute.
if __name__ == "__main__":


    # Run the PDF loading demonstration.
    main()