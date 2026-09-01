# Import Path from pathlib.
#
# Path is used to work with file and directory paths
# in a clean and platform-independent way.
from pathlib import Path


# Import RecursiveCharacterTextSplitter from LangChain.
#
# This is the chunking technique we are using.
#
# It recursively splits large text into smaller chunks
# while trying to preserve meaningful text boundaries.
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Import our PDF loading function.
#
# pdf_loader.py is responsible for:
#
# PDF
#   ↓
# Page text
#
# chunker.py will then take that page text
# and divide it into smaller chunks.
from pdf_loader import load_pdf


# ==========================================================
# PROJECT DATA DIRECTORY
# ==========================================================

# Find the "data" directory.
#
# __file__
#     = ingestion/chunker.py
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
# Therefore DATA_DIR points to:
#
# rag-evaluation-observability/data/
DATA_DIR = Path(__file__).parent.parent / "data"


# ==========================================================
# DEFAULT CHUNKING CONFIGURATION
# ==========================================================

# Maximum target size of each chunk.
#
# We are using 500 characters for our
# current baseline experiment.
#
# Important:
#
# This does NOT always mean that every chunk
# will contain exactly 500 characters.
#
# RecursiveCharacterTextSplitter tries to respect
# meaningful separators such as paragraphs,
# lines, sentences, and words.
DEFAULT_CHUNK_SIZE = 300


# Number of characters that should overlap
# between consecutive chunks.
#
# Currently we use:
#
#     0
#
# This means there is no duplicated text
# between consecutive chunks.
#
# Example:
#
# Chunk 1:
#     "Home loan requires identity proof..."
#
# Chunk 2:
#     "Credit history is important..."
#
# There is no overlapping text between them.
#
# Later we can experiment with:
#
#     50
#     100
#
# to see whether overlap improves retrieval.
DEFAULT_CHUNK_OVERLAP = 50


# ==========================================================
# CREATE CHUNKS
# ==========================================================

# Define a function that creates chunks
# from one PDF file.
#
# Parameters:
#
# pdf_path
#     = path of the PDF
#
# chunk_size
#     = maximum target chunk size
#
# chunk_overlap
#     = number of overlapping characters
#
# Returns:
#
#     list of chunk dictionaries
def create_chunks(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
):


    # Documentation string explaining
    # what this function does.
    """
    Load a PDF and split its pages into chunks.

    Parameters:
        pdf_path:
            Path of the PDF file.

        chunk_size:
            Maximum target size of each chunk.

        chunk_overlap:
            Number of characters shared between
            consecutive chunks.

    Returns:
        List of dictionaries containing:
        - chunk_id
        - document
        - page
        - text
    """


    # ======================================================
    # CREATE TEXT SPLITTER
    # ======================================================

    # Create the RecursiveCharacterTextSplitter.
    #
    # We create this object inside the function
    # instead of creating it globally.
    #
    # Why?
    #
    # Because now we can change chunk_size and
    # chunk_overlap for different experiments.
    #
    # Example:
    #
    # Experiment 1:
    #     chunk_size = 500
    #     chunk_overlap = 0
    #
    # Experiment 2:
    #     chunk_size = 300
    #     chunk_overlap = 50
    text_splitter = RecursiveCharacterTextSplitter(


        # Maximum target size of each chunk.
        #
        # The value comes from the function parameter.
        chunk_size=chunk_size,


        # Number of overlapping characters
        # between consecutive chunks.
        #
        # The value comes from the function parameter.
        chunk_overlap=chunk_overlap,


        # Separators tell the recursive splitter
        # where it should preferably split the text.
        #
        # The splitter tries these in order.
        separators=[


            # First try to split at paragraph boundaries.
            #
            # "\n\n" normally represents a blank line
            # between paragraphs or sections.
            "\n\n",


            # If paragraphs are still too large,
            # try a normal line break.
            "\n",


            # If the text is still too large,
            # try sentence boundaries.
            #
            # ". " means:
            #
            # period + space
            ". ",


            # If sentence-level splitting is not enough,
            # split at spaces between words.
            " ",


            # Final fallback.
            #
            # An empty separator allows splitting
            # at the character level if necessary.
            ""
        ]
    )


    # ======================================================
    # LOAD PDF
    # ======================================================

    # Load the PDF using our pdf_loader.py function.
    #
    # pdf_loader.py extracts text page by page.
    #
    # Example result:
    #
    # [
    #     {
    #         "page": 1,
    #         "text": "Home Loan Policy..."
    #     },
    #
    #     {
    #         "page": 2,
    #         "text": "Eligibility Criteria..."
    #     }
    # ]
    pages = load_pdf(pdf_path)


    # ======================================================
    # PREPARE CHUNK STORAGE
    # ======================================================

    # Create an empty list.
    #
    # Every generated chunk will be stored
    # inside this list.
    chunks = []


    # Start chunk numbering from zero.
    #
    # First chunk:
    #
    #     0
    #
    # Second chunk:
    #
    #     1
    #
    # Third chunk:
    #
    #     2
    chunk_id = 0


    # ======================================================
    # PROCESS EACH PAGE
    # ======================================================

    # Loop through every page of the PDF.
    for page in pages:


        # ==================================================
        # SPLIT PAGE INTO SMALLER CHUNKS
        # ==================================================

        # Take the text from the current page
        # and send it to the recursive splitter.
        #
        # Example:
        #
        # Page text
        #      ↓
        # RecursiveCharacterTextSplitter
        #      ↓
        # [
        #     "chunk 1",
        #     "chunk 2",
        #     "chunk 3"
        # ]
        page_chunks = text_splitter.split_text(
            page["text"]
        )


        # ==================================================
        # STORE EACH CHUNK
        # ==================================================

        # Loop through every chunk generated
        # from the current page.
        for text in page_chunks:


            # Create a dictionary containing
            # the information about this chunk.
            #
            # This metadata will later be useful
            # during vector storage and retrieval.
            chunks.append({


                # Unique ID for this chunk.
                #
                # Example:
                #
                # 0
                "chunk_id": chunk_id,


                # Original PDF filename.
                #
                # Example:
                #
                # "home_loan_policy.pdf"
                "document": pdf_path.name,


                # Original page number.
                #
                # Example:
                #
                # 1
                #
                # This allows us to know which page
                # the chunk came from.
                "page": page["page"],


                # Actual text contained inside
                # this chunk.
                #
                # Example:
                #
                # "Applicants should maintain
                # a good credit history."
                "text": text
            })


            # Increase the chunk ID.
            #
            # Example:
            #
            # 0 → 1
            # 1 → 2
            # 2 → 3
            #
            # This ensures every chunk gets
            # a different ID.
            chunk_id += 1


    # ======================================================
    # RETURN CHUNKS
    # ======================================================

    # Return the complete list of chunks.
    #
    # This list will be received by vector_store.py.
    #
    # Flow:
    #
    # PDF
    #   ↓
    # load_pdf()
    #   ↓
    # pages
    #   ↓
    # RecursiveCharacterTextSplitter
    #   ↓
    # chunks
    #   ↓
    # vector_store.py
    return chunks


# ==========================================================
# MAIN FUNCTION
# ==========================================================

# Define the main function.
#
# This function is mainly used for testing
# and inspecting the generated chunks.
def main():


    # ======================================================
    # EXPERIMENT CONFIGURATION
    # ======================================================

    # Chunk size for our current experiment.
    #
    # Current baseline:
    #
    #     500 characters
    chunk_size = 300


    # Chunk overlap for our current experiment.
    #
    # Current baseline:
    #
    #     0 characters
    chunk_overlap = 50


    # ======================================================
    # FIND PDF FILES
    # ======================================================

    # Find all PDF files inside the data directory.
    #
    # "*.pdf" means:
    #
    # Find files whose names end with ".pdf".
    #
    # Example:
    #
    # home_loan_documents.pdf
    # home_loan_policy.pdf
    # loan_faq.pdf
    pdf_files = sorted(
        DATA_DIR.glob("*.pdf")
    )


    # ======================================================
    # PRINT EXPERIMENT INFORMATION
    # ======================================================

    # Print a separator.
    print("=" * 70)


    # Print the name of our chunking technique.
    print("RECURSIVE CHUNKING")


    # Print the chunk size being used.
    print(
        f"Chunk size    : {chunk_size}"
    )


    # Print the overlap being used.
    print(
        f"Chunk overlap : {chunk_overlap}"
    )


    # Print another separator.
    print("=" * 70)


    # ======================================================
    # PROCESS EACH PDF
    # ======================================================

    # Process every PDF file found in data/.
    for pdf_path in pdf_files:


        # Print a separator before each document.
        print(
            f"\n{'=' * 70}"
        )


        # Print the PDF filename.
        #
        # Example:
        #
        # DOCUMENT: home_loan_policy.pdf
        print(
            f"DOCUMENT: {pdf_path.name}"
        )


        # Print another separator.
        print(
            f"{'=' * 70}"
        )


        # ==================================================
        # CREATE CHUNKS
        # ==================================================

        # Create chunks for the current PDF.
        #
        # We explicitly pass our experiment
        # configuration here.
        chunks = create_chunks(
            pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )


        # ==================================================
        # DISPLAY CHUNK COUNT
        # ==================================================

        # Display the total number of chunks
        # created for this PDF.
        #
        # Example:
        #
        # Total chunks: 5
        print(
            f"Total chunks: {len(chunks)}"
        )


        # ==================================================
        # DISPLAY EACH CHUNK
        # ==================================================

        # Process every generated chunk
        # so that we can inspect it.
        for chunk in chunks:


            # Print the chunk ID.
            #
            # Example:
            #
            # Chunk ID : 0
            print(
                f"\nChunk ID : {chunk['chunk_id']}"
            )


            # Print the original page number.
            #
            # Example:
            #
            # Page     : 1
            print(
                f"Page     : {chunk['page']}"
            )


            # Print the actual chunk text.
            #
            # Example:
            #
            # Text     : Applicants generally need
            #            identity proof...
            print(
                f"Text     : {chunk['text']}"
            )


# ==========================================================
# PROGRAM ENTRY POINT
# ==========================================================

# This condition checks whether this file
# is being executed directly.
#
# Example:
#
# python ingestion/chunker.py
#
# If executed directly:
#
#     main()
#
# will run.
#
# If another Python file imports:
#
#     from chunker import create_chunks
#
# then main() will NOT automatically run.
if __name__ == "__main__":


    # Start the chunking demonstration.
    main()