# Import os so that we can read configuration
# values from environment variables such as .env.
import os


# Import Path so that we can work with file and directory
# paths in a clean and cross-platform way.
from pathlib import Path


# Import ChromaDB, our vector database.
import chromadb


# Import load_dotenv so that values from the .env file
# are loaded into environment variables.
from dotenv import load_dotenv


# Import the function that creates chunks from our PDF.
# chunker.py is responsible for PDF text -> chunks.
from chunker import create_chunks


# Import the function that converts text into an embedding vector.
# embedding.py is responsible for text -> vector.
from embedding import create_embedding


# Load the variables from the .env file.
#
# For example:
#
# CHROMA_PERSIST_DIRECTORY=./chroma_db
# CHROMA_COLLECTION_NAME=loan_documents
#
# After this call, Python can access them using os.getenv().
load_dotenv()


# Find the "data" directory.
#
# __file__
#     = current file: ingestion/vector_store.py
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


# Read the ChromaDB storage location from .env.
#
# If CHROMA_PERSIST_DIRECTORY is not present,
# use "./chroma_db" as the default.
CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_db"
)


# Read the ChromaDB collection name from .env.
#
# If it is not present, use "loan_documents".
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "loan_documents"
)


# Create a persistent ChromaDB client.
#
# "PersistentClient" means ChromaDB will save the
# database on disk instead of keeping everything
# only in memory.
#
# Example:
#
# ./chroma_db/
#     ...
#
# This allows us to close Python and still keep
# our vectors.
client = chromadb.PersistentClient(
    path=CHROMA_PERSIST_DIRECTORY
)


# Get an existing collection or create it if it
# does not already exist.
#
# Think of a collection like a table/group inside
# ChromaDB where our loan document vectors are stored.
#
# Collection name:
#
# loan_documents
collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION_NAME
)


# Define the function responsible for:
#
# PDF
#   ↓
# Chunks
#   ↓
# Embeddings
#   ↓
# ChromaDB
#
def store_documents():

    # Find all PDF files inside the data directory.
    #
    # "*.pdf" means:
    # find files whose names end with .pdf
    #
    # Example:
    #
    # home_loan_documents.pdf
    # home_loan_policy.pdf
    # loan_faq.pdf
    pdf_files = sorted(
        DATA_DIR.glob("*.pdf")
    )


    # Keep track of how many chunks we store.
    #
    # Start from zero.
    total_chunks = 0


    # Process each PDF one by one.
    #
    # If we have 5 PDFs, this loop executes 5 times.
    for pdf_path in pdf_files:


        # Print a separator to make the terminal output
        # easier to read.
        print("\n" + "=" * 70)


        # Print the name of the PDF currently being processed.
        #
        # Example:
        #
        # Processing: home_loan_policy.pdf
        print(f"Processing: {pdf_path.name}")


        # Print another separator.
        print("=" * 70)


        # Send the PDF to our chunking function.
        #
        # create_chunks() does:
        #
        # PDF
        #   ↓
        # PDF text
        #   ↓
        # Recursive chunks
        #
        # The result is a list of dictionaries.
        chunks = create_chunks(pdf_path)


        # Now process every chunk from this PDF.
        #
        # Example:
        #
        # home_loan_policy.pdf
        #     ↓
        # chunk 0
        # chunk 1
        # chunk 2
        #
        for chunk in chunks:


            # Create a unique ID for this chunk.
            #
            # pdf_path.stem
            #     = filename without .pdf
            #
            # Example:
            #
            # home_loan_policy.pdf
            #          ↓
            # home_loan_policy
            #
            # chunk["chunk_id"]
            #     = 0
            #
            # Result:
            #
            # home_loan_policy_0
            document_id = (
                f"{pdf_path.stem}_"
                f"{chunk['chunk_id']}"
            )


            # Convert the chunk's text into an embedding vector.
            #
            # Example:
            #
            # "Applicants should maintain a good credit history."
            #
            #       ↓
            #
            # [0.021, -0.183, 0.092, ...]
            #
            # The actual vector contains many numbers.
            embedding = create_embedding(
                chunk["text"]
            )


            # Store the chunk in ChromaDB.
            #
            # "upsert" means:
            #
            #     If ID doesn't exist → INSERT
            #
            #     If ID already exists → UPDATE
            #
            # This is useful because we can run this ingestion
            # program again without creating duplicate records
            # for the same IDs.
            collection.upsert(


                # Store the unique ID.
                #
                # Example:
                #
                # home_loan_policy_1
                #
                ids=[document_id],


                # Store the original text.
                #
                # This is important because later,
                # when ChromaDB retrieves the vector,
                # we need the actual text to send
                # to the LLM.
                #
                # Example:
                #
                # "Applicants should have a stable
                # source of income."
                documents=[
                    chunk["text"]
                ],


                # Store the embedding vector.
                #
                # This is what ChromaDB uses for
                # similarity search.
                #
                # Query:
                #
                # "What income is required?"
                #
                # Query gets embedded.
                #
                # Then ChromaDB compares:
                #
                # Query vector
                #       ↕
                # Chunk vectors
                #
                embeddings=[
                    embedding
                ],


                # Store metadata associated with the chunk.
                #
                # Metadata is NOT the embedding.
                #
                # It helps us identify where the chunk
                # came from.
                metadatas=[{


                    # Original PDF filename.
                    #
                    # Example:
                    # home_loan_policy.pdf
                    "source": chunk["document"],


                    # Page number where the chunk came from.
                    #
                    # Example:
                    # 1
                    "page": chunk["page"],


                    # Chunk number within the document.
                    #
                    # Example:
                    # 2
                    "chunk_id": chunk["chunk_id"]

                }]
            )


            # Increase our counter because one more
            # chunk has been stored.
            total_chunks += 1


            # Show which chunk was stored.
            #
            # Example:
            #
            # Stored: loan_faq_2
            print(
                f"Stored: {document_id}"
            )


    # Print a separator after all PDFs have been processed.
    print("\n" + "=" * 70)


    # Print completion message.
    print("VECTOR STORE COMPLETE")


    # Print another separator.
    print("=" * 70)


    # Show the total number of chunks stored.
    #
    # In your current run:
    #
    # Total chunks stored: 13
    print(
        f"Total chunks stored: {total_chunks}"
    )


    # Show where ChromaDB is stored.
    #
    # Example:
    #
    # ChromaDB path: ./chroma_db
    print(
        f"ChromaDB path: "
        f"{CHROMA_PERSIST_DIRECTORY}"
    )


    # Show the collection name.
    #
    # Example:
    #
    # Collection: loan_documents
    print(
        f"Collection: "
        f"{CHROMA_COLLECTION_NAME}"
    )


# This condition checks whether this file was executed
# directly.
#
# Example:
#
# python vector_store.py
#
# Then Python executes store_documents().
#
# If this file is imported by another Python file,
# store_documents() will NOT automatically execute.
if __name__ == "__main__":

    # Start the complete PDF → chunks → embeddings
    # → ChromaDB ingestion process.
    store_documents()