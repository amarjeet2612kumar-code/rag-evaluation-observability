# Import os so that we can read configuration
# values from the .env file.
import os


# Import ChromaDB.
#
# We use ChromaDB to search our stored
# document embeddings.
import chromadb


# Import dotenv so that we can load
# configuration from .env.
from dotenv import load_dotenv


# Import our embedding function.
#
# This is the same function used during
# ingestion to create document embeddings.
#
# It can use Ollama or OpenAI depending
# on EMBEDDING_PROVIDER in .env.
from ingestion.embedding import create_embedding


# Load values from the .env file.
load_dotenv()


# Read the ChromaDB storage location.
#
# This should be the same location used
# by ingestion/vector_store.py.
#
# Example:
#
# CHROMA_PERSIST_DIRECTORY=./chroma_db
CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_db"
)


# Read the ChromaDB collection name.
#
# This must also match the collection
# created during ingestion.
#
# Example:
#
# loan_documents
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "loan_documents"
)


# Number of documents/chunks to retrieve.
#
# For our learning project we retrieve
# the top 3 most similar chunks.
#
# This can be changed from .env:
#
# TOP_K=3
TOP_K = int(
    os.getenv("TOP_K", "3")
)


# Create a connection to our persistent
# ChromaDB database.
#
# PersistentClient means ChromaDB reads
# the vectors stored on disk.
client = chromadb.PersistentClient(
    path=CHROMA_PERSIST_DIRECTORY
)


# Get the collection that contains our
# document chunks and embeddings.
collection = client.get_collection(
    name=CHROMA_COLLECTION_NAME
)


# Define the retrieval function.
#
# Input:
#
#     query
#         User's question
#
# Output:
#
#     Top-K matching chunks
def retrieve(
    query: str,
    top_k: int = TOP_K
):

    # Convert the user's question into
    # an embedding vector.
    #
    # Example:
    #
    # "What documents are required?"
    #
    # becomes something like:
    #
    # [0.12, -0.04, 0.28, ...]
    query_embedding = create_embedding(
        query
    )


    # Search ChromaDB using the query vector.
    #
    # ChromaDB compares the query embedding
    # against the stored document embeddings.
    #
    # n_results determines how many results
    # we want back.
    results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=top_k
    )


    # Return the ChromaDB search results.
    #
    # The result contains information such as:
    #
    # ids
    # documents
    # metadatas
    # distances
    return results


# This function is used to test the
# retrieval process for multiple questions.
def main():

    # Test questions.
    #
    # These are the same questions that we
    # use in our RAGAS evaluation.
    #
    # This allows us to compare:
    #
    # Retrieval
    #     ↓
    # RAG generation
    #     ↓
    # RAGAS evaluation
    test_questions = [

        # Question 1
        "What documents are required for a home loan?",

        # Question 2
        "Does a home loan require a good credit history?",

        # Question 3
        "What factors affect home loan eligibility?",

        # Question 4
        "Are salary slips required?",

        # Question 5
        "What affects home loan interest rates?",

        # Question 6
        "Can self-employed applicants apply?"
    ]


    # Print the main section heading.
    print("=" * 70)
    print("VECTOR RETRIEVAL TEST")
    print("=" * 70)


    # Display the configured TOP_K value.
    print(
        f"TOP_K: {TOP_K}"
    )


    # Display the number of vectors currently
    # stored in ChromaDB.
    print(
        f"Total vectors: {collection.count()}"
    )


    # Process every test question.
    for question_number, query in enumerate(
        test_questions,
        start=1
    ):

        # Print a separator before each question.
        print("\n" + "=" * 70)


        # Display question number.
        print(
            f"QUESTION {question_number}"
        )


        # Display the actual question.
        print(
            f"{query}"
        )


        # Print another separator.
        print("=" * 70)


        # Run the retrieval process.
        results = retrieve(
            query
        )


        # ChromaDB returns lists because one query
        # can return multiple results.
        #
        # results["ids"][0]
        #     → IDs for our first query
        #
        # results["documents"][0]
        #     → Documents/chunks for our first query
        #
        # results["metadatas"][0]
        #     → Metadata for our first query
        #
        # results["distances"][0]
        #     → Distance scores
        ids = results["ids"][0]

        documents = results["documents"][0]

        metadatas = results["metadatas"][0]

        distances = results["distances"][0]


        # Loop through every retrieved result.
        for rank, (
            document_id,
            document,
            metadata,
            distance
        ) in enumerate(
            zip(
                ids,
                documents,
                metadatas,
                distances
            ),
            start=1
        ):

            # Print the ranking.
            print(
                f"\nRank: {rank}"
            )


            # Print the chunk ID.
            print(
                f"ID: {document_id}"
            )


            # Print the ChromaDB distance.
            #
            # IMPORTANT:
            #
            # ChromaDB normally returns a distance,
            # not necessarily a similarity score.
            #
            # Smaller distance generally means
            # more similar for the configured metric.
            print(
                f"Distance: {distance:.4f}"
            )


            # Print the source PDF.
            print(
                f"Source: {metadata['source']}"
            )


            # Print the original page number.
            print(
                f"Page: {metadata['page']}"
            )


            # Print the chunk ID stored in metadata.
            print(
                f"Chunk ID: {metadata['chunk_id']}"
            )


            # Print the actual retrieved chunk.
            print(
                f"Document: {document}"
            )


            # Print a separator between results.
            print(
                "-" * 70
            )


# Run main() only when this file is executed
# directly.
#
# Because we are using the package structure,
# execute it from the project root with:
#
# python -m retrieval.retriever
#
# When another file imports retrieve(),
# main() will not execute automatically.
if __name__ == "__main__":

    main()