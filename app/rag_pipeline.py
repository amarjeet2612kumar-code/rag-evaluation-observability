# Import the Opik tracking decorator.
#
# @track allows Opik to create a trace
# for the RAG pipeline execution.
from opik import track


# Import the retrieval function.
#
# This searches ChromaDB and returns
# the most relevant document chunks.
from retrieval.retriever import retrieve


# Import the LLM generation function.
#
# This sends the question + context
# to Ollama or OpenAI.
from generation.llm_generator import generate_answer


# ---------------------------------------------------------
# RAG PIPELINE
# ---------------------------------------------------------

@track
def run_rag(question: str):
    """
    Execute the complete RAG pipeline.

    Flow:

        Question
            ↓
        Retrieval
            ↓
        Retrieved Chunks
            ↓
        Context
            ↓
        LLM
            ↓
        Answer

    Opik tracks this complete function
    as a trace.
    """

    # -----------------------------------------------------
    # STEP 1 — RETRIEVAL
    # -----------------------------------------------------

    # Search ChromaDB.
    #
    # The retriever:
    #
    # Question
    #    ↓
    # Query Embedding
    #    ↓
    # ChromaDB
    #    ↓
    # Top-K Chunks
    results = retrieve(question)


    # Extract retrieved documents.
    #
    # ChromaDB returns:
    #
    # [
    #     [chunk1, chunk2, chunk3]
    # ]
    #
    # because we are sending one query.
    retrieved_chunks = results["documents"][0]


    # Extract IDs of retrieved chunks.
    #
    # Example:
    #
    # [
    #     "loan_faq_1",
    #     "loan_faq_0",
    #     "home_loan_documents_0"
    # ]
    retrieved_ids = results["ids"][0]


    # Extract metadata for each chunk.
    #
    # Metadata contains information such as:
    #
    # source
    # page
    # chunk_id
    retrieved_metadatas = results["metadatas"][0]


    # Extract ChromaDB distance values.
    #
    # Smaller distance generally means
    # greater similarity.
    retrieved_distances = results["distances"][0]


    # -----------------------------------------------------
    # STEP 2 — BUILD CONTEXT
    # -----------------------------------------------------

    # Combine all retrieved chunks into one string.
    #
    # This is the context that will be
    # provided to the LLM.
    context = "\n\n".join(
        retrieved_chunks
    )


    # -----------------------------------------------------
    # STEP 3 — GENERATION
    # -----------------------------------------------------

    # Send:
    #
    # Question
    #    +
    # Context
    #
    # to the configured LLM.
    answer = generate_answer(
        question=question,
        context=context
    )


    # -----------------------------------------------------
    # STEP 4 — RETURN RESULT
    # -----------------------------------------------------

    # Return all information required by:
    #
    # 1. Application
    # 2. RAGAS
    # 3. Opik
    #
    return {
        # Original user question.
        "question": question,

        # Combined context sent to the LLM.
        "context": context,

        # Individual retrieved chunks.
        #
        # RAGAS expects contexts as a list.
        "contexts": retrieved_chunks,

        # Final LLM answer.
        "answer": answer,

        # IDs of retrieved chunks.
        "retrieved_ids": retrieved_ids,

        # Metadata for retrieved chunks.
        "retrieved_metadatas": retrieved_metadatas,

        # ChromaDB distance values.
        "retrieved_distances": retrieved_distances
    }


# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

def main():

    # Example question.
    question = (
        "What documents are required "
        "for a home loan?"
    )


    # Run the complete RAG pipeline.
    #
    # Because run_rag() has @track,
    # Opik will create a trace for this execution.
    result = run_rag(question)


    # -----------------------------------------------------
    # QUESTION
    # -----------------------------------------------------

    print("=" * 70)
    print("QUESTION")
    print("=" * 70)

    print(result["question"])


    # -----------------------------------------------------
    # RETRIEVED CHUNKS
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("RETRIEVED CHUNKS")
    print("=" * 70)


    # Display every retrieved chunk.
    for rank, (
        chunk_id,
        chunk,
        metadata,
        distance
    ) in enumerate(
        zip(
            result["retrieved_ids"],
            result["contexts"],
            result["retrieved_metadatas"],
            result["retrieved_distances"]
        ),
        start=1
    ):

        # Display ranking.
        print(f"\nRank: {rank}")


        # Display unique chunk ID.
        print(f"ID: {chunk_id}")


        # Display ChromaDB distance.
        print(
            f"Distance: {distance:.4f}"
        )


        # Display source PDF.
        print(
            f"Source: {metadata['source']}"
        )


        # Display page number.
        print(
            f"Page: {metadata['page']}"
        )


        # Display chunk number.
        print(
            f"Chunk ID: {metadata['chunk_id']}"
        )


        # Display actual chunk text.
        print(
            f"Document: {chunk}"
        )


        # Separator.
        print("-" * 70)


    # -----------------------------------------------------
    # FINAL ANSWER
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)

    print(result["answer"])


# ---------------------------------------------------------
# PROGRAM ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    # Run the test pipeline.
    main()