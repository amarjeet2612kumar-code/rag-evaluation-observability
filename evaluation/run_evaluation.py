# Import our evaluation dataset.
#
# Contains:
#
#     question
#     reference
#
# for all evaluation test cases.
from evaluation.dataset import EVALUATION_DATASET


# Import our RAG pipeline.
#
# Flow:
#
# Question
#    ↓
# Retrieval
#    ↓
# Context
#    ↓
# LLM
#    ↓
# Answer
from app.rag_pipeline import run_rag


# Import our RAGAS evaluator.
from evaluation.ragas_evaluator import evaluate_rag


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    # Lists required by RAGAS.
    questions = []

    answers = []

    contexts = []

    references = []


    # -----------------------------------------------------
    # HEADER
    # -----------------------------------------------------

    print("=" * 70)
    print("RUNNING RAG PIPELINE")
    print("=" * 70)


    # -----------------------------------------------------
    # RUN EVALUATION DATASET
    # -----------------------------------------------------

    for index, item in enumerate(
        EVALUATION_DATASET,
        start=1
    ):

        # Get question.
        question = item["question"]


        # Get expected/reference answer.
        reference = item["reference"]


        print("\n" + "=" * 70)
        print(f"QUESTION {index}")
        print("=" * 70)

        print(question)


        # -------------------------------------------------
        # RUN RAG
        # -------------------------------------------------

        result = run_rag(question)


        # Generated answer.
        answer = result["answer"]


        # Individual retrieved chunks.
        #
        # IMPORTANT:
        #
        # RAGAS should receive:
        #
        # [
        #     ["chunk1", "chunk2", "chunk3"],
        #     ["chunk1", "chunk2", "chunk3"],
        #     ...
        # ]
        #
        # not:
        #
        # [
        #     ["chunk1\nchunk2\nchunk3"]
        # ]
        context_chunks = result["contexts"]


        # -------------------------------------------------
        # STORE DATA
        # -------------------------------------------------

        questions.append(
            question
        )


        answers.append(
            answer
        )


        contexts.append(
            context_chunks
        )


        references.append(
            reference
        )


        # -------------------------------------------------
        # DISPLAY ANSWER
        # -------------------------------------------------

        print("\n" + "-" * 70)
        print("GENERATED ANSWER")
        print("-" * 70)

        print(answer)


        # -------------------------------------------------
        # DISPLAY REFERENCE
        # -------------------------------------------------

        print("\n" + "-" * 70)
        print("REFERENCE ANSWER")
        print("-" * 70)

        print(reference)


    # -----------------------------------------------------
    # RUN RAGAS
    # -----------------------------------------------------

    print("\n")
    print("=" * 70)
    print("RUNNING RAGAS EVALUATION")
    print("=" * 70)


    # Send collected data to RAGAS.
    results = evaluate_rag(
        questions=questions,
        answers=answers,
        contexts=contexts,
        references=references
    )


    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\n")
    print("=" * 70)
    print("RAGAS RESULTS")
    print("=" * 70)


    print(results)


# ---------------------------------------------------------
# PROGRAM ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()