# Import os so we can read configuration
# values from the .env file.
import os


# Import dotenv so values from .env
# become available through os.getenv().
from dotenv import load_dotenv


# Load the .env file.
#
# This allows us to access values such as:
#
# LLM_PROVIDER=ollama
# OLLAMA_MODEL=llama3.2:3b
# OPENAI_MODEL=gpt-4o-mini
# OPENAI_API_KEY=...
load_dotenv()


# =========================================================
# LLM CONFIGURATION
# =========================================================


# Decide which LLM provider we want to use.
#
# Default:
#
#     ollama
#
# This means our local Ollama model will be used
# unless another provider is configured in .env.
LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "ollama"
)


# Ollama model.
#
# Default local model for our project:
#
#     llama3.2:3b
#
OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:3b"
)


# OpenAI model.
#
# This is used only when:
#
#     LLM_PROVIDER=openai
#
OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o-mini"
)


# OpenAI API key.
#
# Required only when OpenAI is selected.
OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)


# =========================================================
# PROMPT
# =========================================================


def build_prompt(
    question: str,
    context: str
):
    """
    Build the RAG prompt.

    The prompt contains:

        1. Instructions
        2. Retrieved context
        3. User question

    The LLM must answer using only the
    retrieved context.
    """

    return f"""
You are a helpful loan information assistant.

Your task is to answer the user's question using
ONLY the information provided in the context.

IMPORTANT RULES:

1. Read ALL of the provided context before answering.

2. Identify ALL information from the context that
   directly answers the user's question.

3. If the context contains multiple relevant points,
   include ALL of them in the answer.

4. Do not stop after mentioning only the first
   relevant piece of information.

5. Do not invent, assume, or add information that
   is not present in the context.

6. If multiple retrieved chunks contain relevant
   information, combine them into one clear answer.

7. If the context does not contain enough information
   to answer the question, say:

   "The provided documents do not contain sufficient
   information to answer this question."

8. Keep the answer clear and concise.

Context:
==================================================
{context}
==================================================

Question:
{question}

Answer:
""".strip()


# =========================================================
# LLM GENERATION
# =========================================================


def generate_answer(
    question: str,
    context: str
):
    """
    Generate an answer using the configured LLM.

    Flow:

        Question
            +
        Retrieved Context
            ↓
        RAG Prompt
            ↓
        LLM
            ↓
        Answer
    """


    # -----------------------------------------------------
    # STEP 1 — BUILD PROMPT
    # -----------------------------------------------------

    # Create the complete RAG prompt.
    prompt = build_prompt(
        question,
        context
    )


    # -----------------------------------------------------
    # STEP 2 — OLLAMA
    # -----------------------------------------------------

    # Check whether Ollama is configured.
    if LLM_PROVIDER == "ollama":

        # Import Ollama only when it is required.
        import ollama


        # Send the prompt to Ollama.
        response = ollama.chat(

            # Use the configured local model.
            #
            # Default:
            #
            # llama3.2:3b
            model=OLLAMA_MODEL,

            # Send the RAG prompt as a user message.
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )


        # Extract and return the generated answer.
        return response["message"]["content"]


    # -----------------------------------------------------
    # STEP 3 — OPENAI
    # -----------------------------------------------------

    # Check whether OpenAI is configured.
    if LLM_PROVIDER == "openai":

        # Make sure the API key exists.
        if not OPENAI_API_KEY:

            raise ValueError(
                "OPENAI_API_KEY is required when "
                "LLM_PROVIDER=openai"
            )


        # Import OpenAI only when required.
        from openai import OpenAI


        # Create the OpenAI client.
        client = OpenAI(
            api_key=OPENAI_API_KEY
        )


        # Send the RAG prompt to OpenAI.
        response = client.chat.completions.create(

            # Use the configured OpenAI model.
            model=OPENAI_MODEL,

            # Send the RAG prompt.
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )


        # Extract and return the generated answer.
        return response.choices[0].message.content


    # -----------------------------------------------------
    # STEP 4 — INVALID PROVIDER
    # -----------------------------------------------------

    # If the configured provider is neither
    # Ollama nor OpenAI, raise a clear error.
    raise ValueError(
        f"Unsupported LLM provider: "
        f"{LLM_PROVIDER}"
    )


# =========================================================
# TEST GENERATION
# =========================================================


def main():

    # Example question.
    question = (
        "What documents are required "
        "for a home loan?"
    )


    # Example retrieved context.
    #
    # In the actual RAG pipeline this context
    # will come from ChromaDB.
    context = """
Applicants generally need identity proof, address proof,
income documents, salary slips, and bank statements.

Additional documents may be required depending on
the applicant's profile.

Salaried applicants should submit recent salary slips
as part of the income verification process.
"""


    # Generate the answer.
    answer = generate_answer(
        question=question,
        context=context
    )


    # -----------------------------------------------------
    # DISPLAY RESULT
    # -----------------------------------------------------

    print("=" * 70)
    print("LLM GENERATION TEST")
    print("=" * 70)


    print("\nProvider:")
    print(LLM_PROVIDER)


    if LLM_PROVIDER == "ollama":

        print("\nModel:")
        print(OLLAMA_MODEL)

    elif LLM_PROVIDER == "openai":

        print("\nModel:")
        print(OPENAI_MODEL)


    print("\n" + "=" * 70)
    print("QUESTION")
    print("=" * 70)

    print(question)


    print("\n" + "=" * 70)
    print("CONTEXT")
    print("=" * 70)

    print(context.strip())


    print("\n" + "=" * 70)
    print("GENERATED ANSWER")
    print("=" * 70)

    print(answer)


# =========================================================
# PROGRAM ENTRY POINT
# =========================================================


# Run main() only when this file is
# executed directly.
#
# Example:
#
# python -m generation.llm_generator
#
# If another file imports generate_answer(),
# main() will NOT execute automatically.
if __name__ == "__main__":
    main()