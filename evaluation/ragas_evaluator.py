# ==========================================================
# RAGAS EVALUATOR
# ==========================================================
#
# RAG Application LLM:
#     Ollama -> llama3.2:3b
#
# RAGAS Evaluator LLM:
#     OpenAI -> gpt-4o-mini
#
# RAGAS Embeddings:
#     Ollama -> nomic-embed-text
#
# RAGAS Version:
#     0.4.3
#
# ==========================================================


# ----------------------------------------------------------
# IMPORTS
# ----------------------------------------------------------

import os

from dotenv import load_dotenv
from datasets import Dataset
from openai import OpenAI

from ragas import evaluate
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory

from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)


# ----------------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ----------------------------------------------------------

load_dotenv()


# ==========================================================
# CONFIGURATION
# ==========================================================

# RAGAS evaluator provider.
RAGAS_PROVIDER = os.getenv(
    "RAGAS_PROVIDER",
    "openai"
)


# RAGAS evaluator model.
RAGAS_MODEL = os.getenv(
    "RAGAS_MODEL",
    "gpt-4o-mini"
)


# API key used by RAGAS.
RAGAS_API_KEY = os.getenv(
    "RAGAS_API_KEY"
)


# Embedding model used by RAGAS.
RAGAS_EMBEDDING_MODEL = os.getenv(
    "RAGAS_EMBEDDING_MODEL",
    "nomic-embed-text"
)


# Ollama OpenAI-compatible endpoint.
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434/v1"
)


# ==========================================================
# CREATE RAGAS LLM
# ==========================================================

def create_evaluator_llm():
    """
    Create the LLM used by RAGAS.

    Current configuration:

        OpenAI -> gpt-4o-mini
    """

    # Make sure we are using OpenAI.
    if RAGAS_PROVIDER != "openai":

        raise ValueError(
            "RAGAS_PROVIDER must be 'openai'"
        )


    # Make sure the API key exists.
    if not RAGAS_API_KEY:

        raise ValueError(
            "RAGAS_API_KEY is required."
        )


    # Create OpenAI client.
    client = OpenAI(
        api_key=RAGAS_API_KEY
    )


    # Create RAGAS-compatible LLM.
    evaluator_llm = llm_factory(
        RAGAS_MODEL,
        provider="openai",
        client=client
    )


    return evaluator_llm


# ==========================================================
# RAGAS EMBEDDING ADAPTER
# ==========================================================

class RagasEmbeddingAdapter:
    """
    Adapter between RAGAS 0.4.3 and Ollama embeddings.

    RAGAS 0.4.x has two embedding method styles.

    Modern style:
        embed_text()
        embed_texts()

    Legacy style:
        embed_query()
        embed_documents()

    This adapter supports ALL of them.
    """


    def __init__(self):

        # --------------------------------------------------
        # Create Ollama client.
        #
        # Ollama provides an OpenAI-compatible endpoint.
        # --------------------------------------------------

        self.client = OpenAI(
            api_key="ollama",
            base_url=OLLAMA_BASE_URL
        )


        # --------------------------------------------------
        # Create modern RAGAS embedding implementation.
        # --------------------------------------------------

        self.embedding = embedding_factory(
            "openai",
            model=RAGAS_EMBEDDING_MODEL,
            client=self.client,
            interface="modern"
        )


    # ======================================================
    # MODERN RAGAS METHODS
    # ======================================================

    def embed_text(self, text):
        """
        Embed one piece of text.

        Modern RAGAS interface.
        """

        return self.embedding.embed_text(text)


    def embed_texts(self, texts):
        """
        Embed multiple pieces of text.

        Modern RAGAS interface.
        """

        return self.embedding.embed_texts(texts)


    async def aembed_text(self, text):
        """
        Async version of embed_text().
        """

        return await self.embedding.aembed_text(text)


    async def aembed_texts(self, texts):
        """
        Async version of embed_texts().
        """

        return await self.embedding.aembed_texts(texts)


    # ======================================================
    # LEGACY RAGAS METHODS
    # ======================================================

    def embed_query(self, text):
        """
        Embed one query.

        Required by RAGAS legacy metrics.
        """

        return self.embedding.embed_text(text)


    def embed_documents(self, texts):
        """
        Embed multiple documents.

        Required by RAGAS legacy metrics.
        """

        return self.embedding.embed_texts(texts)


    async def aembed_query(self, text):
        """
        Async version of embed_query().
        """

        return await self.embedding.aembed_text(text)


    async def aembed_documents(self, texts):
        """
        Async version of embed_documents().
        """

        return await self.embedding.aembed_texts(texts)


# ==========================================================
# CREATE EVALUATOR EMBEDDINGS
# ==========================================================

def create_evaluator_embeddings():
    """
    Create the embeddings used by RAGAS.

    Current configuration:

        Ollama -> nomic-embed-text
    """

    return RagasEmbeddingAdapter()


# ==========================================================
# EVALUATE RAG
# ==========================================================

def evaluate_rag(
    questions,
    answers,
    contexts,
    references
):
    """
    Evaluate the RAG pipeline using RAGAS.

    Parameters
    ----------
    questions:
        User questions.

    answers:
        Answers generated by our RAG application.

    contexts:
        Retrieved documents/chunks.

    references:
        Ground-truth answers.
    """


    # ------------------------------------------------------
    # CREATE RAGAS DATASET
    # ------------------------------------------------------

    data = {

        # Original user questions.
        "user_input": questions,

        # Answers generated by our RAG application.
        "response": answers,

        # Retrieved chunks.
        "retrieved_contexts": contexts,

        # Ground-truth answers.
        "reference": references,
    }


    # Convert Python dictionary into Dataset.
    dataset = Dataset.from_dict(data)


    # ------------------------------------------------------
    # CREATE EVALUATOR LLM
    # ------------------------------------------------------

    # OpenAI gpt-4o-mini.
    evaluator_llm = create_evaluator_llm()


    # ------------------------------------------------------
    # CREATE EVALUATOR EMBEDDINGS
    # ------------------------------------------------------

    # Ollama nomic-embed-text.
    evaluator_embeddings = (
        create_evaluator_embeddings()
    )


    # ------------------------------------------------------
    # CONFIGURE METRICS
    # ------------------------------------------------------

    metrics = [

        # Measures whether retrieved context is relevant.
        context_precision,

        # Measures whether required information
        # was retrieved.
        context_recall,

        # Measures whether answer is supported
        # by retrieved context.
        faithfulness,

        # Measures whether answer addresses
        # the original question.
        answer_relevancy,
    ]


    # ------------------------------------------------------
    # ATTACH EVALUATOR LLM
    # ------------------------------------------------------

    context_precision.llm = evaluator_llm

    context_recall.llm = evaluator_llm

    faithfulness.llm = evaluator_llm

    answer_relevancy.llm = evaluator_llm


    # ------------------------------------------------------
    # ATTACH EMBEDDINGS
    # ------------------------------------------------------

    # Answer Relevancy uses embeddings to compare
    # the original question with generated questions.
    #
    # Our adapter now supports both:
    #
    #     embed_query()
    #     embed_documents()
    #
    # as required by the legacy metric implementation.

    answer_relevancy.embeddings = (
        evaluator_embeddings
    )


    # ------------------------------------------------------
    # RUN RAGAS
    # ------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RUNNING RAGAS EVALUATION"
    )

    print(
        "=" * 70
    )


    results = evaluate(
        dataset,
        metrics=metrics
    )


    # Return RAGAS results.
    return results