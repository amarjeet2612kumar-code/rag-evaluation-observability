
# Your complete architecture

                    ┌──────────────────────┐
                    │       PDF Files      │
                    └──────────┬───────────┘
                               │
                               ↓
                     Recursive Chunking
                               │
                               ↓
                     nomic-embed-text
                       EMBEDDING MODEL
                               │
                               ↓
                         768D vectors
                               │
                               ↓
                         ┌───────────┐
                         │ ChromaDB  │
                         └─────┬─────┘
                               │
                               │
User Question ────────────────┐│
                              ↓↓
                     nomic-embed-text
                              │
                              ↓
                         Retrieval
                              │
                              ↓
                       Relevant Chunks
                              │
                              ↓
                       llama3.2:3b
                       GENERATION LLM
                              │
                              ↓
                       Generated Answer
                              │
                              │
              ┌───────────────┴──────────────┐
              │                              │
              ↓                              ↓
          User sees                    RAGAS Evaluation
                                             │
                                             ↓
                                      gpt-4o-mini
                                      EVALUATOR LLM
                                             │
                                             ↓
                                  ┌─────────────────────┐
                                  │ Context Precision   │
                                  │ Context Recall      │
                                  │ Faithfulness        │
                                  │ Answer Relevancy    │
                                  └─────────────────────┘



| Model                | Provider | Job                        | Generates answer?        |
| -------------------- | -------- | -------------------------- | ------------------------ |
| **nomic-embed-text** | Ollama   | Text → vectors / retrieval | ❌                        |
| **llama3.2:3b**      | Ollama   | Generate RAG answer        | ✅                        |
| **gpt-4o-mini**      | OpenAI   | Evaluate RAG quality       | ✅, but only as evaluator |

