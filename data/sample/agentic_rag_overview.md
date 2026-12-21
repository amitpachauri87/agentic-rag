# Agentic RAG overview

Retrieval-Augmented Generation (RAG) grounds a language model's answers in documents retrieved
from a knowledge base. In an *agentic* RAG system the model itself decides when retrieval is
needed, what to search for, and whether to search again before answering.

This demo stores document chunks in a local FAISS index and uses OpenAI models for embeddings
and generation. Supported input formats are PDF, DOCX and plain text / Markdown.
