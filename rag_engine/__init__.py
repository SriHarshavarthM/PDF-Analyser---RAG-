"""
RAG Engine - Core modules for the PDF analysis pipeline.

Modules:
    pdf_processor : PDF text extraction and chunking
    embedder      : Sentence-transformer embedding generation
    vector_store  : FAISS-based vector index management
    generator     : Local LLM text generation
    pipeline      : End-to-end RAG pipeline orchestration
"""

from .pipeline import RAGPipeline

__all__ = ["RAGPipeline"]
