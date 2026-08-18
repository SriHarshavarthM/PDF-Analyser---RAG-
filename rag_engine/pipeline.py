"""
RAG Pipeline — End-to-end orchestration of the PDF analysis workflow.

Ties together: PDF processing → embedding → indexing → retrieval → generation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .pdf_processor import process_pdf, TextChunk, DocumentInfo
from .embedder import Embedder
from .vector_store import VectorStore
from .generator import Generator
import config

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""
    answer: str
    source_chunks: List[dict]   # list of {"chunk": TextChunk, "score": float, "rank": int}
    query: str
    retrieval_time_ms: float
    generation_time_ms: float


class RAGPipeline:
    """
    Full RAG pipeline: ingest a PDF, then answer questions about it.

    Usage
    -----
    >>> rag = RAGPipeline()
    >>> doc_info = rag.ingest("paper.pdf")
    >>> response = rag.query("What is the main contribution?")
    >>> print(response.answer)
    """

    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.generator = Generator()

        self._doc_info: Optional[DocumentInfo] = None
        self._chunks: List[TextChunk] = []

    # ── Ingestion ───────────────────────────────────────────────

    def ingest(self, pdf_path: str | Path) -> DocumentInfo:
        """
        Process and index a PDF document.

        Clears any previously indexed document and replaces it
        with the new one.

        Parameters
        ----------
        pdf_path : path-like
            Path to the PDF to ingest.

        Returns
        -------
        DocumentInfo
            Metadata about the processed document.
        """
        logger.info("Ingesting PDF: %s", pdf_path)
        start = time.perf_counter()

        # Clear previous index
        self.vector_store.clear()
        self._chunks.clear()

        # Extract and chunk
        chunks, doc_info = process_pdf(pdf_path)
        if not chunks:
            raise ValueError(
                "No extractable text found in the PDF. "
                "It may be a scanned/image-only document."
            )

        self._chunks = chunks
        self._doc_info = doc_info

        # Embed all chunks
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress=True)

        # Index
        self.vector_store.add(chunks, embeddings)

        elapsed = time.perf_counter() - start
        logger.info(
            "Indexed %d chunks from %d pages in %.1fs",
            doc_info.total_chunks,
            doc_info.total_pages,
            elapsed,
        )
        return doc_info

    # ── Query ───────────────────────────────────────────────────

    def query(self, question: str, top_k: int = config.TOP_K) -> RAGResponse:
        """
        Answer a question using the indexed document.

        Parameters
        ----------
        question : str
            The user's question.
        top_k : int
            Number of chunks to retrieve.

        Returns
        -------
        RAGResponse
            Structured answer with sources and timing info.
        """
        if self.vector_store.is_empty:
            return RAGResponse(
                answer="⚠️ No document has been uploaded yet. Please upload a PDF first.",
                source_chunks=[],
                query=question,
                retrieval_time_ms=0,
                generation_time_ms=0,
            )

        # 1. Retrieve
        t0 = time.perf_counter()
        query_emb = self.embedder.encode_query(question)
        results = self.vector_store.search(query_emb, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        # 2. Build context
        context_parts = []
        for r in results:
            chunk: TextChunk = r["chunk"]
            context_parts.append(
                f"[Page {chunk.page_number}]: {chunk.text}"
            )
        context = "\n\n".join(context_parts)

        # 3. Generate
        t1 = time.perf_counter()
        answer = self.generator.generate(context=context, question=question)
        generation_ms = (time.perf_counter() - t1) * 1000

        return RAGResponse(
            answer=answer,
            source_chunks=results,
            query=question,
            retrieval_time_ms=round(retrieval_ms, 1),
            generation_time_ms=round(generation_ms, 1),
        )

    # ── Info ────────────────────────────────────────────────────

    @property
    def doc_info(self) -> Optional[DocumentInfo]:
        return self._doc_info

    @property
    def is_ready(self) -> bool:
        """True if a document has been ingested and the index is non-empty."""
        return not self.vector_store.is_empty

    @property
    def status_summary(self) -> str:
        if not self.is_ready:
            return "No document loaded"
        info = self._doc_info
        return (
            f"📄 **{info.filename}** — "
            f"{info.total_pages} pages, "
            f"{info.total_chunks} chunks, "
            f"{info.file_size_mb} MB"
        )
