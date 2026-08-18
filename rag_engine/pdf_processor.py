"""
PDF Processor — Extract text from PDFs and split into overlapping chunks.

Uses PyMuPDF (fitz) for fast, reliable text extraction and a recursive
character splitter to produce chunks with controlled overlap so that
information at chunk boundaries is never lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pymupdf  # PyMuPDF (formerly fitz)

import config


@dataclass
class TextChunk:
    """A single chunk of text with its metadata."""
    text: str
    page_number: int
    chunk_index: int
    source_file: str = ""

    def __repr__(self) -> str:
        preview = self.text[:80].replace("\n", " ")
        return f"Chunk(page={self.page_number}, idx={self.chunk_index}, text='{preview}…')"


@dataclass
class DocumentInfo:
    """Metadata about a processed PDF."""
    filename: str
    total_pages: int
    total_chunks: int
    file_size_mb: float
    page_texts: List[str] = field(default_factory=list, repr=False)


def extract_text_from_pdf(pdf_path: str | Path) -> tuple[List[str], str]:
    """
    Extract text from each page of a PDF.

    Returns
    -------
    page_texts : list[str]
        One string per page.
    filename : str
        The base name of the PDF file.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    page_texts: List[str] = []

    for page in doc:
        text = page.get_text("text")
        # Clean up excessive whitespace while preserving paragraph structure
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        page_texts.append(text.strip())

    doc.close()
    return page_texts, pdf_path.name


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> List[str]:
    """
    Split *text* into chunks of at most *chunk_size* characters,
    trying each separator in order to find natural break points.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", ", ", " ", ""]

    chunks: List[str] = []

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    # Find the best separator that actually exists in the text
    separator = separators[-1]
    for sep in separators:
        if sep in text:
            separator = sep
            break

    splits = text.split(separator) if separator else list(text)

    current_chunk = ""
    for piece in splits:
        candidate = (current_chunk + separator + piece) if current_chunk else piece
        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # If a single piece is longer than chunk_size, recurse with
            # the next separator level
            if len(piece) > chunk_size:
                remaining_seps = separators[separators.index(separator) + 1 :]
                chunks.extend(
                    _recursive_split(piece, chunk_size, chunk_overlap, remaining_seps)
                )
                current_chunk = ""
            else:
                current_chunk = piece

    if current_chunk:
        chunks.append(current_chunk)

    # Apply overlap by prepending the tail of the previous chunk
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped: List[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-chunk_overlap:]
            overlapped.append(prev_tail + chunks[i])
        chunks = overlapped

    return chunks


def process_pdf(
    pdf_path: str | Path,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    min_chunk_length: int = config.MIN_CHUNK_LENGTH,
) -> tuple[List[TextChunk], DocumentInfo]:
    """
    Full PDF processing pipeline: extract → chunk → return metadata.

    Parameters
    ----------
    pdf_path : path-like
        Path to the PDF file.
    chunk_size : int
        Maximum characters per chunk.
    chunk_overlap : int
        Characters of overlap between consecutive chunks.
    min_chunk_length : int
        Discard chunks shorter than this.

    Returns
    -------
    chunks : list[TextChunk]
        The text chunks ready for embedding.
    doc_info : DocumentInfo
        Summary metadata about the document.
    """
    page_texts, filename = extract_text_from_pdf(pdf_path)
    file_size_mb = Path(pdf_path).stat().st_size / (1024 * 1024)

    all_chunks: List[TextChunk] = []
    chunk_idx = 0

    for page_num, page_text in enumerate(page_texts, start=1):
        if not page_text.strip():
            continue

        raw_chunks = _recursive_split(page_text, chunk_size, chunk_overlap)
        for raw in raw_chunks:
            raw = raw.strip()
            if len(raw) < min_chunk_length:
                continue
            all_chunks.append(
                TextChunk(
                    text=raw,
                    page_number=page_num,
                    chunk_index=chunk_idx,
                    source_file=filename,
                )
            )
            chunk_idx += 1

    doc_info = DocumentInfo(
        filename=filename,
        total_pages=len(page_texts),
        total_chunks=len(all_chunks),
        file_size_mb=round(file_size_mb, 2),
        page_texts=page_texts,
    )

    return all_chunks, doc_info
