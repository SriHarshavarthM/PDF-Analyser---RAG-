"""
Centralized configuration for the RAG PDF Analysis System.
All hyperparameters, model names, and system settings live here.
"""

import torch

# ──────────────────────────────────────────────
# Device Configuration
# ──────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────────────────────────
# Embedding Model
# ──────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # Output dimension of all-MiniLM-L6-v2

# ──────────────────────────────────────────────
# Text Generation LLM
# ──────────────────────────────────────────────
# TinyLlama works on CPU (slow but functional).
# Switch to "Qwen/Qwen2.5-3B-Instruct" if you have a CUDA GPU with >= 6 GB VRAM.
LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15

# ──────────────────────────────────────────────
# PDF Chunking
# ──────────────────────────────────────────────
CHUNK_SIZE = 1000       # Characters per chunk
CHUNK_OVERLAP = 200     # Overlap between consecutive chunks
MIN_CHUNK_LENGTH = 50   # Discard chunks shorter than this

# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────
TOP_K = 3  # Number of chunks to retrieve per query

# ──────────────────────────────────────────────
# Prompt Template
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise document analysis assistant. Answer the user's question based ONLY on the provided context from the PDF document. If the context does not contain enough information to answer the question, say so clearly. Always cite the page number(s) where you found the information."""

RAG_PROMPT_TEMPLATE = """<|system|>
{system_prompt}</s>
<|user|>
Context from the document:
---
{context}
---

Question: {question}</s>
<|assistant|>
"""
