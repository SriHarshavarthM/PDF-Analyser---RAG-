# 🔬 RAG PDF Analyzer

A fully local, open-source **Retrieval-Augmented Generation (RAG)** system for PDF document analysis. Upload any PDF and ask questions about it — no API keys, no cloud services, everything runs on your machine.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- **📄 PDF Processing** — Extract text from any PDF using PyMuPDF
- **🧩 Smart Chunking** — Recursive character splitting with overlap for context preservation
- **🧠 Semantic Search** — Dense vector embeddings via sentence-transformers
- **⚡ Fast Retrieval** — FAISS-powered similarity search
- **🤖 Local LLM** — Text generation via HuggingFace Transformers (no API keys!)
- **💬 Chat Interface** — Beautiful Gradio UI with source attribution
- **📚 Source Citations** — See exactly which parts of the document were used

---

## 🏗️ Architecture

```
┌──────────┐     ┌──────────────┐     ┌──────────┐     ┌───────────┐
│  PDF     │────▶│  Chunking    │────▶│ Embedding│────▶│  FAISS    │
│  Upload  │     │  (1000 char  │     │ (MiniLM) │     │  Index    │
│          │     │   + overlap) │     │          │     │           │
└──────────┘     └──────────────┘     └──────────┘     └─────┬─────┘
                                                              │
┌──────────┐     ┌──────────────┐     ┌──────────┐           │
│  Answer  │◀────│  LLM Gen     │◀────│ Top-K    │◀──────────┘
│  + Cite  │     │ (TinyLlama)  │     │ Retrieve │
└──────────┘     └──────────────┘     └──────────┘
```

---

## 🛠️ Tech Stack

| Component       | Technology                              |
|:----------------|:----------------------------------------|
| PDF Parsing     | PyMuPDF (fitz)                          |
| Embeddings      | sentence-transformers/all-MiniLM-L6-v2  |
| Vector Store    | FAISS (faiss-cpu)                       |
| LLM             | TinyLlama-1.1B-Chat-v1.0               |
| UI              | Gradio                                  |
| ML Framework    | PyTorch + HuggingFace Transformers      |

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
cd ASSIGNMENT
pip install -r requirements.txt
```

### 2. Run

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

### 3. Use

1. **Upload** a PDF using the sidebar
2. **Wait** for processing (embedding + indexing)
3. **Ask** questions in the chat box
4. **View** source chunks in the expandable "Source Chunks" section

---

## ⚙️ Configuration

Edit `config.py` to customize:

| Setting             | Default                                   | Description                   |
|:--------------------|:------------------------------------------|:------------------------------|
| `EMBEDDING_MODEL`   | `sentence-transformers/all-MiniLM-L6-v2`  | Embedding model name          |
| `LLM_MODEL`         | `TinyLlama/TinyLlama-1.1B-Chat-v1.0`     | Generation model name         |
| `CHUNK_SIZE`        | 1000                                      | Characters per chunk          |
| `CHUNK_OVERLAP`     | 200                                       | Overlap between chunks        |
| `TOP_K`             | 3                                         | Chunks retrieved per query    |
| `MAX_NEW_TOKENS`    | 512                                       | Max tokens in generated answer|

### GPU Users

If you have a CUDA-capable GPU with ≥ 6 GB VRAM, switch to a stronger model in `config.py`:

```python
LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
```

---

## 📁 Project Structure

```
ASSIGNMENT/
├── app.py                  # Gradio web application
├── config.py               # Centralized configuration
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── rag_engine/
    ├── __init__.py          # Package init
    ├── pdf_processor.py     # PDF extraction + chunking
    ├── embedder.py          # Sentence-transformer wrapper
    ├── vector_store.py      # FAISS index management
    ├── generator.py         # Local LLM generation
    └── pipeline.py          # RAG orchestration
```

---

## 📝 License

MIT — use freely for learning and projects.
