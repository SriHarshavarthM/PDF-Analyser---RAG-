"""
RAG PDF Analyzer — Gradio Application

A premium, dark-themed Gradio interface for uploading PDFs and asking
questions about them using a fully local, open-source RAG pipeline.
"""

import logging
import sys
import os
import tempfile
from pathlib import Path

import gradio as gr

# Ensure project root is on sys.path so `config` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from rag_engine.pipeline import RAGPipeline, RAGResponse

# ── Logging ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("app")

# ── Global Pipeline ─────────────────────────────────────────────
rag = RAGPipeline()

# ── Custom CSS ──────────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Global ──────────────────────────────── */
.gradio-container {
    max-width: 1400px !important;
    margin: auto;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ── Header ──────────────────────────────── */
#app-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 20px;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
#app-header h1 {
    background: linear-gradient(90deg, #a78bfa, #818cf8, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
#app-header p {
    color: #a5b4fc;
    font-size: 0.95rem;
    margin: 0;
    opacity: 0.85;
}

/* ── Sidebar Panel ───────────────────────── */
#sidebar-panel {
    background: linear-gradient(180deg, #1e1b4b 0%, #0f0c29 100%);
    border-radius: 14px;
    border: 1px solid rgba(99, 102, 241, 0.2);
    padding: 20px;
}

/* ── Status box ──────────────────────────── */
#doc-status {
    background: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 10px;
    padding: 16px;
    min-height: 80px;
}
#doc-status .prose {
    color: #c7d2fe !important;
    font-size: 0.9rem;
}

/* ── Model info badges ───────────────────── */
#model-info {
    background: rgba(30, 27, 75, 0.6);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 10px;
    padding: 14px;
}
#model-info .prose {
    color: #a5b4fc !important;
    font-size: 0.82rem;
    line-height: 1.7;
}

/* ── Chat area ───────────────────────────── */
#chatbot {
    border-radius: 14px !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    min-height: 520px !important;
}

/* ── Sources accordion ───────────────────── */
#sources-display {
    background: rgba(15, 12, 41, 0.5);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 10px;
}
#sources-display .prose {
    color: #c7d2fe !important;
    font-size: 0.85rem;
    line-height: 1.6;
}

/* ── Buttons ─────────────────────────────── */
.primary-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
}
.primary-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
}
.danger-btn {
    background: linear-gradient(135deg, #dc2626, #ef4444) !important;
    border: none !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 15px rgba(220, 38, 38, 0.2) !important;
}

/* ── File upload ─────────────────────────── */
#pdf-upload {
    border: 2px dashed rgba(99, 102, 241, 0.35) !important;
    border-radius: 12px !important;
    background: rgba(99, 102, 241, 0.05) !important;
    transition: all 0.3s ease !important;
}
#pdf-upload:hover {
    border-color: rgba(99, 102, 241, 0.6) !important;
    background: rgba(99, 102, 241, 0.1) !important;
}

/* ── Animations ──────────────────────────── */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-in {
    animation: fadeIn 0.5s ease-out;
}

/* ── Scrollbar ───────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(99, 102, 241, 0.3);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(99, 102, 241, 0.5);
}
"""

# ── Helper Functions ────────────────────────────────────────────

def handle_pdf_upload(file) -> tuple[str, str]:
    """Process an uploaded PDF and return status + model info."""
    if file is None:
        return (
            "⏳ **No document loaded**\n\nUpload a PDF to get started.",
            _model_info_text(),
        )

    try:
        # file is a NamedString or filepath from Gradio
        pdf_path = file.name if hasattr(file, "name") else str(file)
        doc_info = rag.ingest(pdf_path)

        status = (
            f"✅ **Document loaded successfully!**\n\n"
            f"📄 **File:** {doc_info.filename}\n\n"
            f"📑 **Pages:** {doc_info.total_pages}\n\n"
            f"🧩 **Chunks:** {doc_info.total_chunks}\n\n"
            f"💾 **Size:** {doc_info.file_size_mb} MB"
        )
        return status, _model_info_text()

    except Exception as e:
        logger.exception("PDF upload failed")
        return f"❌ **Error:** {e}", _model_info_text()


def handle_chat(message: str, history: list) -> tuple[list, str, str]:
    """
    Process a user message and return updated chat history + sources.
    Gradio 6 uses messages format: list of {"role": ..., "content": ...}
    """
    if not message.strip():
        return history, "", ""

    if not rag.is_ready:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "⚠️ Please upload a PDF document first before asking questions."},
        ]
        return history, "", ""

    # Run RAG query
    response: RAGResponse = rag.query(message)

    # Build sources display
    sources_md = _format_sources(response)
    timing = (
        f"⚡ Retrieval: {response.retrieval_time_ms}ms  |  "
        f"🤖 Generation: {response.generation_time_ms}ms"
    )

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": response.answer},
    ]
    return history, sources_md, timing


def clear_chat() -> tuple[list, str, str]:
    """Clear chat history and sources."""
    return [], "", ""


def _format_sources(response: RAGResponse) -> str:
    """Format source chunks as markdown."""
    if not response.source_chunks:
        return "*No sources retrieved.*"

    parts = ["### 📚 Retrieved Sources\n"]
    for r in response.source_chunks:
        chunk = r["chunk"]
        score = r["score"]
        # Truncate long text for display
        preview = chunk.text[:300].replace("\n", " ")
        if len(chunk.text) > 300:
            preview += "…"

        score_bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
        parts.append(
            f"**#{r['rank']}** — 📄 Page {chunk.page_number}  "
            f"`{score_bar}` {score:.3f}\n\n"
            f"> {preview}\n\n---\n"
        )
    return "\n".join(parts)


def _model_info_text() -> str:
    """Return model info as markdown."""
    device_emoji = "🟢 GPU (CUDA)" if config.DEVICE == "cuda" else "🟡 CPU"
    return (
        f"**🧠 Embedding:** `{config.EMBEDDING_MODEL.split('/')[-1]}`\n\n"
        f"**🤖 LLM:** `{config.LLM_MODEL.split('/')[-1]}`\n\n"
        f"**💻 Device:** {device_emoji}\n\n"
        f"**📐 Chunk Size:** {config.CHUNK_SIZE} chars\n\n"
        f"**🔍 Top-K:** {config.TOP_K}"
    )


# ── Theme ───────────────────────────────────────────────────────
_theme = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.violet,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#0a0a1a",
    body_background_fill_dark="#0a0a1a",
    block_background_fill="#111133",
    block_background_fill_dark="#111133",
    block_border_width="0px",
    input_background_fill="#1a1a3e",
    input_background_fill_dark="#1a1a3e",
    button_primary_background_fill="linear-gradient(135deg, #6366f1, #8b5cf6)",
    button_primary_text_color="white",
)

# ── Build the UI ────────────────────────────────────────────────

def create_app() -> gr.Blocks:

    with gr.Blocks(title="RAG PDF Analyzer") as app:

        # ── Header ──────────────────────────────────────────
        with gr.Column(elem_id="app-header"):
            gr.HTML(
                """
                <h1>🔬 RAG PDF Analyzer</h1>
                <p>Upload a PDF document and ask questions — powered entirely by open-source ML models running locally on your machine.</p>
                """
            )

        # ── Main Layout ─────────────────────────────────────
        with gr.Row():

            # ── Left Sidebar ────────────────────────────────
            with gr.Column(scale=1, min_width=320, elem_id="sidebar-panel"):
                gr.Markdown("### 📤 Upload Document")

                pdf_upload = gr.File(
                    label="Drop your PDF here",
                    file_types=[".pdf"],
                    type="filepath",
                    elem_id="pdf-upload",
                )

                gr.Markdown("### 📊 Document Status")
                doc_status = gr.Markdown(
                    value="⏳ **No document loaded**\n\nUpload a PDF to get started.",
                    elem_id="doc-status",
                )

                gr.Markdown("### ⚙️ Model Configuration")
                model_info = gr.Markdown(
                    value=_model_info_text(),
                    elem_id="model-info",
                )

                with gr.Row():
                    clear_btn = gr.Button(
                        "🗑️ Clear Chat",
                        size="sm",
                        elem_classes=["danger-btn"],
                    )

            # ── Right Chat Panel ────────────────────────────
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Chat",
                    elem_id="chatbot",
                    height=520,
                    buttons=["copy"],
                    placeholder=(
                        "### 💬 Start a conversation\n"
                        "Upload a PDF on the left, then ask anything about it here."
                    ),
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Ask a question about your document…",
                        show_label=False,
                        scale=5,
                        container=False,
                        autofocus=True,
                    )
                    send_btn = gr.Button(
                        "Send ➤",
                        scale=1,
                        elem_classes=["primary-btn"],
                    )

                timing_display = gr.Markdown(value="", elem_id="timing-info")

                with gr.Accordion("📚 Source Chunks", open=False):
                    sources_display = gr.Markdown(
                        value="*Sources will appear here after you ask a question.*",
                        elem_id="sources-display",
                    )

        # ── Example Questions ───────────────────────────────
        gr.Markdown("### 💡 Example Questions")
        gr.Examples(
            examples=[
                "What is the main topic of this document?",
                "Summarize the key findings.",
                "What methodology was used?",
                "List the main conclusions.",
                "What are the limitations discussed?",
            ],
            inputs=msg_input,
            label="",
        )

        # ── Footer ──────────────────────────────────────────
        gr.HTML(
            """
            <div style="text-align:center; padding: 20px 0 10px; color: #6366f1; opacity: 0.6; font-size: 0.8rem;">
                Built with 🔬 sentence-transformers · FAISS · HuggingFace Transformers · Gradio
            </div>
            """
        )

        # ── Event Wiring ────────────────────────────────────
        pdf_upload.change(
            fn=handle_pdf_upload,
            inputs=[pdf_upload],
            outputs=[doc_status, model_info],
            show_progress="full",
        )

        # Send on button click
        send_btn.click(
            fn=handle_chat,
            inputs=[msg_input, chatbot],
            outputs=[chatbot, sources_display, timing_display],
            show_progress="minimal",
        ).then(
            fn=lambda: "",
            outputs=[msg_input],
        )

        # Send on Enter key
        msg_input.submit(
            fn=handle_chat,
            inputs=[msg_input, chatbot],
            outputs=[chatbot, sources_display, timing_display],
            show_progress="minimal",
        ).then(
            fn=lambda: "",
            outputs=[msg_input],
        )

        # Clear chat
        clear_btn.click(
            fn=clear_chat,
            outputs=[chatbot, sources_display, timing_display],
        )

    return app


# ── Entry Point ─────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("Starting RAG PDF Analyzer…")
    logger.info("Device: %s", config.DEVICE)
    logger.info("Embedding model: %s", config.EMBEDDING_MODEL)
    logger.info("LLM model: %s", config.LLM_MODEL)

    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=_theme,
    )
