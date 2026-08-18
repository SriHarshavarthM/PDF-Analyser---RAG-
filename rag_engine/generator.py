"""
Generator — Local LLM text generation via HuggingFace Transformers.

Loads a causal-LM (e.g. TinyLlama-1.1B-Chat) through the `pipeline` API
and generates answers given retrieved context + user question.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

import config

logger = logging.getLogger(__name__)


class Generator:
    """
    Local text-generation wrapper.

    Loads the model once and exposes a simple `generate(context, question)` API.
    """

    _instance: "Generator | None" = None

    def __new__(cls, model_name: str = config.LLM_MODEL) -> "Generator":
        if cls._instance is None or cls._instance._model_name != model_name:
            instance = super().__new__(cls)
            instance._model_name = model_name
            instance._pipeline = None   # lazy-loaded
            cls._instance = instance
        return cls._instance

    # ── Lazy Loading ────────────────────────────────────────────

    def _load_pipeline(self) -> None:
        """Load the model and tokenizer into a text-generation pipeline."""
        if self._pipeline is not None:
            return

        logger.info("Loading LLM: %s on %s …", self._model_name, config.DEVICE)

        # Determine dtype based on device
        torch_dtype = torch.float16 if config.DEVICE == "cuda" else torch.float32

        self._pipeline = pipeline(
            "text-generation",
            model=self._model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("LLM loaded successfully.")

    # ── Public API ──────────────────────────────────────────────

    def generate(
        self,
        context: str,
        question: str,
        max_new_tokens: int = config.MAX_NEW_TOKENS,
        temperature: float = config.TEMPERATURE,
        top_p: float = config.TOP_P,
        repetition_penalty: float = config.REPETITION_PENALTY,
    ) -> str:
        """
        Generate an answer given retrieved context and a user question.

        Parameters
        ----------
        context : str
            Concatenated relevant chunks from the vector store.
        question : str
            The user's question.
        max_new_tokens : int
            Maximum tokens to generate.
        temperature : float
            Sampling temperature.
        top_p : float
            Nucleus sampling probability.
        repetition_penalty : float
            Penalty for repeated tokens.

        Returns
        -------
        str
            The generated answer text.
        """
        self._load_pipeline()

        prompt = config.RAG_PROMPT_TEMPLATE.format(
            system_prompt=config.SYSTEM_PROMPT,
            context=context,
            question=question,
        )

        outputs = self._pipeline(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=self._pipeline.tokenizer.eos_token_id,
        )

        full_text = outputs[0]["generated_text"]

        # Extract only the assistant's response (after the last <|assistant|> tag)
        if "<|assistant|>" in full_text:
            answer = full_text.split("<|assistant|>")[-1].strip()
        else:
            # Fallback: return everything after the prompt
            answer = full_text[len(prompt):].strip()

        # Clean up any trailing special tokens
        for token in ["</s>", "<|endoftext|>", "<|end|>"]:
            answer = answer.replace(token, "").strip()

        return answer

    def generate_simple(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Generate from a raw prompt string (no template)."""
        self._load_pipeline()
        outputs = self._pipeline(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=config.TEMPERATURE,
            pad_token_id=self._pipeline.tokenizer.eos_token_id,
        )
        return outputs[0]["generated_text"][len(prompt):].strip()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None
