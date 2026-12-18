"""Local causal LM generation for Base model and Base + LoRA adapter.

Uses greedy decoding (`do_sample=False`) so Baseline RAG and Hybrid RAG + LoRA
are strictly reproducible and comparable with zero sampling noise.
"""

import time
from pathlib import Path
from typing import Any, Protocol

from src.exceptions import TrainingError


class TextGenerator(Protocol):
    """Minimal generation contract so pipeline tests run fast and offline with fakes."""

    def generate(
        self, messages: list[dict[str, str]], max_new_tokens: int = 80
    ) -> tuple[str, float]:
        """Return `(generated_text, latency_ms)`."""
        ...


class LocalCausalLMGenerator:
    """Runs SmolLM2-135M-Instruct on CPU, optionally with a saved PEFT LoRA adapter."""

    def __init__(
        self,
        base_model_name: str,
        base_model_revision: str | None = None,
        adapter_path: Path | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.base_model_name = base_model_name
        self.base_model_revision = base_model_revision
        self.adapter_path = adapter_path
        self._torch = torch

        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            base_model_name, revision=base_model_revision or None
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            revision=base_model_revision or None,
            dtype=torch.float32,
        )

        if adapter_path is not None:
            if not adapter_path.is_dir():
                raise TrainingError(f"Adapter directory not found: {adapter_path}")
            from peft import PeftModel

            self._model: Any = PeftModel.from_pretrained(base, str(adapter_path))
        else:
            self._model = base

        self._model.eval()

    def generate(
        self, messages: list[dict[str, str]], max_new_tokens: int = 80
    ) -> tuple[str, float]:
        """Generate assistant reply deterministically and return `(text, latency_ms)`."""
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        input_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with self._torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        new_tokens = output_ids[0, input_len:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, latency_ms
