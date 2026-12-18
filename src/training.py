"""Real local PEFT LoRA fine-tuning loop with response-only loss masking (-100).

Trains a low-rank adapter on top of frozen `SmolLM2-135M-Instruct` weights on CPU,
saves the adapter weights separately from the base model, and writes an auditable
`training_manifest.json` alongside the adapter.
"""

import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config import Settings
from src.exceptions import TrainingError
from src.models import DataAuditReport, TrainingExample, TrainingSummary
from src.prompts import PROMPT_FORMAT_NAME, build_messages


@dataclass(frozen=True)
class EncodedSFTExample:
    """One tokenized SFT example with prompt tokens masked to -100."""

    example_id: str
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    n_prompt_tokens: int
    n_answer_tokens: int


def tokenize_sft_example(
    tokenizer: Any,
    example: TrainingExample,
    max_sequence_length: int,
) -> EncodedSFTExample:
    """Tokenize prompt+answer with chat template and mask prompt tokens to -100.

    PyTorch CrossEntropyLoss ignores label == -100, so gradients update the LoRA
    adapter ONLY on assistant answer tokens, never on system/context/question tokens.
    """
    prompt_messages = build_messages(example.context, example.question)
    full_messages = build_messages(example.context, example.question, example.answer)

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids: list[int] = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids: list[int] = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if len(full_ids) > max_sequence_length:
        raise TrainingError(
            f"Example '{example.id}' has {len(full_ids)} tokens (> max_sequence_length="
            f"{max_sequence_length}); refusing to silently truncate the target answer."
        )

    n_prompt = len(prompt_ids)
    n_answer = len(full_ids) - n_prompt
    if n_answer <= 0:
        raise TrainingError(f"Example '{example.id}' produced zero supervised answer tokens.")

    labels = [-100] * n_prompt + list(full_ids[n_prompt:])
    attention_mask = [1] * len(full_ids)

    return EncodedSFTExample(
        example_id=example.id,
        input_ids=list(full_ids),
        attention_mask=attention_mask,
        labels=labels,
        n_prompt_tokens=n_prompt,
        n_answer_tokens=n_answer,
    )


def count_parameters(model: Any) -> tuple[int, int, float]:
    """Return (trainable_params, total_params, trainable_pct)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return trainable, total, round(pct, 4)


def train_lora_adapter(
    settings: Settings,
    train_examples: Sequence[TrainingExample],
    audit_report: DataAuditReport | None = None,
) -> TrainingSummary:
    """Run a real local PEFT LoRA optimization loop and save the adapter to disk."""
    if not train_examples:
        raise TrainingError("Cannot train LoRA adapter with zero training examples.")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lora_cfg = settings.lora
    random.seed(lora_cfg.random_seed)
    np.random.seed(lora_cfg.random_seed)
    torch.manual_seed(lora_cfg.random_seed)

    tokenizer = AutoTokenizer.from_pretrained(
        settings.base_model,
        revision=settings.base_model_revision or None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize and validate all examples BEFORE loading the model weights.
    encoded = [
        tokenize_sft_example(tokenizer, ex, lora_cfg.max_sequence_length) for ex in train_examples
    ]

    base_model = AutoModelForCausalLM.from_pretrained(
        settings.base_model,
        revision=settings.base_model_revision or None,
        dtype=torch.float32,
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.rank,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=list(lora_cfg.target_modules),
        bias="none",
    )
    model = get_peft_model(base_model, peft_config)
    model.peft_config["default"].revision = settings.base_model_revision
    trainable_params, total_params, trainable_pct = count_parameters(model)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lora_cfg.learning_rate,
        weight_decay=0.01,
    )

    model.train()
    rng = random.Random(lora_cfg.random_seed)
    loss_history: list[float] = []
    t0 = time.perf_counter()

    for _epoch in range(lora_cfg.epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        epoch_losses: list[float] = []

        for idx in order:
            item = encoded[idx]
            input_ids = torch.tensor([item.input_ids], dtype=torch.long)
            attention_mask = torch.tensor([item.attention_mask], dtype=torch.long)
            labels = torch.tensor([item.labels], dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), max_norm=1.0
            )
            optimizer.step()
            epoch_losses.append(float(loss.detach().item()))

        loss_history.append(round(sum(epoch_losses) / len(epoch_losses), 4))

    duration_s = round(time.perf_counter() - t0, 2)

    adapter_dir = settings.adapter_path
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = TrainingSummary(
        base_model=settings.base_model,
        base_model_revision=settings.base_model_revision,
        adapter_path=str(adapter_dir),
        prompt_format=PROMPT_FORMAT_NAME,
        target_modules=lora_cfg.target_modules,
        lora_rank=lora_cfg.rank,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        max_sequence_length=lora_cfg.max_sequence_length,
        epochs=lora_cfg.epochs,
        learning_rate=lora_cfg.learning_rate,
        random_seed=lora_cfg.random_seed,
        n_train_examples=len(train_examples),
        train_example_ids=tuple(ex.id for ex in train_examples),
        excluded_train_ids=audit_report.excluded_train_ids if audit_report else (),
        trainable_params=trainable_params,
        total_params=total_params,
        trainable_pct=trainable_pct,
        loss_history=tuple(loss_history),
        duration_s=duration_s,
    )
    (adapter_dir / "training_manifest.json").write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
