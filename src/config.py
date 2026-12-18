"""Explicit, immutable application settings loaded from `.env` and environment.

Nothing executes at import time. Callers invoke `load_settings()` explicitly,
which keeps unit tests deterministic and free of hidden global state.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from src.exceptions import ConfigurationError

# Exact Hugging Face commits pinned for reproducibility (same revisions cached in Week 20/21).
DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_BASE_MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

# Human-audited gray-zone leaks (cosine sim 0.65-0.80) documented in Phase 1:
# - train-subscription-02: exact 45-day annual refund scenario as eval-annual-refund (sim 0.7080)
# - train-style-03: embeds exact ground-truth answer to eval-standard-shipping (sim 0.6748)
DEFAULT_MANUAL_EXCLUSIONS: tuple[str, ...] = ("train-subscription-02", "train-style-03")

ChunkStrategy = Literal["whole_document", "fixed", "recursive"]


class ChunkingConfig(BaseModel):
    """How Markdown policy documents are split into chunks."""

    model_config = ConfigDict(frozen=True)

    strategy: ChunkStrategy = "recursive"
    max_chars: int = Field(default=500, ge=20)
    overlap_chars: int = Field(default=40, ge=0)
    overlap_sentences: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def _valid_overlap(self) -> "ChunkingConfig":
        if self.strategy == "fixed" and self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")
        return self


class RetrievalConfig(BaseModel):
    """Hybrid retrieval + cross-encoder reranking stages (ported from Week 20)."""

    model_config = ConfigDict(frozen=True)

    dense: bool = True
    lexical: bool = True
    rerank: bool = True
    pool: int = Field(default=10, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    top_k: int = Field(default=3, ge=1)
    include_title: bool = True

    @model_validator(mode="after")
    def _at_least_one_first_stage(self) -> "RetrievalConfig":
        if not (self.dense or self.lexical):
            raise ValueError("at least one of dense or lexical must be enabled")
        return self


class GateConfig(BaseModel):
    """Abstention gate thresholds applied identically to Baseline RAG and Hybrid RAG+LoRA."""

    model_config = ConfigDict(frozen=True)

    min_score: float = 0.30
    min_coverage: float = Field(default=0.25, ge=0.0, le=1.0)


class LoRAConfig(BaseModel):
    """Hyperparameters for local PEFT LoRA fine-tuning."""

    model_config = ConfigDict(frozen=True)

    rank: int = Field(default=8, ge=1)
    alpha: int = Field(default=16, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    max_sequence_length: int = Field(default=256, ge=32)
    epochs: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    random_seed: int = 42
    max_new_tokens: int = Field(default=80, ge=8)


class JudgeConfig(BaseModel):
    """Optional OpenAI-compatible LLM-as-a-Judge configuration (e.g. Qwen3.8-27B-FP8).

    Uses SecretStr so the API key is never accidentally logged or serialized.
    """

    model_config = ConfigDict(frozen=True)

    provider: str = ""
    base_url: str = ""
    api_key: SecretStr = SecretStr("")
    model: str = ""
    timeout_s: float = Field(default=60.0, gt=0.0)
    max_tokens: int = Field(default=1024, ge=64)

    @property
    def is_configured(self) -> bool:
        """True when a live OpenAI-compatible judge endpoint is ready to call."""
        if not self.provider or not self.base_url or not self.model:
            return False
        if self.provider.lower() == "local":
            return True
        return bool(self.api_key.get_secret_value().strip())


class Settings(BaseModel):
    """Top-level frozen configuration for the entire project."""

    model_config = ConfigDict(frozen=True)

    project_root: Path
    knowledge_base_dir: Path
    training_file: Path
    evaluation_file: Path
    adapter_path: Path
    vector_storage_path: Path | None = None

    base_model: str = DEFAULT_BASE_MODEL
    base_model_revision: str = DEFAULT_BASE_MODEL_REVISION
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    reranker_model: str = DEFAULT_RERANKER_MODEL
    reranker_revision: str = DEFAULT_RERANKER_REVISION

    leakage_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    exclude_near_duplicates: bool = True
    manual_exclusions: tuple[str, ...] = DEFAULT_MANUAL_EXCLUSIONS

    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    gate: GateConfig = GateConfig()
    lora: LoRAConfig = LoRAConfig()
    judge: JudgeConfig = JudgeConfig()


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(
    project_root: Path | None = None,
    env_override: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from `.env` (if present) overridden by process environment variables."""
    root = (project_root or Path.cwd()).resolve()
    env_file = root / ".env"

    merged: dict[str, str] = {}
    if env_file.exists():
        for k, v in dotenv_values(env_file).items():
            if v is not None:
                merged[k] = v
    for k, v in (os.environ if env_override is None else env_override).items():
        merged[k] = v

    def get_str(key: str, default: str = "") -> str:
        val = merged.get(key, "")
        return val.strip() if val and val.strip() else default

    storage_raw = get_str("VECTOR_STORAGE_PATH", "")
    storage_path = (root / storage_raw) if storage_raw else None

    try:
        return Settings(
            project_root=root,
            knowledge_base_dir=root / get_str("KNOWLEDGE_BASE_DIR", "data/knowledge_base"),
            training_file=root / get_str("TRAINING_FILE", "data/training/instruction_examples.jsonl"),
            evaluation_file=root / get_str("EVALUATION_FILE", "data/evaluation/cases.json"),
            adapter_path=root / get_str("ADAPTER_PATH", "artifacts/support-lora-adapter"),
            vector_storage_path=storage_path,
            base_model=get_str("BASE_MODEL", DEFAULT_BASE_MODEL),
            base_model_revision=get_str("BASE_MODEL_REVISION", DEFAULT_BASE_MODEL_REVISION),
            embedding_model=get_str("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            embedding_revision=get_str("EMBEDDING_REVISION", DEFAULT_EMBEDDING_REVISION),
            reranker_model=get_str("RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
            reranker_revision=get_str("RERANKER_REVISION", DEFAULT_RERANKER_REVISION),
            leakage_threshold=float(get_str("LEAKAGE_THRESHOLD", "0.80")),
            exclude_near_duplicates=_parse_bool(merged.get("EXCLUDE_NEAR_DUPLICATES"), True),
            retrieval=RetrievalConfig(
                dense=_parse_bool(merged.get("RETRIEVAL_DENSE"), True),
                lexical=_parse_bool(merged.get("RETRIEVAL_LEXICAL"), True),
                rerank=_parse_bool(merged.get("RETRIEVAL_RERANK"), True),
                pool=int(get_str("RETRIEVAL_POOL", "10")),
                rrf_k=int(get_str("RETRIEVAL_RRF_K", "60")),
                top_k=int(get_str("TOP_K", "3")),
                include_title=_parse_bool(merged.get("INDEX_INCLUDE_TITLE"), True),
            ),
            gate=GateConfig(
                min_score=float(get_str("MIN_SCORE", "0.30")),
                min_coverage=float(get_str("MIN_COVERAGE", "0.25")),
            ),
            lora=LoRAConfig(
                rank=int(get_str("LORA_RANK", "8")),
                alpha=int(get_str("LORA_ALPHA", "16")),
                dropout=float(get_str("LORA_DROPOUT", "0.05")),
                max_sequence_length=int(get_str("MAX_SEQUENCE_LENGTH", "256")),
                epochs=int(get_str("TRAIN_EPOCHS", "8")),
                learning_rate=float(get_str("LEARNING_RATE", "0.0002")),
                random_seed=int(get_str("RANDOM_SEED", "42")),
                max_new_tokens=int(get_str("MAX_NEW_TOKENS", "80")),
            ),
            judge=JudgeConfig(
                provider=get_str("LLM_PROVIDER", ""),
                base_url=get_str("LLM_BASE_URL", ""),
                api_key=SecretStr(get_str("LLM_API_KEY", "")),
                model=get_str("LLM_MODEL", ""),
                timeout_s=float(get_str("LLM_TIMEOUT_S", "60")),
                max_tokens=int(get_str("LLM_MAX_TOKENS", "1024")),
            ),
        )
    except (ValidationError, ValueError) as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc
