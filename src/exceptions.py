"""Domain exceptions for the hybrid RAG + LoRA assistant.

Keeping failures typed lets the CLI, pipeline, and tests distinguish a broken
data contract from a configuration typo or a live judge outage.
"""


class HybridProjectError(Exception):
    """Base exception for all project-specific errors."""


class ConfigurationError(HybridProjectError):
    """Invalid or incomplete runtime configuration."""


class DataContractError(HybridProjectError):
    """Violated schema, missing source ID, or duplicate ID in supplied data."""


class RetrievalError(HybridProjectError):
    """Failure while building or querying the retrieval index."""


class TrainingError(HybridProjectError):
    """Failure during LoRA training or adapter loading."""


class JudgeError(HybridProjectError):
    """Failure calling or validating the optional LLM-as-a-Judge endpoint."""
