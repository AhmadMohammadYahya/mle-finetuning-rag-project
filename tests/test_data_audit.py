"""Unit tests for Phase 1: 3-layer data contracts and train/eval leakage audit."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.data_audit import audit_data_layers, detect_leakage, normalize_question
from src.exceptions import DataContractError
from src.models import EvalCase, TrainingExample


class _TokenBagEmbedder:
    """Fast stateless fake embedder for offline unit tests (L2-normalized hashed bag-of-words)."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in normalize_question(text).split():
                bucket = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(tok)) % self._dim
                mat[i, bucket] += 1.0
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat


def _write_fixture_layers(tmp_path: Path) -> tuple[Path, Path, Path]:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "refunds.md").write_text("# Refunds\n\nRefunds within 30 days.\n", encoding="utf-8")
    (kb / "shipping.md").write_text("# Shipping\n\nStandard shipping takes 3-5 days.\n", encoding="utf-8")

    train = tmp_path / "train.jsonl"
    train_rows = [
        {
            "id": "train-1",
            "reference_ids": ["shipping"],
            "context": "[shipping] Standard shipping takes 3-5 days.",
            "question": "How long does standard shipping take?",
            "answer": "Standard shipping takes 3-5 days. [shipping]",
        },
        {
            "id": "train-2",
            "reference_ids": ["refunds"],
            "context": "[refunds] Refunds within 30 days.",
            "question": "Can I get a refund after 10 days?",
            "answer": "Yes, within 30 days. [refunds]",
        },
    ]
    train.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    eval_path = tmp_path / "cases.json"
    eval_rows = [
        {
            "id": "eval-1",
            "question": "How long does standard shipping take?",
            "expected_sources": ["shipping"],
            "required_terms": ["3-5 days"],
            "forbidden_terms": [],
            "should_abstain": False,
        },
        {
            "id": "eval-2",
            "question": "Where is the cafeteria?",
            "expected_sources": [],
            "required_terms": [],
            "forbidden_terms": [],
            "should_abstain": True,
        },
    ]
    eval_path.write_text(json.dumps(eval_rows), encoding="utf-8")
    return kb, train, eval_path


def test_audit_passes_and_filters_exact_leakage(tmp_path: Path) -> None:
    kb, train, eval_path = _write_fixture_layers(tmp_path)
    docs, clean_train, cases, report = audit_data_layers(
        kb, train, eval_path, embedder=_TokenBagEmbedder(), leakage_threshold=0.80
    )
    assert len(docs) == 2
    assert len(cases) == 2
    assert report.n_train_raw == 2
    assert report.n_train_clean == 1
    assert report.excluded_train_ids == ("train-1",)
    assert [ex.id for ex in clean_train] == ["train-2"]
    assert report.leakage_matches[0].match_type == "exact"

    _, clean_with_manual, _, report_manual = audit_data_layers(
        kb,
        train,
        eval_path,
        embedder=_TokenBagEmbedder(),
        leakage_threshold=0.80,
        manual_exclusions=("train-2",),
    )
    assert clean_with_manual == []
    assert report_manual.excluded_train_ids == ("train-1", "train-2")


def test_audit_rejects_unknown_kb_reference_in_training(tmp_path: Path) -> None:
    kb, train, eval_path = _write_fixture_layers(tmp_path)
    bad_row = {
        "id": "train-bad",
        "reference_ids": ["nonexistent-policy"],
        "context": "ctx",
        "question": "q?",
        "answer": "a.",
    }
    train.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(DataContractError, match="unknown KB source"):
        audit_data_layers(kb, train, eval_path)


def test_audit_rejects_unsupported_case_with_expected_sources(tmp_path: Path) -> None:
    kb, train, eval_path = _write_fixture_layers(tmp_path)
    bad_eval = [
        {
            "id": "eval-bad",
            "question": "Unsupported?",
            "expected_sources": ["refunds"],
            "required_terms": [],
            "forbidden_terms": [],
            "should_abstain": True,
        }
    ]
    eval_path.write_text(json.dumps(bad_eval), encoding="utf-8")
    with pytest.raises(DataContractError, match="should_abstain=True"):
        audit_data_layers(kb, train, eval_path)


def test_semantic_leakage_detects_paraphrase() -> None:
    train = [
        TrainingExample(
            id="t1",
            reference_ids=("shipping",),
            context="ctx",
            question="How long does standard shipping normally take?",
            answer="3-5 days. [shipping]",
        )
    ]
    eval_cases = [
        EvalCase(
            id="e1",
            question="How long does standard shipping take?",
            expected_sources=("shipping",),
            should_abstain=False,
        )
    ]
    matches = detect_leakage(train, eval_cases, embedder=_TokenBagEmbedder(), threshold=0.80)
    assert len(matches) == 1
    assert matches[0].match_type == "semantic"
    assert matches[0].similarity >= 0.80


def test_real_project_data_passes_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    docs, clean_train, cases, report = audit_data_layers(
        root / "data/knowledge_base",
        root / "data/training/instruction_examples.jsonl",
        root / "data/evaluation/cases.json",
        embedder=None,
    )
    assert report.passed
    assert report.n_documents == 6
    assert report.n_train_raw == 16
    assert report.n_eval_cases == 14
    assert report.n_supported == 10
    assert report.n_unsupported == 4
