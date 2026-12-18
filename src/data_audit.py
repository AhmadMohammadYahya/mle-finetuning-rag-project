"""3-Layer Data Contract Validation and Train/Eval Leakage Audit.

Enforces before training:
1. Every KB document has a valid ID, title, and body.
2. Every SFT training example has a unique ID, required fields, and valid KB reference IDs.
3. Every held-out evaluation case has a unique ID, consistent abstention contract, and
   valid KB expected sources.
4. No exact OR semantic near-duplicate leakage exists between training and evaluation
   questions (cosine similarity >= threshold). When `exclude_near_duplicates=True`,
   flagged training rows are filtered out at load time without modifying `data/`.
"""

import json
import re
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from src.embeddings import Embedder
from src.exceptions import DataContractError
from src.ingestion import load_documents
from src.models import (
    DataAuditReport,
    Document,
    EvalCase,
    LeakageMatch,
    TrainingExample,
)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_question(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for exact-match checks."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def load_training_examples(path: Path) -> list[TrainingExample]:
    """Load and validate JSONL supervised fine-tuning examples."""
    if not path.is_file():
        raise DataContractError(f"Training file not found: {path}")

    examples: list[TrainingExample] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            example = TrainingExample.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DataContractError(f"{path.name} line {line_no}: {exc}") from exc

        if example.id in seen_ids:
            raise DataContractError(f"Duplicate training example id: {example.id}")
        seen_ids.add(example.id)
        examples.append(example)

    if not examples:
        raise DataContractError(f"Training file is empty: {path}")
    return examples


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load and validate held-out evaluation cases from JSON."""
    if not path.is_file():
        raise DataContractError(f"Evaluation file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataContractError(f"{path.name}: invalid JSON: {exc}") from exc

    if not isinstance(raw, list) or not raw:
        raise DataContractError(f"{path.name}: expected a non-empty JSON list")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw):
        try:
            case = EvalCase.model_validate(item)
        except ValidationError as exc:
            raise DataContractError(f"{path.name} item {idx}: {exc}") from exc

        if case.id in seen_ids:
            raise DataContractError(f"Duplicate evaluation case id: {case.id}")
        seen_ids.add(case.id)
        cases.append(case)

    return cases


def detect_leakage(
    train_examples: list[TrainingExample],
    eval_cases: list[EvalCase],
    embedder: Embedder | None = None,
    threshold: float = 0.80,
) -> list[LeakageMatch]:
    """Find exact normalized matches and (when an embedder is provided) semantic near-duplicates.

    Because embeddings are L2-normalized, matrix multiplication `T @ E.T` yields the full
    cosine similarity matrix between every training question and every held-out eval question.
    """
    matches: list[LeakageMatch] = []
    exact_pairs: set[tuple[str, str]] = set()

    norm_eval = [(c, normalize_question(c.question)) for c in eval_cases]
    for ex in train_examples:
        nq = normalize_question(ex.question)
        for case, neq in norm_eval:
            if nq == neq:
                exact_pairs.add((ex.id, case.id))
                matches.append(
                    LeakageMatch(
                        train_id=ex.id,
                        eval_id=case.id,
                        train_question=ex.question,
                        eval_question=case.question,
                        similarity=1.0,
                        match_type="exact",
                    )
                )

    if embedder is not None and train_examples and eval_cases:
        train_vecs = embedder.embed([ex.question for ex in train_examples])
        eval_vecs = embedder.embed([c.question for c in eval_cases])
        sim_matrix = np.matmul(train_vecs, eval_vecs.T)

        for i, ex in enumerate(train_examples):
            for j, case in enumerate(eval_cases):
                if (ex.id, case.id) in exact_pairs:
                    continue
                sim = float(sim_matrix[i, j])
                if sim >= threshold:
                    matches.append(
                        LeakageMatch(
                            train_id=ex.id,
                            eval_id=case.id,
                            train_question=ex.question,
                            eval_question=case.question,
                            similarity=round(sim, 4),
                            match_type="semantic",
                        )
                    )

    matches.sort(key=lambda m: (-m.similarity, m.train_id, m.eval_id))
    return matches


def audit_data_layers(
    knowledge_base_dir: Path,
    training_file: Path,
    evaluation_file: Path,
    embedder: Embedder | None = None,
    leakage_threshold: float = 0.80,
    exclude_near_duplicates: bool = True,
    manual_exclusions: tuple[str, ...] = (),
    extra_training_files: tuple[Path, ...] = (),
) -> tuple[list[Document], list[TrainingExample], list[EvalCase], DataAuditReport]:
    """Validate all three data layers, audit train/eval leakage, and filter if enabled."""
    documents = load_documents(knowledge_base_dir)
    valid_doc_ids = {doc.document_id for doc in documents}

    raw_train = load_training_examples(training_file)
    seen_train_ids = {ex.id for ex in raw_train}
    for extra_path in extra_training_files:
        if extra_path.is_file():
            for ex in load_training_examples(extra_path):
                if ex.id in seen_train_ids:
                    raise DataContractError(f"Duplicate training example id across files: {ex.id}")
                seen_train_ids.add(ex.id)
                raw_train.append(ex)
    eval_cases = load_eval_cases(evaluation_file)

    # Cross-layer referential integrity checks
    for ex in raw_train:
        unknown = [ref for ref in ex.reference_ids if ref not in valid_doc_ids]
        if unknown:
            raise DataContractError(
                f"Training example '{ex.id}' cites unknown KB source(s): {unknown}"
            )

    for case in eval_cases:
        unknown = [src for src in case.expected_sources if src not in valid_doc_ids]
        if unknown:
            raise DataContractError(
                f"Eval case '{case.id}' expects unknown KB source(s): {unknown}"
            )

    # Check ID namespace collisions between train and eval
    overlap_ids = {ex.id for ex in raw_train} & {c.id for c in eval_cases}
    if overlap_ids:
        raise DataContractError(f"IDs shared between train and eval: {sorted(overlap_ids)}")

    matches = detect_leakage(
        raw_train,
        eval_cases,
        embedder=embedder,
        threshold=leakage_threshold,
    )

    train_id_set = {ex.id for ex in raw_train}
    auto_excluded = tuple(sorted({m.train_id for m in matches}))
    manual_excluded = tuple(sorted(eid for eid in manual_exclusions if eid in train_id_set))
    combined_excluded = tuple(sorted(set(auto_excluded) | set(manual_excluded)))

    if exclude_near_duplicates and combined_excluded:
        excluded_set = set(combined_excluded)
        clean_train = [ex for ex in raw_train if ex.id not in excluded_set]
    else:
        clean_train = list(raw_train)

    n_unsupported = sum(1 for c in eval_cases if c.should_abstain)
    n_supported = len(eval_cases) - n_unsupported

    report = DataAuditReport(
        n_documents=len(documents),
        document_ids=tuple(d.document_id for d in documents),
        n_train_raw=len(raw_train),
        n_train_clean=len(clean_train),
        n_eval_cases=len(eval_cases),
        n_supported=n_supported,
        n_unsupported=n_unsupported,
        leakage_threshold=leakage_threshold,
        leakage_matches=tuple(matches),
        auto_excluded_train_ids=auto_excluded if exclude_near_duplicates else (),
        manual_excluded_train_ids=manual_excluded if exclude_near_duplicates else (),
        excluded_train_ids=combined_excluded if exclude_near_duplicates else (),
        filter_applied=exclude_near_duplicates,
        passed=True,
    )
    return documents, clean_train, eval_cases, report
