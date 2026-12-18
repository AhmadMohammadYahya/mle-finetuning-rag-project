"""Knowledge-base document ingestion.

Reads approved Markdown policy files from disk, extracts each file's `# Title`,
and returns immutable `Document` records in deterministic filename order.
"""

from pathlib import Path

from pydantic import ValidationError

from src.exceptions import DataContractError
from src.models import Document


def load_documents(knowledge_base_dir: Path) -> list[Document]:
    """Load and validate all Markdown policy files in `knowledge_base_dir`."""
    if not knowledge_base_dir.is_dir():
        raise DataContractError(f"Knowledge base directory not found: {knowledge_base_dir}")

    md_files = sorted(knowledge_base_dir.glob("*.md"))
    if not md_files:
        raise DataContractError(f"No Markdown files found in: {knowledge_base_dir}")

    documents: list[Document] = []
    seen_ids: set[str] = set()

    for path in md_files:
        raw_text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        lines = raw_text.split("\n")
        if not lines or not lines[0].startswith("# "):
            raise DataContractError(f"{path.name}: first line must be a `# Title` heading")

        title = lines[0][2:].strip()
        body_start = len(lines[0]) + (1 if len(lines) > 1 else 0)
        doc_id = path.stem

        if doc_id in seen_ids:
            raise DataContractError(f"Duplicate document_id: {doc_id}")
        seen_ids.add(doc_id)

        try:
            documents.append(
                Document(
                    document_id=doc_id,
                    title=title,
                    text=raw_text,
                    body_start=body_start,
                )
            )
        except ValidationError as exc:
            raise DataContractError(f"{path.name}: invalid document contract: {exc}") from exc

    return documents
