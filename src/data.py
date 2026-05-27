from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class Document:
    path: Path
    label: str
    text: str


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    raise ValueError(f"Unsupported file type: {suffix}")


def iter_documents(root: Path) -> Iterator[Document]:
    if not root.is_dir():
        raise NotADirectoryError(f"Data root does not exist: {root}")

    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if not class_dirs:
        raise RuntimeError(
            f"No class subdirectories found in {root}. "
            "Expected one folder per class containing documents."
        )

    for class_dir in class_dirs:
        label = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                text = extract_text(file_path)
            except Exception as error:
                logger.warning("Skipping %s: extraction failed (%s)", file_path, error)
                continue
            if not text.strip():
                logger.warning("Skipping %s: no extractable text", file_path)
                continue
            yield Document(path=file_path, label=label, text=text)


def load_dataset(root: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for document in iter_documents(root):
        texts.append(document.text)
        labels.append(document.label)

    if not texts:
        raise RuntimeError(f"No usable documents found in {root}")

    class_counts = {label: labels.count(label) for label in sorted(set(labels))}
    logger.info(
        "Loaded %d documents across %d classes: %s",
        len(texts),
        len(class_counts),
        class_counts,
    )
    return texts, labels
