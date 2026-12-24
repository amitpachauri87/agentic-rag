"""Load PDF, DOCX and plain-text files into Document objects."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".rst"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


class UnsupportedFileType(ValueError):
    pass


def load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(text=text, metadata={"source": str(path), "page": i}))
    return docs


def load_docx(path: Path) -> list[Document]:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    return [Document(text=text, metadata={"source": str(path)})] if text else []


def load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [Document(text=text, metadata={"source": str(path)})] if text else []


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in TEXT_EXTENSIONS:
        return load_text(path)
    raise UnsupportedFileType(f"Unsupported file type: {path.name}")


def iter_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """Expand files and directories (recursively) into supported file paths."""
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    yield child
        elif p.is_file():
            yield p
        else:
            raise FileNotFoundError(p)
