import pytest

from agentic_rag.loaders import UnsupportedFileType, iter_files, load_file


def test_load_txt(sample_dir):
    docs = load_file(sample_dir / "notes.txt")
    assert len(docs) == 1
    assert "Lutz" in docs[0].text
    assert docs[0].metadata["source"].endswith("notes.txt")


def test_load_docx(sample_dir):
    docs = load_file(sample_dir / "falcon.docx")
    assert "Project Falcon" in docs[0].text
    assert "2 million" in docs[0].text


def test_load_pdf_has_page_metadata(sample_dir):
    docs = load_file(sample_dir / "policy.pdf")
    assert docs and "25 vacation days" in docs[0].text
    assert docs[0].metadata["page"] == 1


def test_unsupported_type(sample_dir):
    with pytest.raises(UnsupportedFileType):
        load_file(sample_dir / "ignored.xyz")


def test_iter_files_filters_unsupported(sample_dir):
    names = {p.name for p in iter_files([sample_dir])}
    assert names == {"notes.txt", "falcon.docx", "policy.pdf"}


def test_iter_files_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(iter_files([tmp_path / "nope"]))
