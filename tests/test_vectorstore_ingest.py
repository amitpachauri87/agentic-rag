from agentic_rag.ingest import ingest_paths
from agentic_rag.loaders import Document
from agentic_rag.vectorstore import FaissStore


def test_empty_store_search(store):
    assert store.search("anything") == []


def test_add_and_search_ranks_relevant_first(store):
    store.add(
        [
            Document("cats purr and chase mice", {"source": "a"}),
            Document("rockets launch into orbit", {"source": "b"}),
        ]
    )
    hits = store.search("why do cats purr", k=2)
    assert hits[0].document.metadata["source"] == "a"
    assert hits[0].score >= hits[1].score


def test_persistence_roundtrip(tmp_path, embedder):
    s1 = FaissStore(embedder, tmp_path / "idx")
    s1.add([Document("persistent knowledge about otters", {"source": "o"})])
    s1.save()
    s2 = FaissStore(embedder, tmp_path / "idx")
    assert len(s2) == 1
    assert s2.search("otters")[0].document.metadata["source"] == "o"


def test_reset(store):
    store.add([Document("x", {"source": "x"})])
    store.save()
    store.reset()
    assert len(store) == 0 and store.search("x") == []


def test_ingest_directory(store, sample_dir):
    report = ingest_paths(store, [sample_dir], chunk_size=200, chunk_overlap=20)
    assert len(report.files) == 3
    assert report.chunks == len(store) >= 3
    top = store.search("how many vacation days do employees get", k=1)[0]
    assert top.document.metadata["source"].endswith("policy.pdf")


def test_ingest_reports_bad_files(store, tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf")
    report = ingest_paths(store, [bad])
    assert str(bad) in report.skipped
    assert report.chunks == 0
