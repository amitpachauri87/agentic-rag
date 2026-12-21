from agentic_rag.ingest import ingest_paths
from agentic_rag.loaders import Document
from agentic_rag.retriever import BM25Store, tokenize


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
    assert [h.document.metadata["source"] for h in hits] == ["a"]  # BM25 returns only matches
    hits = store.search("cats launch", k=2)
    assert len(hits) == 2 and hits[0].score >= hits[1].score


def test_persistence_roundtrip(tmp_path):
    s1 = BM25Store(tmp_path / "idx")
    s1.add([Document("persistent knowledge about otters", {"source": "o"})])
    s1.save()
    s2 = BM25Store(tmp_path / "idx")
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


def test_reingest_replaces_instead_of_duplicating(store, sample_dir):
    ingest_paths(store, [sample_dir / "notes.txt", sample_dir / "falcon.docx"], 200, 20)
    before = len(store)
    ingest_paths(store, [sample_dir / "notes.txt"], 200, 20)
    assert len(store) == before
    hits = store.search("capital of Zubrowka", k=before)
    assert len({(h.document.text, h.document.metadata["source"]) for h in hits}) == len(hits)
    assert (
        store.search("Project Falcon budget", k=1)[0]
        .document.metadata["source"]
        .endswith("falcon.docx")
    )


def test_remove_source(store):
    store.add([Document("alpha", {"source": "a"}), Document("beta", {"source": "b"})])
    assert store.remove_source("a") == 1
    assert [d.metadata["source"] for d in store.docs] == ["b"]
    assert store.search("beta", k=5)[0].document.metadata["source"] == "b"
    assert store.remove_source("missing") == 0


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("How many vacation days are there?") == ["many", "vacation", "day"]
    assert tokenize("Launched launching launch") == ["launch", "launch", "launch"]


def test_no_match_returns_empty(store):
    store.add([Document("cats purr", {"source": "a"})])
    assert store.search("quantum chromodynamics") == []
    assert store.search("the of and") == []  # only stopwords


def test_rare_terms_outrank_common_ones(store):
    store.add(
        [
            Document("report report report summary", {"source": "common"}),
            Document("report on the zeppelin incident", {"source": "rare"}),
            Document("report about budgets", {"source": "other"}),
        ]
    )
    assert store.search("zeppelin report", k=1)[0].document.metadata["source"] == "rare"
