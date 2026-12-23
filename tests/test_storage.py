"""Tests for storage layer connectors and fallbacks."""

from cleave.graph import ContextGraph
from cleave.models import (
    ChunkingDecision,
    ContentElement,
    Context,
    KnowledgeUnit,
    Modality,
    Provenance,
)
from cleave.storage.graph_db import GraphDB
from cleave.storage.object_store import ObjectStore
from cleave.storage.vector_db import VectorDB


def test_object_store_fallback(tmp_path):
    store = ObjectStore(endpoint_url="http://127.0.0.1:9999")
    store.local_root = tmp_path

    key = "test/sample.txt"
    payload = b"Hello, Cleave Storage!"

    uri = store.put_object(key, payload)
    assert uri.startswith("file://")

    retrieved = store.get_object(uri)
    assert retrieved == payload


def test_graph_db_offline_fallback():
    db = GraphDB(http_url="http://127.0.0.1:9999")
    assert db.is_available() is False

    elements = [
        ContentElement(id="e1", kind="heading", text="Chapter 1"),
        ContentElement(id="e2", kind="paragraph", text="Intro", parent_id="e1"),
    ]
    graph = ContextGraph(elements)
    stats = db.save_graph(graph, job_id="job_test_01")
    assert stats["nodes_synced"] == 2
    assert stats["neo4j_synced"] is False


def test_vector_db_offline_fallback():
    vdb = VectorDB(endpoint_url="http://127.0.0.1:9999")
    assert vdb.is_available() is False

    unit = KnowledgeUnit(
        id="ku_0001",
        content="Test vector chunk",
        modality=Modality.DOCUMENT,
        context=Context(document_title="Title"),
        provenance=Provenance(source_uri="test.pdf"),
        decision=ChunkingDecision(strategy="structural", reason="test chunk"),
    )
    inserted = vdb.insert_units([unit])
    assert inserted == 0


def test_vector_ids_are_stable_and_differ_between_jobs(monkeypatch):
    """Re-indexing a job must overwrite its points, not add new ones."""
    sent = []

    class FakeClient:
        def put(self, url, json, timeout):
            sent.append([p["id"] for p in json["points"]])
            return type("R", (), {"status_code": 200})()

    monkeypatch.setattr("cleave.storage.vector_db.client", FakeClient)
    db = VectorDB()
    monkeypatch.setattr(db, "is_available", lambda: True)
    monkeypatch.setattr(db, "_ensure_collection", lambda dim: None)

    def unit(source):
        return KnowledgeUnit(
            id="f0_ku_0000",
            content="text",
            modality=Modality.DOCUMENT,
            context=Context(document_title="t"),
            provenance=Provenance(source_uri=source),
            decision=ChunkingDecision(strategy="structural", reason="test"),
            token_count=1,
        )

    for source in ("a.pdf", "a.pdf", "b.pdf"):
        assert db.insert_units([unit(source)], embeddings=[[0.1, 0.2]]) == 1
    assert sent[0] == sent[1]
    assert sent[0] != sent[2]
