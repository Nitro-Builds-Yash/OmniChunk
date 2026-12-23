"""Hybrid search: ranking, linked chunks and previews."""

from __future__ import annotations

import pytest

from cleave.web import search as search_mod

pytestmark = pytest.mark.usefixtures("no_models")

UNITS = [
    {
        "id": "schema",
        "content": "Schema: order_id, revenue_usd, region",
        "embed_text": "sales.csv schema card: order_id text, revenue_usd number",
        "relationships": [{"type": "schema_of", "target_id": "rows1"}],
        "context": {"heading_path": ["sales.csv"]},
    },
    {
        "id": "rows1",
        "content": "| order_id | revenue_usd |\n| SO-10042 | 991.5 |",
        "embed_text": "| order_id | revenue_usd |\n| SO-10042 | 991.5 |",
        "relationships": [
            {"type": "has_schema", "target_id": "schema"},
            {"type": "next", "target_id": "rows2"},
        ],
        "context": {"heading_path": ["sales.csv"]},
    },
    {
        "id": "rows2",
        "content": "| order_id | revenue_usd |\n| SO-10077 | 12.0 |",
        "embed_text": "| order_id | revenue_usd |\n| SO-10077 | 12.0 |",
        "relationships": [],
        "context": {"heading_path": ["sales.csv"]},
    },
]


def test_bm25_finds_exact_identifiers_without_any_embedding_model(tmp_data_dir, write_units):
    write_units("j1", UNITS)
    hits = search_mod.search_jobs(["j1"], "revenue for SO-10042")
    assert hits[0].unit["id"] == "rows1"
    assert "bm25" in hits[0].signals


def test_hits_carry_graph_context_but_not_reading_order(tmp_data_dir, write_units):
    write_units("j1", UNITS)
    top = search_mod.search_jobs(["j1"], "SO-10042")[0]
    related = {r["id"]: r["_relation"] for r in top.related}
    assert related == {"schema": "has_schema"}  # `next` is not followed


def test_search_spans_jobs_and_api_returns_json(client, tmp_data_dir, write_units):
    write_units("j1", UNITS[:2])
    write_units("j2", [{**UNITS[2], "relationships": []}])
    r = client.get("/api/search", params={"q": "SO-10077"})
    assert r.status_code == 200
    body = r.json()
    assert body["hits"][0]["job_id"] == "j2"
    assert client.get("/api/search", params={"q": "x", "jobs": "nope"}).status_code == 404


def test_query_page_works_without_embeddings(client, tmp_data_dir, write_units):
    write_units("j1", UNITS)
    r = client.post("/jobs/j1/query", data={"q": "SO-10042"})
    assert r.status_code == 200
    assert "rows1" in r.text


def test_tokenize_keeps_codes_whole_and_split():
    toks = search_mod.tokenize("Order SO-10042 in §3.2.1")
    assert {"so-10042", "so", "10042", "3.2.1"} <= set(toks)


def test_search_preview_shows_the_matching_row_not_the_first_rows():
    rows = "\n".join(f"| SO-{i} | {i} |" for i in range(100, 140))
    unit = {
        "content": f"| order_id | units |\n|---|---|\n{rows}",
        "metadata": {"element_kind": "row_group"},
    }
    pv = search_mod.preview(unit, "SO-139")
    assert pv["header"] == ["order_id", "units"]
    assert ["SO-139", "139"] in pv["rows"]
    assert search_mod.preview(unit, "139")["rows"] == [["SO-139", "139"]]  # no filler rows
    assert pv["total"] == 40


def test_search_preview_centres_prose_on_the_match():
    unit = {"content": "filler words " * 80 + "the binding constraint is preparation."}
    assert "binding constraint" in search_mod.preview(unit, "binding constraint")["text"]
