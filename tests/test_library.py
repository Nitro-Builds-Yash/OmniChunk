"""The Python API, the CLI and the retrieval benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("no_models")


def test_library_chunk_file(fixtures):
    from cleave import chunk_file_detailed

    res = chunk_file_detailed(fixtures / "sales_q3.csv")
    assert res.units
    assert res.profile.get("route") == "tabular"
    assert all("order_id" in u.content for u in res.units if "SO-" in u.content)


def test_cli_chunk_writes_jsonl(fixtures, tmp_path):
    from cleave.cli import main

    out = tmp_path / "u.jsonl"
    assert main(["chunk", str(fixtures / "flat_essay.md"), "-o", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows
    assert rows[0]["source_file"].endswith("flat_essay.md")


def test_cli_serve_refuses_public_bind_without_key():
    from cleave.cli import main

    assert main(["serve", "--host", "0.0.0.0"]) == 2  # noqa: S104


def test_retrieval_benchmark_cleave_beats_fixed(fixtures, tmp_path):
    from cleave.evaluation.retrieval import run

    qa = Path(__file__).resolve().parent.parent / "benchmarks" / "qa_fixtures.jsonl"
    report = run(qa, fixtures, dense=False)
    o = report["overall"]
    assert o["cleave"]["recall@3"] >= o["fixed"]["recall@3"]
    assert o["cleave"]["recall@3"] >= 0.9
