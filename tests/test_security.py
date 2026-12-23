"""API key, rate limit, cross-site requests, headers and escaping."""

from __future__ import annotations

import base64

from cleave import config
from cleave.web import jobs as jobs_mod
from cleave.web import security as security_mod


def test_no_key_configured_keeps_local_access_open(client):
    assert client.get("/api/usage").status_code == 200


def test_api_key_is_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("CLEAVE_API_KEY", "s3cret")
    config.reload()
    assert client.get("/api/usage").status_code == 401
    assert client.get("/api/usage", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/usage", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/api/usage", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    basic = base64.b64encode(b"anyone:s3cret").decode()
    assert client.get("/", headers={"Authorization": f"Basic {basic}"}).status_code == 200
    r = client.get("/")
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Basic")


def test_health_and_static_stay_public(client, monkeypatch):
    monkeypatch.setenv("CLEAVE_API_KEY", "s3cret")
    config.reload()
    assert client.get("/health/live").status_code == 200
    assert client.get("/static/favicon.svg").status_code == 200


def test_job_submissions_are_rate_limited(client, monkeypatch, fixtures):
    monkeypatch.setenv("CLEAVE_RATE_LIMIT_PER_MIN", "2")
    config.reload()
    security_mod.submissions.clear()
    monkeypatch.setattr(jobs_mod, "submit", lambda *a, **k: None)
    data = (fixtures / "flat_essay.md").read_bytes()
    codes = [
        client.post(
            "/api/jobs",
            files={"files": ("a.md", data, "text/markdown")},
            follow_redirects=False,
        ).status_code
        for _ in range(3)
    ]
    assert codes == [303, 303, 429]


def test_cross_site_posts_are_refused(client, tmp_data_dir, monkeypatch, fixtures):
    monkeypatch.setattr(jobs_mod, "submit", lambda *a, **k: None)
    data = (fixtures / "flat_essay.md").read_bytes()

    def post(headers):
        return client.post(
            "/api/jobs",
            files={"files": ("a.md", data, "text/markdown")},
            headers=headers,
            follow_redirects=False,
        ).status_code

    assert post({"Origin": "https://evil.example"}) == 403
    assert post({"Origin": "null"}) == 403
    assert post({"Sec-Fetch-Site": "cross-site"}) == 403
    assert post({"Origin": "http://testserver"}) == 303  # the UI itself
    assert post({}) == 303  # curl / scripts send no Origin


def test_security_headers_and_csp(client):
    r = client.get("/")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    csp = r.headers["content-security-policy"]
    assert "script-src 'self';" in csp
    assert "frame-ancestors 'none'" in csp
    assert "https://" not in csp  # nothing is loaded from another origin
    assert "content-security-policy" not in client.get("/docs").headers


def test_pages_load_no_third_party_scripts(client):
    html = client.get("/").text
    assert "cdn.tailwindcss.com" not in html
    assert "fonts.googleapis.com" not in html
    assert '<link rel="stylesheet" href="/static/css/tailwind.css">' in html
    assert client.get("/static/css/tailwind.css").status_code == 200


def test_document_content_is_escaped_not_executed(client, tmp_data_dir, write_units):
    evil = '<script>alert(1)</script><img src=x onerror="alert(2)">'
    write_units(
        "jx",
        [
            {
                "id": "u1",
                "content": f"quarterly report {evil}",
                "embed_text": f"quarterly report {evil}",
                "relationships": [],
                "context": {"heading_path": [evil]},
            }
        ],
    )
    html = client.post("/jobs/jx/query", data={"q": "quarterly report"}).text
    assert "u1" in html
    assert "<script>alert(1)" not in html
    assert 'onerror="alert(2)"' not in html
    assert "&lt;script&gt;alert(1)" in html


def test_docling_only_enables_the_formats_cleave_uses():
    """JATS/USPTO XML, METS-GBS and DoclingDocument JSON carry most of
    Docling's 2026 advisories and Cleave never routes them to Docling."""
    from docling.datamodel.base_models import InputFormat

    from cleave.ingest.document import _get_converter

    allowed = set(_get_converter().allowed_formats)
    assert InputFormat.PDF in allowed
    assert InputFormat.HTML in allowed
    for risky in (InputFormat.JSON_DOCLING, InputFormat.XML_JATS, InputFormat.METS_GBS):
        assert risky not in allowed
