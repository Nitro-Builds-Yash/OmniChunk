"""Offline token counting."""

from __future__ import annotations


def test_approx_encoder_is_lossless_and_counts():
    from cleave.models import _ApproxEncoder

    enc = _ApproxEncoder()
    text = "  Revenue grew 12%\nin Q3 ,  say  analysts. "
    toks = enc.encode(text)
    assert enc.decode(toks) == text
    assert len(toks) >= 6


def test_encoder_falls_back_when_tiktoken_cannot_load(monkeypatch):
    import sys
    import types

    from cleave import models

    broken = types.ModuleType("tiktoken")

    def boom(_name):
        raise OSError("network blocked")

    broken.get_encoding = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", broken)
    models._encoder.cache_clear()
    models._count_cached.cache_clear()
    try:
        assert models.count_tokens("one two three") == 3
    finally:
        models._encoder.cache_clear()
        models._count_cached.cache_clear()
