"""Unit tests for deterministic Markdown/text parsing and offer_id generation."""

from __future__ import annotations

from career_ops.models import OfferInput
from career_ops.parser import normalize_text, parse_offer


def test_parse_offer_with_frontmatter_and_deterministic_id() -> None:
    raw = """---
title: Junior Data Analyst
company: Laboratorios Almirall
location: Madrid
modality: Híbrido
url: https://example.invalid/jobs/1
---

# Junior Data Analyst — Laboratorios Almirall
Buscamos analista de datos con SQL y Python.
"""
    offer_a = parse_offer(OfferInput(raw_text=raw, source_name="a.md"))
    offer_b = parse_offer(OfferInput(raw_text=raw + "\n", source_name="b.md"))

    assert offer_a.title == "Junior Data Analyst"
    assert offer_a.company == "Laboratorios Almirall"
    assert offer_a.location == "Madrid"
    assert offer_a.modality == "Híbrido"
    assert offer_a.url == "https://example.invalid/jobs/1"
    assert offer_a.offer_id == offer_b.offer_id
    assert offer_a.offer_id.startswith("laboratorios-almirall-junior-data")


def test_parse_offer_with_inline_fields_and_heading_fallback() -> None:
    raw = """# Risk Audit Analyst — Banco Mediolanum

Ubicación: Madrid
Modalidad: Híbrido (3 días remoto)
Enlace: https://example.invalid/risk

Experiencia 0-2 años en Business Risk y SQL.
"""
    offer = parse_offer(OfferInput(raw_text=raw, source_name="inline.md"))

    assert offer.title == "Risk Audit Analyst"
    assert offer.company == "Banco Mediolanum"
    assert offer.location == "Madrid"
    assert "Híbrido" in offer.modality
    assert offer.url == "https://example.invalid/risk"


def test_normalize_text_strips_accents_and_lowercases() -> None:
    assert normalize_text("  Auditoría   de   Riesgos — Híbrido  ") == "auditoria de riesgos — hibrido"
