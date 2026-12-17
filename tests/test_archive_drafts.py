"""Unit tests for immutable frozen archive and interview prep draft sheets."""

from __future__ import annotations

from pathlib import Path

from career_ops.archive import archive_offer
from career_ops.drafts import write_draft
from career_ops.models import CandidateProfile, OfferInput
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer


def test_archive_is_immutable_on_rerun(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archive"
    original_raw = """---
title: Junior Data Analyst
company: Novartis
location: Madrid
---
Versión ORIGINAL de la oferta para preparar entrevista.
"""
    modified_raw = """---
title: Junior Data Analyst
company: Novartis
location: Madrid
---
Versión MODIFICADA que NO debe sobrescribir la copia congelada.
"""
    offer_v1 = parse_offer(OfferInput(raw_text=original_raw, source_name="v1.md"))
    offer_v2 = parse_offer(OfferInput(raw_text=modified_raw, source_name="v2.md"))
    assert offer_v1.offer_id == offer_v2.offer_id

    path_1, created_1 = archive_offer(offer_v1, archive_dir)
    path_2, created_2 = archive_offer(offer_v2, archive_dir)

    assert created_1 is True
    assert created_2 is False
    assert path_1 == path_2
    content = path_1.read_text(encoding="utf-8")
    assert "Versión ORIGINAL" in content
    assert "Versión MODIFICADA" not in content


def test_draft_contains_breakdown_cv_block_and_archive_link(
    tmp_path: Path, sample_profile: CandidateProfile
) -> None:
    raw = """---
title: Junior Data & BI Analyst
company: Pfizer
location: Madrid
modality: Híbrido
url: https://example.invalid/pfizer
---
0-2 años en Madrid híbrido. Requisitos: SQL, Python, Power BI, Excel y Airflow.
"""
    offer = parse_offer(OfferInput(raw_text=raw, source_name="pfizer.md"))
    result = score_offer(offer, sample_profile)
    archive_path, _ = archive_offer(offer, tmp_path / "archive")
    result.archive_path = archive_path

    draft_path = write_draft(result, tmp_path / "drafts")
    text = draft_path.read_text(encoding="utf-8")

    assert offer.offer_id in text
    assert str(archive_path) in text
    assert "## 1. Desglose de puntuación" in text
    assert "## 4. Bloque de adaptación de CV" in text
    assert "## 5. Plantilla de preparación de entrevista" in text
    assert "Airflow" in text
