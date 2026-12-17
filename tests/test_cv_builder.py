"""Unit tests for verified Master CV selection, 1-page budget, ATS HTML, and PDF interface."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from career_ops.cv_builder import (
    CVPageBudget,
    build_tailored_cv,
    export_cv_to_pdf,
    render_ats_html,
)
from career_ops.models import CandidateProfile, OfferInput
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer


def _all_verified_texts(master_cv: dict) -> set[str]:
    texts: set[str] = set()
    for exp in master_cv.get("experiences", []):
        for ach in exp.get("achievements", []):
            texts.add(ach["text"].strip())
    for proj in master_cv.get("projects", []):
        for ach in proj.get("achievements", []):
            texts.add(ach["text"].strip())
    return texts


def test_cv_builder_selects_only_verified_achievements_within_budget(
    tmp_path: Path, sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Business Risk / Risk Audit Analyst
company: BBVA
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Buscamos Business Risk & Risk Audit Analyst con SQL, Python,
controles internos, KRIs, gestión de riesgos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    budget = CVPageBudget(
        max_total_bullets=5,
        max_bullets_per_experience=2,
        max_bullets_per_project=1,
        max_total_chars=1250,
    )
    built = build_tailored_cv(
        result,
        sample_master_cv,
        budget=budget,
        output_dir=tmp_path / "cv",
    )

    assert built is not None
    assert built.html_path is not None
    assert built.html_path.is_file()
    assert built.total_bullets <= budget.max_total_bullets
    assert built.total_chars <= budget.max_total_chars
    assert "Risk" in built.headline

    verified = _all_verified_texts(sample_master_cv)
    selected_texts = [
        b["text"]
        for sec in (*built.selected_experience_bullets, *built.selected_project_bullets)
        for b in sec["bullets"]
    ]
    assert len(selected_texts) == built.total_bullets
    assert all(text in verified for text in selected_texts)

    # Risk bullets must be prioritized for a Risk Audit offer
    assert any("control interno" in t.lower() or "kris" in t.lower() for t in selected_texts)

    # Verify ATS single-column A4 HTML print structure (default English headings)
    html = built.html_path.read_text(encoding="utf-8")
    assert "@page" in html
    assert "size: A4;" in html
    assert result.offer.offer_id in html
    assert '<html lang="en">' in html
    assert "<h2>Professional Summary</h2>" in html
    assert "<h2>Experience</h2>" in html
    assert "<h2>Relevant Projects</h2>" in html
    assert "<h2>Technical Skills</h2>" in html
    assert "<h2>Education</h2>" in html
    assert "<h2>Certifications & Languages</h2>" in html
    assert "<strong>Certifications:</strong>" in html
    assert "<strong>Languages:</strong>" in html


def test_cv_builder_empty_certifications_shows_languages_only(
    sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Business Risk / Risk Audit Analyst
company: BBVA
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Buscamos Business Risk & Risk Audit Analyst con SQL, Python,
controles internos, KRIs, gestión de riesgos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    cv_no_certs = deepcopy(sample_master_cv)
    cv_no_certs["certifications"] = []

    built_en = build_tailored_cv(result, cv_no_certs)
    assert built_en is not None
    assert '<html lang="en">' in built_en.html_content
    assert "<h2>Languages</h2>" in built_en.html_content
    assert "Certifications & Languages" not in built_en.html_content
    assert "Certifications:" not in built_en.html_content

    built_es = build_tailored_cv(result, cv_no_certs, language="es")
    assert built_es is not None
    assert '<html lang="es">' in built_es.html_content
    assert "<h2>Idiomas</h2>" in built_es.html_content
    assert "Certificaciones e Idiomas" not in built_es.html_content
    assert "Certificaciones:" not in built_es.html_content


def test_cv_builder_language_es_master_cv_param_and_english_fallback(
    sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Business Risk / Risk Audit Analyst
company: BBVA
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Buscamos Business Risk & Risk Audit Analyst con SQL, Python,
controles internos, KRIs, gestión de riesgos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)

    # Read "language": "es" from master_cv
    cv_es = deepcopy(sample_master_cv)
    cv_es["language"] = "es"
    built_es = build_tailored_cv(result, cv_es)
    assert built_es is not None
    html_es = built_es.html_content
    assert '<html lang="es">' in html_es
    assert "<h2>Perfil Profesional</h2>" in html_es
    assert "<h2>Experiencia</h2>" in html_es
    assert "<h2>Proyectos Relevantes</h2>" in html_es
    assert "<h2>Skills Técnicas</h2>" in html_es
    assert "<h2>Educación</h2>" in html_es
    assert "<h2>Certificaciones e Idiomas</h2>" in html_es
    assert "<strong>Certificaciones:</strong>" in html_es
    assert "<strong>Idiomas:</strong>" in html_es

    # Explicit language parameter overrides master_cv["language"]
    built_override_en = build_tailored_cv(result, cv_es, language="en")
    assert built_override_en is not None
    assert '<html lang="en">' in built_override_en.html_content
    assert "<h2>Professional Summary</h2>" in built_override_en.html_content

    # Unsupported language falls back to "en"
    cv_unknown = deepcopy(sample_master_cv)
    cv_unknown["language"] = "fr"
    built_fallback = build_tailored_cv(result, cv_unknown)
    assert built_fallback is not None
    assert '<html lang="en">' in built_fallback.html_content
    assert "<h2>Professional Summary</h2>" in built_fallback.html_content

    # Default candidate fallback text respects selected language
    minimal_en = render_ats_html(
        {},
        offer_id="test-offer",
        headline="Analyst",
        summary="Summary",
        selected_experiences=[],
        selected_projects=[],
    )
    assert "<title>CV — Candidate (test-offer)</title>" in minimal_en
    assert "<h1>Candidate</h1>" in minimal_en

    minimal_es = render_ats_html(
        {},
        offer_id="test-offer",
        headline="Analista",
        summary="Resumen",
        selected_experiences=[],
        selected_projects=[],
        language="es",
    )
    assert "<title>CV — Candidato (test-offer)</title>" in minimal_es
    assert "<h1>Candidato</h1>" in minimal_es


def test_cv_builder_returns_none_for_discarded_offer(
    tmp_path: Path, sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Junior Data Analyst
company: PwC
location: Madrid
modality: Híbrido
---
0-2 años en SQL y Power BI.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    built = build_tailored_cv(result, sample_master_cv, output_dir=tmp_path / "cv")
    assert built is None
    assert not (tmp_path / "cv").exists()


def test_pdf_exporter_interface_for_phase_2(tmp_path: Path) -> None:
    html_file = tmp_path / "sample.html"
    html_file.write_text("<html><body>CV</body></html>", encoding="utf-8")

    with pytest.raises(NotImplementedError):
        export_cv_to_pdf(html_file)

    class DummyPdfExporter:
        def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
            pdf_path.write_bytes(b"%PDF-1.4 dummy")
            return pdf_path

    pdf_out = export_cv_to_pdf(html_file, exporter=DummyPdfExporter())
    assert pdf_out == html_file.with_suffix(".pdf")
    assert pdf_out.read_bytes().startswith(b"%PDF-")
