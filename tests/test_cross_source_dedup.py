"""Offline tests for Phase 2B cross-source deduplication (Entity Resolution)."""

from __future__ import annotations

from pathlib import Path

from career_ops.collectors.base import BaseCollector
from career_ops.models import (
    CollectedOffer,
    CollectorBatchResult,
    CollectorsConfig,
)
from career_ops.parser import canonical_entity_key
from career_ops.service import collect_offers, evaluate_offer_text


class _StubCollector(BaseCollector):
    def __init__(self, name: str, offers: list[CollectedOffer]) -> None:
        self.name = name
        self._offers = list(offers)

    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        return CollectorBatchResult(offers=list(self._offers), errors=[])


def _full_description(extra: str = "") -> str:
    return (
        "Buscamos perfil junior (0-2 años de experiencia) en Madrid modalidad híbrida. "
        "Stack técnico principal: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos, "
        "controles internos, automatización de reporting y KPIs. Idiomas: español e inglés B2/C1. "
        f"{extra}"
    )


def test_canonical_entity_key_normalizes_company_suffixes_and_gender_tags() -> None:
    assert canonical_entity_key("Santander S.A.", "Junior Data Analyst (m/f/d)") == (
        "santander",
        "junior data analyst",
    )
    assert canonical_entity_key("Santander", "Junior Data Analyst") == (
        "santander",
        "junior data analyst",
    )
    assert canonical_entity_key("Tecnología Ibérica, S.L.U.", "Risk & Data Analyst (H/M/X)") == (
        "tecnologia iberica",
        "risk data analyst",
    )
    # Distinguishing role keywords are preserved
    assert canonical_entity_key("Santander", "Risk Data Analyst") != canonical_entity_key(
        "Santander", "Risk Data Engineer"
    )
    # Missing company or title disables entity key to prevent false collisions
    assert canonical_entity_key("", "Junior Data Analyst") is None
    assert canonical_entity_key("Santander", "") is None


def test_cross_source_dedup_keeps_full_indeed_over_truncated_linkedin_regardless_of_order(
    isolated_workspace: Path,
) -> None:
    linkedin_429_truncated = CollectedOffer(
        title="Junior Data & BI Analyst (m/f/d)",
        company="Roche Farma, S.A.",
        location="Madrid, Comunidad de Madrid",
        modality="Híbrido",
        url="https://www.linkedin.com/jobs/view/999000111",
        source="jobspy:linkedin",
        description="",  # Simulates 429 blocked description fetch
    )
    indeed_complete = CollectedOffer(
        title="Junior Data & BI Analyst",
        company="Roche Farma",
        location="Madrid",
        modality="Híbrido",
        url="https://es.indeed.com/viewjob?jk=abc12345",
        source="jobspy:indeed",
        description=_full_description("Puesto estable con plan de carrera en analítica."),
    )
    second_unique = CollectedOffer(
        title="Business Risk Analytics Analyst",
        company="Amadeus",
        location="Madrid",
        modality="Híbrido",
        url="https://es.indeed.com/viewjob?jk=def67890",
        source="jobspy:indeed",
        description=_full_description("Equipo global de riesgos y control interno."),
    )

    # Order A: truncated LinkedIn arrives FIRST, complete Indeed arrives SECOND -> Indeed must win
    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[
            _StubCollector("jobspy", [linkedin_429_truncated, indeed_complete, second_unique])
        ],
        dry_run=True,
        evaluate=True,
        top_k=3,
        min_score=70,
        use_ai=False,
    )

    assert report.fetched_count == 3
    assert report.duplicate_count == 1
    assert report.new_offers_count == 2
    assert len(report.top_k_results) == 2

    roche_results = [r for r in report.top_k_results if "roche" in r.offer.company.lower()]
    assert len(roche_results) == 1
    assert roche_results[0].offer.source == "jobspy:indeed"
    assert "Puesto estable" in roche_results[0].offer.raw_text


def test_cross_source_dedup_keeps_longer_complete_description_when_both_complete(
    isolated_workspace: Path,
) -> None:
    short_complete = CollectedOffer(
        title="Operations Automation Analyst",
        company="Iberdrola S.A.",
        location="Madrid",
        modality="Híbrido",
        url="https://es.indeed.com/viewjob?jk=short1",
        source="jobspy:indeed",
        description=_full_description(),
    )
    longer_complete = CollectedOffer(
        title="Operations Automation Analyst",
        company="Iberdrola",
        location="Madrid, España",
        modality="Híbrido",
        url="https://www.linkedin.com/jobs/view/777888999",
        source="jobspy:linkedin",
        description=_full_description(
            "Responsabilidades detalladas: diseño de flujos ETL, automatización con Python y Power Automate, "
            "monitorización de SLAs y reporting ejecutivo semanal con equipos internacionales."
        ),
    )

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", [short_complete, longer_complete])],
        dry_run=True,
        evaluate=True,
        top_k=3,
        min_score=70,
        use_ai=False,
    )

    assert report.duplicate_count == 1
    assert report.new_offers_count == 1
    assert len(report.top_k_results) == 1
    assert report.top_k_results[0].offer.source == "jobspy:linkedin"
    assert "Responsabilidades detalladas" in report.top_k_results[0].offer.raw_text


def test_cross_source_dedup_blocks_historical_duplicate_from_different_portal(
    isolated_workspace: Path,
) -> None:
    # Persist an offer initially evaluated from Indeed
    indeed_md = f"""---
title: Junior Data & BI Analyst
company: Mapfre S.A.
location: Madrid
modality: Híbrido
url: https://es.indeed.com/viewjob?jk=mapfre001
source: jobspy:indeed
---
{_full_description()}
"""
    evaluate_offer_text(
        indeed_md,
        base_dir=isolated_workspace,
        dry_run=False,
        use_ai=False,
        export_pdf=False,
    )

    # Later ingestion receives the same role from LinkedIn with different URL & location formatting
    linkedin_dup = CollectedOffer(
        title="Junior Data & BI Analyst (h/m/x)",
        company="Mapfre",
        location="Madrid, Comunidad de Madrid",
        modality="Híbrido",
        url="https://www.linkedin.com/jobs/view/555444333",
        source="jobspy:linkedin",
        description=_full_description("Mismo puesto publicado también en LinkedIn."),
    )

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", [linkedin_dup])],
        dry_run=True,
        evaluate=True,
        use_ai=False,
    )

    assert report.fetched_count == 1
    assert report.duplicate_count == 1
    assert report.new_offers_count == 0
    assert report.top_k_results == []
