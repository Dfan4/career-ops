"""Offline end-to-end tests for collect_offers, seen_offers.jsonl, deduplication, Top-K, and CLI collect."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from career_ops.cli import main as cli_main
from career_ops.collectors.base import BaseCollector
from career_ops.models import (
    COMPANY_PREFERRED_END_CLIENT,
    REC_DISCARD,
    CollectedOffer,
    CollectorBatchResult,
    CollectorError,
    CollectorsConfig,
    OfferInput,
)
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.service import collect_offers, evaluate_offer_text, load_seen_offers
from career_ops.tracker import load_tracker_rows


class _StubCollector(BaseCollector):
    def __init__(
        self,
        name: str,
        offers: list[CollectedOffer],
        errors: list[CollectorError] | None = None,
    ) -> None:
        self.name = name
        self._offers = list(offers)
        self._errors = list(errors or [])

    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        return CollectorBatchResult(offers=list(self._offers), errors=list(self._errors))


def _high_score_offer(
    *,
    title: str,
    company: str,
    url: str,
    source: str = "jobspy:linkedin",
    extra_desc: str = "",
) -> CollectedOffer:
    return CollectedOffer(
        title=title,
        company=company,
        location="Madrid",
        modality="Híbrido",
        url=url,
        source=source,
        description=(
            "Buscamos perfil junior (0-2 años) en Madrid modalidad híbrida. "
            "Requisitos: SQL, Python, Power BI, Excel, ETL, reporting y KPIs, automatización, riesgos. "
            f"Español e inglés B2/C1. {extra_desc}"
        ),
    )


def test_bbva_and_bbva_technology_excluded_at_ingestion_without_blocking_in_scorer(
    isolated_workspace: Path,
    sample_profile,
) -> None:
    offers = [
        _high_score_offer(
            title="Junior Data Analyst",
            company="BBVA",
            url="https://example.invalid/jobs/bbva-1",
        ),
        _high_score_offer(
            title="Risk Analytics Specialist",
            company="BBVA Technology",
            url="https://example.invalid/jobs/bbva-tech-2",
        ),
        _high_score_offer(
            title="Junior Data & BI Analyst",
            company="Roche Farma España",
            url="https://example.invalid/jobs/roche-1",
        ),
    ]

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        dry_run=False,
        evaluate=False,
    )

    assert report.fetched_count == 3
    assert report.ignored_company_count == 2
    assert report.new_offers_count == 1
    assert len(report.saved_paths) == 1
    assert report.collected_offers[0].company == "Roche Farma España"

    # Verify BBVA was NOT added to blocked_consultancies in scorer
    bbva_parsed = parse_offer(
        OfferInput(raw_text=offers[0].to_markdown(), source_name="manual_bbva.md")
    )
    bbva_eval = score_offer(bbva_parsed, sample_profile)
    assert bbva_eval.company_type == COMPANY_PREFERRED_END_CLIENT
    assert bbva_eval.recommendation != REC_DISCARD


def test_deduplication_against_archive_tracker_seen_offers_and_intra_batch(
    isolated_workspace: Path,
) -> None:
    # 1. Seed one offer via evaluate_offer_text -> exists in data/archive/ AND applications.csv
    existing = _high_score_offer(
        title="Junior Data Analyst",
        company="Amadeus",
        url="https://example.invalid/jobs/amadeus-1",
    )
    evaluate_offer_text(
        existing.to_markdown(),
        base_dir=isolated_workspace,
        dry_run=False,
    )

    # 2. Seed another offer in seen_offers.jsonl only
    seen_path = isolated_workspace / "data" / "tracker" / "seen_offers.jsonl"
    seen_path.write_text(
        json.dumps(
            {
                "offer_id": "already-seen-id-1234567890",
                "normalized_url": "https://example.invalid/jobs/seen-99",
                "seen_at": "2026-12-17T10:00:00+00:00",
                "score": 55,
                "recommendation": "ADAPTAR_CV",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Incoming batch contains:
    # - Same offer_id as archived/tracker Amadeus offer (different URL)
    # - Different title/company but SAME normalized URL as archived Amadeus offer (with utm params)
    # - Same URL as seen_offers.jsonl (with tracking params)
    # - Two copies of a brand new Telefónica offer (intra-batch duplicate)
    incoming = [
        _high_score_offer(
            title="Junior Data Analyst",
            company="Amadeus",
            url="https://example.invalid/jobs/amadeus-different-url",
        ),
        _high_score_offer(
            title="Senior-ish Data Analyst Renamed",
            company="Amadeus Group",
            url="https://example.invalid/jobs/amadeus-1?utm_source=linkedin&trk=abc",
        ),
        _high_score_offer(
            title="BI Analyst Seen Before",
            company="Sanitas",
            url="https://example.invalid/jobs/seen-99/?utm_campaign=daily#details",
        ),
        _high_score_offer(
            title="Junior BI Analyst",
            company="Telefónica",
            url="https://example.invalid/jobs/telefonica-1",
            source="jobspy:indeed",
        ),
        _high_score_offer(
            title="Junior BI Analyst",
            company="Telefónica",
            url="https://example.invalid/jobs/telefonica-1?utm_source=alert",
            source="ats:greenhouse:telefonica",
        ),
    ]

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", incoming)],
        dry_run=False,
        evaluate=False,
    )

    assert report.fetched_count == 5
    assert report.duplicate_count == 4
    assert report.new_offers_count == 1
    assert report.collected_offers[0].company == "Telefónica"
    assert len(report.saved_paths) == 1


def test_collect_evaluate_persists_only_top_k_and_records_all_in_seen_offers_jsonl(
    isolated_workspace: Path,
) -> None:
    fixed_now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)

    # 4 valid high-scoring offers (>=70), 1 blocked consultancy (DESCARTAR even with high raw score),
    # and 1 low-scoring offer (<70)
    offers = [
        _high_score_offer(
            title="Junior Data & BI Analyst",
            company="Roche",
            url="https://example.invalid/jobs/roche-top",
            extra_desc="Multinacional global con Power BI, SQL, Python, Git, Tableau, APIs.",
        ),
        _high_score_offer(
            title="Risk Analytics Analyst",
            company="Santander",
            url="https://example.invalid/jobs/santander-top",
            extra_desc="Multinacional IBEX 35 con SQL, Python, Power BI, Tableau, Estadística.",
        ),
        _high_score_offer(
            title="Business Risk Audit Analyst",
            company="ING",
            url="https://example.invalid/jobs/ing-top",
            extra_desc="Global bank with SQL, Python, Power BI, Control Interno, Riesgos.",
        ),
        _high_score_offer(
            title="Operations & Automation Analyst",
            company="Amadeus",
            url="https://example.invalid/jobs/amadeus-4th",
            extra_desc="Empresa global. SQL, Excel, automatización.",
        ),
        _high_score_offer(
            title="Junior Data Analyst",
            company="Capgemini",  # Blocked consultancy -> REC_DISCARD
            url="https://example.invalid/jobs/capgemini-blocked",
            extra_desc="Multinacional consultora con SQL, Python, Power BI, Excel, ETL.",
        ),
        CollectedOffer(
            title="General Operations Support",
            company="Acme Corp",
            location="Madrid",
            modality="Presencial",
            url="https://example.invalid/jobs/acme-low",
            source="jobspy:indeed",
            description="Soporte administrativo general en oficina de Madrid. 2 años de experiencia.",
        ),
    ]

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        dry_run=False,
        evaluate=True,
        top_k=3,
        min_score=70,
        now=fixed_now,
    )

    assert report.new_offers_count == 6
    assert len(report.evaluations) == 6
    assert len(report.top_k_results) == 3
    assert all(r.score >= 70 for r in report.top_k_results)
    assert all(r.recommendation != REC_DISCARD for r in report.top_k_results)
    assert "Capgemini" not in {r.offer.company for r in report.top_k_results}

    # ALL 6 offers must be recorded in seen_offers.jsonl
    seen_records = load_seen_offers(
        isolated_workspace / "data" / "tracker" / "seen_offers.jsonl"
    )
    assert report.seen_recorded_count == 6
    assert len(seen_records) == 6
    assert all(rec.seen_at == "2026-12-18T12:00:00+00:00" for rec in seen_records)

    # ONLY the Top 3 selected offers are persisted to inbox, archive, drafts, CV, and applications.csv
    inbox_files = [
        p
        for p in (isolated_workspace / "data" / "inbox").glob("*.md")
        if not p.name.endswith(".example.md")
    ]
    archive_files = list((isolated_workspace / "data" / "archive").glob("*.md"))
    draft_files = list((isolated_workspace / "outputs" / "drafts").glob("*.md"))
    cv_files = list((isolated_workspace / "outputs" / "cv").glob("*.html"))
    tracker_rows = load_tracker_rows(
        isolated_workspace / "data" / "tracker" / "applications.csv"
    )

    assert len(report.saved_paths) == 3
    assert len(inbox_files) == 3
    assert len(archive_files) == 3
    assert len(draft_files) == 3
    assert len(cv_files) == 3
    assert len(tracker_rows) == 3
    assert {row["company"] for row in tracker_rows} == {
        r.offer.company for r in report.top_k_results
    }

    # Running a second collection with the exact same 6 offers skips all 6 via seen_offers.jsonl
    second_report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        dry_run=False,
        evaluate=True,
        top_k=3,
        min_score=70,
        now=fixed_now,
    )
    assert second_report.fetched_count == 6
    assert second_report.duplicate_count == 6
    assert second_report.new_offers_count == 0
    assert second_report.top_k_results == []


def test_top_k_strictly_respects_min_score_without_padding(isolated_workspace: Path) -> None:
    offers = [
        _high_score_offer(
            title="Junior Data & BI Analyst",
            company="Roche",
            url="https://example.invalid/jobs/roche-only-winner",
        ),
        CollectedOffer(
            title="Office Assistant",
            company="SmallCo A",
            location="Madrid",
            modality="Presencial",
            url="https://example.invalid/jobs/low-1",
            source="jobspy:indeed",
            description="Tareas administrativas en Madrid con Excel básico.",
        ),
        CollectedOffer(
            title="Customer Care Agent",
            company="SmallCo B",
            location="Madrid",
            modality="Presencial",
            url="https://example.invalid/jobs/low-2",
            source="jobspy:indeed",
            description="Atención al cliente en Madrid.",
        ),
        _high_score_offer(
            title="Junior Data Analyst",
            company="KPMG",  # Blocked consultancy -> DESCARTAR
            url="https://example.invalid/jobs/kpmg-discard",
        ),
    ]

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        dry_run=True,
        evaluate=True,
        top_k=3,
        min_score=70,
    )

    assert len(report.evaluations) == 4
    # Strictly 1 offer above min_score and != DESCARTAR; MUST NOT pad to 3
    assert len(report.top_k_results) == 1
    assert report.top_k_results[0].offer.company == "Roche"
    assert report.top_k_results[0].score >= 70

    # dry-run writes ZERO files
    assert list((isolated_workspace / "data" / "inbox").glob("*.md")) == []
    assert list((isolated_workspace / "data" / "archive").glob("*.md")) == []
    assert not (isolated_workspace / "data" / "tracker" / "applications.csv").exists()
    assert not (isolated_workspace / "data" / "tracker" / "seen_offers.jsonl").exists()
    assert list((isolated_workspace / "outputs" / "drafts").glob("*.md")) == []
    assert list((isolated_workspace / "outputs" / "cv").glob("*.html")) == []


def test_cli_collect_command_dry_run_evaluate_and_partial_error_output(
    isolated_workspace: Path,
    monkeypatch,
    capsys,
) -> None:
    stub_jobspy = _StubCollector(
        "jobspy",
        offers=[
            _high_score_offer(
                title="Junior Data Analyst",
                company="Stripe",
                url="https://example.invalid/jobs/stripe-1",
                source="jobspy:linkedin",
            )
        ],
        errors=[
            CollectorError(
                source="jobspy:indeed",
                target="data_bi",
                message="HTTP 429 Too Many Requests",
                status_code=429,
            )
        ],
    )
    stub_ats = _StubCollector(
        "ats",
        offers=[
            _high_score_offer(
                title="Risk Analytics Junior",
                company="Adyen",
                url="https://example.invalid/jobs/adyen-1",
                source="ats:greenhouse:adyen",
            )
        ],
    )

    monkeypatch.setattr(
        "career_ops.service._resolve_collectors",
        lambda source, injected: [stub_jobspy, stub_ats]
        if source == "all"
        else [c for c in (stub_jobspy, stub_ats) if c.name == source],
    )

    rc = cli_main(
        [
            "collect",
            "--source",
            "all",
            "--dry-run",
            "--evaluate",
            "--top-k",
            "3",
            "--base-dir",
            str(isolated_workspace),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
    assert "HTTP 429" in out
    assert "Top 3 diario" in out
    assert "Stripe" in out
    assert "Adyen" in out

    # JSON output mode with --source ats
    rc_json = cli_main(
        [
            "collect",
            "--source",
            "ats",
            "--dry-run",
            "--evaluate",
            "--top-k",
            "3",
            "--base-dir",
            str(isolated_workspace),
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["source_filter"] == "ats"
    assert payload["dry_run"] is True
    assert len(payload["top_k_results"]) == 1
    assert payload["top_k_results"][0]["offer"]["company"] == "Adyen"


def test_cli_collect_help_emits_no_runtime_warning() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "career_ops.cli", "collect", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--source" in proc.stdout
    assert "--dry-run" in proc.stdout
    assert "--evaluate" in proc.stdout
    assert "--top-k" in proc.stdout
    assert "RuntimeWarning" not in proc.stderr


def test_top_k_blocks_foreign_locations_senior_titles_and_429_incomplete_descriptions(
    isolated_workspace: Path,
) -> None:
    full_desc = (
        "Buscamos perfil analítico junior (0-2 años de experiencia) en Madrid modalidad híbrida. "
        "Stack principal: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos, "
        "controles internos, reporting y KPIs. Idiomas: español e inglés fluido."
    )
    offers = [
        # 1-3: Geographic leaks with remote/hybrid mentions -> MUST NOT enter Top-K
        CollectedOffer(
            title="Junior Data Analyst",
            company="N26",
            location="Berlin",
            modality="Remoto",
            url="https://example.invalid/jobs/n26-berlin",
            source="ats:greenhouse:n26",
            description=f"Flexible remote work from Berlin. {full_desc}",
        ),
        CollectedOffer(
            title="Risk Analytics Analyst",
            company="Adyen",
            location="São Paulo",
            modality="Híbrido",
            url="https://example.invalid/jobs/adyen-sp",
            source="ats:greenhouse:adyen",
            description=f"Hybrid & remote flexibility. Global offices in Madrid and Amsterdam. {full_desc}",
        ),
        CollectedOffer(
            title="BI & Reporting Analyst",
            company="Adyen",
            location="Amsterdam",
            modality="Remoto",
            url="https://example.invalid/jobs/adyen-ams",
            source="ats:greenhouse:adyen",
            description=f"Remote-friendly analytics team in Amsterdam. {full_desc}",
        ),
        # 4-5: Incompatible seniority titles -> MUST NOT enter Top-K
        CollectedOffer(
            title="Senior Fraud Risk Management Analyst",
            company="Santander",
            location="Madrid",
            modality="Híbrido",
            url="https://example.invalid/jobs/senior-fraud-risk",
            source="jobspy:linkedin",
            description=full_desc,
        ),
        CollectedOffer(
            title="Product Manager - BI",
            company="ING",
            location="Madrid",
            modality="Híbrido",
            url="https://example.invalid/jobs/pm-bi",
            source="jobspy:linkedin",
            description=full_desc,
        ),
        # 6-7: Madrid offers simulating HTTP 429 empty / < 150-char descriptions -> MUST NOT enter Top-K
        CollectedOffer(
            title="Junior Data Analyst Power BI SQL",
            company="Santander",
            location="Madrid",
            modality="Híbrido",
            url="https://example.invalid/jobs/li-429-empty",
            source="jobspy:linkedin",
            description="",
        ),
        CollectedOffer(
            title="Junior BI Analyst SQL Python",
            company="Telefónica",
            location="Madrid",
            modality="Híbrido",
            url="https://example.invalid/jobs/li-429-short",
            source="jobspy:linkedin",
            description="Descripción truncada por rate limit en Madrid con SQL y Power BI.",
        ),
        # 8: Legitimate Madrid offer ('Risk Management Analyst' != 'Manager') -> MUST PASS into Top-K
        CollectedOffer(
            title="Risk Management Analyst",
            company="Amadeus",
            location="Madrid",
            modality="Híbrido",
            url="https://example.invalid/jobs/amadeus-risk-mgmt",
            source="jobspy:indeed",
            description=full_desc,
        ),
    ]

    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        dry_run=True,
        evaluate=True,
        top_k=3,
        min_score=50,  # Even with lowered threshold, blocked/incomplete offers must stay out of Top-K
    )

    assert len(report.evaluations) == 8
    assert len(report.top_k_results) == 1
    winner = report.top_k_results[0]
    assert winner.offer.title == "Risk Management Analyst"
    assert winner.offer.company == "Amadeus"
    assert winner.recommendation == "APLICAR_YA"

    # Double-check the two 429-simulated offers never got APLICAR_YA
    by_url = {ev.offer.url: ev for ev in report.evaluations}
    for blocked_url in (
        "https://example.invalid/jobs/li-429-empty",
        "https://example.invalid/jobs/li-429-short",
    ):
        assert by_url[blocked_url].recommendation != "APLICAR_YA"
        assert any(
            "descripción incompleta / bloqueada en descarga" in q.lower()
            for q in by_url[blocked_url].clarification_questions
        )
