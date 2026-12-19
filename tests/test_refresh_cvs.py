"""Offline unit tests for refresh-cvs CLI/service and outputs/cv/html separation."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from career_ops.cli import main as cli_main
from career_ops.collectors.base import BaseCollector
from career_ops.config import WorkspacePaths
from career_ops.cv_builder import ChromePdfExporter, build_tailored_cv
from career_ops.models import (
    AI_STATUS_OK,
    AIAdvisoryReport,
    CandidateProfile,
    CollectedOffer,
    CollectorBatchResult,
    CollectorsConfig,
    EvaluationResult,
    OfferInput,
    STATUS_SENT,
)
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.service import (
    collect_offers,
    evaluate_offer_text,
    load_candidates_queue,
    refresh_cvs,
    update_application,
)
from career_ops.tracker import load_tracker_rows


class _StubCollector(BaseCollector):
    def __init__(self, name: str, offers: list[CollectedOffer]) -> None:
        self.name = name
        self._offers = offers

    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        return CollectorBatchResult(offers=list(self._offers), errors=[])


class _FakePdfExporter:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, Path]] = []

    def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
        self.calls.append((html_path, pdf_path))
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        html_text = html_path.read_text(encoding="utf-8")
        marker = "V2" if "MasterCV-Refresh-Marker-V2" in html_text else "V1"
        pdf_path.write_bytes(f"%PDF-1.4\n% Fake offline PDF {marker}\n%%EOF\n".encode("utf-8"))
        return pdf_path


class _SpyAIAdvisor:
    def __init__(self, *, summary_text: str = "AI tailored summary verified.") -> None:
        self.calls: list[str] = []
        self._summary_text = summary_text

    def advise(
        self,
        result: EvaluationResult,
        master_cv: dict,
        selected_achievements: list[dict],
        *,
        profile: CandidateProfile | None = None,
    ) -> AIAdvisoryReport:
        self.calls.append(result.offer.offer_id)
        return AIAdvisoryReport(
            status=AI_STATUS_OK,
            model="gemini-test-offline",
            tailored_cv_summary=self._summary_text,
        )


def _sample_collected_offer(idx: int, company: str, title: str) -> CollectedOffer:
    return CollectedOffer(
        title=title,
        company=company,
        location="Madrid",
        modality="Híbrido",
        url=f"https://example.invalid/jobs/refresh-{idx}",
        source="jobspy:indeed",
        description=(
            f"Posición junior #{idx} en Madrid modalidad híbrida (0-2 años de experiencia). "
            "Stack técnico: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos, "
            "controles internos, KRIs y reporting corporativo. Idiomas: español e inglés B2/C1."
        ),
    )


def _sample_offer_md(company: str, title: str) -> str:
    return f"""---
title: {title}
company: {company}
location: Madrid
modality: Híbrido
url: https://example.invalid/jobs/{company.lower().replace(' ', '-')}-{title.lower().replace(' ', '-')}
---
Posición junior en Madrid modalidad híbrida (0-2 años de experiencia).
Stack técnico: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos, controles internos y KPIs.
Idiomas: español e inglés B2/C1.
"""


def test_refresh_cvs_pending_regenerates_tracker_pending_and_prematerialized_reserve_only(
    isolated_workspace: Path,
    sample_master_cv: dict,
) -> None:
    offers = [
        _sample_collected_offer(1, "Santander", "Risk Data Analyst"),
        _sample_collected_offer(2, "Telefónica", "Business Intelligence Analyst"),
        _sample_collected_offer(3, "Roche", "Junior Data Analyst"),
        _sample_collected_offer(4, "Amadeus", "Risk & Control Analyst"),
        _sample_collected_offer(5, "Stripe", "Data Operations Analyst"),
    ]
    initial_pdf = _FakePdfExporter()
    collection = collect_offers(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        dry_run=False,
        evaluate=True,
        top_k=2,
        reserve_k=2,
        min_score=70,
        use_ai=False,
        pdf_exporter=initial_pdf,
        export_pdf=True,
    )

    assert len(collection.top_k_results) == 2
    assert len(collection.reserve_results) == 2

    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    queue_records = load_candidates_queue(paths.candidates_queue_path)
    assert len(queue_records) == 5

    id_pending = collection.top_k_results[0].offer.offer_id
    id_sent = collection.top_k_results[1].offer.offer_id
    reserve_ids = [r.offer.offer_id for r in collection.reserve_results]
    non_premat_rec = next(
        r
        for r in queue_records
        if r.offer_id not in {id_pending, id_sent, *reserve_ids}
    )
    assert non_premat_rec.cv_html_path == ""
    assert non_premat_rec.cv_pdf_path == ""

    # Mark second tracker offer as enviada (must NOT be regenerated by --pending)
    update_application(
        id_sent,
        estado=STATUS_SENT,
        fecha_envio="2026-12-18",
        notas="Already sent",
        base_dir=isolated_workspace,
    )

    # Update real data/master_cv.json in isolated workspace
    updated_cv = deepcopy(sample_master_cv)
    updated_cv["summaries"]["default"] = (
        "MasterCV-Refresh-Marker-V2: Updated verified summary for refresh test."
    )
    for track_key in list(updated_cv["summaries"].keys()):
        updated_cv["summaries"][track_key] = (
            "MasterCV-Refresh-Marker-V2: Updated verified summary for refresh test."
        )
    (paths.data_dir / "master_cv.json").write_text(
        json.dumps(updated_cv, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Snapshot tracker, queue, drafts, and archive before refresh
    tracker_before = paths.tracker_path.read_text(encoding="utf-8")
    queue_before = paths.candidates_queue_path.read_text(encoding="utf-8")
    drafts_before = {
        p.name: p.read_text(encoding="utf-8") for p in paths.drafts_dir.glob("*.md")
    }
    archives_before = {
        p.name: p.read_text(encoding="utf-8") for p in paths.archive_dir.glob("*.md")
    }

    refresh_pdf = _FakePdfExporter()
    report = refresh_cvs(
        pending=True,
        base_dir=isolated_workspace,
        use_ai=False,
        pdf_exporter=refresh_pdf,
        export_pdf=True,
    )

    # Regenerated: 1 pending tracker + 2 pre-materialized reserve = 3 total
    assert report.mode == "pending"
    assert report.use_ai is False
    assert report.requested_count == 3
    assert report.regenerated_count == 3
    assert report.pdf_generated_count == 3
    assert report.skipped_missing_archive_count == 0

    regenerated_map = {item.offer_id: item for item in report.items}
    assert set(regenerated_map.keys()) == {id_pending, *reserve_ids}
    assert regenerated_map[id_pending].origin == "tracker"
    for rid in reserve_ids:
        assert regenerated_map[rid].origin == "reserve"

    # Regenerated HTML lives in outputs/cv/html/ and PDF in outputs/cv/
    for oid in (id_pending, *reserve_ids):
        item = regenerated_map[oid]
        assert item.cv_html_path is not None and item.cv_html_path.is_file()
        assert item.cv_pdf_path is not None and item.cv_pdf_path.is_file()
        assert item.cv_html_path.parent == paths.cv_html_dir
        assert item.cv_pdf_path.parent == paths.cv_dir
        assert "MasterCV-Refresh-Marker-V2" in item.cv_html_path.read_text(encoding="utf-8")
        assert b"V2" in item.cv_pdf_path.read_bytes()

    # outputs/cv/ contains ONLY .pdf files (no .html)
    assert list(paths.cv_dir.glob("*.html")) == []
    assert len(list(paths.cv_dir.glob("*.pdf"))) == 4
    assert len(list(paths.cv_html_dir.glob("*.html"))) == 4

    # Offer marked enviada was NOT touched
    sent_html = Path(collection.top_k_results[1].cv_html_path)  # type: ignore[arg-type]
    sent_pdf = Path(collection.top_k_results[1].cv_pdf_path)  # type: ignore[arg-type]
    assert "MasterCV-Refresh-Marker-V2" not in sent_html.read_text(encoding="utf-8")
    assert b"V1" in sent_pdf.read_bytes()

    # Non-pre-materialized offer #5 was NOT materialized
    assert non_premat_rec.offer_id not in regenerated_map

    # Strict rules: tracker, queue, drafts, archive, and Telegram untouched
    assert paths.tracker_path.read_text(encoding="utf-8") == tracker_before
    assert paths.candidates_queue_path.read_text(encoding="utf-8") == queue_before
    assert {
        p.name: p.read_text(encoding="utf-8") for p in paths.drafts_dir.glob("*.md")
    } == drafts_before
    assert {
        p.name: p.read_text(encoding="utf-8") for p in paths.archive_dir.glob("*.md")
    } == archives_before
    assert not paths.telegram_state_path.exists()


def test_refresh_cvs_cli_offer_id_and_missing_archive_summary(
    isolated_workspace: Path,
    sample_master_cv: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    res_1 = evaluate_offer_text(
        _sample_offer_md("Santander", "Risk Data Analyst"),
        base_dir=isolated_workspace,
        dry_run=False,
        use_ai=False,
        export_pdf=False,
    )
    res_2 = evaluate_offer_text(
        _sample_offer_md("Roche", "Junior Data Analyst"),
        base_dir=isolated_workspace,
        dry_run=False,
        use_ai=False,
        export_pdf=False,
    )
    assert res_1.cv_html_path is not None and res_2.cv_html_path is not None

    updated_cv = deepcopy(sample_master_cv)
    for key in list(updated_cv["summaries"].keys()):
        updated_cv["summaries"][key] = "MasterCV-Refresh-Marker-V2: Offer-id test."
    (paths.data_dir / "master_cv.json").write_text(
        json.dumps(updated_cv, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tracker_before = paths.tracker_path.read_text(encoding="utf-8")

    # 1. CLI refresh-cvs --offer-id <id1> --no-ai
    rc = cli_main(
        [
            "refresh-cvs",
            "--offer-id",
            res_1.offer.offer_id,
            "--no-ai",
            "--base-dir",
            str(isolated_workspace),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "CVs regenerados    : 1" in out
    assert "Omitidos sin fuente: 0" in out
    assert res_1.offer.offer_id in out

    # Only offer 1 updated; offer 2 untouched; tracker byte-for-byte identical
    assert "MasterCV-Refresh-Marker-V2" in res_1.cv_html_path.read_text(encoding="utf-8")
    assert "MasterCV-Refresh-Marker-V2" not in res_2.cv_html_path.read_text(encoding="utf-8")
    assert paths.tracker_path.read_text(encoding="utf-8") == tracker_before

    # 2. Delete archive for offer 2 and run default CLI `refresh-cvs --no-ai` (defaults to --pending)
    assert res_2.archive_path is not None
    res_2.archive_path.unlink()

    rc_pending = cli_main(
        [
            "refresh-cvs",
            "--no-ai",
            "--base-dir",
            str(isolated_workspace),
        ]
    )
    assert rc_pending == 0
    out_pending = capsys.readouterr().out
    assert "CVs regenerados    : 1" in out_pending
    assert "Omitidos sin fuente: 1" in out_pending
    assert res_2.offer.offer_id in out_pending
    assert paths.tracker_path.read_text(encoding="utf-8") == tracker_before

    # 3. Missing explicit --offer-id reported cleanly in JSON mode too
    rc_missing = cli_main(
        [
            "refresh-cvs",
            "--offer-id",
            "missing-offer-0000000000",
            "--no-ai",
            "--base-dir",
            str(isolated_workspace),
            "--json",
        ]
    )
    assert rc_missing == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "offer_id"
    assert payload["regenerated_count"] == 0
    assert payload["skipped_missing_archive_count"] == 1
    assert payload["items"][0]["status"] == "skipped_missing_archive"


def test_refresh_cvs_no_ai_deterministic_vs_ai_enabled_and_idempotency(
    isolated_workspace: Path,
) -> None:
    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    res = evaluate_offer_text(
        _sample_offer_md("Telefónica", "Data & BI Analyst"),
        base_dir=isolated_workspace,
        dry_run=False,
        use_ai=False,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
    )
    tracker_before = paths.tracker_path.read_text(encoding="utf-8")
    rows_before = load_tracker_rows(paths.tracker_path)
    assert len(rows_before) == 1

    # 1. --no-ai never calls AI advisor
    spy_no_ai = _SpyAIAdvisor(summary_text="Should never appear in --no-ai mode.")
    pdf_1 = _FakePdfExporter()
    rep_no_ai = refresh_cvs(
        offer_id=res.offer.offer_id,
        base_dir=isolated_workspace,
        use_ai=False,
        ai_advisor=spy_no_ai,
        pdf_exporter=pdf_1,
        export_pdf=True,
    )
    assert rep_no_ai.regenerated_count == 1
    assert spy_no_ai.calls == []
    assert rep_no_ai.items[0].ai_status == "disabled"
    assert rep_no_ai.items[0].cv_html_path is not None
    assert "Should never appear" not in rep_no_ai.items[0].cv_html_path.read_text(encoding="utf-8")

    # 2. Repeat run is strictly idempotent: same files, zero _2 suffixes, zero tracker duplicates
    rep_repeat = refresh_cvs(
        offer_id=res.offer.offer_id,
        base_dir=isolated_workspace,
        use_ai=False,
        ai_advisor=spy_no_ai,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
    )
    assert rep_repeat.items[0].cv_html_path == rep_no_ai.items[0].cv_html_path
    assert rep_repeat.items[0].cv_pdf_path == rep_no_ai.items[0].cv_pdf_path
    assert len(list(paths.cv_html_dir.glob("*.html"))) == 1
    assert len(list(paths.cv_dir.glob("*.pdf"))) == 1
    assert list(paths.cv_dir.glob("*.html")) == []
    assert paths.tracker_path.read_text(encoding="utf-8") == tracker_before
    assert len(load_tracker_rows(paths.tracker_path)) == 1

    # 3. With AI enabled, advisor IS invoked and tailored summary is written to HTML
    spy_with_ai = _SpyAIAdvisor(summary_text="AI refreshed summary for Data & BI role.")
    rep_ai = refresh_cvs(
        offer_id=res.offer.offer_id,
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_with_ai,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
    )
    assert rep_ai.regenerated_count == 1
    assert spy_with_ai.calls == [res.offer.offer_id]
    assert rep_ai.items[0].ai_status == AI_STATUS_OK
    assert rep_ai.items[0].cv_html_path is not None
    assert "AI refreshed summary for Data &amp; BI role." in rep_ai.items[0].cv_html_path.read_text(
        encoding="utf-8"
    )
    assert paths.tracker_path.read_text(encoding="utf-8") == tracker_before


def test_html_pdf_separation_with_chrome_headless_and_gitignore(
    tmp_path: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    cv_dir = tmp_path / "outputs" / "cv"
    # outputs/cv/html does NOT exist beforehand and must be created automatically
    assert not (cv_dir / "html").exists()

    fake_chrome = tmp_path / "chrome.exe"
    fake_chrome.write_text("stub", encoding="utf-8")
    recorded_cmd: list[str] = []

    def _fake_runner(cmd, **kwargs):
        recorded_cmd.extend(cmd)
        for arg in cmd:
            if arg.startswith("--print-to-pdf="):
                Path(arg.split("=", 1)[1]).write_bytes(b"%PDF-1.4 headless ok")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    scored = score_offer(
        parse_offer(OfferInput(raw_text=_sample_offer_md("Santander S.A.", "Risk Data Analyst"))),
        sample_profile,
    )
    built = build_tailored_cv(
        scored,
        sample_master_cv,
        output_dir=cv_dir,
        pdf_exporter=ChromePdfExporter(executable_path=fake_chrome, runner=_fake_runner),
    )

    assert built is not None
    assert built.html_path is not None and built.html_path.is_file()
    assert built.pdf_path is not None and built.pdf_path.is_file()
    assert built.html_path.parent == cv_dir / "html"
    assert built.pdf_path.parent == cv_dir
    assert list(cv_dir.glob("*.html")) == []
    assert [p.name for p in cv_dir.glob("*.pdf")] == [built.pdf_path.name]

    # Verify Chrome headless received the HTML file URI from outputs/cv/html/ and wrote PDF to outputs/cv/
    assert f"--print-to-pdf={built.pdf_path.resolve()}" in recorded_cmd
    assert recorded_cmd[-1] == built.html_path.resolve().as_uri()

    # Verify .gitignore covers outputs/cv/html/
    repo_root = Path(__file__).resolve().parent.parent
    gitignore_text = (repo_root / ".gitignore").read_text(encoding="utf-8")
    assert "outputs/cv/html/" in gitignore_text
