"""Offline tests for deterministic 1-page A4 ChromePdfExporter and backward-compatible tracker cv_pdf_path."""

from __future__ import annotations

import csv
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import career_ops.config as config_mod
from career_ops.config import detect_chrome_executable
from career_ops.cv_builder import (
    ChromePdfExportError,
    ChromePdfExporter,
    build_tailored_cv,
    export_cv_to_pdf,
)
from career_ops.models import CandidateProfile, OfferInput
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.service import evaluate_offer_text
from career_ops.tracker import load_tracker_rows, update_application


def _sample_offer_md(company: str = "Santander S.A.", title: str = "Risk Data Analyst") -> str:
    return f"""---
title: {title}
company: {company}
location: Madrid
modality: Híbrido
---
Posición junior en Madrid modalidad híbrida (0-2 años de experiencia).
Stack técnico: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos, controles internos y KPIs.
Idiomas: español e inglés B2/C1.
"""


def test_chrome_pdf_exporter_invokes_headless_no_header_footer_with_file_uri(
    tmp_path: Path,
) -> None:
    fake_chrome = tmp_path / "chrome.exe"
    fake_chrome.write_text("binary-stub", encoding="utf-8")

    html_file = tmp_path / "Alex_Navarro_CV_Santander_Risk_Data.html"
    html_file.write_text("<html><body>CV</body></html>", encoding="utf-8")
    pdf_target = html_file.with_suffix(".pdf")

    recorded: dict[str, object] = {}

    def _fake_runner(cmd, **kwargs):
        recorded["cmd"] = list(cmd)
        recorded["kwargs"] = dict(kwargs)
        # Simulate Chrome writing the PDF file specified in --print-to-pdf=...
        for arg in cmd:
            if arg.startswith("--print-to-pdf="):
                out_path = Path(arg.split("=", 1)[1])
                out_path.write_bytes(b"%PDF-1.4 simulated one-page A4")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    exporter = ChromePdfExporter(executable_path=fake_chrome, runner=_fake_runner, timeout_seconds=25)
    out = export_cv_to_pdf(html_file, pdf_target, exporter=exporter)

    assert out == pdf_target.resolve()
    assert out.is_file() and out.read_bytes().startswith(b"%PDF-")

    cmd = recorded["cmd"]
    assert isinstance(cmd, list)
    assert cmd[0] == str(fake_chrome.resolve())
    assert "--headless" in cmd
    assert "--disable-gpu" in cmd
    assert "--no-pdf-header-footer" in cmd
    assert f"--print-to-pdf={pdf_target.resolve()}" in cmd
    assert cmd[-1] == html_file.resolve().as_uri()
    assert cmd[-1].startswith("file:///")

    kwargs = recorded["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs.get("capture_output") is True
    assert kwargs.get("text") is True
    assert kwargs.get("timeout") == 25


def test_detect_chrome_executable_respects_env_override_and_windows_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_chrome = tmp_path / "custom_chrome.exe"
    env_chrome.write_text("stub", encoding="utf-8")
    monkeypatch.setenv("CHROME_PATH", str(env_chrome))

    assert detect_chrome_executable() == env_chrome.resolve()

    # Without CHROME_PATH, falls back to detected Windows default installation paths
    monkeypatch.delenv("CHROME_PATH", raising=False)
    win_edge = tmp_path / "msedge.exe"
    win_edge.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(config_mod, "_windows_chrome_candidate_paths", lambda: [win_edge])

    assert detect_chrome_executable() == win_edge.resolve()


def test_service_generates_sibling_pdf_and_persists_backward_compatible_tracker_column(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
) -> None:
    # Seed a legacy applications.csv WITHOUT cv_pdf_path column to verify backward compatibility
    tracker_path = isolated_workspace / "data" / "tracker" / "applications.csv"
    legacy_fieldnames = [
        "offer_id",
        "title",
        "company",
        "company_type",
        "location",
        "modality",
        "score",
        "recommendation",
        "red_flags",
        "matched_skills",
        "missing_skills",
        "archive_path",
        "draft_path",
        "cv_html_path",
        "first_seen_at",
        "last_evaluated_at",
        "estado",
        "fecha_envio",
        "cv_version",
        "notas",
    ]
    with tracker_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=legacy_fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "offer_id": "legacy-offer-1",
                "title": "Legacy Analyst",
                "company": "Legacy Corp",
                "company_type": "end_client",
                "location": "Madrid",
                "modality": "Híbrido",
                "score": "82",
                "recommendation": "APLICAR_YA",
                "red_flags": "",
                "matched_skills": "SQL",
                "missing_skills": "",
                "archive_path": "a.md",
                "draft_path": "d.md",
                "cv_html_path": "c.html",
                "first_seen_at": "2026-12-01T10:00:00+00:00",
                "last_evaluated_at": "2026-12-01T10:00:00+00:00",
                "estado": "enviada",
                "fecha_envio": "2026-12-02",
                "cv_version": "legacy-v1",
                "notas": "Manual note preserved",
            }
        )

    fake_chrome = isolated_workspace / "msedge.exe"
    fake_chrome.write_text("stub", encoding="utf-8")

    def _fake_runner(cmd, **kwargs):
        for arg in cmd:
            if arg.startswith("--print-to-pdf="):
                Path(arg.split("=", 1)[1]).write_bytes(b"%PDF-1.4 ok")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    exporter = ChromePdfExporter(executable_path=fake_chrome, runner=_fake_runner)

    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=False,
        pdf_exporter=exporter,
    )

    assert res.cv_html_path is not None and res.cv_html_path.is_file()
    assert res.cv_pdf_path is not None and res.cv_pdf_path.is_file()
    assert res.cv_pdf_warning is None
    assert res.cv_html_path.parent == isolated_workspace / "outputs" / "cv" / "html"
    assert res.cv_pdf_path.parent == isolated_workspace / "outputs" / "cv"
    assert res.cv_pdf_path.stem == res.cv_html_path.stem
    assert res.cv_pdf_path.name == "Alex_Navarro_CV_Santander_Risk_Data.pdf"
    assert list((isolated_workspace / "outputs" / "cv").glob("*.html")) == []

    # Verify print CSS rules for clean 1-page A4 output
    html = res.cv_html_path.read_text(encoding="utf-8")
    assert "@page" in html
    assert "size: A4;" in html
    assert "margin: 10mm 12mm;" in html
    assert "@media print" in html
    assert "break-inside: avoid;" in html

    # Verify tracker preserved legacy row + manual columns AND recorded new cv_pdf_path
    rows = load_tracker_rows(tracker_path)
    assert len(rows) == 2
    legacy_row = next(r for r in rows if r["offer_id"] == "legacy-offer-1")
    assert legacy_row["estado"] == "enviada"
    assert legacy_row["notas"] == "Manual note preserved"
    assert legacy_row["cv_pdf_path"] == ""

    new_row = next(r for r in rows if r["offer_id"] == res.offer.offer_id)
    assert new_row["cv_html_path"] == str(res.cv_html_path)
    assert new_row["cv_pdf_path"] == str(res.cv_pdf_path)

    # Updating manual fields preserves cv_pdf_path
    updated = update_application(tracker_path, res.offer.offer_id, estado="enviada", notas="PDF enviado")
    assert updated.cv_pdf_path == str(res.cv_pdf_path)
    assert updated.estado == "enviada"


def test_pdf_export_degrades_gracefully_preserving_html_when_chrome_unavailable_or_fails(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    # 1. Chrome not available (isolated_workspace + conftest disables host Chrome)
    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=False,
    )
    assert res.cv_html_path is not None and res.cv_html_path.is_file()
    assert res.cv_pdf_path is None
    assert res.cv_pdf_warning is not None
    assert "Chrome/Edge" in res.cv_pdf_warning

    # 2. Chrome returns non-zero or times out -> non-blocking warning, HTML preserved
    fake_chrome = isolated_workspace / "chrome.exe"
    fake_chrome.write_text("stub", encoding="utf-8")

    def _timeout_runner(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=30)

    scored = score_offer(parse_offer(OfferInput(raw_text=_sample_offer_md())), sample_profile)
    built = build_tailored_cv(
        scored,
        sample_master_cv,
        output_dir=isolated_workspace / "outputs" / "cv_fail",
        pdf_exporter=ChromePdfExporter(executable_path=fake_chrome, runner=_timeout_runner),
    )
    assert built is not None
    assert built.html_path is not None and built.html_path.is_file()
    assert built.pdf_path is None
    assert built.pdf_warning is not None
    assert "Timeout" in built.pdf_warning

    # 3. Direct exporter raises ChromePdfExportError when process exits non-zero
    failing_exporter = ChromePdfExporter(
        executable_path=fake_chrome,
        runner=lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="crash"),
    )
    with pytest.raises(ChromePdfExportError):
        export_cv_to_pdf(built.html_path, exporter=failing_exporter)
