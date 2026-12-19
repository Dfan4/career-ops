"""End-to-end offline tests for service.py and unified CLI (evaluate, status, update, market)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from career_ops.cli import main as cli_main
from career_ops.service import evaluate_inbox, evaluate_offer_file, update_application


def test_evaluate_inbox_ignores_example_files_by_default(isolated_workspace: Path) -> None:
    inbox = isolated_workspace / "data" / "inbox"
    example_file = inbox / "template.example.md"
    real_file = inbox / "real_offer.md"

    sample_text = """---
title: Junior Data Analyst
company: Amadeus
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. SQL, Python, Power BI, Excel y ETL.
"""
    example_file.write_text(sample_text, encoding="utf-8")
    real_file.write_text(
        sample_text.replace("Amadeus", "Telefónica"),
        encoding="utf-8",
    )

    # Directory scan ignores *.example.md by default
    inbox_results = evaluate_inbox(base_dir=isolated_workspace)
    assert len(inbox_results) == 1
    assert inbox_results[0].offer.company == "Telefónica"

    # Passing *.example.md explicitly by file path IS allowed
    explicit_res = evaluate_offer_file(
        example_file,
        base_dir=isolated_workspace,
        dry_run=True,
    )
    assert explicit_res.offer.company == "Amadeus"
    assert explicit_res.archive_path is None


def test_dry_run_writes_zero_files(isolated_workspace: Path, capsys) -> None:
    offer_file = isolated_workspace / "data" / "inbox" / "sample.example.md"
    offer_file.write_text(
        """---
title: Junior Data & BI Analyst
company: Roche
location: Madrid
modality: Híbrido
---
Buscamos Junior Data & BI Analyst en Madrid modalidad híbrida con 0-2 años de experiencia.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado y procesos ETL para reporting corporativo.
Idiomas: español e inglés B2.
""",
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "evaluate",
            str(offer_file),
            "--base-dir",
            str(isolated_workspace),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["recommendation"] == "APLICAR_YA"
    assert payload[0]["archive_path"] is None
    assert payload[0]["draft_path"] is None
    assert payload[0]["cv_html_path"] is None

    assert list((isolated_workspace / "data" / "archive").glob("*.md")) == []
    assert not (isolated_workspace / "data" / "tracker" / "applications.csv").exists()
    assert list((isolated_workspace / "outputs" / "drafts").glob("*.md")) == []
    assert list((isolated_workspace / "outputs" / "cv").glob("*.html")) == []
    assert not (isolated_workspace / "outputs" / "cv" / "html").exists()


def test_cli_end_to_end_evaluate_update_status_market(
    isolated_workspace: Path, capsys
) -> None:
    offer_file = isolated_workspace / "data" / "inbox" / "roche_real.md"
    offer_file.write_text(
        """---
title: Junior Data & BI Analyst
company: Roche
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Requisitos: SQL, Python, Power BI, Excel, dbt.
""",
        encoding="utf-8",
    )

    # 1. evaluate inbox
    assert cli_main(["evaluate", "--base-dir", str(isolated_workspace)]) == 0
    eval_out = capsys.readouterr().out
    assert "Roche" in eval_out

    # Verify archive, draft, CV HTML (in outputs/cv/html/), and tracker created
    archived = list((isolated_workspace / "data" / "archive").glob("*.md"))
    drafts = list((isolated_workspace / "outputs" / "drafts").glob("*.md"))
    cvs = list((isolated_workspace / "outputs" / "cv" / "html").glob("*.html"))
    assert len(archived) == 1
    assert len(drafts) == 1
    assert len(cvs) == 1
    assert list((isolated_workspace / "outputs" / "cv").glob("*.html")) == []
    offer_id = archived[0].stem

    # 2. update via CLI & service
    assert (
        cli_main(
            [
                "update",
                offer_id,
                "--estado",
                "enviada",
                "--fecha-envio",
                "2026-12-17",
                "--cv-version",
                "roche-ats-v1",
                "--notas",
                "Enviada sin incidencias",
                "--base-dir",
                str(isolated_workspace),
            ]
        )
        == 0
    )
    upd_out = capsys.readouterr().out
    assert "estado=enviada" in upd_out

    rec = update_application(
        offer_id,
        estado="entrevista",
        base_dir=isolated_workspace,
    )
    assert rec.estado == "entrevista"
    assert rec.cv_version == "roche-ats-v1"

    # 3. status
    assert cli_main(["status", "--base-dir", str(isolated_workspace)]) == 0
    status_out = capsys.readouterr().out
    assert "Total ofertas  : 1" in status_out
    assert "entrevista" in status_out

    # 4. market
    assert cli_main(["market", "--base-dir", str(isolated_workspace)]) == 0
    market_out = capsys.readouterr().out
    assert "SQL" in market_out
    assert "dbt" in market_out


def test_python_module_cli_emits_no_runtime_warning(isolated_workspace: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env_pythonpath = str(repo_root / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = env_pythonpath
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "career_ops.cli", "status", "--base-dir", str(isolated_workspace)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeWarning" not in proc.stderr
