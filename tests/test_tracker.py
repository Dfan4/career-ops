"""Unit tests for idempotent CSV tracker, manual update_application, and weekly quota."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from career_ops.models import CandidateProfile, OfferInput
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.tracker import (
    calculate_weekly_quota,
    load_tracker_rows,
    update_application,
    upsert_evaluation,
)


def _make_result(company: str, title: str, profile: CandidateProfile):
    raw = f"""---
title: {title}
company: {company}
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Requisitos: SQL, Python, Power BI y Excel.
"""
    return score_offer(parse_offer(OfferInput(raw_text=raw)), profile)


def test_tracker_idempotency_preserves_manual_columns(
    tmp_path: Path, sample_profile: CandidateProfile
) -> None:
    tracker_path = tmp_path / "applications.csv"
    res = _make_result("Visa", "Junior Data Analyst", sample_profile)

    first = upsert_evaluation(
        res,
        tracker_path,
        now=datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc),
    )
    updated = update_application(
        tracker_path,
        first.offer_id,
        estado="enviada",
        fecha_envio="2026-12-15",
        cv_version="cv-visa-v1",
        notas="Enviada vía portal oficial",
    )
    assert updated.estado == "enviada"
    assert updated.fecha_envio == "2026-12-15"

    # Re-evaluate the exact same offer later: no duplicate row, manual fields preserved
    second = upsert_evaluation(
        res,
        tracker_path,
        now=datetime(2026, 12, 17, 18, 0, tzinfo=timezone.utc),
    )
    rows = load_tracker_rows(tracker_path)
    assert len(rows) == 1
    assert second.first_seen_at == first.first_seen_at
    assert second.last_evaluated_at != first.last_evaluated_at
    assert second.estado == "enviada"
    assert second.fecha_envio == "2026-12-15"
    assert second.cv_version == "cv-visa-v1"
    assert second.notas == "Enviada vía portal oficial"


def test_update_application_partial_and_error_cases(
    tmp_path: Path, sample_profile: CandidateProfile
) -> None:
    tracker_path = tmp_path / "applications.csv"
    res = _make_result("Stripe", "Junior Operations Analyst", sample_profile)
    upsert_evaluation(res, tracker_path)

    rec1 = update_application(
        tracker_path,
        res.offer.offer_id,
        estado="enviada",
        fecha_envio="2026-12-16",
        cv_version="v1",
    )
    # Update only estado & notas -> fecha_envio and cv_version remain intact
    rec2 = update_application(
        tracker_path,
        res.offer.offer_id,
        estado="entrevista",
        notas="Primera llamada HR confirmada",
    )
    assert rec2.estado == "entrevista"
    assert rec2.fecha_envio == rec1.fecha_envio == "2026-12-16"
    assert rec2.cv_version == "v1"
    assert rec2.notas == "Primera llamada HR confirmada"

    with pytest.raises(ValueError):
        update_application(tracker_path, res.offer.offer_id, fecha_envio="16-12-2026")

    with pytest.raises(KeyError):
        update_application(tracker_path, "non-existent-offer-id", estado="descartada")


def test_weekly_quota_counts_only_current_iso_week(
    tmp_path: Path, sample_profile: CandidateProfile
) -> None:
    tracker_path = tmp_path / "applications.csv"
    # Reference week: Monday 2026-12-14 .. Sunday 2026-12-20
    ref = date(2026, 12, 17)

    # 10 applications sent in current week
    for idx in range(10):
        res = _make_result(f"Empresa {idx}", "Junior Data Analyst", sample_profile)
        upsert_evaluation(res, tracker_path)
        sent_day = date(2026, 12, 14 + (idx % 7)).isoformat()
        update_application(tracker_path, res.offer.offer_id, estado="enviada", fecha_envio=sent_day)

    # 2 applications sent in previous week (must NOT count toward current week)
    for idx in range(2):
        res = _make_result(f"Empresa Anterior {idx}", "Junior BI Analyst", sample_profile)
        upsert_evaluation(res, tracker_path)
        update_application(
            tracker_path,
            res.offer.offer_id,
            estado="enviada",
            fecha_envio="2026-12-10",
        )

    quota = calculate_weekly_quota(tracker_path, weekly_limit=10, reference_date=ref)
    assert quota.week_start == "2026-12-14"
    assert quota.week_end == "2026-12-20"
    assert quota.sent_this_week == 10
    assert quota.remaining == 0
    assert quota.quota_reached is True
