"""Idempotent CSV application tracker preserving manual columns and weekly quota."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from career_ops.models import (
    STATUS_PENDING,
    EvaluationResult,
    TrackerRecord,
    TrackerStatus,
    WeeklyQuotaStatus,
)

TRACKER_FIELDNAMES: tuple[str, ...] = (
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
    "cv_pdf_path",
    "first_seen_at",
    "last_evaluated_at",
    # Manual columns preserved across re-evaluations
    "estado",
    "fecha_envio",
    "cv_version",
    "notas",
)

MANUAL_COLUMNS: tuple[str, ...] = ("estado", "fecha_envio", "cv_version", "notas")


def _join_list(values: list[str]) -> str:
    return "; ".join(v.strip() for v in values if v.strip())


def _row_to_record(row: dict[str, str]) -> TrackerRecord:
    return TrackerRecord(
        offer_id=row.get("offer_id", ""),
        title=row.get("title", ""),
        company=row.get("company", ""),
        company_type=row.get("company_type", ""),
        location=row.get("location", ""),
        modality=row.get("modality", ""),
        score=int(row.get("score") or 0),
        recommendation=row.get("recommendation", ""),
        red_flags=row.get("red_flags", ""),
        matched_skills=row.get("matched_skills", ""),
        missing_skills=row.get("missing_skills", ""),
        archive_path=row.get("archive_path", ""),
        draft_path=row.get("draft_path", ""),
        cv_html_path=row.get("cv_html_path", ""),
        cv_pdf_path=row.get("cv_pdf_path", ""),
        first_seen_at=row.get("first_seen_at", ""),
        last_evaluated_at=row.get("last_evaluated_at", ""),
        estado=row.get("estado") or STATUS_PENDING,
        fecha_envio=row.get("fecha_envio", ""),
        cv_version=row.get("cv_version", ""),
        notas=row.get("notas", ""),
    )


def _record_to_row(rec: TrackerRecord) -> dict[str, str]:
    return {
        "offer_id": rec.offer_id,
        "title": rec.title,
        "company": rec.company,
        "company_type": rec.company_type,
        "location": rec.location,
        "modality": rec.modality,
        "score": str(rec.score),
        "recommendation": rec.recommendation,
        "red_flags": rec.red_flags,
        "matched_skills": rec.matched_skills,
        "missing_skills": rec.missing_skills,
        "archive_path": rec.archive_path,
        "draft_path": rec.draft_path,
        "cv_html_path": rec.cv_html_path,
        "cv_pdf_path": rec.cv_pdf_path,
        "first_seen_at": rec.first_seen_at,
        "last_evaluated_at": rec.last_evaluated_at,
        "estado": rec.estado,
        "fecha_envio": rec.fecha_envio,
        "cv_version": rec.cv_version,
        "notas": rec.notas,
    }


def load_tracker_rows(tracker_path: Path) -> list[dict[str, str]]:
    """Read all rows from applications.csv (returns empty list if file does not exist)."""
    if not tracker_path.is_file():
        return []
    with tracker_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {field: (row.get(field) or "") for field in TRACKER_FIELDNAMES}
            if cleaned["offer_id"]:
                rows.append(cleaned)
        return rows


def _write_tracker_rows(tracker_path: Path, rows: list[dict[str, str]]) -> None:
    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    with tracker_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRACKER_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _validate_iso_date(date_str: str) -> str:
    cleaned = date_str.strip()
    if not cleaned:
        return ""
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Formato de fecha_envio inválido: '{date_str}'. Usa YYYY-MM-DD."
        ) from exc
    return parsed.isoformat()


def upsert_evaluation(
    result: EvaluationResult,
    tracker_path: Path,
    *,
    now: datetime | None = None,
) -> TrackerRecord:
    """Insert or update an evaluation row idempotently by offer_id.

    Manual columns (estado, fecha_envio, cv_version, notas) and first_seen_at are
    strictly preserved when re-evaluating an existing offer_id.
    """
    ts = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    rows = load_tracker_rows(tracker_path)

    existing_index: int | None = None
    for idx, row in enumerate(rows):
        if row["offer_id"] == result.offer.offer_id:
            existing_index = idx
            break

    if existing_index is not None:
        existing = rows[existing_index]
        first_seen_at = existing.get("first_seen_at") or ts
        estado = existing.get("estado") or STATUS_PENDING
        fecha_envio = existing.get("fecha_envio", "")
        cv_version = existing.get("cv_version", "")
        notas = existing.get("notas", "")
    else:
        first_seen_at = ts
        estado = STATUS_PENDING
        fecha_envio = ""
        cv_version = ""
        notas = ""

    record = TrackerRecord(
        offer_id=result.offer.offer_id,
        title=result.offer.title,
        company=result.offer.company,
        company_type=result.company_type,
        location=result.offer.location,
        modality=result.offer.modality,
        score=result.score,
        recommendation=result.recommendation,
        red_flags=_join_list(result.red_flags),
        matched_skills=_join_list(result.matched_skills),
        missing_skills=_join_list(result.missing_skills),
        archive_path=str(result.archive_path) if result.archive_path else "",
        draft_path=str(result.draft_path) if result.draft_path else "",
        cv_html_path=str(result.cv_html_path) if result.cv_html_path else "",
        cv_pdf_path=str(result.cv_pdf_path) if result.cv_pdf_path else "",
        first_seen_at=first_seen_at,
        last_evaluated_at=ts,
        estado=estado,
        fecha_envio=fecha_envio,
        cv_version=cv_version,
        notas=notas,
    )

    new_row = _record_to_row(record)
    if existing_index is not None:
        rows[existing_index] = new_row
    else:
        rows.append(new_row)

    _write_tracker_rows(tracker_path, rows)
    return record


def update_application(
    tracker_path: Path,
    offer_id: str,
    *,
    estado: str | None = None,
    fecha_envio: str | None = None,
    cv_version: str | None = None,
    notas: str | None = None,
) -> TrackerRecord:
    """Update manual tracking fields for an existing offer_id without touching other columns."""
    rows = load_tracker_rows(tracker_path)
    target_idx: int | None = None
    for idx, row in enumerate(rows):
        if row["offer_id"] == offer_id:
            target_idx = idx
            break

    if target_idx is None:
        raise KeyError(f"No se encontró ninguna candidatura con offer_id='{offer_id}'.")

    row = rows[target_idx]
    if estado is not None:
        cleaned_estado = estado.strip().lower()
        if not cleaned_estado:
            raise ValueError("El campo 'estado' no puede estar vacío.")
        row["estado"] = cleaned_estado
    if fecha_envio is not None:
        row["fecha_envio"] = _validate_iso_date(fecha_envio)
    if cv_version is not None:
        row["cv_version"] = cv_version.strip()
    if notas is not None:
        row["notas"] = notas.strip()

    rows[target_idx] = row
    _write_tracker_rows(tracker_path, rows)
    return _row_to_record(row)


def calculate_weekly_quota(
    tracker_path: Path,
    *,
    weekly_limit: int = 10,
    reference_date: date | None = None,
) -> WeeklyQuotaStatus:
    """Calculate applications sent in the current ISO week (Monday-Sunday) vs weekly limit."""
    ref = reference_date or date.today()
    week_start = ref - timedelta(days=ref.weekday())
    week_end = week_start + timedelta(days=6)

    rows = load_tracker_rows(tracker_path)
    sent_count = 0
    for row in rows:
        raw_date = row.get("fecha_envio", "").strip()
        if not raw_date:
            continue
        try:
            sent_day = date.fromisoformat(raw_date)
        except ValueError:
            continue
        if week_start <= sent_day <= week_end:
            sent_count += 1

    remaining = max(0, weekly_limit - sent_count)
    return WeeklyQuotaStatus(
        week_start=week_start.isoformat(),
        week_end=week_end.isoformat(),
        sent_this_week=sent_count,
        weekly_limit=weekly_limit,
        remaining=remaining,
        quota_reached=sent_count >= weekly_limit,
    )


def get_tracker_status(
    tracker_path: Path,
    *,
    weekly_limit: int = 10,
    reference_date: date | None = None,
) -> TrackerStatus:
    """Return summary counts and weekly quota status from applications.csv."""
    rows = load_tracker_rows(tracker_path)
    by_rec = dict(Counter(row.get("recommendation", "SIN_DATO") for row in rows))
    by_estado = dict(Counter(row.get("estado") or STATUS_PENDING for row in rows))
    quota = calculate_weekly_quota(
        tracker_path,
        weekly_limit=weekly_limit,
        reference_date=reference_date,
    )
    return TrackerStatus(
        total_offers=len(rows),
        by_recommendation=by_rec,
        by_estado=by_estado,
        quota=quota,
        tracker_path=tracker_path,
    )
