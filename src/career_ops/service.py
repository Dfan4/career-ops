"""Clean service facade invoked by the CLI and ready for Phase 2 (Telegram + LLM)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from career_ops.archive import archive_offer
from career_ops.config import (
    WorkspacePaths,
    load_local_env,
    load_master_cv,
    load_profile,
    resolve_master_cv_path,
    resolve_profile_path,
)
from career_ops.cv_builder import CVPageBudget, build_tailored_cv
from career_ops.drafts import write_draft
from career_ops.market import analyze_market_from_tracker
from career_ops.models import (
    REC_DISCARD,
    CandidateProfile,
    EvaluationResult,
    MarketReport,
    OfferInput,
    TrackerRecord,
    TrackerStatus,
)
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.tracker import (
    get_tracker_status,
    update_application as _tracker_update_application,
    upsert_evaluation,
)


def evaluate_offer_text(
    raw_text: str,
    *,
    source_name: str = "inline",
    metadata_overrides: dict[str, str] | None = None,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    dry_run: bool = False,
    cv_budget: CVPageBudget | None = None,
    now: datetime | None = None,
) -> EvaluationResult:
    """Evaluate raw offer text and optionally persist archive, ATS CV, draft, and tracker."""
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    active_profile = profile or load_profile(
        resolve_profile_path(root, explicit_path=profile_path)
    )
    offer = parse_offer(
        OfferInput(
            raw_text=raw_text,
            source_name=source_name,
            metadata_overrides=metadata_overrides or {},
        )
    )
    result = score_offer(offer, active_profile)

    if dry_run:
        return result

    archive_path, _ = archive_offer(offer, paths.archive_dir, archived_at=now)
    result.archive_path = archive_path

    if result.recommendation != REC_DISCARD:
        resolved_cv_path = resolve_master_cv_path(root, explicit_path=master_cv_path)
        if resolved_cv_path is not None:
            master_cv = load_master_cv(resolved_cv_path)
            built_cv = build_tailored_cv(
                result,
                master_cv,
                budget=cv_budget,
                output_dir=paths.cv_dir,
            )
            if built_cv is not None:
                result.cv_html_path = built_cv.html_path

    result.draft_path = write_draft(result, paths.drafts_dir)
    upsert_evaluation(result, paths.tracker_path, now=now)
    return result


def evaluate_offer_file(
    offer_path: Path,
    *,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    dry_run: bool = False,
    cv_budget: CVPageBudget | None = None,
    now: datetime | None = None,
) -> EvaluationResult:
    """Evaluate a specific Markdown offer file (allows *.example.md when passed explicitly)."""
    resolved_offer = offer_path.resolve()
    if not resolved_offer.is_file():
        raise FileNotFoundError(f"Archivo de oferta no encontrado: '{resolved_offer}'")
    raw_text = resolved_offer.read_text(encoding="utf-8")
    return evaluate_offer_text(
        raw_text,
        source_name=resolved_offer.name,
        base_dir=base_dir,
        profile=profile,
        profile_path=profile_path,
        master_cv_path=master_cv_path,
        dry_run=dry_run,
        cv_budget=cv_budget,
        now=now,
    )


def evaluate_inbox(
    inbox_dir: Path | None = None,
    *,
    include_examples: bool = False,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    dry_run: bool = False,
    cv_budget: CVPageBudget | None = None,
    now: datetime | None = None,
) -> list[EvaluationResult]:
    """Scan a directory of Markdown offers and evaluate them.

    By default ignores '*.example.md' templates so example files never pollute real runs.
    """
    root = (base_dir or Path.cwd()).resolve()
    paths = WorkspacePaths.from_base_dir(root)
    target_dir = (inbox_dir or paths.inbox_dir).resolve()
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Directorio inbox no encontrado: '{target_dir}'")

    offer_files = sorted(
        p
        for p in target_dir.glob("*.md")
        if p.is_file() and (include_examples or not p.name.lower().endswith(".example.md"))
    )

    results: list[EvaluationResult] = []
    for offer_file in offer_files:
        results.append(
            evaluate_offer_file(
                offer_file,
                base_dir=root,
                profile=profile,
                profile_path=profile_path,
                master_cv_path=master_cv_path,
                dry_run=dry_run,
                cv_budget=cv_budget,
                now=now,
            )
        )
    return results


def update_application(
    offer_id: str,
    *,
    estado: str | None = None,
    fecha_envio: str | None = None,
    cv_version: str | None = None,
    notas: str | None = None,
    base_dir: Path | None = None,
    tracker_path: Path | None = None,
) -> TrackerRecord:
    """Update manual tracking fields for an application by offer_id (ready for CLI & Telegram)."""
    root = (base_dir or Path.cwd()).resolve()
    paths = WorkspacePaths.from_base_dir(root)
    target_tracker = (tracker_path or paths.tracker_path).resolve()
    return _tracker_update_application(
        target_tracker,
        offer_id,
        estado=estado,
        fecha_envio=fecha_envio,
        cv_version=cv_version,
        notas=notas,
    )


def get_status(
    *,
    base_dir: Path | None = None,
    profile_path: Path | None = None,
    tracker_path: Path | None = None,
    weekly_limit: int | None = None,
    reference_date: date | None = None,
) -> TrackerStatus:
    """Return tracker summary counts and weekly application quota status."""
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)
    target_tracker = (tracker_path or paths.tracker_path).resolve()

    if weekly_limit is None:
        try:
            prof = load_profile(resolve_profile_path(root, explicit_path=profile_path))
            effective_limit = prof.weekly_quota
        except FileNotFoundError:
            effective_limit = 10
    else:
        effective_limit = weekly_limit

    return get_tracker_status(
        target_tracker,
        weekly_limit=effective_limit,
        reference_date=reference_date,
    )


def get_market_report(
    *,
    base_dir: Path | None = None,
    tracker_path: Path | None = None,
    top_n: int = 15,
) -> MarketReport:
    """Generate market skills demand & gap frequency report from tracker history."""
    root = (base_dir or Path.cwd()).resolve()
    paths = WorkspacePaths.from_base_dir(root)
    target_tracker = (tracker_path or paths.tracker_path).resolve()
    return analyze_market_from_tracker(target_tracker, top_n=top_n)
