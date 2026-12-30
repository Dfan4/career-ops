"""Clean service facade invoked by the CLI and ready for Phase 2 (Telegram + LLM)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import re
import time

from career_ops.ai_advisor import GeminiOfferAdvisor, OfferAIAdvisor
from career_ops.archive import archive_offer
from career_ops.collectors import (
    ATSCollector,
    BaseCollector,
    JobSpyCollector,
    is_ignored_company,
    normalize_url,
)
from career_ops.config import (
    TelegramSettings,
    WorkspacePaths,
    load_ai_settings,
    load_collectors_config,
    load_local_env,
    load_master_cv,
    load_profile,
    load_telegram_settings,
    resolve_chrome_path,
    resolve_collectors_config_path,
    resolve_master_cv_path,
    resolve_profile_path,
)
from career_ops.cv_builder import (
    CVPageBudget,
    ChromePdfExporter,
    PdfExporter,
    build_tailored_cv,
    select_verified_achievements_for_offer,
)
from career_ops.drafts import write_draft
from career_ops.market import analyze_market_from_tracker
from career_ops.models import (
    AI_STATUS_DISABLED,
    AI_STATUS_OK,
    QUEUE_STATUS_PRESENTED,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_SKIPPED,
    REC_DISCARD,
    STATUS_DISCARDED,
    STATUS_PENDING,
    STATUS_SENT,
    AIAdvisoryReport,
    BuiltCV,
    CandidateProfile,
    CandidateQueueRecord,
    CollectedOffer,
    CollectionReport,
    CollectorError,
    CollectorsConfig,
    DailyRunReport,
    EvaluationResult,
    MarketReport,
    OfferData,
    OfferInput,
    RefreshCVItem,
    RefreshCVsReport,
    SeenOfferRecord,
    SkipResult,
    TelegramNotificationResult,
    TelegramSyncReport,
    TrackerRecord,
    TrackerStatus,
)
from career_ops.parser import canonical_entity_key, parse_offer, parse_offer_file
from career_ops.scorer import (
    MIN_USEFUL_DESCRIPTION_CHARS,
    extract_useful_description,
    is_incomplete_description_result,
    score_offer,
)
from career_ops.telegram_bot import (
    ACTION_APPLY,
    ACTION_DISCARD,
    ACTION_SKIP,
    TelegramAPIError,
    TelegramBotClient,
    decode_callback_data,
    escape_html,
    extract_update_chat_id,
    format_cv_usage_message,
    format_daily_zero_summary,
    format_help_message,
    format_manual_cv_caption,
    format_status_message,
    is_authorized_chat,
    load_telegram_state,
    parse_manual_cv_command,
    redact_telegram_token,
    save_telegram_state,
)
from career_ops.tracker import (
    get_tracker_status,
    load_tracker_rows,
    update_application as _tracker_update_application,
    upsert_evaluation,
)

logger = logging.getLogger(__name__)


def _run_cv_generation_pipeline(
    result: EvaluationResult,
    *,
    root: Path,
    paths: WorkspacePaths,
    active_profile: CandidateProfile,
    master_cv: dict,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    allow_discarded: bool = False,
) -> BuiltCV | None:
    """Run the unified verified achievement selector + optional AI advisor + ATS HTML/PDF builder."""
    selected_achievements = select_verified_achievements_for_offer(
        result,
        master_cv,
        budget=cv_budget,
        allow_discarded=allow_discarded,
    )

    headline_override: str | None = None
    summary_override: str | None = None
    bullet_overrides: dict[str, str] | None = None
    if not use_ai:
        result.ai_advisory = AIAdvisoryReport(
            status=AI_STATUS_DISABLED,
            model="",
            reason="Capa IA desactivada (--no-ai).",
        )
    else:
        active_advisor = ai_advisor or GeminiOfferAdvisor(
            load_ai_settings(root, use_ai=True)
        )
        advisory = active_advisor.advise(
            result,
            master_cv,
            selected_achievements,
            profile=active_profile,
        )
        result.ai_advisory = advisory
        if advisory.status == AI_STATUS_OK:
            headline_override = advisory.tailored_headline
            summary_override = advisory.tailored_cv_summary
            bullet_overrides = advisory.tailored_bullets or None

    active_pdf_exporter: PdfExporter | None = None
    if export_pdf:
        active_pdf_exporter = (
            pdf_exporter
            if pdf_exporter is not None
            else ChromePdfExporter(resolve_chrome_path(root))
        )

    built_cv = build_tailored_cv(
        result,
        master_cv,
        budget=cv_budget,
        output_dir=paths.cv_dir,
        headline_override=headline_override,
        summary_override=summary_override,
        bullet_overrides=bullet_overrides,
        pdf_exporter=active_pdf_exporter,
        allow_discarded=allow_discarded,
    )
    if built_cv is not None:
        result.cv_html_path = built_cv.html_path
        result.cv_pdf_path = built_cv.pdf_path
        result.cv_pdf_warning = built_cv.pdf_warning
    return built_cv


def generate_manual_cv(
    company: str,
    title: str,
    description: str,
    *,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
) -> EvaluationResult:
    """Generate an on-demand tailored ATS CV (HTML + PDF) in total isolation from daily queue/tracker/archive."""
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    active_profile = profile or load_profile(
        resolve_profile_path(root, explicit_path=profile_path)
    )
    resolved_cv_path = resolve_master_cv_path(root, explicit_path=master_cv_path)
    if resolved_cv_path is None:
        raise FileNotFoundError(
            f"No se encontró master_cv.json ni master_cv.example.json en '{paths.data_dir}'."
        )
    master_cv = load_master_cv(resolved_cv_path)

    offer = parse_offer(
        OfferInput(
            raw_text=description,
            source_name="telegram:manual_cv",
            metadata_overrides={
                "company": company.strip(),
                "title": title.strip(),
            },
        )
    )
    result = score_offer(offer, active_profile)

    _run_cv_generation_pipeline(
        result,
        root=root,
        paths=paths,
        active_profile=active_profile,
        master_cv=master_cv,
        cv_budget=cv_budget,
        use_ai=use_ai,
        ai_advisor=ai_advisor,
        pdf_exporter=pdf_exporter,
        export_pdf=export_pdf,
        allow_discarded=True,
    )
    return result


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
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    record_in_tracker: bool = True,
    now: datetime | None = None,
) -> EvaluationResult:
    """Evaluate raw offer text and optionally persist archive, hybrid AI insights, ATS CV (HTML/PDF), draft, and tracker."""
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
            _run_cv_generation_pipeline(
                result,
                root=root,
                paths=paths,
                active_profile=active_profile,
                master_cv=master_cv,
                cv_budget=cv_budget,
                use_ai=use_ai,
                ai_advisor=ai_advisor,
                pdf_exporter=pdf_exporter,
                export_pdf=export_pdf,
                allow_discarded=False,
            )

    result.draft_path = write_draft(result, paths.drafts_dir)
    if record_in_tracker:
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
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    record_in_tracker: bool = True,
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
        use_ai=use_ai,
        ai_advisor=ai_advisor,
        pdf_exporter=pdf_exporter,
        export_pdf=export_pdf,
        record_in_tracker=record_in_tracker,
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
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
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
                use_ai=use_ai,
                ai_advisor=ai_advisor,
                pdf_exporter=pdf_exporter,
                export_pdf=export_pdf,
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


_ARCHIVE_OFFER_ID_RE = re.compile(r"<!--\s*offer_id:\s*(.+?)\s*-->")
_ARCHIVE_URL_RE = re.compile(r"<!--\s*url:\s*(.+?)\s*-->")


def load_seen_offers(seen_offers_path: Path) -> list[SeenOfferRecord]:
    """Load lightweight deduplication records from data/tracker/seen_offers.jsonl."""
    if not seen_offers_path.is_file():
        return []
    records: list[SeenOfferRecord] = []
    for line in seen_offers_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        offer_id = str(item.get("offer_id") or "").strip()
        if not offer_id:
            continue
        records.append(
            SeenOfferRecord(
                offer_id=offer_id,
                normalized_url=str(item.get("normalized_url") or "").strip(),
                seen_at=str(item.get("seen_at") or "").strip(),
                score=int(item.get("score") or 0),
                recommendation=str(item.get("recommendation") or "").strip(),
                title=str(item.get("title") or "").strip(),
                company=str(item.get("company") or "").strip(),
                source=str(item.get("source") or "").strip(),
            )
        )
    return records


def append_seen_offers(
    seen_offers_path: Path,
    records: list[SeenOfferRecord],
) -> int:
    """Append newly evaluated offer records to seen_offers.jsonl."""
    if not records:
        return 0
    seen_offers_path.parent.mkdir(parents=True, exist_ok=True)
    with seen_offers_path.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            payload = {
                "offer_id": rec.offer_id,
                "normalized_url": rec.normalized_url,
                "seen_at": rec.seen_at,
                "score": rec.score,
                "recommendation": rec.recommendation,
                "title": rec.title,
                "company": rec.company,
                "source": rec.source,
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(records)


def load_candidates_queue(queue_path: Path) -> list[CandidateQueueRecord]:
    """Load on-demand replacement queue records from data/tracker/candidates_queue.jsonl."""
    if not queue_path.is_file():
        return []
    records: list[CandidateQueueRecord] = []
    for line in queue_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        rec = CandidateQueueRecord.from_dict(item)
        if rec.offer_id:
            records.append(rec)
    return records


def save_candidates_queue(
    queue_path: Path,
    records: list[CandidateQueueRecord],
) -> None:
    """Persist candidate queue records ordered by descending score."""
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (-r.score, r.offer_id))
    with queue_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in ordered:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def get_candidate_queue(
    *,
    base_dir: Path | None = None,
    include_all: bool = False,
) -> list[CandidateQueueRecord]:
    """Return candidate queue records ordered by score (pending queued only by default)."""
    root = (base_dir or Path.cwd()).resolve()
    paths = WorkspacePaths.from_base_dir(root)
    records = load_candidates_queue(paths.candidates_queue_path)
    records.sort(key=lambda r: (-r.score, r.offer_id))
    if include_all:
        return records
    return [r for r in records if r.status == QUEUE_STATUS_QUEUED]


def _sync_queue_record_artifacts(
    rec: CandidateQueueRecord,
    result: EvaluationResult,
) -> None:
    """Copy materialized artifact paths & AI observability metadata onto a CandidateQueueRecord."""
    rec.archive_path = str(result.archive_path) if result.archive_path else ""
    rec.draft_path = str(result.draft_path) if result.draft_path else ""
    rec.cv_html_path = str(result.cv_html_path) if result.cv_html_path else ""
    rec.cv_pdf_path = str(result.cv_pdf_path) if result.cv_pdf_path else ""
    rec.cv_pdf_warning = str(result.cv_pdf_warning or "")
    if result.ai_advisory is not None:
        rec.ai_status = str(result.ai_advisory.status or "")
        rec.ai_model = str(result.ai_advisory.model or "")
        rec.ai_reason = str(result.ai_advisory.reason or "")


def skip_offer(
    offer_id: str,
    *,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    now: datetime | None = None,
) -> SkipResult:
    """Mark an offer as skipped (queue) & descartada (tracker), and promote next queued candidate."""
    cleaned_id = offer_id.strip()
    if not cleaned_id:
        raise ValueError("El parámetro offer_id no puede estar vacío.")

    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    queue_records = load_candidates_queue(paths.candidates_queue_path)
    tracker_rows = load_tracker_rows(paths.tracker_path)

    queue_rec = next((r for r in queue_records if r.offer_id == cleaned_id), None)
    in_tracker = any(row.get("offer_id") == cleaned_id for row in tracker_rows)

    if queue_rec is None and not in_tracker:
        raise KeyError(
            f"No se encontró ninguna oferta con offer_id='{cleaned_id}' ni en la cola ni en el tracker."
        )

    if queue_rec is not None and queue_rec.status == QUEUE_STATUS_SKIPPED:
        raise ValueError(
            f"La oferta '{cleaned_id}' ya fue rechazada (skipped) anteriormente."
        )

    ts = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")

    if queue_rec is not None:
        queue_rec.status = QUEUE_STATUS_SKIPPED
        queue_rec.updated_at = ts

    if in_tracker:
        _tracker_update_application(
            paths.tracker_path,
            cleaned_id,
            estado=STATUS_DISCARDED,
        )

    pending = [
        r
        for r in queue_records
        if r.status == QUEUE_STATUS_QUEUED and r.offer_id != cleaned_id
    ]
    pending.sort(key=lambda r: (-r.score, r.offer_id))

    if not pending:
        if queue_records:
            save_candidates_queue(paths.candidates_queue_path, queue_records)
        return SkipResult(
            skipped_offer_id=cleaned_id,
            skipped_in_queue=queue_rec is not None,
            skipped_in_tracker=in_tracker,
            promoted=None,
            remaining_queued=0,
            message=(
                f"Oferta '{cleaned_id}' marcada como descartada. "
                "No quedan más ofertas candidatas en cola por encima del umbral."
            ),
        )

    next_rec = pending[0]
    md_content = next_rec.raw_markdown
    if not md_content.strip():
        md_content = CollectedOffer(
            title=next_rec.title,
            company=next_rec.company,
            location=next_rec.location,
            modality=next_rec.modality,
            url=next_rec.url,
            source=next_rec.source,
            description="",
        ).to_markdown()

    paths.inbox_dir.mkdir(parents=True, exist_ok=True)
    inbox_file = paths.inbox_dir / f"{next_rec.offer_id}.md"
    if not inbox_file.is_file():
        inbox_file.write_text(md_content, encoding="utf-8")

    existing_draft = Path(next_rec.draft_path) if next_rec.draft_path else None
    existing_html = Path(next_rec.cv_html_path) if next_rec.cv_html_path else None
    existing_pdf = Path(next_rec.cv_pdf_path) if next_rec.cv_pdf_path else None
    existing_archive = Path(next_rec.archive_path) if next_rec.archive_path else None

    draft_ready = bool(existing_draft and existing_draft.is_file())
    pdf_ready = bool(existing_pdf and existing_pdf.is_file())
    html_ready = bool(existing_html and existing_html.is_file())
    can_reuse_prematerialized = draft_ready and (
        pdf_ready if export_pdf else (pdf_ready or html_ready)
    )

    if can_reuse_prematerialized:
        # Reuse pre-materialized draft + CV HTML/PDF directly without re-calling Gemini or Chrome
        promoted = evaluate_offer_text(
            md_content,
            source_name=inbox_file.name,
            base_dir=root,
            profile=profile,
            profile_path=profile_path,
            dry_run=True,
            cv_budget=cv_budget,
            use_ai=False,
            export_pdf=False,
            now=now,
        )
        if existing_archive and existing_archive.is_file():
            promoted.archive_path = existing_archive
        else:
            archive_path, _ = archive_offer(promoted.offer, paths.archive_dir, archived_at=now)
            promoted.archive_path = archive_path
        promoted.draft_path = existing_draft
        promoted.cv_html_path = existing_html if html_ready else None
        promoted.cv_pdf_path = existing_pdf if pdf_ready else None
        promoted.cv_pdf_warning = next_rec.cv_pdf_warning or None
        if next_rec.ai_status:
            promoted.ai_advisory = AIAdvisoryReport(
                status=next_rec.ai_status,
                model=next_rec.ai_model,
                reason=next_rec.ai_reason,
            )
        upsert_evaluation(promoted, paths.tracker_path, now=now)
    else:
        # On-demand materialization fallback (e.g. offer #7 beyond pre-materialized reserve)
        inbox_file.write_text(md_content, encoding="utf-8")
        promoted = evaluate_offer_file(
            inbox_file,
            base_dir=root,
            profile=profile,
            profile_path=profile_path,
            master_cv_path=master_cv_path,
            dry_run=False,
            cv_budget=cv_budget,
            use_ai=use_ai,
            ai_advisor=ai_advisor,
            pdf_exporter=pdf_exporter,
            export_pdf=export_pdf,
            now=now,
        )

    _sync_queue_record_artifacts(next_rec, promoted)
    next_rec.status = QUEUE_STATUS_PRESENTED
    next_rec.updated_at = ts
    save_candidates_queue(paths.candidates_queue_path, queue_records)

    remaining = sum(1 for r in queue_records if r.status == QUEUE_STATUS_QUEUED)
    return SkipResult(
        skipped_offer_id=cleaned_id,
        skipped_in_queue=queue_rec is not None,
        skipped_in_tracker=in_tracker,
        promoted=promoted,
        remaining_queued=remaining,
        message=(
            f"Oferta '{cleaned_id}' marcada como descartada. "
            f"Promocionada '{promoted.offer.offer_id}' ({promoted.score}/100). "
            f"Quedan {remaining} ofertas en cola."
        ),
    )


def _description_quality(md_text: str) -> tuple[int, int]:
    """Rank offer description completeness: complete (>= MIN_USEFUL_DESCRIPTION_CHARS) then length."""
    useful = extract_useful_description(md_text)
    length = len(useful)
    return (1 if length >= MIN_USEFUL_DESCRIPTION_CHARS else 0, length)


def _build_dedup_index(
    paths: WorkspacePaths,
) -> tuple[set[str], set[str], set[tuple[str, str]]]:
    """Build known (offer_ids, normalized_urls, canonical_entities) across tracker, seen_offers, queue, archive, and inbox."""
    known_ids: set[str] = set()
    known_urls: set[str] = set()
    known_entities: set[tuple[str, str]] = set()

    # 1. Tracker CSV (applications.csv)
    for row in load_tracker_rows(paths.tracker_path):
        oid = row.get("offer_id", "").strip()
        if oid:
            known_ids.add(oid)
        entity_key = canonical_entity_key(row.get("company", ""), row.get("title", ""))
        if entity_key is not None:
            known_entities.add(entity_key)

    # 2. Lightweight seen offers memory (seen_offers.jsonl)
    for rec in load_seen_offers(paths.seen_offers_path):
        if rec.offer_id:
            known_ids.add(rec.offer_id)
        norm_url = normalize_url(rec.normalized_url)
        if norm_url:
            known_urls.add(norm_url)
        entity_key = canonical_entity_key(rec.company, rec.title)
        if entity_key is not None:
            known_entities.add(entity_key)

    # 2b. Candidate replacement queue (candidates_queue.jsonl)
    for qrec in load_candidates_queue(paths.candidates_queue_path):
        if qrec.offer_id:
            known_ids.add(qrec.offer_id)
        norm_url = normalize_url(qrec.normalized_url or qrec.url)
        if norm_url:
            known_urls.add(norm_url)
        entity_key = canonical_entity_key(qrec.company, qrec.title)
        if entity_key is not None:
            known_entities.add(entity_key)

    # 3. Frozen archive (data/archive/*.md)
    if paths.archive_dir.is_dir():
        for md_file in paths.archive_dir.glob("*.md"):
            if not md_file.is_file():
                continue
            known_ids.add(md_file.stem)
            try:
                content = md_file.read_text(encoding="utf-8")
            except OSError:
                continue
            oid_match = _ARCHIVE_OFFER_ID_RE.search(content)
            if oid_match and oid_match.group(1).strip():
                known_ids.add(oid_match.group(1).strip())
            parsed = parse_offer(OfferInput(raw_text=content, source_name=md_file.name))
            entity_key = canonical_entity_key(parsed.company, parsed.title)
            if entity_key is not None:
                known_entities.add(entity_key)
            url_match = _ARCHIVE_URL_RE.search(content)
            if url_match and url_match.group(1).strip():
                norm_url = normalize_url(url_match.group(1).strip())
                if norm_url:
                    known_urls.add(norm_url)
            else:
                norm_url = normalize_url(parsed.url)
                if norm_url:
                    known_urls.add(norm_url)

    # 4. Existing inbox files (data/inbox/*.md, excluding *.example.md)
    if paths.inbox_dir.is_dir():
        for md_file in paths.inbox_dir.glob("*.md"):
            if not md_file.is_file() or md_file.name.lower().endswith(".example.md"):
                continue
            try:
                parsed = parse_offer_file(md_file)
            except OSError:
                continue
            if parsed.offer_id:
                known_ids.add(parsed.offer_id)
            norm_url = normalize_url(parsed.url)
            if norm_url:
                known_urls.add(norm_url)
            entity_key = canonical_entity_key(parsed.company, parsed.title)
            if entity_key is not None:
                known_entities.add(entity_key)

    return known_ids, known_urls, known_entities


def select_eligible_candidates(
    evaluations: list[EvaluationResult],
    *,
    min_score: int = 70,
) -> list[EvaluationResult]:
    """Return all valid candidate offers (score >= min_score, != DESCARTAR, complete description) sorted by score."""
    eligible = [
        res
        for res in evaluations
        if (
            res.score >= min_score
            and res.recommendation != REC_DISCARD
            and not is_incomplete_description_result(res)
        )
    ]
    eligible.sort(key=lambda r: (-r.score, r.offer.offer_id))
    return eligible


def select_daily_top_k(
    evaluations: list[EvaluationResult],
    *,
    top_k: int = 3,
    min_score: int = 70,
) -> list[EvaluationResult]:
    """Select strictly up to top_k offers meeting score >= min_score, != DESCARTAR, and complete description.

    Never pads with offers below min_score, discarded offers, or offers with incomplete/blocked descriptions.
    """
    if top_k <= 0:
        return []
    return select_eligible_candidates(evaluations, min_score=min_score)[:top_k]


def _resolve_collectors(
    source: str,
    injected: list[BaseCollector] | None,
) -> list[BaseCollector]:
    valid_sources = {"all", "jobspy", "ats"}
    cleaned = source.strip().lower()
    if cleaned not in valid_sources:
        raise ValueError(
            f"Fuente inválida: '{source}'. Opciones válidas: all, jobspy, ats."
        )
    if injected is not None:
        if cleaned == "all":
            return list(injected)
        return [c for c in injected if c.name == cleaned]

    if cleaned == "jobspy":
        return [JobSpyCollector()]
    if cleaned == "ats":
        return [ATSCollector()]
    return [JobSpyCollector(), ATSCollector()]


def collect_offers(
    *,
    source: str = "all",
    base_dir: Path | None = None,
    collectors_config: CollectorsConfig | None = None,
    collectors_config_path: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    dry_run: bool = False,
    evaluate: bool = False,
    top_k: int | None = None,
    reserve_k: int = 0,
    min_score: int | None = None,
    collectors: list[BaseCollector] | None = None,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    now: datetime | None = None,
) -> CollectionReport:
    """Ingest offers from configured collectors with filtering, deduplication, and optional Top-K evaluation."""
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    active_config = collectors_config or load_collectors_config(
        resolve_collectors_config_path(root, explicit_path=collectors_config_path)
    )
    effective_top_k = active_config.daily_top_k if top_k is None else top_k
    if effective_top_k < 1:
        raise ValueError("El parámetro --top-k debe ser un entero mayor o igual a 1.")
    effective_reserve_k = int(reserve_k)
    if effective_reserve_k < 0:
        raise ValueError("El parámetro --reserve-k debe ser un entero mayor o igual a 0.")
    effective_min_score = (
        active_config.min_score if min_score is None else min_score
    )

    active_collectors = _resolve_collectors(source, collectors)

    fetched_offers: list[CollectedOffer] = []
    errors: list[CollectorError] = []
    for collector in active_collectors:
        try:
            batch = collector.collect(active_config)
        except Exception as exc:
            errors.append(
                CollectorError(
                    source=collector.name,
                    target="collector",
                    message=str(exc),
                )
            )
            continue
        fetched_offers.extend(batch.offers)
        errors.extend(batch.errors)

    known_ids, known_urls, known_entities = _build_dedup_index(paths)

    ignored_company_count = 0
    duplicate_count = 0
    accepted: list[tuple[CollectedOffer, str, str, str]] = []
    batch_id_to_idx: dict[str, int] = {}
    batch_url_to_idx: dict[str, int] = {}
    batch_entity_to_idx: dict[tuple[str, str], int] = {}

    for offer in fetched_offers:
        if is_ignored_company(offer.company, active_config.ignore_companies):
            ignored_company_count += 1
            continue

        md_text = offer.to_markdown()
        parsed = parse_offer(OfferInput(raw_text=md_text, source_name=offer.source))
        offer_id = parsed.offer_id
        norm_url = normalize_url(offer.url)
        entity_key = canonical_entity_key(parsed.company, parsed.title)

        # 1. Historical deduplication across tracker, seen_offers, queue, archive, and inbox
        if (
            offer_id in known_ids
            or (norm_url and norm_url in known_urls)
            or (entity_key is not None and entity_key in known_entities)
        ):
            duplicate_count += 1
            continue

        # 2. In-batch cross-source deduplication (keep the copy with the most complete description)
        existing_idx: int | None = batch_id_to_idx.get(offer_id)
        if existing_idx is None and norm_url:
            existing_idx = batch_url_to_idx.get(norm_url)
        if existing_idx is None and entity_key is not None:
            existing_idx = batch_entity_to_idx.get(entity_key)

        if existing_idx is not None:
            duplicate_count += 1
            existing_md_text = accepted[existing_idx][1]
            if _description_quality(md_text) > _description_quality(existing_md_text):
                accepted[existing_idx] = (offer, md_text, offer_id, norm_url)
            batch_id_to_idx[offer_id] = existing_idx
            if norm_url:
                batch_url_to_idx[norm_url] = existing_idx
            if entity_key is not None:
                batch_entity_to_idx[entity_key] = existing_idx
            continue

        new_idx = len(accepted)
        accepted.append((offer, md_text, offer_id, norm_url))
        batch_id_to_idx[offer_id] = new_idx
        if norm_url:
            batch_url_to_idx[norm_url] = new_idx
        if entity_key is not None:
            batch_entity_to_idx[entity_key] = new_idx

    saved_paths: list[Path] = []
    evaluations: list[EvaluationResult] = []
    top_k_results: list[EvaluationResult] = []
    reserve_results: list[EvaluationResult] = []
    seen_recorded_count = 0
    queued_count = 0

    if evaluate:
        active_profile = profile or load_profile(
            resolve_profile_path(root, explicit_path=profile_path)
        )
        by_offer_id: dict[str, tuple[CollectedOffer, str, str]] = {}
        for offer, md_text, offer_id, norm_url in accepted:
            eval_res = evaluate_offer_text(
                md_text,
                source_name=f"{offer_id}.md",
                base_dir=root,
                profile=active_profile,
                dry_run=True,
                cv_budget=cv_budget,
                use_ai=False,
                export_pdf=False,
                now=now,
            )
            evaluations.append(eval_res)
            by_offer_id[eval_res.offer.offer_id] = (offer, md_text, norm_url)

        eligible_candidates = select_eligible_candidates(
            evaluations,
            min_score=effective_min_score,
        )
        preliminary_top_k = eligible_candidates[:effective_top_k]
        preliminary_reserve = (
            eligible_candidates[effective_top_k : effective_top_k + effective_reserve_k]
            if effective_reserve_k > 0
            else []
        )
        queued_count = max(0, len(eligible_candidates) - len(preliminary_top_k))

        if dry_run:
            top_k_results = preliminary_top_k
            reserve_results = preliminary_reserve
        else:
            ts = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
            seen_records = [
                SeenOfferRecord(
                    offer_id=res.offer.offer_id,
                    normalized_url=by_offer_id[res.offer.offer_id][2],
                    seen_at=ts,
                    score=res.score,
                    recommendation=res.recommendation,
                    title=res.offer.title,
                    company=res.offer.company,
                    source=res.offer.source,
                )
                for res in evaluations
            ]
            seen_recorded_count = append_seen_offers(
                paths.seen_offers_path, seen_records
            )

            persisted_by_id: dict[str, EvaluationResult] = {}
            if preliminary_top_k:
                paths.inbox_dir.mkdir(parents=True, exist_ok=True)
            for res in preliminary_top_k:
                oid = res.offer.offer_id
                _, md_text, _ = by_offer_id[oid]
                inbox_file = paths.inbox_dir / f"{oid}.md"
                inbox_file.write_text(md_text, encoding="utf-8")
                saved_paths.append(inbox_file)
                persisted = evaluate_offer_file(
                    inbox_file,
                    base_dir=root,
                    profile=active_profile,
                    master_cv_path=master_cv_path,
                    dry_run=False,
                    cv_budget=cv_budget,
                    use_ai=use_ai,
                    ai_advisor=ai_advisor,
                    pdf_exporter=pdf_exporter,
                    export_pdf=export_pdf,
                    record_in_tracker=True,
                    now=now,
                )
                top_k_results.append(persisted)
                persisted_by_id[oid] = persisted

            # Pre-materialize reserve_k queued offers (draft + CV HTML + CV PDF) without adding to tracker
            for res in preliminary_reserve:
                oid = res.offer.offer_id
                _, md_text, _ = by_offer_id[oid]
                premat = evaluate_offer_text(
                    md_text,
                    source_name=f"{oid}.md",
                    base_dir=root,
                    profile=active_profile,
                    master_cv_path=master_cv_path,
                    dry_run=False,
                    cv_budget=cv_budget,
                    use_ai=use_ai,
                    ai_advisor=ai_advisor,
                    pdf_exporter=pdf_exporter,
                    export_pdf=export_pdf,
                    record_in_tracker=False,
                    now=now,
                )
                reserve_results.append(premat)
                persisted_by_id[oid] = premat

            if eligible_candidates:
                existing_queue = load_candidates_queue(paths.candidates_queue_path)
                queue_by_id = {rec.offer_id: rec for rec in existing_queue}
                presented_ids = {res.offer.offer_id for res in preliminary_top_k}
                for res in eligible_candidates:
                    oid = res.offer.offer_id
                    if oid in queue_by_id:
                        continue
                    _, md_text, norm_url = by_offer_id[oid]
                    qrec = CandidateQueueRecord(
                        offer_id=oid,
                        status=(
                            QUEUE_STATUS_PRESENTED
                            if oid in presented_ids
                            else QUEUE_STATUS_QUEUED
                        ),
                        score=res.score,
                        recommendation=res.recommendation,
                        title=res.offer.title,
                        company=res.offer.company,
                        location=res.offer.location,
                        modality=res.offer.modality,
                        url=res.offer.url,
                        normalized_url=norm_url,
                        source=res.offer.source,
                        min_score=effective_min_score,
                        queued_at=ts,
                        updated_at=ts,
                        raw_markdown=md_text,
                    )
                    mat_res = persisted_by_id.get(oid)
                    if mat_res is not None:
                        _sync_queue_record_artifacts(qrec, mat_res)
                    queue_by_id[oid] = qrec
                save_candidates_queue(
                    paths.candidates_queue_path, list(queue_by_id.values())
                )

            evaluations = [
                persisted_by_id.get(res.offer.offer_id, res) for res in evaluations
            ]
    else:
        if not dry_run and accepted:
            paths.inbox_dir.mkdir(parents=True, exist_ok=True)
            for _, md_text, offer_id, _ in accepted:
                inbox_file = paths.inbox_dir / f"{offer_id}.md"
                inbox_file.write_text(md_text, encoding="utf-8")
                saved_paths.append(inbox_file)

    return CollectionReport(
        source_filter=source.strip().lower(),
        dry_run=dry_run,
        evaluated=evaluate,
        fetched_count=len(fetched_offers),
        ignored_company_count=ignored_company_count,
        duplicate_count=duplicate_count,
        new_offers_count=len(accepted),
        effective_top_k=effective_top_k,
        effective_reserve_k=effective_reserve_k,
        effective_min_score=effective_min_score,
        saved_paths=saved_paths,
        collected_offers=[item[0] for item in accepted],
        errors=errors,
        evaluations=evaluations,
        top_k_results=top_k_results,
        reserve_results=reserve_results,
        seen_recorded_count=seen_recorded_count,
        queued_count=queued_count,
    )


def _resolve_telegram_client(
    root: Path,
    *,
    use_telegram: bool = True,
    telegram_client: TelegramBotClient | None = None,
    telegram_settings: TelegramSettings | None = None,
) -> TelegramBotClient | None:
    if not use_telegram:
        return None
    if telegram_client is not None:
        return telegram_client if telegram_client.is_ready else None
    settings = telegram_settings or load_telegram_settings(root, enabled=True)
    if not settings.is_configured:
        return None
    return TelegramBotClient(settings)


def notify_offers_telegram(
    results: list[EvaluationResult],
    *,
    base_dir: Path | None = None,
    telegram_client: TelegramBotClient | None = None,
    telegram_settings: TelegramSettings | None = None,
    origin: str = "daily",
    promoted: bool = False,
    now: datetime | None = None,
) -> list[TelegramNotificationResult]:
    """Idempotently notify materialized EvaluationResult items via Telegram (card + PDF)."""
    if not results:
        return []
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    client = _resolve_telegram_client(
        root,
        use_telegram=True,
        telegram_client=telegram_client,
        telegram_settings=telegram_settings,
    )
    if client is None:
        return [
            TelegramNotificationResult(
                offer_id=res.offer.offer_id,
                sent=False,
                error="Telegram desactivado o sin credenciales configuradas.",
            )
            for res in results
        ]

    state = load_telegram_state(paths.telegram_state_path)
    outcomes: list[TelegramNotificationResult] = []
    for res in results:
        outcomes.append(
            client.notify_offer(
                res,
                state,
                paths.telegram_state_path,
                origin=origin,
                promoted=promoted,
                now=now,
            )
        )
    return outcomes


def _send_telegram_safe(
    client: TelegramBotClient,
    text: str,
    errors: list[str],
) -> None:
    try:
        client.send_message(text)
    except TelegramAPIError as exc:
        logger.warning("No se pudo enviar mensaje a Telegram: %s", exc)
        errors.append(str(exc))


def sync_telegram(
    *,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    telegram_client: TelegramBotClient | None = None,
    telegram_settings: TelegramSettings | None = None,
    watch: bool = False,
    poll_interval: float = 2.0,
    long_poll_timeout: int = 20,
    max_iterations: int | None = None,
    now: datetime | None = None,
) -> TelegramSyncReport:
    """Process pending Telegram button callbacks and commands (single pass or --watch loop)."""
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    client = _resolve_telegram_client(
        root,
        use_telegram=True,
        telegram_client=telegram_client,
        telegram_settings=telegram_settings,
    )
    if client is None:
        return TelegramSyncReport(
            enabled=False,
            status="disabled",
            errors=["Telegram desactivado o sin credenciales configuradas."],
        )

    state = load_telegram_state(paths.telegram_state_path)
    report = TelegramSyncReport(
        enabled=True,
        status="ok",
        last_update_id=state.last_update_id,
    )

    def _handle_callback(cb: dict) -> None:
        cb_id = str(cb.get("id") or "").strip()
        raw_data = str(cb.get("data") or "").strip()
        msg_obj = cb.get("message")
        raw_msg_id = msg_obj.get("message_id") if isinstance(msg_obj, dict) else None
        message_id = int(raw_msg_id) if raw_msg_id is not None else None

        decoded = decode_callback_data(raw_data, state=state)
        if decoded is None:
            if cb_id:
                client.answer_callback_query(cb_id, text="Acción no reconocida o expirada.")
            return

        action, offer_id = decoded

        if action == ACTION_APPLY:
            today_iso = (now.date() if now else date.today()).isoformat()
            try:
                update_application(
                    offer_id,
                    estado=STATUS_SENT,
                    fecha_envio=today_iso,
                    base_dir=root,
                )
            except (KeyError, ValueError) as exc:
                if cb_id:
                    client.answer_callback_query(cb_id, text=str(exc))
                return

            report.processed_callbacks += 1
            report.applied_offer_ids.append(offer_id)
            if cb_id:
                client.answer_callback_query(cb_id, text="Marcada como aplicada.")
            if message_id is not None:
                client.edit_message_reply_markup(message_id)
            _send_telegram_safe(
                client,
                f"✅ <b>Aplicada:</b> <code>{escape_html(offer_id)}</code> marcada como enviada ({today_iso}).",
                report.errors,
            )
            return

        if action == ACTION_DISCARD:
            try:
                skip_res = skip_offer(
                    offer_id,
                    base_dir=root,
                    profile=profile,
                    profile_path=profile_path,
                    master_cv_path=master_cv_path,
                    cv_budget=cv_budget,
                    use_ai=use_ai,
                    ai_advisor=ai_advisor,
                    pdf_exporter=pdf_exporter,
                    export_pdf=export_pdf,
                    now=now,
                )
            except ValueError as exc:
                if cb_id:
                    client.answer_callback_query(cb_id, text=str(exc))
                if message_id is not None:
                    client.edit_message_reply_markup(message_id)
                return
            except KeyError as exc:
                if cb_id:
                    client.answer_callback_query(cb_id, text=str(exc))
                return

            report.processed_callbacks += 1
            report.discarded_offer_ids.append(offer_id)
            toast = (
                "Descartada. Promocionando siguiente oferta..."
                if skip_res.promoted is not None
                else "Descartada. La cola diaria está vacía."
            )
            if cb_id:
                client.answer_callback_query(cb_id, text=toast)
            if message_id is not None:
                client.edit_message_reply_markup(message_id)

            if skip_res.promoted is not None:
                promoted_id = skip_res.promoted.offer.offer_id
                report.promoted_offer_ids.append(promoted_id)
                _send_telegram_safe(
                    client,
                    (
                        f"❌ <b>Descartada:</b> <code>{escape_html(offer_id)}</code> marcada como descartada; "
                        f"promocionada <code>{escape_html(promoted_id)}</code> "
                        f"(quedan {skip_res.remaining_queued} en cola)."
                    ),
                    report.errors,
                )
                notif = client.notify_offer(
                    skip_res.promoted,
                    state,
                    paths.telegram_state_path,
                    origin="discard_promoted",
                    promoted=True,
                    now=now,
                )
                if notif.error:
                    report.errors.append(notif.error)
            else:
                _send_telegram_safe(
                    client,
                    (
                        f"❌ <b>Descartada:</b> <code>{escape_html(offer_id)}</code> marcada como descartada. "
                        "La cola diaria está vacía."
                    ),
                    report.errors,
                )
            return

        if action == ACTION_SKIP:
            try:
                skip_res = skip_offer(
                    offer_id,
                    base_dir=root,
                    profile=profile,
                    profile_path=profile_path,
                    master_cv_path=master_cv_path,
                    cv_budget=cv_budget,
                    use_ai=use_ai,
                    ai_advisor=ai_advisor,
                    pdf_exporter=pdf_exporter,
                    export_pdf=export_pdf,
                    now=now,
                )
            except ValueError as exc:
                if cb_id:
                    client.answer_callback_query(cb_id, text=str(exc))
                if message_id is not None:
                    client.edit_message_reply_markup(message_id)
                return
            except KeyError as exc:
                if cb_id:
                    client.answer_callback_query(cb_id, text=str(exc))
                return

            report.processed_callbacks += 1
            report.skipped_offer_ids.append(offer_id)
            toast = (
                "Saltada. Promocionando siguiente oferta..."
                if skip_res.promoted is not None
                else "Saltada. No quedan ofertas en cola."
            )
            if cb_id:
                client.answer_callback_query(cb_id, text=toast)
            if message_id is not None:
                client.edit_message_reply_markup(message_id)

            if skip_res.promoted is not None:
                promoted_id = skip_res.promoted.offer.offer_id
                report.promoted_offer_ids.append(promoted_id)
                _send_telegram_safe(
                    client,
                    (
                        f"⏭️ <b>Saltada:</b> <code>{escape_html(offer_id)}</code> descartada; "
                        f"promocionada <code>{escape_html(promoted_id)}</code> "
                        f"(quedan {skip_res.remaining_queued} en cola)."
                    ),
                    report.errors,
                )
                notif = client.notify_offer(
                    skip_res.promoted,
                    state,
                    paths.telegram_state_path,
                    origin="skip_promoted",
                    promoted=True,
                    now=now,
                )
                if notif.error:
                    report.errors.append(notif.error)
            else:
                _send_telegram_safe(
                    client,
                    (
                        f"⏭️ <b>Saltada:</b> <code>{escape_html(offer_id)}</code> descartada. "
                        "No quedan más ofertas candidatas en cola."
                    ),
                    report.errors,
                )

    def _handle_command(message: dict) -> None:
        raw_text = str(message.get("text") or "").strip()
        if not raw_text.startswith("/"):
            return
        parts = raw_text.split(maxsplit=1)
        cmd = parts[0].split("@", 1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/help", "/start"):
            _send_telegram_safe(client, format_help_message(), report.errors)
            report.processed_commands += 1
            return

        if cmd == "/status":
            st = get_status(
                base_dir=root,
                profile_path=profile_path,
                reference_date=now.date() if now else None,
            )
            queued = get_candidate_queue(base_dir=root, include_all=False)
            _send_telegram_safe(
                client,
                format_status_message(st, queued_count=len(queued)),
                report.errors,
            )
            report.processed_commands += 1
            return

        if cmd == "/cv":
            report.processed_commands += 1
            parsed_cv = parse_manual_cv_command(raw_text)
            if parsed_cv is None:
                _send_telegram_safe(client, format_cv_usage_message(), report.errors)
                return

            company, title, description = parsed_cv
            try:
                cv_result = generate_manual_cv(
                    company,
                    title,
                    description,
                    base_dir=root,
                    profile=profile,
                    profile_path=profile_path,
                    master_cv_path=master_cv_path,
                    cv_budget=cv_budget,
                    use_ai=use_ai,
                    ai_advisor=ai_advisor,
                    pdf_exporter=pdf_exporter,
                    export_pdf=export_pdf,
                )
            except Exception as exc:
                safe_err = redact_telegram_token(
                    str(exc), bot_token=client.settings.bot_token
                )
                logger.warning("Error generando CV manual (/cv): %s", safe_err)
                report.errors.append(f"Error en /cv: {safe_err}")
                _send_telegram_safe(
                    client,
                    (
                        f"⚠️ No se pudo generar el CV para <b>{escape_html(company)}</b> — "
                        f"{escape_html(title)}: {escape_html(safe_err)}"
                    ),
                    report.errors,
                )
                return

            if cv_result.cv_pdf_path and Path(cv_result.cv_pdf_path).is_file():
                try:
                    client.send_document(
                        Path(cv_result.cv_pdf_path),
                        caption=format_manual_cv_caption(company, title),
                    )
                except (TelegramAPIError, OSError) as exc:
                    safe_err = redact_telegram_token(
                        str(exc), bot_token=client.settings.bot_token
                    )
                    logger.warning("Error enviando PDF de /cv a Telegram: %s", safe_err)
                    report.errors.append(safe_err)
                    _send_telegram_safe(
                        client,
                        (
                            f"⚠️ Se generó el CV para <b>{escape_html(company)}</b> — {escape_html(title)}, "
                            f"pero no se pudo adjuntar el PDF: {escape_html(safe_err)}"
                        ),
                        report.errors,
                    )
                return

            detail = redact_telegram_token(
                cv_result.cv_pdf_warning or "solo se generó versión HTML local",
                bot_token=client.settings.bot_token,
            )
            html_note = (
                f" (<code>{escape_html(Path(cv_result.cv_html_path).name)}</code>)"
                if cv_result.cv_html_path
                else ""
            )
            _send_telegram_safe(
                client,
                (
                    f"📄 <b>CV manual generado sin PDF</b> para <b>{escape_html(company)}</b> — "
                    f"{escape_html(title)}{html_note}: {escape_html(detail)}."
                ),
                report.errors,
            )
            return

        if cmd == "/skip":
            report.processed_commands += 1
            if not arg:
                pending_rows = [
                    row.get("offer_id", "")
                    for row in load_tracker_rows(paths.tracker_path)
                    if (row.get("estado") or STATUS_PENDING) == STATUS_PENDING
                    and row.get("offer_id")
                ]
                if pending_rows:
                    listing = "\n".join(
                        f"• <code>{escape_html(oid)}</code>" for oid in pending_rows[:5]
                    )
                    hint = (
                        "Uso: <code>/skip &lt;offer_id&gt;</code>\n"
                        f"Ofertas pendientes recientes:\n{listing}"
                    )
                else:
                    hint = "Uso: <code>/skip &lt;offer_id&gt;</code> (no hay ofertas pendientes en el tracker)."
                _send_telegram_safe(client, hint, report.errors)
                return

            try:
                skip_res = skip_offer(
                    arg,
                    base_dir=root,
                    profile=profile,
                    profile_path=profile_path,
                    master_cv_path=master_cv_path,
                    cv_budget=cv_budget,
                    use_ai=use_ai,
                    ai_advisor=ai_advisor,
                    pdf_exporter=pdf_exporter,
                    export_pdf=export_pdf,
                    now=now,
                )
            except (KeyError, ValueError) as exc:
                _send_telegram_safe(client, f"⚠️ {escape_html(str(exc))}", report.errors)
                return

            report.skipped_offer_ids.append(arg)
            if skip_res.promoted is not None:
                promoted_id = skip_res.promoted.offer.offer_id
                report.promoted_offer_ids.append(promoted_id)
                _send_telegram_safe(
                    client,
                    (
                        f"⏭️ <b>Saltada:</b> <code>{escape_html(arg)}</code> descartada; "
                        f"promocionada <code>{escape_html(promoted_id)}</code> "
                        f"(quedan {skip_res.remaining_queued} en cola)."
                    ),
                    report.errors,
                )
                notif = client.notify_offer(
                    skip_res.promoted,
                    state,
                    paths.telegram_state_path,
                    origin="skip_promoted",
                    promoted=True,
                    now=now,
                )
                if notif.error:
                    report.errors.append(notif.error)
            else:
                _send_telegram_safe(
                    client,
                    (
                        f"⏭️ <b>Saltada:</b> <code>{escape_html(arg)}</code> descartada. "
                        "No quedan más ofertas candidatas en cola."
                    ),
                    report.errors,
                )

    def _run_pass() -> bool:
        nonlocal state
        state = load_telegram_state(paths.telegram_state_path)
        offset = (state.last_update_id + 1) if state.last_update_id is not None else None
        try:
            updates = client.get_updates(
                offset=offset,
                timeout=long_poll_timeout if watch else 0,
            )
        except TelegramAPIError as exc:
            logger.warning("Error consultando getUpdates de Telegram: %s", exc)
            report.errors.append(str(exc))
            report.status = "error"
            return False

        def _update_sort_key(item: dict) -> int:
            try:
                return int(item.get("update_id", -1))
            except (TypeError, ValueError):
                return -1

        for update in sorted(updates, key=_update_sort_key):
            raw_uid = update.get("update_id")
            update_id: int | None = None
            if raw_uid is not None:
                try:
                    update_id = int(raw_uid)
                except (TypeError, ValueError):
                    update_id = None

            if (
                update_id is not None
                and state.last_update_id is not None
                and update_id <= state.last_update_id
            ):
                continue

            report.updates_fetched += 1
            incoming_chat_id = extract_update_chat_id(update)
            if not is_authorized_chat(incoming_chat_id, client.settings.chat_id):
                logger.warning(
                    "Ignorado evento de Telegram de chat_id no autorizado (allowlist estricta)."
                )
                report.ignored_unauthorized += 1
            elif isinstance(update.get("callback_query"), dict):
                _handle_callback(update["callback_query"])
            elif isinstance(update.get("message"), dict):
                _handle_command(update["message"])

            if update_id is not None:
                state.last_update_id = max(
                    state.last_update_id if state.last_update_id is not None else -1,
                    update_id,
                )
                save_telegram_state(paths.telegram_state_path, state)
                report.last_update_id = state.last_update_id

        return True

    if not watch:
        _run_pass()
        return report

    iteration = 0
    try:
        while True:
            iteration += 1
            ok = _run_pass()
            if max_iterations is not None and iteration >= max_iterations:
                break
            if poll_interval > 0:
                time.sleep(poll_interval if ok else max(poll_interval, 5.0))
    except KeyboardInterrupt:
        pass
    return report


def run_daily(
    *,
    source: str = "jobspy",
    base_dir: Path | None = None,
    collectors_config: CollectorsConfig | None = None,
    collectors_config_path: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    dry_run: bool = False,
    top_k: int | None = None,
    reserve_k: int = 3,
    min_score: int | None = None,
    collectors: list[BaseCollector] | None = None,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
    use_telegram: bool = True,
    telegram_client: TelegramBotClient | None = None,
    telegram_settings: TelegramSettings | None = None,
    now: datetime | None = None,
) -> DailyRunReport:
    """Full daily pipeline: (1) Telegram sync, (2) collect + evaluate, (3) notify new Top-K or brief summary."""
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)

    client = _resolve_telegram_client(
        root,
        use_telegram=use_telegram,
        telegram_client=telegram_client,
        telegram_settings=telegram_settings,
    )
    telegram_active = bool(use_telegram and client is not None and client.is_ready)

    sync_report: TelegramSyncReport | None = None
    telegram_errors: list[str] = []

    # Step 1: Process pending Telegram button clicks/commands (if enabled and not dry-run)
    if telegram_active and not dry_run:
        sync_report = sync_telegram(
            base_dir=root,
            profile=profile,
            profile_path=profile_path,
            master_cv_path=master_cv_path,
            cv_budget=cv_budget,
            use_ai=use_ai,
            ai_advisor=ai_advisor,
            pdf_exporter=pdf_exporter,
            export_pdf=export_pdf,
            telegram_client=client,
            watch=False,
            now=now,
        )
        telegram_errors.extend(sync_report.errors)

    # Step 2: Run collect --source <source> --evaluate (never broken by Telegram failures)
    collection_report = collect_offers(
        source=source,
        base_dir=root,
        collectors_config=collectors_config,
        collectors_config_path=collectors_config_path,
        profile=profile,
        profile_path=profile_path,
        master_cv_path=master_cv_path,
        dry_run=dry_run,
        evaluate=True,
        top_k=top_k,
        reserve_k=reserve_k,
        min_score=min_score,
        collectors=collectors,
        cv_budget=cv_budget,
        use_ai=use_ai,
        ai_advisor=ai_advisor,
        pdf_exporter=pdf_exporter,
        export_pdf=export_pdf,
        now=now,
    )

    # Step 3: Notify only newly materialized offers (or brief summary if 0 new)
    notifications: list[TelegramNotificationResult] = []
    zero_new_summary_sent = False

    if telegram_active and not dry_run and client is not None:
        if collection_report.top_k_results:
            notifications = notify_offers_telegram(
                collection_report.top_k_results,
                base_dir=root,
                telegram_client=client,
                origin="daily",
                promoted=False,
                now=now,
            )
            for item in notifications:
                if item.error:
                    telegram_errors.append(item.error)
        else:
            st = get_status(
                base_dir=root,
                profile_path=profile_path,
                reference_date=now.date() if now else None,
            )
            queued = get_candidate_queue(base_dir=root, include_all=False)
            summary_text = format_daily_zero_summary(
                collection_report,
                st,
                queued_count=len(queued),
            )
            try:
                client.send_message(summary_text)
                zero_new_summary_sent = True
            except TelegramAPIError as exc:
                logger.warning("Error enviando resumen diario a Telegram: %s", exc)
                telegram_errors.append(str(exc))

    return DailyRunReport(
        dry_run=dry_run,
        use_ai=use_ai,
        telegram_enabled=telegram_active,
        sync_report=sync_report,
        collection_report=collection_report,
        notifications=notifications,
        zero_new_summary_sent=zero_new_summary_sent,
        telegram_errors=telegram_errors,
    )


_ARCHIVE_COMMENT_LINE_RE = re.compile(
    r"^\s*<!--\s*([a-zA-Z0-9_]+)\s*:\s*(.*?)\s*-->\s*$"
)
_ARCHIVE_BANNER_PREFIX = "<!-- career-ops frozen archive:"


def _read_archived_offer(archive_path: Path, target_offer_id: str) -> OfferData:
    """Read an archived Markdown offer, stripping the frozen header comment block."""
    raw_content = archive_path.read_text(encoding="utf-8")
    lines = raw_content.splitlines(keepends=True)

    meta_comments: dict[str, str] = {}
    body_start_idx = 0
    if lines and lines[0].lstrip().startswith(_ARCHIVE_BANNER_PREFIX):
        idx = 1
        while idx < len(lines):
            stripped = lines[idx].strip()
            if stripped.startswith("<!--") and stripped.endswith("-->"):
                match = _ARCHIVE_COMMENT_LINE_RE.match(stripped)
                if match:
                    key = match.group(1).strip().lower()
                    val = match.group(2).strip()
                    if val:
                        meta_comments[key] = val
                idx += 1
                continue
            if stripped == "":
                idx += 1
            break
        body_start_idx = idx

    restored_raw = "".join(lines[body_start_idx:])
    source_name = meta_comments.get("source") or archive_path.name
    parsed = parse_offer(
        OfferInput(
            raw_text=restored_raw,
            source_name=source_name,
        )
    )
    overrides: dict[str, str] = {}
    for field_name in ("title", "company", "location", "url"):
        if not getattr(parsed, field_name) and meta_comments.get(field_name):
            overrides[field_name] = meta_comments[field_name]
    if overrides:
        parsed = parse_offer(
            OfferInput(
                raw_text=restored_raw,
                source_name=source_name,
                metadata_overrides=overrides,
            )
        )

    if parsed.offer_id != target_offer_id:
        parsed = replace(parsed, offer_id=target_offer_id)
    return parsed


def _resolve_archive_file(
    paths: WorkspacePaths,
    offer_id: str,
    archive_hint: str = "",
) -> Path | None:
    canonical = paths.archive_dir / f"{offer_id}.md"
    if canonical.is_file():
        return canonical
    cleaned_hint = (archive_hint or "").strip()
    if cleaned_hint:
        hint_path = Path(cleaned_hint)
        if hint_path.is_file():
            return hint_path
        if not hint_path.is_absolute():
            rel_candidate = paths.base_dir / hint_path
            if rel_candidate.is_file():
                return rel_candidate
    return None


def refresh_cvs(
    *,
    offer_id: str | None = None,
    pending: bool = True,
    base_dir: Path | None = None,
    profile: CandidateProfile | None = None,
    profile_path: Path | None = None,
    master_cv_path: Path | None = None,
    cv_budget: CVPageBudget | None = None,
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
) -> RefreshCVsReport:
    """Regenerate only the HTML and PDF CVs for already-evaluated offers from master_cv.json and data/archive/.

    Strictly read-only with respect to scraping, tracker rows/states/scores, drafts, archive, and Telegram.
    """
    root = (base_dir or Path.cwd()).resolve()
    load_local_env(root)
    paths = WorkspacePaths.from_base_dir(root)

    active_profile = profile or load_profile(
        resolve_profile_path(root, explicit_path=profile_path)
    )
    resolved_cv_path = resolve_master_cv_path(root, explicit_path=master_cv_path)
    if resolved_cv_path is None:
        raise FileNotFoundError(
            f"No se encontró master_cv.json ni master_cv.example.json en '{paths.data_dir}'."
        )
    master_cv = load_master_cv(resolved_cv_path)

    tracker_rows = load_tracker_rows(paths.tracker_path)
    queue_records = load_candidates_queue(paths.candidates_queue_path)

    targets: list[tuple[str, str, str]] = []
    if offer_id is not None:
        cleaned_id = offer_id.strip()
        if not cleaned_id:
            raise ValueError("El parámetro --offer-id no puede estar vacío.")
        mode = "offer_id"
        archive_hint = ""
        for row in tracker_rows:
            if (row.get("offer_id") or "").strip() == cleaned_id:
                archive_hint = (row.get("archive_path") or "").strip()
                break
        if not archive_hint:
            for qrec in queue_records:
                if (qrec.offer_id or "").strip() == cleaned_id:
                    archive_hint = (qrec.archive_path or "").strip()
                    break
        targets.append((cleaned_id, "explicit", archive_hint))
    else:
        if not pending:
            raise ValueError("Debes usar --pending o especificar --offer-id <id>.")
        mode = "pending"
        seen_ids: set[str] = set()
        for row in tracker_rows:
            oid = (row.get("offer_id") or "").strip()
            if not oid or oid in seen_ids:
                continue
            estado = (row.get("estado") or STATUS_PENDING).strip().lower()
            if estado != STATUS_PENDING:
                continue
            if (row.get("recommendation") or "").strip() == REC_DISCARD:
                continue
            seen_ids.add(oid)
            targets.append((oid, "tracker", (row.get("archive_path") or "").strip()))

        for qrec in queue_records:
            oid = (qrec.offer_id or "").strip()
            if not oid or oid in seen_ids:
                continue
            if qrec.status != QUEUE_STATUS_QUEUED:
                continue
            is_prematerialized = bool(
                qrec.cv_html_path
                or qrec.cv_pdf_path
                or qrec.draft_path
                or qrec.archive_path
            )
            if not is_prematerialized:
                continue
            if (qrec.recommendation or "").strip() == REC_DISCARD:
                continue
            seen_ids.add(oid)
            targets.append((oid, "reserve", (qrec.archive_path or "").strip()))

    active_advisor: OfferAIAdvisor | None = ai_advisor
    active_pdf_exporter: PdfExporter | None = None
    if export_pdf:
        active_pdf_exporter = (
            pdf_exporter
            if pdf_exporter is not None
            else ChromePdfExporter(resolve_chrome_path(root))
        )

    report = RefreshCVsReport(
        mode=mode,
        use_ai=bool(use_ai),
        requested_count=len(targets),
    )

    for target_oid, origin, archive_hint in targets:
        archive_file = _resolve_archive_file(paths, target_oid, archive_hint)
        if archive_file is None:
            report.skipped_missing_archive_count += 1
            report.items.append(
                RefreshCVItem(
                    offer_id=target_oid,
                    origin=origin,
                    status="skipped_missing_archive",
                    reason=f"Archivo fuente no encontrado en '{paths.archive_dir / f'{target_oid}.md'}'.",
                )
            )
            continue

        offer = _read_archived_offer(archive_file, target_oid)
        result = score_offer(offer, active_profile)
        result.archive_path = archive_file

        if result.recommendation == REC_DISCARD:
            report.skipped_other_count += 1
            report.items.append(
                RefreshCVItem(
                    offer_id=target_oid,
                    origin=origin,
                    status="skipped_discarded",
                    reason="Oferta descartada (DESCARTAR); no requiere CV.",
                )
            )
            continue

        if use_ai and active_advisor is None:
            active_advisor = GeminiOfferAdvisor(load_ai_settings(root, use_ai=True))

        built_cv = _run_cv_generation_pipeline(
            result,
            root=root,
            paths=paths,
            active_profile=active_profile,
            master_cv=master_cv,
            cv_budget=cv_budget,
            use_ai=use_ai,
            ai_advisor=active_advisor,
            pdf_exporter=active_pdf_exporter,
            export_pdf=export_pdf,
            allow_discarded=False,
        )
        ai_status = (
            result.ai_advisory.status
            if result.ai_advisory is not None
            else AI_STATUS_DISABLED
        )
        ai_model = (
            result.ai_advisory.model
            if result.ai_advisory is not None
            else ""
        )
        if built_cv is None:
            report.skipped_other_count += 1
            report.items.append(
                RefreshCVItem(
                    offer_id=target_oid,
                    origin=origin,
                    status="skipped_discarded",
                    reason="CV no generado para oferta descartada.",
                )
            )
            continue

        report.regenerated_count += 1
        if built_cv.pdf_path is not None:
            report.pdf_generated_count += 1
        report.items.append(
            RefreshCVItem(
                offer_id=target_oid,
                origin=origin,
                status="regenerated",
                cv_html_path=built_cv.html_path,
                cv_pdf_path=built_cv.pdf_path,
                cv_pdf_warning=built_cv.pdf_warning,
                ai_status=ai_status,
                ai_model=ai_model,
            )
        )

    return report
