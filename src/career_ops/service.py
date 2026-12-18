"""Clean service facade invoked by the CLI and ready for Phase 2 (Telegram + LLM)."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import re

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
    WorkspacePaths,
    load_ai_settings,
    load_collectors_config,
    load_local_env,
    load_master_cv,
    load_profile,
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
    AIAdvisoryReport,
    CandidateProfile,
    CandidateQueueRecord,
    CollectedOffer,
    CollectionReport,
    CollectorError,
    CollectorsConfig,
    EvaluationResult,
    MarketReport,
    OfferInput,
    SeenOfferRecord,
    SkipResult,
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
from career_ops.tracker import (
    get_tracker_status,
    load_tracker_rows,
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
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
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
            selected_achievements = select_verified_achievements_for_offer(
                result,
                master_cv,
                budget=cv_budget,
            )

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
                summary_override=summary_override,
                bullet_overrides=bullet_overrides,
                pdf_exporter=active_pdf_exporter,
            )
            if built_cv is not None:
                result.cv_html_path = built_cv.html_path
                result.cv_pdf_path = built_cv.pdf_path
                result.cv_pdf_warning = built_cv.pdf_warning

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
    use_ai: bool = True,
    ai_advisor: OfferAIAdvisor | None = None,
    pdf_exporter: PdfExporter | None = None,
    export_pdf: bool = True,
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
        queued_count = max(0, len(eligible_candidates) - len(preliminary_top_k))

        if dry_run:
            top_k_results = preliminary_top_k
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
                    now=now,
                )
                top_k_results.append(persisted)
                persisted_by_id[oid] = persisted

            if eligible_candidates:
                existing_queue = load_candidates_queue(paths.candidates_queue_path)
                queue_by_id = {rec.offer_id: rec for rec in existing_queue}
                presented_ids = {res.offer.offer_id for res in preliminary_top_k}
                for res in eligible_candidates:
                    oid = res.offer.offer_id
                    if oid in queue_by_id:
                        continue
                    _, md_text, norm_url = by_offer_id[oid]
                    queue_by_id[oid] = CandidateQueueRecord(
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
        effective_min_score=effective_min_score,
        saved_paths=saved_paths,
        collected_offers=[item[0] for item in accepted],
        errors=errors,
        evaluations=evaluations,
        top_k_results=top_k_results,
        seen_recorded_count=seen_recorded_count,
        queued_count=queued_count,
    )
