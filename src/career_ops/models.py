"""Typed data models shared across the deterministic core, CLI, and Phase 2 adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Recommendations (gapless decision outputs)
REC_APPLY_NOW = "APLICAR_YA"
REC_ADAPT_CV = "ADAPTAR_CV"
REC_REVIEW_DOUBT = "REVISAR_DUDA"
REC_DISCARD = "DESCARTAR"

# Company classifications
COMPANY_END_CLIENT = "end_client"
COMPANY_PREFERRED_END_CLIENT = "preferred_end_client"
COMPANY_WHITELISTED_CONSULTING = "whitelisted_consulting"
COMPANY_BLOCKED_CONSULTING = "blocked_consulting"
COMPANY_UNKNOWN = "unknown"

# Standard application statuses
STATUS_PENDING = "pendiente"
STATUS_SENT = "enviada"
STATUS_INTERVIEW = "entrevista"
STATUS_OFFER = "oferta"
STATUS_DISCARDED = "descartada"
STATUS_REJECTED = "rechazada"
STATUS_WITHDRAWN = "retirada"

# Candidate queue statuses (on-demand replacement queue)
QUEUE_STATUS_PRESENTED = "presented"
QUEUE_STATUS_QUEUED = "queued"
QUEUE_STATUS_SKIPPED = "skipped"

# Hybrid AI advisor statuses
AI_STATUS_OK = "ai_ok"
AI_STATUS_FALLBACK = "fallback_deterministic"
AI_STATUS_DISABLED = "disabled"

STANDARD_STATUSES = (
    STATUS_PENDING,
    STATUS_SENT,
    STATUS_INTERVIEW,
    STATUS_OFFER,
    STATUS_DISCARDED,
    STATUS_REJECTED,
    STATUS_WITHDRAWN,
)


@dataclass(frozen=True)
class TargetRoleSpec:
    name: str
    track: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class ScoringConfig:
    apply_now_min_score: int = 75
    adapt_cv_min_score: int = 50
    max_bonus_points: int = 8
    max_gaps_for_apply_now: int = 2


@dataclass(frozen=True)
class CandidateProfile:
    candidate_name: str
    target_cities: tuple[str, ...]
    preferred_modality: str
    allow_remote_spain: bool
    optimal_max_years: int
    viable_max_years: int
    weekly_quota: int
    allowed_languages: tuple[str, ...]
    target_roles: tuple[TargetRoleSpec, ...]
    core_skills: dict[str, tuple[str, ...]]
    secondary_skills: dict[str, tuple[str, ...]]
    preferred_companies: tuple[str, ...]
    big_company_signals: tuple[str, ...]
    whitelisted_consultancies: tuple[str, ...]
    whitelisted_consultancy_aliases: dict[str, tuple[str, ...]]
    whitelisted_consulting_areas: tuple[str, ...]
    blocked_consultancies: tuple[str, ...]
    consulting_generic_signals: tuple[str, ...]
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateProfile":
        loc = data.get("location", {})
        exp = data.get("experience", {})
        scoring_raw = data.get("scoring", {})

        roles = tuple(
            TargetRoleSpec(
                name=str(r["name"]),
                track=str(r.get("track", "default")),
                keywords=tuple(str(k) for k in r.get("keywords", [])),
            )
            for r in data.get("target_roles", [])
        )

        core_skills = {
            str(name): tuple(str(alias) for alias in aliases)
            for name, aliases in data.get("core_skills", {}).items()
        }
        secondary_skills = {
            str(name): tuple(str(alias) for alias in aliases)
            for name, aliases in data.get("secondary_skills", {}).items()
        }
        aliases_map = {
            str(name): tuple(str(a) for a in aliases)
            for name, aliases in data.get("whitelisted_consultancy_aliases", {}).items()
        }

        return cls(
            candidate_name=str(data.get("candidate_name", "Candidato")),
            target_cities=tuple(str(c) for c in loc.get("target_cities", ["madrid"])),
            preferred_modality=str(loc.get("preferred_modality", "hibrido")),
            allow_remote_spain=bool(loc.get("allow_remote_spain", True)),
            optimal_max_years=int(exp.get("optimal_max_years", 2)),
            viable_max_years=int(exp.get("viable_max_years", 3)),
            weekly_quota=int(data.get("weekly_quota", 10)),
            allowed_languages=tuple(
                str(lang) for lang in data.get("allowed_languages", ["espanol", "ingles"])
            ),
            target_roles=roles,
            core_skills=core_skills,
            secondary_skills=secondary_skills,
            preferred_companies=tuple(str(c) for c in data.get("preferred_companies", [])),
            big_company_signals=tuple(str(s) for s in data.get("big_company_signals", [])),
            whitelisted_consultancies=tuple(
                str(c) for c in data.get("whitelisted_consultancies", [])
            ),
            whitelisted_consultancy_aliases=aliases_map,
            whitelisted_consulting_areas=tuple(
                str(a) for a in data.get("whitelisted_consulting_areas", [])
            ),
            blocked_consultancies=tuple(
                str(c) for c in data.get("blocked_consultancies", [])
            ),
            consulting_generic_signals=tuple(
                str(s) for s in data.get("consulting_generic_signals", [])
            ),
            scoring=ScoringConfig(
                apply_now_min_score=int(scoring_raw.get("apply_now_min_score", 75)),
                adapt_cv_min_score=int(scoring_raw.get("adapt_cv_min_score", 50)),
                max_bonus_points=int(scoring_raw.get("max_bonus_points", 8)),
                max_gaps_for_apply_now=int(scoring_raw.get("max_gaps_for_apply_now", 2)),
            ),
        )


@dataclass(frozen=True)
class OfferInput:
    raw_text: str
    source_name: str = "inline"
    metadata_overrides: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OfferData:
    offer_id: str
    title: str
    company: str
    location: str
    modality: str
    url: str
    source: str
    raw_text: str
    normalized_text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoreBreakdown:
    role_score: int        # 0-35
    skills_score: int      # 0-35
    location_score: int    # 0-15
    experience_score: int  # 0-15
    company_bonus: int     # 0-8 (capped at 100 total)
    raw_total: int
    final_score: int       # 0-100


@dataclass
class AIAdvisoryReport:
    """Structured result and observability metadata from the hybrid Gemini AI layer."""

    status: str = AI_STATUS_DISABLED  # "ai_ok" | "fallback_deterministic" | "disabled"
    model: str = ""
    reason: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    semantic_summary: dict[str, Any] = field(default_factory=dict)
    hitl_hints: list[dict[str, str]] = field(default_factory=list)
    tailored_headline: str | None = None
    tailored_cv_summary: str | None = None
    tailored_bullets: dict[str, str] = field(default_factory=dict)
    interview_prep: dict[str, Any] = field(default_factory=dict)
    guardrail_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationResult:
    offer: OfferData
    score: int
    breakdown: ScoreBreakdown
    recommendation: str
    company_type: str
    company_reason: str
    matched_roles: list[str]
    primary_track: str
    matched_skills: list[str]
    missing_skills: list[str]
    missing_core_skills: list[str]
    red_flags: list[str]
    warnings: list[str]
    clarification_questions: list[str]
    detected_experience_years: float | None = None
    archive_path: Path | None = None
    draft_path: Path | None = None
    cv_html_path: Path | None = None
    cv_pdf_path: Path | None = None
    cv_pdf_warning: str | None = None
    ai_advisory: AIAdvisoryReport | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["archive_path"] = str(self.archive_path) if self.archive_path else None
        payload["draft_path"] = str(self.draft_path) if self.draft_path else None
        payload["cv_html_path"] = str(self.cv_html_path) if self.cv_html_path else None
        payload["cv_pdf_path"] = str(self.cv_pdf_path) if self.cv_pdf_path else None
        payload["ai_advisory"] = self.ai_advisory.to_dict() if self.ai_advisory else None
        return payload


@dataclass
class TrackerRecord:
    offer_id: str
    title: str
    company: str
    company_type: str
    location: str
    modality: str
    score: int
    recommendation: str
    red_flags: str
    matched_skills: str
    missing_skills: str
    archive_path: str
    draft_path: str
    cv_html_path: str
    first_seen_at: str
    last_evaluated_at: str
    # Manual columns preserved across re-evaluations
    estado: str = STATUS_PENDING
    fecha_envio: str = ""
    cv_version: str = ""
    notas: str = ""
    # Optional Phase 2B PDF artifact path (backward-compatible)
    cv_pdf_path: str = ""


@dataclass(frozen=True)
class WeeklyQuotaStatus:
    week_start: str
    week_end: str
    sent_this_week: int
    weekly_limit: int
    remaining: int
    quota_reached: bool


@dataclass(frozen=True)
class TrackerStatus:
    total_offers: int
    by_recommendation: dict[str, int]
    by_estado: dict[str, int]
    quota: WeeklyQuotaStatus
    tracker_path: Path


@dataclass(frozen=True)
class SkillFrequency:
    skill: str
    count: int
    percentage: float


@dataclass(frozen=True)
class MarketReport:
    total_offers: int
    top_demanded_skills: list[SkillFrequency]
    top_missing_skills: list[SkillFrequency]
    top_matched_skills: list[SkillFrequency]


@dataclass(frozen=True)
class BuiltCV:
    offer_id: str
    headline: str
    summary: str
    selected_experience_bullets: list[dict[str, Any]]
    selected_project_bullets: list[dict[str, Any]]
    total_bullets: int
    total_chars: int
    html_content: str
    html_path: Path | None = None
    pdf_path: Path | None = None
    pdf_warning: str | None = None


def _clean_frontmatter_value(value: str) -> str:
    return " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split()).strip()


@dataclass(frozen=True)
class JobSpyQuerySpec:
    name: str
    search_term: str
    location: str = "Madrid"
    hours_old: int | None = None
    results_wanted: int | None = None


@dataclass(frozen=True)
class JobSpySettings:
    sites: tuple[str, ...] = ("indeed", "linkedin")
    country_indeed: str = "Spain"
    hours_old: int = 72
    results_wanted: int = 15
    pause_seconds: float = 2.0
    linkedin_fetch_description: bool = True
    linkedin_results_wanted: int | None = None
    linkedin_pause_seconds: float | None = None


@dataclass(frozen=True)
class ATSBoardSpec:
    company: str
    provider: str  # "greenhouse" | "lever"
    board_token: str


DEFAULT_LOCATION_KEYWORDS: tuple[str, ...] = (
    "madrid",
    "comunidad de madrid",
    "pozuelo",
    "boadilla",
    "alcobendas",
    "las rozas",
    "tres cantos",
    "getafe",
    "spain",
    "espana",
    "emea-spain",
    "remote",
    "remoto",
)

DEFAULT_ATS_TITLE_KEYWORDS: tuple[str, ...] = (
    "data",
    "analyst",
    "analytics",
    "bi",
    "business intelligence",
    "risk",
    "grc",
    "audit",
    "auditoria",
    "control",
    "operations",
    "automation",
    "automatizacion",
    "reporting",
    "graduate",
    "ai",
    "genai",
    "consultant",
    "consultor",
    "riesgo",
    "riesgos",
    "datos",
    "analista",
)


@dataclass(frozen=True)
class CollectorsConfig:
    ignore_companies: tuple[str, ...] = ("bbva",)
    daily_top_k: int = 3
    min_score: int = 70
    location_keywords: tuple[str, ...] = DEFAULT_LOCATION_KEYWORDS
    ats_title_keywords: tuple[str, ...] = DEFAULT_ATS_TITLE_KEYWORDS
    jobspy: JobSpySettings = field(default_factory=JobSpySettings)
    jobspy_queries: tuple[JobSpyQuerySpec, ...] = ()
    ats_boards: tuple[ATSBoardSpec, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CollectorsConfig":
        jobspy_raw = data.get("jobspy", {}) or {}
        raw_queries = data.get("jobspy_queries")
        if raw_queries is None:
            raw_queries = jobspy_raw.get("queries", [])

        queries = tuple(
            JobSpyQuerySpec(
                name=str(q.get("name") or f"query_{idx + 1}"),
                search_term=str(q["search_term"]),
                location=str(q.get("location", "Madrid")),
                hours_old=int(q["hours_old"]) if q.get("hours_old") is not None else None,
                results_wanted=(
                    int(q["results_wanted"]) if q.get("results_wanted") is not None else None
                ),
            )
            for idx, q in enumerate(raw_queries or [])
            if isinstance(q, dict) and q.get("search_term")
        )

        boards = tuple(
            ATSBoardSpec(
                company=str(b.get("company") or b["board_token"]),
                provider=str(b["provider"]).strip().lower(),
                board_token=str(b["board_token"]).strip(),
            )
            for b in (data.get("ats_boards") or [])
            if isinstance(b, dict) and b.get("provider") and b.get("board_token")
        )

        sites = tuple(
            str(s).strip().lower()
            for s in jobspy_raw.get("sites", ["indeed", "linkedin"])
            if str(s).strip()
        ) or ("indeed", "linkedin")

        loc_keywords_raw = data.get("location_keywords")
        location_keywords = (
            tuple(str(k) for k in loc_keywords_raw if str(k).strip())
            if loc_keywords_raw is not None
            else DEFAULT_LOCATION_KEYWORDS
        )

        title_keywords_raw = data.get("ats_title_keywords")
        ats_title_keywords = (
            tuple(str(k) for k in title_keywords_raw if str(k).strip())
            if title_keywords_raw is not None
            else DEFAULT_ATS_TITLE_KEYWORDS
        )

        return cls(
            ignore_companies=tuple(
                str(c).strip() for c in data.get("ignore_companies", ["bbva"]) if str(c).strip()
            ),
            daily_top_k=max(1, int(data.get("daily_top_k", 3))),
            min_score=int(data.get("min_score", 70)),
            location_keywords=location_keywords,
            ats_title_keywords=ats_title_keywords,
            jobspy=JobSpySettings(
                sites=sites,
                country_indeed=str(jobspy_raw.get("country_indeed", "Spain")),
                hours_old=int(jobspy_raw.get("hours_old", 72)),
                results_wanted=int(jobspy_raw.get("results_wanted", 15)),
                pause_seconds=max(0.0, float(jobspy_raw.get("pause_seconds", 2.0))),
                linkedin_fetch_description=bool(
                    jobspy_raw.get("linkedin_fetch_description", True)
                ),
                linkedin_results_wanted=(
                    max(1, int(jobspy_raw["linkedin_results_wanted"]))
                    if jobspy_raw.get("linkedin_results_wanted") is not None
                    else None
                ),
                linkedin_pause_seconds=(
                    max(0.0, float(jobspy_raw["linkedin_pause_seconds"]))
                    if jobspy_raw.get("linkedin_pause_seconds") is not None
                    else None
                ),
            ),
            jobspy_queries=queries,
            ats_boards=boards,
        )


@dataclass(frozen=True)
class CollectedOffer:
    title: str
    company: str
    location: str
    modality: str
    url: str
    source: str
    description: str
    published_at: str = ""

    def to_markdown(self) -> str:
        """Render the normalized offer as YAML-frontmatter Markdown compatible with data/inbox/."""
        title_clean = _clean_frontmatter_value(self.title)
        company_clean = _clean_frontmatter_value(self.company)
        location_clean = _clean_frontmatter_value(self.location)
        modality_clean = _clean_frontmatter_value(self.modality)
        url_clean = _clean_frontmatter_value(self.url)
        source_clean = _clean_frontmatter_value(self.source)
        published_clean = _clean_frontmatter_value(self.published_at)

        lines = [
            "---",
            f"title: {title_clean}",
            f"company: {company_clean}",
            f"location: {location_clean}",
            f"modality: {modality_clean}",
            f"url: {url_clean}",
            f"source: {source_clean}",
        ]
        if published_clean:
            lines.append(f"published_at: {published_clean}")
        lines.append("---")
        lines.append("")

        heading = (
            f"# {title_clean} — {company_clean}"
            if title_clean and company_clean
            else f"# {title_clean or company_clean or 'Oferta sin título'}"
        )
        lines.append(heading)
        lines.append("")

        body = (self.description or "").strip()
        if body:
            lines.append(body)
        else:
            lines.append("(Descripción no disponible en la fuente de origen.)")
        lines.append("")
        return "\n".join(lines)


@dataclass(frozen=True)
class CollectorError:
    source: str
    target: str
    message: str
    status_code: int | None = None


@dataclass(frozen=True)
class CollectorBatchResult:
    offers: list[CollectedOffer] = field(default_factory=list)
    errors: list[CollectorError] = field(default_factory=list)


@dataclass(frozen=True)
class SeenOfferRecord:
    offer_id: str
    normalized_url: str
    seen_at: str
    score: int
    recommendation: str
    title: str = ""
    company: str = ""
    source: str = ""


@dataclass
class CandidateQueueRecord:
    offer_id: str
    status: str  # "presented" | "queued" | "skipped"
    score: int
    recommendation: str
    title: str
    company: str
    location: str
    modality: str
    url: str
    normalized_url: str
    source: str
    min_score: int
    queued_at: str
    updated_at: str
    raw_markdown: str
    # Optional pre-materialized artifact paths & AI metadata (Block 2C reserve)
    archive_path: str = ""
    draft_path: str = ""
    cv_html_path: str = ""
    cv_pdf_path: str = ""
    cv_pdf_warning: str = ""
    ai_status: str = ""
    ai_model: str = ""
    ai_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateQueueRecord":
        return cls(
            offer_id=str(data.get("offer_id") or "").strip(),
            status=str(data.get("status") or QUEUE_STATUS_QUEUED).strip().lower(),
            score=int(data.get("score") or 0),
            recommendation=str(data.get("recommendation") or "").strip(),
            title=str(data.get("title") or "").strip(),
            company=str(data.get("company") or "").strip(),
            location=str(data.get("location") or "").strip(),
            modality=str(data.get("modality") or "").strip(),
            url=str(data.get("url") or "").strip(),
            normalized_url=str(data.get("normalized_url") or "").strip(),
            source=str(data.get("source") or "").strip(),
            min_score=int(data.get("min_score") or 70),
            queued_at=str(data.get("queued_at") or "").strip(),
            updated_at=str(data.get("updated_at") or "").strip(),
            raw_markdown=str(data.get("raw_markdown") or ""),
            archive_path=str(data.get("archive_path") or "").strip(),
            draft_path=str(data.get("draft_path") or "").strip(),
            cv_html_path=str(data.get("cv_html_path") or "").strip(),
            cv_pdf_path=str(data.get("cv_pdf_path") or "").strip(),
            cv_pdf_warning=str(data.get("cv_pdf_warning") or "").strip(),
            ai_status=str(data.get("ai_status") or "").strip(),
            ai_model=str(data.get("ai_model") or "").strip(),
            ai_reason=str(data.get("ai_reason") or "").strip(),
        )


@dataclass
class SkipResult:
    skipped_offer_id: str
    skipped_in_queue: bool
    skipped_in_tracker: bool
    promoted: EvaluationResult | None = None
    remaining_queued: int = 0
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "skipped_offer_id": self.skipped_offer_id,
            "skipped_in_queue": self.skipped_in_queue,
            "skipped_in_tracker": self.skipped_in_tracker,
            "promoted": self.promoted.to_dict() if self.promoted else None,
            "remaining_queued": self.remaining_queued,
            "message": self.message,
        }


@dataclass
class CollectionReport:
    source_filter: str
    dry_run: bool
    evaluated: bool
    fetched_count: int
    ignored_company_count: int
    duplicate_count: int
    new_offers_count: int
    effective_top_k: int
    effective_min_score: int
    saved_paths: list[Path] = field(default_factory=list)
    collected_offers: list[CollectedOffer] = field(default_factory=list)
    errors: list[CollectorError] = field(default_factory=list)
    evaluations: list[EvaluationResult] = field(default_factory=list)
    top_k_results: list[EvaluationResult] = field(default_factory=list)
    effective_reserve_k: int = 0
    reserve_results: list[EvaluationResult] = field(default_factory=list)
    seen_recorded_count: int = 0
    queued_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_filter": self.source_filter,
            "dry_run": self.dry_run,
            "evaluated": self.evaluated,
            "fetched_count": self.fetched_count,
            "ignored_company_count": self.ignored_company_count,
            "duplicate_count": self.duplicate_count,
            "new_offers_count": self.new_offers_count,
            "effective_top_k": self.effective_top_k,
            "effective_reserve_k": self.effective_reserve_k,
            "effective_min_score": self.effective_min_score,
            "seen_recorded_count": self.seen_recorded_count,
            "queued_count": self.queued_count,
            "saved_paths": [str(p) for p in self.saved_paths],
            "errors": [asdict(err) for err in self.errors],
            "top_k_results": [r.to_dict() for r in self.top_k_results],
            "reserve_results": [r.to_dict() for r in self.reserve_results],
            "evaluations_count": len(self.evaluations),
        }


@dataclass
class TelegramNotificationResult:
    offer_id: str
    sent: bool
    skipped_already_notified: bool = False
    message_id: int | None = None
    pdf_sent: bool = False
    pdf_warning: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelegramSyncReport:
    enabled: bool
    status: str  # "ok" | "disabled" | "error"
    updates_fetched: int = 0
    processed_callbacks: int = 0
    processed_commands: int = 0
    ignored_unauthorized: int = 0
    applied_offer_ids: list[str] = field(default_factory=list)
    discarded_offer_ids: list[str] = field(default_factory=list)
    skipped_offer_ids: list[str] = field(default_factory=list)
    promoted_offer_ids: list[str] = field(default_factory=list)
    last_update_id: int | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DailyRunReport:
    dry_run: bool
    use_ai: bool
    telegram_enabled: bool
    sync_report: TelegramSyncReport | None = None
    collection_report: CollectionReport | None = None
    notifications: list[TelegramNotificationResult] = field(default_factory=list)
    zero_new_summary_sent: bool = False
    telegram_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "use_ai": self.use_ai,
            "telegram_enabled": self.telegram_enabled,
            "sync_report": self.sync_report.to_dict() if self.sync_report else None,
            "collection_report": (
                self.collection_report.to_dict() if self.collection_report else None
            ),
            "notifications": [n.to_dict() for n in self.notifications],
            "zero_new_summary_sent": self.zero_new_summary_sent,
            "telegram_errors": list(self.telegram_errors),
        }


@dataclass
class RefreshCVItem:
    offer_id: str
    origin: str  # "tracker" | "reserve" | "explicit"
    status: str  # "regenerated" | "skipped_missing_archive" | "skipped_discarded"
    cv_html_path: Path | None = None
    cv_pdf_path: Path | None = None
    cv_pdf_warning: str | None = None
    ai_status: str = ""
    ai_model: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "origin": self.origin,
            "status": self.status,
            "cv_html_path": str(self.cv_html_path) if self.cv_html_path else None,
            "cv_pdf_path": str(self.cv_pdf_path) if self.cv_pdf_path else None,
            "cv_pdf_warning": self.cv_pdf_warning,
            "ai_status": self.ai_status,
            "ai_model": self.ai_model,
            "reason": self.reason,
        }


@dataclass
class RefreshCVsReport:
    mode: str  # "pending" | "offer_id"
    use_ai: bool
    requested_count: int = 0
    regenerated_count: int = 0
    pdf_generated_count: int = 0
    skipped_missing_archive_count: int = 0
    skipped_other_count: int = 0
    items: list[RefreshCVItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "use_ai": self.use_ai,
            "requested_count": self.requested_count,
            "regenerated_count": self.regenerated_count,
            "pdf_generated_count": self.pdf_generated_count,
            "skipped_missing_archive_count": self.skipped_missing_archive_count,
            "skipped_other_count": self.skipped_other_count,
            "items": [item.to_dict() for item in self.items],
        }
