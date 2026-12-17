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

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["archive_path"] = str(self.archive_path) if self.archive_path else None
        payload["draft_path"] = str(self.draft_path) if self.draft_path else None
        payload["cv_html_path"] = str(self.cv_html_path) if self.cv_html_path else None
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
