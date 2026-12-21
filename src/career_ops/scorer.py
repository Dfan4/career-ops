"""Deterministic offer scoring engine (role-first, sector-agnostic, 100 + 8 capped at 100)."""

from __future__ import annotations

import re

from career_ops.collectors.base import (
    MADRID_LOCATION_TERMS,
    SPAIN_REMOTE_GEO_TERMS,
    find_non_madrid_locations,
)
from career_ops.models import (
    COMPANY_BLOCKED_CONSULTING,
    COMPANY_END_CLIENT,
    COMPANY_PREFERRED_END_CLIENT,
    COMPANY_UNKNOWN,
    COMPANY_WHITELISTED_CONSULTING,
    REC_ADAPT_CV,
    REC_APPLY_NOW,
    REC_DISCARD,
    REC_REVIEW_DOUBT,
    CandidateProfile,
    EvaluationResult,
    OfferData,
    ScoreBreakdown,
)
from career_ops.parser import normalize_text

# Default market skills catalog used to identify gaps when demanded by an offer
# but absent from the candidate's core_skills / secondary_skills.
DEFAULT_MARKET_SKILLS: dict[str, tuple[str, ...]] = {
    "Looker": ("looker", "looker studio"),
    "Cloud (Azure/AWS/GCP)": ("azure", "aws", "gcp", "google cloud", "databricks", "microsoft fabric"),
    "dbt": ("dbt",),
    "Spark": ("spark", "pyspark"),
    "Airflow": ("airflow", "apache airflow"),
    "Snowflake": ("snowflake",),
    "R": ("lenguaje r", "rstudio", "programacion en r"),
    "SAP / ERP": ("sap", "erp", "sap bi", "sap bw"),
    "SAS": ("sas", "sas enterprise"),
    "Qlik": ("qlik", "qlik sense", "qlikview"),
    "Alteryx": ("alteryx",),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "Terraform": ("terraform",),
    "Scala": ("scala",),
    "Java": ("java",),
    "Salesforce": ("salesforce",),
    "Jira": ("jira",),
    "MicroStrategy": ("microstrategy",),
}

_EXCLUDED_SALES_PATTERNS: tuple[str, ...] = (
    "ventas puras",
    "comercial de seguros",
    "agente de seguros",
    "asesor comercial de seguros",
    "comercial de banca",
    "gestor comercial bancario",
    "telemarketing",
    "teleoperador",
    "teleoperadora",
    "puerta fria",
    "venta fria",
    "cold calling",
    "asesor comercial",
    "ejecutivo comercial",
    "comercial captacion",
    "sales representative",
    "business development representative",
)

_CLASSICAL_AUDIT_PATTERNS: tuple[str, ...] = (
    "auditoria financiera",
    "auditoria de cuentas",
    "auditor financiero",
    "auditora financiera",
    "auditor de cuentas",
    "auditor contable",
    "auditoria contable",
    "statutory audit",
    "financial audit",
    "cuentas anuales",
    "plan general contable",
    "cierre contable",
    "asientos contables",
    "contabilidad general",
)

_RISK_AUDIT_PROTECTION_PATTERNS: tuple[str, ...] = (
    "business risk",
    "risk audit",
    "risk analytics",
    "it risk",
    "data risk",
    "auditoria de riesgos",
    "auditoria de datos",
    "auditoria tecnologica",
    "riesgo operacional",
    "riesgo de credito",
    "risk & compliance",
)

_REMOTE_PATTERNS: tuple[str, ...] = (
    "100% remoto",
    "full remote",
    "fully remote",
    "teletrabajo 100%",
    "remoto",
    "remote",
    "teletrabajo total",
    "work from home",
)

_FOREIGN_REMOTE_RESTRICTION_PATTERNS: tuple[str, ...] = (
    "remote us",
    "us remote",
    "remote usa",
    "usa remote",
    "remote uk",
    "uk remote",
    "remote germany",
    "germany remote",
    "remote berlin",
    "berlin remote",
    "remote amsterdam",
    "amsterdam remote",
    "remote netherlands",
    "remote france",
    "remote brazil",
    "remote sao paulo",
    "remote london",
    "remote ireland",
    "remote poland",
    "solo residentes en alemania",
    "us citizens only",
    "based in germany",
    "based in the netherlands",
    "based in brazil",
)

MIN_USEFUL_DESCRIPTION_CHARS: int = 150
INCOMPLETE_DESCRIPTION_SCORE_CAP: int = 55
INCOMPLETE_DESCRIPTION_QUESTION_PREFIX: str = "Descripción incompleta / bloqueada en descarga"
_EMPTY_DESCRIPTION_PLACEHOLDER_NORM: str = normalize_text(
    "(Descripción no disponible en la fuente de origen.)"
)
_FRONTMATTER_BLOCK_RE = re.compile(r"\A---\s*\r?\n.*?\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_INLINE_META_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ_ ]{2,24})(?:\*\*)?\s*:\s*(.+?)\s*$"
)
_INLINE_META_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "titulo",
        "puesto",
        "rol",
        "role",
        "company",
        "empresa",
        "compania",
        "location",
        "ubicacion",
        "ciudad",
        "localizacion",
        "modality",
        "modalidad",
        "work_mode",
        "url",
        "enlace",
        "link",
        "source",
        "fuente",
        "published_at",
    }
)

_HYBRID_PATTERNS: tuple[str, ...] = (
    "hibrido",
    "hibrida",
    "hybrid",
    "teletrabajo parcial",
    "modelo hibrido",
    "modalidad hibrida",
    "dias en oficina",
    "dias oficina",
)

_ONSITE_PATTERNS: tuple[str, ...] = (
    "100% presencial",
    "presencial",
    "on-site",
    "onsite",
    "en oficina",
)

_JUNIOR_SIGNALS: tuple[str, ...] = (
    "junior",
    "graduate",
    "graduado",
    "recien graduado",
    "entry level",
    "entry-level",
    "early career",
    "early careers",
    "trainee",
    "sin experiencia",
    "practicas",
    "beca",
    "junior talent",
)

# Role Tier hierarchy (bloque Rol / 35 pts):
# - Tier 1 (35/35): Risk Data / Risk Analytics / Business Risk / GRC / Risk Audit
#                   & Enterprise AI / GenAI / AI Solutions / Process Automation.
# - Tier 2 (28/35): Data / BI / Operations Analyst explicitly mentioning AI, LLMs,
#                   advanced automation, or banking/risk.
# - Tier 3 (16-18/35): Generic Data / Reporting Analyst without AI, automation, or risk.
ROLE_TIER_1_SCORE: int = 35
ROLE_TIER_2_SCORE: int = 28
ROLE_TIER_3_JUNIOR_SCORE: int = 18
ROLE_TIER_3_TITLE_SCORE: int = 17
ROLE_TIER_3_BODY_SCORE: int = 16

_TIER1_ROLE_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "risk_audit",
        "Risk Data / GRC / Risk Audit",
        (
            "risk data",
            "risk analytics",
            "risk analyst",
            "analista de riesgos",
            "analista de riesgo",
            "business risk",
            "grc",
            "governance risk",
            "risk audit",
            "risk audit analyst",
            "risk management",
            "credit risk",
            "operational risk",
            "model risk",
            "fraud risk",
            "market risk",
            "it risk",
            "data risk",
            "compliance analytics",
            "auditoria de riesgos",
            "auditoria de datos",
            "riesgo operacional",
            "riesgo de credito",
            "riesgos y control",
            "gestion de riesgos",
        ),
    ),
    (
        "ai_consulting",
        "Enterprise AI / GenAI / AI Solutions",
        (
            "enterprise ai",
            "genai",
            "generative ai",
            "ia generativa",
            "ai solutions",
            "ai analyst",
            "analista ia",
            "analista de ia",
            "ai consultant",
            "consultor ia",
            "consultor de ia",
            "ai & data",
            "data & ai",
            "data and ai",
            "ai engineer",
            "ai specialist",
            "llm",
            "ai automation",
            "ai operations",
            "agentic ai",
        ),
    ),
    (
        "ops_automation",
        "Process Automation",
        (
            "process automation",
            "automatizacion de procesos",
            "intelligent automation",
            "hyperautomation",
            "hiperautomatizacion",
            "operations & automation",
            "operations automation",
            "automation analyst",
            "analista de automatizacion",
            "automation specialist",
            "rpa",
        ),
    ),
)

_TIER2_DIFFERENTIATOR_SIGNALS: tuple[str, ...] = (
    # IA / LLMs / GenAI
    "ia",
    "ai",
    "inteligencia artificial",
    "artificial intelligence",
    "llm",
    "llms",
    "genai",
    "generative ai",
    "ia generativa",
    "rag",
    "agentes ia",
    "ai agents",
    "agentic",
    "prompt engineering",
    "machine learning",
    "nlp",
    "openai",
    "copilot",
    # Automatizacion avanzada
    "automatizacion",
    "automation",
    "process automation",
    "automatizacion de procesos",
    "power automate",
    "rpa",
    "n8n",
    "orquestacion",
    "orchestration",
    "workflows",
    "workflow automation",
    "hyperautomation",
    "hiperautomatizacion",
    # Banca / Riesgos / GRC / Control
    "banca",
    "banking",
    "entidad financiera",
    "fintech",
    "riesgo",
    "riesgos",
    "risk",
    "grc",
    "risk analytics",
    "business risk",
    "risk audit",
    "control interno",
    "controles internos",
    "internal controls",
    "compliance",
    "cumplimiento normativo",
    "fraude",
    "fraud",
    "basilea",
    "basel",
    "dora",
    "kyc",
    "aml",
)

_GENERIC_ANALYST_TITLE_TERMS: tuple[str, ...] = (
    "data analyst",
    "analista de datos",
    "reporting analyst",
    "bi analyst",
    "business intelligence",
    "business analyst",
    "operations analyst",
    "analytics analyst",
    "data & bi",
    "bi & reporting",
)

_SENIOR_TITLE_SIGNALS: tuple[str, ...] = (
    "senior",
    "sr",
    "lead",
    "leader",
    "lider",
    "staff",
    "principal",
    "head of",
    "director",
    "vp",
    "vice president",
    "manager",
    "architect",
)

_COMPANY_CONSULTING_NAME_SIGNALS: tuple[str, ...] = (
    "consulting",
    "consultoria",
    "consultores",
    "outsourcing",
    "staffing",
    "ett",
    "talent solutions",
)

_FOREIGN_LANGUAGES: dict[str, tuple[str, ...]] = {
    "Alemán": ("aleman", "german", "deutsch"),
    "Francés": ("frances", "french", "francais"),
    "Italiano": ("italiano", "italian"),
    "Portugués": ("portugues", "portuguese"),
    "Neerlandés": ("neerlandes", "holandes", "dutch"),
    "Catalán": ("catalan", "catala"),
    "Euskera": ("euskera", "vasco", "basque"),
    "Chino": ("chino", "mandarin", "chinese"),
    "Japonés": ("japones", "japanese"),
    "Árabe": ("arabe", "arabic"),
    "Polaco": ("polaco", "polish"),
    "Ruso": ("ruso", "russian"),
    "Sueco": ("sueco", "swedish"),
    "Coreano": ("coreano", "korean"),
}

_LANG_MANDATORY_CUES: tuple[str, ...] = (
    "imprescindible",
    "obligatorio",
    "obligatoria",
    "requerido",
    "requerida",
    "required",
    "mandatory",
    "must",
    "fluent",
    "fluido",
    "fluida",
    "nativo",
    "nativa",
    "native",
    "bilingue",
    "bilingual",
    "c1",
    "c2",
    "b2",
    "nivel alto",
    "nivel avanzado",
    "avanzado",
    "proficiency",
    "indispensable",
    "requisito",
)

_LANG_OPTIONAL_CUES: tuple[str, ...] = (
    "valorable",
    "se valorara",
    "plus",
    "nice to have",
    "nice-to-have",
    "deseable",
    "opcional",
    "bonus",
    "no imprescindible",
    "preferred",
    "beneficial",
    "un plus",
)

_REQUIRED_SECTION_CUES: tuple[str, ...] = (
    "imprescindible",
    "obligatorio",
    "requisitos",
    "requirements",
    "must have",
    "required",
    "minimo",
)

_EXP_RANGE_RE = re.compile(
    r"(?<![0-9])(\d{1,2})\s*(?:-|–|a|al|to)\s*(\d{1,2})\s*(?:\+\s*)?(?:anos|years|yrs)(?![a-z0-9])"
)
_EXP_MIN_PREFIX_RE = re.compile(
    r"(?:minimo|al menos|at least|minimum|mas de|more than|over|\+|>=)\s*(\d{1,2})\s*(?:\+\s*)?(?:anos|years|yrs)(?![a-z0-9])"
)
_EXP_PLUS_RE = re.compile(
    r"(?<![0-9])(\d{1,2})\s*\+\s*(?:anos|years|yrs)(?![a-z0-9])"
)
_EXP_PLAIN_RE = re.compile(
    r"(?<![0-9])(\d{1,2})\s*(?:anos|years|yrs)\s+(?:de\s+)?(?:experiencia|experience)"
)


def _contains_term(norm_text: str, term: str) -> bool:
    norm_term = normalize_text(term)
    if not norm_term:
        return False
    escaped = re.escape(norm_term).replace(r"\ ", r"\s+")
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, norm_text) is not None


def _any_term(norm_text: str, terms: tuple[str, ...] | list[str]) -> list[str]:
    return [t for t in terms if _contains_term(norm_text, t)]


def _extract_required_lines(raw_text: str) -> str:
    """Extract normalized lines belonging to mandatory/requirements context."""
    lines = raw_text.splitlines()
    in_required = False
    in_optional = False
    collected: list[str] = []

    for line in lines:
        norm_line = normalize_text(line)
        if not norm_line:
            continue
        is_heading = line.lstrip().startswith("#") or norm_line.endswith(":")
        if is_heading:
            if any(c in norm_line for c in ("valorable", "nice to have", "deseable", "plus", "preferred")):
                in_optional = True
                in_required = False
                continue
            if any(c in norm_line for c in ("requisito", "requirement", "imprescindible", "perfil buscado", "que buscamos", "what you bring")):
                in_required = True
                in_optional = False
                continue
            in_required = False
            in_optional = False

        if in_required or (not in_optional and any(c in norm_line for c in _REQUIRED_SECTION_CUES)):
            collected.append(norm_line)

    return " ".join(collected)


def _check_role_and_exclusions(
    offer: OfferData,
    profile: CandidateProfile,
    red_flags: list[str],
    clarification_questions: list[str],
) -> tuple[int, list[str], str]:
    norm_title = normalize_text(offer.title)
    norm_text = offer.normalized_text

    # 1. Pure sales / telemarketing / commercial banking-insurance exclusion
    sales_hits = _any_term(norm_text, _EXCLUDED_SALES_PATTERNS)
    if sales_hits:
        red_flags.append(
            f"Rol excluido (ventas/comercial/telemarketing): detectado '{sales_hits[0]}'."
        )

    # 2. Classical financial/accounting audit exclusion (protecting Business Risk / Risk Audit)
    classical_title_hits = _any_term(norm_title, _CLASSICAL_AUDIT_PATTERNS)
    classical_body_hits = _any_term(norm_text, _CLASSICAL_AUDIT_PATTERNS)
    risk_protection_title = _any_term(norm_title, _RISK_AUDIT_PROTECTION_PATTERNS)
    risk_protection_body = _any_term(norm_text, _RISK_AUDIT_PROTECTION_PATTERNS)

    if classical_title_hits:
        red_flags.append(
            f"Rol excluido (auditoría financiera/contable clásica): detectado '{classical_title_hits[0]}' en el título."
        )
    elif classical_body_hits and not risk_protection_title and not risk_protection_body:
        red_flags.append(
            f"Rol excluido (auditoría financiera/contable clásica): detectado '{classical_body_hits[0]}'."
        )

    # 3. Target role matching with Tier hierarchy (0-35)
    matched_roles: list[str] = []
    title_matched_tracks: list[str] = []
    body_matched_tracks: list[str] = []

    for role in profile.target_roles:
        title_hits = _any_term(norm_title, role.keywords)
        body_hits = _any_term(norm_text, role.keywords)
        if title_hits or body_hits:
            matched_roles.append(role.name)
            if title_hits:
                title_matched_tracks.append(role.track)
            else:
                body_matched_tracks.append(role.track)

    tier1_title_track: str | None = None
    tier1_title_label: str | None = None
    tier1_body_hits_count = 0
    tier1_body_track: str | None = None
    tier1_body_label: str | None = None

    for track, label, terms in _TIER1_ROLE_GROUPS:
        t_hits = _any_term(norm_title, terms)
        if t_hits and tier1_title_track is None:
            tier1_title_track = track
            tier1_title_label = label
        b_hits = _any_term(norm_text, terms)
        if b_hits:
            tier1_body_hits_count += len(b_hits)
            if tier1_body_track is None:
                tier1_body_track = track
                tier1_body_label = label

    has_tier2_signal = bool(_any_term(norm_text, _TIER2_DIFFERENTIATOR_SIGNALS))
    has_generic_title = bool(_any_term(norm_title, _GENERIC_ANALYST_TITLE_TERMS))
    has_any_title_role = bool(title_matched_tracks) or has_generic_title
    has_any_body_role = bool(body_matched_tracks)
    has_junior = bool(_any_term(norm_text, _JUNIOR_SIGNALS))

    # Tier 1 (35/35): Risk Data / Risk Analytics / Business Risk / GRC / Risk Audit
    #                 or Enterprise AI / GenAI / AI Solutions / Process Automation in title.
    if tier1_title_track is not None:
        if not matched_roles and tier1_title_label:
            matched_roles.append(tier1_title_label)
        return ROLE_TIER_1_SCORE, matched_roles, tier1_title_track

    # Tier 2 (28/35): Data / BI / Operations / Graduate Analyst explicitly mentioning
    #                 AI, LLMs, advanced automation, or banking/risk.
    if has_any_title_role and has_tier2_signal:
        primary_track = (
            title_matched_tracks[0]
            if title_matched_tracks
            else (tier1_body_track or "data_bi")
        )
        if not matched_roles:
            matched_roles.append("Data / BI / Operations Analyst (Tier 2)")
        return ROLE_TIER_2_SCORE, matched_roles, primary_track

    # Body-only strong Tier 1 signals (when title is non-specific, e.g. generic graduate/analyst)
    if tier1_body_hits_count >= 2 and (has_any_body_role or not norm_title):
        primary_track = tier1_body_track or (body_matched_tracks[0] if body_matched_tracks else "default")
        if not matched_roles and tier1_body_label:
            matched_roles.append(tier1_body_label)
        return ROLE_TIER_2_SCORE, matched_roles, primary_track

    # Tier 3 (16-18/35): Generic Data / Reporting / BI / Operations Analyst without AI,
    #                    automation, or risk layer (always strictly below Tier 1 and Tier 2).
    if has_any_title_role:
        primary_track = title_matched_tracks[0] if title_matched_tracks else "data_bi"
        if not matched_roles:
            matched_roles.append("Data / Reporting Analyst")
        tier3_score = ROLE_TIER_3_JUNIOR_SCORE if has_junior else ROLE_TIER_3_TITLE_SCORE
        return tier3_score, matched_roles, primary_track

    if has_any_body_role:
        primary_track = body_matched_tracks[0]
        if has_tier2_signal:
            return ROLE_TIER_2_SCORE, matched_roles, primary_track
        return ROLE_TIER_3_BODY_SCORE, matched_roles, primary_track

    if not norm_title:
        clarification_questions.append(
            "No se ha podido identificar el título del puesto. ¿Qué rol exacto desempeñarías?"
        )
    return 6, [], "default"


def _score_skills(
    offer: OfferData,
    profile: CandidateProfile,
    clarification_questions: list[str],
) -> tuple[int, list[str], list[str], list[str]]:
    norm_text = offer.normalized_text
    required_context = _extract_required_lines(offer.raw_text)

    matched_core: list[str] = []
    matched_secondary: list[str] = []
    missing_skills: list[str] = []
    missing_core_skills: list[str] = []

    known_skill_names_norm = {
        normalize_text(name)
        for name in (*profile.core_skills.keys(), *profile.secondary_skills.keys())
    }

    for skill_name, aliases in profile.core_skills.items():
        if _any_term(norm_text, aliases):
            matched_core.append(skill_name)

    for skill_name, aliases in profile.secondary_skills.items():
        if _any_term(norm_text, aliases):
            matched_secondary.append(skill_name)

    for market_skill, aliases in DEFAULT_MARKET_SKILLS.items():
        if normalize_text(market_skill) in known_skill_names_norm:
            continue
        if _any_term(norm_text, aliases):
            missing_skills.append(market_skill)
            if required_context and _any_term(required_context, aliases):
                missing_core_skills.append(market_skill)

    matched_skills = matched_core + matched_secondary
    core_hits = len(matched_core)
    sec_hits = len(matched_secondary)
    gap_hits = len(missing_skills)
    total_demanded = core_hits + sec_hits + gap_hits

    if total_demanded == 0:
        clarification_questions.append(
            "La oferta no detalla herramientas o skills técnicas concretas. ¿Qué stack (SQL, Python, Power BI, Excel) se utilizará?"
        )
        return 14, matched_skills, missing_skills, missing_core_skills

    coverage = (core_hits * 1.0 + sec_hits * 0.85) / total_demanded
    depth_factor = min(1.0, (core_hits * 1.0 + sec_hits * 0.6) / 3.5)
    skills_score = int(round(35 * (0.65 * coverage + 0.35 * depth_factor)))
    skills_score = max(0, min(35, skills_score))

    return skills_score, matched_skills, missing_skills, missing_core_skills


def extract_useful_description(raw_text: str) -> str:
    """Extract useful description body excluding YAML frontmatter, top heading, metadata lines, and empty placeholder."""
    body = _FRONTMATTER_BLOCK_RE.sub("", raw_text or "")
    useful_lines: list[str] = []
    skipped_top_heading = False

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not skipped_top_heading and stripped.startswith("# ") and not stripped.startswith("##"):
            skipped_top_heading = True
            continue
        inline_match = _INLINE_META_LINE_RE.match(line)
        if inline_match:
            key_norm = normalize_text(inline_match.group(1))
            if key_norm in _INLINE_META_HEADER_KEYS:
                continue
        if normalize_text(stripped) == _EMPTY_DESCRIPTION_PLACEHOLDER_NORM:
            continue
        useful_lines.append(stripped)

    return re.sub(r"\s+", " ", " ".join(useful_lines)).strip()


def is_incomplete_description_result(result: EvaluationResult) -> bool:
    """Return True if the offer was flagged for an incomplete or download-blocked description."""
    return any(
        q.startswith(INCOMPLETE_DESCRIPTION_QUESTION_PREFIX)
        for q in result.clarification_questions
    )


def _score_location(
    offer: OfferData,
    profile: CandidateProfile,
    red_flags: list[str],
    warnings: list[str],
    clarification_questions: list[str],
) -> int:
    meta_loc_norm = normalize_text(offer.location)
    loc_text = normalize_text(f"{offer.location} {offer.modality}")
    full_text = offer.normalized_text

    # Check foreign remote restriction first
    if _any_term(full_text, _FOREIGN_REMOTE_RESTRICTION_PATTERNS):
        red_flags.append(
            "Oferta remota restringida fuera de España (no compatible con residencia en Madrid)."
        )
        return 0

    madrid_terms = tuple(dict.fromkeys((*profile.target_cities, *MADRID_LOCATION_TERMS)))

    in_madrid_meta = bool(_any_term(meta_loc_norm, madrid_terms))
    other_geo_meta = find_non_madrid_locations(meta_loc_norm, include_short_codes=True)
    has_spain_meta = bool(_any_term(meta_loc_norm, SPAIN_REMOTE_GEO_TERMS))

    is_hybrid = bool(_any_term(loc_text, _HYBRID_PATTERNS)) or bool(
        _any_term(full_text, _HYBRID_PATTERNS)
    )
    is_remote = bool(_any_term(loc_text, _REMOTE_PATTERNS)) or bool(
        _any_term(full_text, _REMOTE_PATTERNS)
    )
    is_onsite = bool(_any_term(loc_text, _ONSITE_PATTERNS)) or bool(
        _any_term(full_text, _ONSITE_PATTERNS)
    )

    # Full remote vs hybrid distinction when both "remoto" and "hibrido" appear (e.g. "2 días oficina / 3 remoto")
    is_full_remote = (
        bool(
            _any_term(
                full_text,
                (
                    "100% remoto",
                    "full remote",
                    "fully remote",
                    "teletrabajo 100%",
                    "teletrabajo total",
                ),
            )
        )
        or (is_remote and not is_hybrid and not is_onsite)
    )
    meta_loc_is_remote = (
        bool(_any_term(loc_text, _REMOTE_PATTERNS))
        and not bool(_any_term(loc_text, _HYBRID_PATTERNS))
        and not bool(_any_term(loc_text, _ONSITE_PATTERNS))
    )

    # Strict allowlist when explicit `location` metadata is present:
    # ONLY Madrid / Comunidad de Madrid (including municipalities) OR explicit remote valid in Spain/EMEA-Spain.
    if meta_loc_norm:
        if in_madrid_meta:
            if is_hybrid:
                return 15
            if is_full_remote:
                return 13
            if is_onsite:
                warnings.append(
                    "Modalidad 100% presencial en Madrid (preferencia del perfil: híbrido)."
                )
                return 11
            warnings.append(
                "Ubicación en Madrid sin modalidad detallada (confirmar política de teletrabajo)."
            )
            return 12

        # Never accept remote/hybrid tied to another city or foreign country (Berlin, Amsterdam, São Paulo, etc.)
        if other_geo_meta:
            red_flags.append(
                f"Ubicación fuera de Madrid ({other_geo_meta[0].title()}): "
                "no compatible con residencia en Madrid ni remoto exclusivo en España."
            )
            return 0

        if has_spain_meta:
            if (is_full_remote or meta_loc_is_remote) and profile.allow_remote_spain:
                return 12
            company_norm = normalize_text(offer.company)
            body_geo_norm = normalize_text(extract_useful_description(offer.raw_text))
            other_geo_body = [
                loc
                for loc in find_non_madrid_locations(body_geo_norm, include_short_codes=False)
                if not (company_norm and _contains_term(company_norm, loc))
            ]
            if _any_term(body_geo_norm, madrid_terms) and not other_geo_body:
                if is_hybrid:
                    return 15
                if is_onsite:
                    warnings.append(
                        "Modalidad 100% presencial en Madrid (preferencia del perfil: híbrido)."
                    )
                    return 11
                warnings.append(
                    "Ubicación en Madrid sin modalidad detallada (confirmar política de teletrabajo)."
                )
                return 12
            if other_geo_body:
                red_flags.append(
                    f"Ubicación fuera de Madrid ('{offer.location}' / {other_geo_body[0].title()}) "
                    "sin opción 100% remota explícita en España."
                )
                return 0
            clarification_questions.append(
                f"Ubicación genérica ('{offer.location}') sin indicar Madrid ni confirmar modalidad 100% remota en España. "
                "¿El puesto está en Madrid o permite teletrabajo 100% desde España?"
            )
            return 7

        red_flags.append(
            f"Ubicación fuera de Madrid ('{offer.location}'): solo se aceptan puestos en Madrid "
            "o remoto explícito en España / EMEA-Spain."
        )
        return 0

    # Fallback when no explicit `location` metadata exists (e.g. raw unstructured text)
    company_norm = normalize_text(offer.company)
    body_geo_norm = normalize_text(extract_useful_description(offer.raw_text))
    in_madrid_body = bool(_any_term(body_geo_norm, madrid_terms))
    other_geo_body = [
        loc
        for loc in find_non_madrid_locations(body_geo_norm, include_short_codes=False)
        if not (company_norm and _contains_term(company_norm, loc))
    ]
    has_spain_body = bool(_any_term(body_geo_norm, SPAIN_REMOTE_GEO_TERMS))

    if in_madrid_body and not other_geo_body:
        if is_hybrid:
            return 15
        if is_full_remote:
            return 13
        if is_onsite:
            warnings.append("Modalidad 100% presencial en Madrid (preferencia del perfil: híbrido).")
            return 11
        warnings.append("Ubicación en Madrid sin modalidad detallada (confirmar política de teletrabajo).")
        return 12

    if other_geo_body and not in_madrid_body:
        red_flags.append(
            f"Ubicación fuera de Madrid ({other_geo_body[0].title()}): "
            "no compatible con residencia en Madrid ni remoto exclusivo en España."
        )
        return 0

    if is_full_remote and has_spain_body and profile.allow_remote_spain:
        return 12

    clarification_questions.append(
        "No se especifica ubicación ni modalidad de trabajo. ¿El puesto está en Madrid o permite 100% remoto desde España?"
    )
    return 7


def _score_experience(
    offer: OfferData,
    profile: CandidateProfile,
    red_flags: list[str],
    warnings: list[str],
    clarification_questions: list[str],
) -> tuple[int, float | None]:
    norm_title = normalize_text(offer.title)
    norm_text = offer.normalized_text

    ranges: list[tuple[int, int]] = []
    for m in _EXP_RANGE_RE.finditer(norm_text):
        low, high = int(m.group(1)), int(m.group(2))
        if 0 <= low <= 20 and 0 <= high <= 25 and low <= high:
            ranges.append((low, high))

    mins: list[int] = []
    for regex in (_EXP_MIN_PREFIX_RE, _EXP_PLUS_RE, _EXP_PLAIN_RE):
        for m in regex.finditer(norm_text):
            val = int(m.group(1))
            if 0 <= val <= 20:
                mins.append(val)

    # Unconditional title seniority check (word-boundary matched, so 'manager' does NOT match 'management'):
    # Must fire even if the description mentions 1-2 years for a specific tool or sub-skill.
    senior_title_hits = _any_term(norm_title, _SENIOR_TITLE_SIGNALS)
    if senior_title_hits:
        detected_years: float | None = None
        if ranges:
            detected_years = float(max(r[1] for r in ranges))
        elif mins:
            detected_years = float(max(mins))
        red_flags.append(
            f"Nivel de seniority incompatible en el título ('{offer.title}', señal '{senior_title_hits[0]}'); "
            f"el perfil es junior (0-{profile.viable_max_years} años)."
        )
        return 0, detected_years

    # Evaluate ranges first if present
    if ranges:
        worst_low = max(r[0] for r in ranges)
        worst_high = max(r[1] for r in ranges)
        # Check also standalone minimums
        standalone_max = max(mins) if mins else 0
        effective_min = max(worst_low, standalone_max) if standalone_max > worst_high else worst_low

        if effective_min > profile.viable_max_years or (
            worst_low >= profile.viable_max_years and worst_high > profile.viable_max_years
        ):
            red_flags.append(
                f"Exige más de {profile.viable_max_years} años de experiencia ({worst_low}-{worst_high} años)."
            )
            return 0, float(worst_high)
        if worst_high <= profile.optimal_max_years:
            return 15, float(worst_high)
        if worst_high <= profile.viable_max_years:
            warnings.append(
                f"Experiencia solicitada en rango límite ({worst_low}-{worst_high} años; óptimo 0-{profile.optimal_max_years})."
            )
            return 10, float(worst_high)
        # e.g. 2-4 years -> low <= 2 but high > 3
        warnings.append(
            f"Rango de experiencia amplio ({worst_low}-{worst_high} años): confirmar si aceptan perfil junior."
        )
        return 8, float(worst_low)

    if mins:
        req_years = max(mins)
        if req_years > profile.viable_max_years:
            red_flags.append(
                f"Exige más de {profile.viable_max_years} años de experiencia ({req_years}+ años)."
            )
            return 0, float(req_years)
        if req_years <= profile.optimal_max_years:
            return 15, float(req_years)
        warnings.append(
            f"Exige {req_years} años de experiencia (rango viable 2-{profile.viable_max_years} años con aviso)."
        )
        return 10, float(req_years)

    # No explicit years found: inspect junior signals
    if _any_term(norm_text, _JUNIOR_SIGNALS):
        return 15, 0.0

    clarification_questions.append(
        f"La oferta no indica años de experiencia ni nivel de seniority. ¿Es válida para un perfil de 0-{profile.optimal_max_years} años?"
    )
    return 8, None


def _check_languages(
    offer: OfferData,
    profile: CandidateProfile,
    red_flags: list[str],
    clarification_questions: list[str],
) -> None:
    allowed_norm = {normalize_text(lang) for lang in profile.allowed_languages}
    lines = offer.raw_text.splitlines()

    for lang_label, aliases in _FOREIGN_LANGUAGES.items():
        if any(normalize_text(a) in allowed_norm for a in aliases):
            continue
        if not _any_term(offer.normalized_text, aliases):
            continue

        # Inspect lines mentioning this language to distinguish mandatory vs optional vs ambiguous
        matching_lines = [
            normalize_text(line)
            for line in lines
            if _any_term(normalize_text(line), aliases)
        ]
        context = " ".join(matching_lines) if matching_lines else offer.normalized_text

        has_optional = bool(_any_term(context, _LANG_OPTIONAL_CUES))
        has_mandatory = bool(_any_term(context, _LANG_MANDATORY_CUES))

        if has_mandatory and not has_optional:
            red_flags.append(
                f"Idioma obligatorio fuera del perfil (español/inglés): {lang_label}."
            )
        elif not has_optional:
            clarification_questions.append(
                f"La oferta menciona {lang_label} sin aclarar si es obligatorio o solo valorable. ¿Es requisito imprescindible?"
            )


def _match_whitelisted_consultancy(company_norm: str, profile: CandidateProfile) -> str | None:
    if not company_norm:
        return None
    for canonical, aliases in profile.whitelisted_consultancy_aliases.items():
        if any(_contains_term(company_norm, alias) for alias in aliases):
            return canonical
    for name in profile.whitelisted_consultancies:
        if _contains_term(company_norm, name):
            return name
    return None


def _classify_company_and_bonus(
    offer: OfferData,
    profile: CandidateProfile,
    red_flags: list[str],
    clarification_questions: list[str],
) -> tuple[str, str, int]:
    company_norm = normalize_text(offer.company)
    text_norm = offer.normalized_text
    max_bonus = profile.scoring.max_bonus_points

    if not company_norm:
        clarification_questions.append(
            "No se ha identificado el nombre de la empresa. ¿Se trata de cliente final o de una consultora/ETT?"
        )
        return COMPANY_UNKNOWN, "Empresa no especificada en la oferta.", 0

    # 1. Explicit blocked consultancies (PwC, KPMG, Capgemini, Indra, ETTs, etc.)
    for blocked in profile.blocked_consultancies:
        if _contains_term(company_norm, blocked):
            red_flags.append(
                f"Consultora/outsourcing bloqueada por política del candidato: {offer.company}."
            )
            return (
                COMPANY_BLOCKED_CONSULTING,
                f"Consultora/outsourcing bloqueada explícitamente ({blocked}).",
                0,
            )

    # 2. Whitelisted consultancies (exact 7, only in data/AI/automation/risk areas)
    whitelisted = _match_whitelisted_consultancy(company_norm, profile)
    if whitelisted is not None:
        area_hits = _any_term(text_norm, profile.whitelisted_consulting_areas)
        big_signals = _any_term(text_norm, profile.big_company_signals)
        if area_hits:
            bonus = min(max_bonus, 6 if big_signals else 4)
            return (
                COMPANY_WHITELISTED_CONSULTING,
                f"Consultora en lista blanca ({whitelisted}) con área válida ({area_hits[0]}).",
                bonus,
            )
        clarification_questions.append(
            f"La empresa ({whitelisted}) está en la lista blanca de consultoras, pero el anuncio no confirma que el área sea Datos, IA, Automatización o Riesgos. ¿Puedes confirmar el área?"
        )
        return (
            COMPANY_WHITELISTED_CONSULTING,
            f"Consultora en lista blanca ({whitelisted}) con área pendiente de confirmar.",
            0,
        )

    # 3. Preferred end-client companies (multisectorial list)
    for pref in profile.preferred_companies:
        if _contains_term(company_norm, pref):
            return (
                COMPANY_PREFERRED_END_CLIENT,
                f"Gran empresa cliente final en lista preferred_companies ({pref}).",
                max_bonus,
            )

    # 4. Generic consultancy / outsourcing / ETT NOT in whitelist
    company_looks_consulting = bool(_any_term(company_norm, _COMPANY_CONSULTING_NAME_SIGNALS))
    text_looks_consulting = bool(_any_term(text_norm, profile.consulting_generic_signals))
    if company_looks_consulting or text_looks_consulting:
        red_flags.append(
            f"Consultora/outsourcing/ETT fuera de la lista blanca de 7 consultoras permitidas ({offer.company})."
        )
        return (
            COMPANY_BLOCKED_CONSULTING,
            "Detectada como consultora/outsourcing/ETT fuera de la lista blanca.",
            0,
        )

    # 5. Any other end-client company (sector-agnostic, ZERO penalty!)
    big_signals = _any_term(text_norm, profile.big_company_signals)
    if big_signals:
        bonus = min(max_bonus, 6 if len(big_signals) >= 2 else 5)
        return (
            COMPANY_END_CLIENT,
            f"Empresa cliente final con señales de gran empresa ({', '.join(big_signals[:2])}).",
            bonus,
        )

    return (
        COMPANY_END_CLIENT,
        "Empresa cliente final válida por defecto (agnóstico al sector, sin penalización).",
        0,
    )


def score_offer(offer: OfferData, profile: CandidateProfile) -> EvaluationResult:
    """Evaluate an OfferData deterministically against CandidateProfile."""
    red_flags: list[str] = []
    warnings: list[str] = []
    clarification_questions: list[str] = []

    role_score, matched_roles, primary_track = _check_role_and_exclusions(
        offer, profile, red_flags, clarification_questions
    )
    skills_score, matched_skills, missing_skills, missing_core_skills = _score_skills(
        offer, profile, clarification_questions
    )
    location_score = _score_location(
        offer, profile, red_flags, warnings, clarification_questions
    )
    experience_score, detected_years = _score_experience(
        offer, profile, red_flags, warnings, clarification_questions
    )
    _check_languages(offer, profile, red_flags, clarification_questions)
    company_type, company_reason, company_bonus = _classify_company_and_bonus(
        offer, profile, red_flags, clarification_questions
    )

    useful_description = extract_useful_description(offer.raw_text)
    incomplete_description = len(useful_description) < MIN_USEFUL_DESCRIPTION_CHARS
    if incomplete_description:
        clarification_questions.append(
            f"{INCOMPLETE_DESCRIPTION_QUESTION_PREFIX} "
            f"({len(useful_description)} caracteres útiles; mínimo {MIN_USEFUL_DESCRIPTION_CHARS}). "
            "Revisa el enlace original antes de decidir."
        )

    raw_total = (
        role_score
        + skills_score
        + location_score
        + experience_score
        + company_bonus
    )
    final_score = max(0, min(100, raw_total))
    if incomplete_description:
        final_score = min(final_score, INCOMPLETE_DESCRIPTION_SCORE_CAP)

    breakdown = ScoreBreakdown(
        role_score=role_score,
        skills_score=skills_score,
        location_score=location_score,
        experience_score=experience_score,
        company_bonus=company_bonus,
        raw_total=raw_total,
        final_score=final_score,
    )

    # Gapless decision logic:
    # - DESCARTAR if any red_flag OR score < 50
    # - REVISAR_DUDA if no red_flags and score >= 50 and clarification_questions exist
    # - APLICAR_YA if score >= 75 without critical/relevant gaps
    # - ADAPTAR_CV if 50 <= score <= 74 OR (score >= 75 with relevant gaps)
    if red_flags or final_score < profile.scoring.adapt_cv_min_score:
        recommendation = REC_DISCARD
    elif clarification_questions:
        recommendation = REC_REVIEW_DOUBT
    elif (
        final_score >= profile.scoring.apply_now_min_score
        and not missing_core_skills
        and len(missing_skills) <= profile.scoring.max_gaps_for_apply_now
    ):
        recommendation = REC_APPLY_NOW
    else:
        recommendation = REC_ADAPT_CV

    return EvaluationResult(
        offer=offer,
        score=final_score,
        breakdown=breakdown,
        recommendation=recommendation,
        company_type=company_type,
        company_reason=company_reason,
        matched_roles=matched_roles,
        primary_track=primary_track,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        missing_core_skills=missing_core_skills,
        red_flags=red_flags,
        warnings=warnings,
        clarification_questions=clarification_questions,
        detected_experience_years=detected_years,
    )
