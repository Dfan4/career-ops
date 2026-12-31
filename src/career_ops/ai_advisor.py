"""Hybrid Gemini API advisor with PII minimization, Pydantic structured outputs, guardrails, and safe fallback."""

from __future__ import annotations

from copy import deepcopy
import json
import re
import time
from typing import Any, Callable, Protocol

from pydantic import BaseModel, Field, ValidationError

from career_ops.config import AISettings, DEFAULT_GEMINI_MODEL
from career_ops.models import (
    AI_STATUS_DISABLED,
    AI_STATUS_FALLBACK,
    AI_STATUS_OK,
    AIAdvisoryReport,
    CandidateProfile,
    EvaluationResult,
)
from career_ops.parser import normalize_company_name, normalize_text
from career_ops.scorer import DEFAULT_MARKET_SKILLS


# ---------------------------------------------------------------------------
# Pydantic Structured Output Schema (compatible with google-genai 3.x)
# ---------------------------------------------------------------------------


class SemanticSummary(BaseModel):
    executive_summary: str = Field(
        description="Resumen ejecutivo (2-4 frases) del rol, propósito del equipo y encaje con el perfil."
    )
    mandatory_requirements: list[str] = Field(
        default_factory=list,
        description="Requisitos obligatorios o imprescindibles extraídos del texto de la oferta.",
    )
    nice_to_have_requirements: list[str] = Field(
        default_factory=list,
        description="Requisitos valorables o deseables extraídos del texto de la oferta.",
    )


class HitlHint(BaseModel):
    topic: str = Field(
        description="Tema de la duda o matiz contextual (ej. modalidad, experiencia, idioma, área)."
    )
    evidence_quote: str = Field(
        description="Cita breve o evidencia textual directa del anuncio."
    )
    guidance: str = Field(
        description="Pista para ayudar al humano a decidir sin anular red flags ni dudas obligatorias."
    )


class TailoredBullet(BaseModel):
    achievement_id: str = Field(
        description="ID exacto de un logro verificado incluido en el CV sanitizado de entrada."
    )
    text: str = Field(
        description=(
            "Reformulación 100% en inglés del logro alineada al vocabulario de la oferta. "
            "Si el logro original tiene formato '<Prefijo>: <cuerpo>', conserva exactamente el mismo "
            "'<Prefijo>:' literal al inicio sin añadir nada delante ni crear dobles dos puntos, "
            "manteniendo la profundidad técnica y exactamente los hechos, cifras y tecnologías verificadas."
        )
    )


class GapDefense(BaseModel):
    gap: str = Field(description="Gap real detectado frente a los requisitos de la oferta.")
    defense_strategy: str = Field(
        description=(
            "Estrategia honesta para defender el gap apoyándose solo en experiencia y proyectos verificados."
        )
    )


class ApplicationFormAnswer(BaseModel):
    question: str = Field(
        description="Pregunta corta habitual del formulario de candidatura."
    )
    suggested_answer: str = Field(
        description="Respuesta breve (2-4 frases), honesta y alineada con el CV verificado."
    )


class InterviewPrep(BaseModel):
    gap_defenses: list[GapDefense] = Field(
        default_factory=list,
        description="Defensa honesta de los gaps reales detectados en la evaluación.",
    )
    form_answers: list[ApplicationFormAnswer] = Field(
        default_factory=list,
        description="Entre 2 y 3 respuestas cortas sugeridas listas para formularios de aplicación.",
    )


class OfferAIInsights(BaseModel):
    semantic_summary: SemanticSummary
    hitl_hints: list[HitlHint] = Field(
        default_factory=list,
        description="Pistas del anuncio para ayudar en dudas HITL (sin contradecir reglas duras).",
    )
    tailored_headline: str = Field(
        default="",
        description=(
            "Titular profesional 100% en inglés (máx. 110 caracteres, 2-3 pilares separados por ' · ') "
            "adaptado con keywords reales de la oferta estrictamente respaldadas por el CV sanitizado, "
            "sin añadir herramientas ni años de experiencia no verificados."
        ),
    )
    tailored_cv_summary: str = Field(
        description=(
            "Resumen profesional 100% en inglés (2-3 frases) adaptado al vocabulario de la oferta "
            "sin añadir herramientas, empresas, años de experiencia ni métricas no verificadas."
        )
    )
    tailored_bullets: list[TailoredBullet] = Field(
        default_factory=list,
        description="Logros verificados reformulados 100% en inglés manteniendo sus IDs exactos y detalle técnico.",
    )
    interview_prep: InterviewPrep


# ---------------------------------------------------------------------------
# PII Minimization (scrubbed across ALL fields before calling Gemini)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_INTL_PHONE_RE = re.compile(r"(?<!\w)\+\d{1,3}(?:[\s.-]?\d){7,13}(?!\w)")
_ES_PHONE_RE = re.compile(r"(?<!\d)(?:[6789]\d{2}[\s.-]\d{3}[\s.-]\d{3}|[6789]\d{8})(?!\d)")
_HTTP_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_SOCIAL_PROFILE_RE = re.compile(
    r"\b(?:linkedin|github|gitlab|bitbucket|behance|dribbble|x|twitter|medium)\.com/\S+",
    re.IGNORECASE,
)

_SENSITIVE_CANDIDATE_KEYS: tuple[str, ...] = (
    "full_name",
    "name",
    "email",
    "phone",
    "telephone",
    "mobile",
    "address",
    "street",
    "postal_code",
    "zip",
    "location",
    "linkedin",
    "github",
    "portfolio",
    "website",
    "url",
)


def scrub_pii_text(
    text: str,
    *,
    sensitive_literals: tuple[str, ...] = (),
) -> str:
    """Remove emails, phone numbers, personal URLs, and candidate contact literals from a string."""
    cleaned = str(text or "")
    if not cleaned:
        return ""

    for literal in sensitive_literals:
        lit = literal.strip()
        if len(lit) >= 4:
            cleaned = re.sub(re.escape(lit), "[REDACTED]", cleaned, flags=re.IGNORECASE)

    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _HTTP_URL_RE.sub("[REDACTED_URL]", cleaned)
    cleaned = _SOCIAL_PROFILE_RE.sub("[REDACTED_URL]", cleaned)
    cleaned = _INTL_PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _ES_PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def _scrub_recursive(value: Any, *, sensitive_literals: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return scrub_pii_text(value, sensitive_literals=sensitive_literals)
    if isinstance(value, list):
        return [_scrub_recursive(item, sensitive_literals=sensitive_literals) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _scrub_recursive(v, sensitive_literals=sensitive_literals)
            for k, v in value.items()
        }
    return value


def sanitize_master_cv_for_llm(
    master_cv: dict[str, Any],
    *,
    selected_achievement_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Return a PII-minimized copy of master_cv containing only verified skills and achievements.

    Strips the entire personal contact section and scrubs emails, phone numbers,
    personal URLs, and candidate contact literals across every text field.
    """
    cand = master_cv.get("candidate") or {}
    literals_list: list[str] = []
    if isinstance(cand, dict):
        for key in _SENSITIVE_CANDIDATE_KEYS:
            val = str(cand.get(key) or "").strip()
            if val and len(val) >= 4:
                literals_list.append(val)
    # Sort longest first so compound literals are replaced before substrings
    sensitive_literals = tuple(sorted(set(literals_list), key=len, reverse=True))

    def _filter_achievements(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ach in items or []:
            if not isinstance(ach, dict):
                continue
            aid = str(ach.get("id") or "").strip()
            text = str(ach.get("text") or "").strip()
            if not text:
                continue
            if selected_achievement_ids is not None and aid not in selected_achievement_ids:
                continue
            out.append(
                {
                    "id": aid,
                    "text": text,
                    "tags": [str(t) for t in (ach.get("tags") or [])],
                }
            )
        return out

    sanitized_experiences: list[dict[str, Any]] = []
    for exp in master_cv.get("experiences") or []:
        if not isinstance(exp, dict):
            continue
        achs = _filter_achievements(exp.get("achievements") or [])
        if selected_achievement_ids is not None and not achs:
            continue
        sanitized_experiences.append(
            {
                "id": str(exp.get("id") or ""),
                "role": str(exp.get("role") or ""),
                "company": str(exp.get("company") or ""),
                "period": str(exp.get("period") or ""),
                "achievements": achs,
            }
        )

    sanitized_projects: list[dict[str, Any]] = []
    for proj in master_cv.get("projects") or []:
        if not isinstance(proj, dict):
            continue
        achs = _filter_achievements(proj.get("achievements") or [])
        if selected_achievement_ids is not None and not achs:
            continue
        sanitized_projects.append(
            {
                "id": str(proj.get("id") or ""),
                "name": str(proj.get("name") or ""),
                "context": str(proj.get("context") or ""),
                "period": str(proj.get("period") or ""),
                "achievements": achs,
            }
        )

    sanitized_education: list[dict[str, Any]] = []
    for edu in master_cv.get("education") or []:
        if not isinstance(edu, dict):
            continue
        sanitized_education.append(
            {
                "degree": str(edu.get("degree") or ""),
                "institution": str(edu.get("institution") or ""),
                "period": str(edu.get("period") or ""),
                "details": str(edu.get("details") or ""),
            }
        )

    payload: dict[str, Any] = {
        "language": "en",
        "headlines": deepcopy(master_cv.get("headlines") or {}),
        "summaries": deepcopy(master_cv.get("summaries") or {}),
        "experiences": sanitized_experiences,
        "projects": sanitized_projects,
        "skills_by_category": deepcopy(master_cv.get("skills_by_category") or {}),
        "education": sanitized_education,
        "certifications": list(master_cv.get("certifications") or []),
        "languages": list(master_cv.get("languages") or []),
    }

    return _scrub_recursive(payload, sensitive_literals=sensitive_literals)


# ---------------------------------------------------------------------------
# Anti-Hallucination Guardrail (metrics per achievement, tech, companies)
# ---------------------------------------------------------------------------

_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)(%?)(?![A-Za-z0-9])"
)

_EXTRA_TECH_CATALOG: dict[str, tuple[str, ...]] = {
    "SQL": ("sql",),
    "PostgreSQL": ("postgresql", "postgres"),
    "SQL Server": ("sql server", "mssql", "t-sql"),
    "MySQL": ("mysql",),
    "Oracle": ("oracle", "pl/sql"),
    "Python": ("python",),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "SciPy": ("scipy",),
    "Power BI": ("power bi",),
    "DAX": ("dax",),
    "Power Query": ("power query",),
    "Power Automate": ("power automate",),
    "Looker Studio": ("looker studio",),
    "Looker": ("looker",),
    "Excel": ("excel",),
    "VBA": ("vba",),
    "Tableau": ("tableau",),
    "Qlik": ("qlik", "qlik sense", "qlikview"),
    "MicroStrategy": ("microstrategy",),
    "Alteryx": ("alteryx",),
    "UiPath": ("uipath",),
    "Databricks": ("databricks",),
    "Microsoft Fabric": ("microsoft fabric",),
    "Azure": ("azure",),
    "AWS": ("aws", "amazon web services"),
    "GCP": ("gcp", "google cloud"),
    "BigQuery": ("bigquery",),
    "Snowflake": ("snowflake",),
    "Redshift": ("redshift",),
    "dbt": ("dbt",),
    "Spark": ("spark", "pyspark"),
    "Airflow": ("airflow", "apache airflow"),
    "Kafka": ("kafka", "apache kafka"),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "Terraform": ("terraform",),
    "MongoDB": ("mongodb",),
    "Redis": ("redis",),
    "PyTorch": ("pytorch",),
    "TensorFlow": ("tensorflow",),
    "Scikit-Learn": ("scikit-learn", "sklearn"),
    "Pydantic": ("pydantic",),
    "LangChain": ("langchain",),
    "FastAPI": ("fastapi",),
    "Django": ("django",),
    "Flask": ("flask",),
    "React": ("react",),
    "TypeScript": ("typescript",),
    "JavaScript": ("javascript",),
    "Java": ("java",),
    "Scala": ("scala",),
    "C++": ("c++",),
    "C#": ("c#",),
    "SAP": ("sap", "sap bi", "sap bw"),
    "SAS": ("sas", "sas enterprise"),
    "SPSS": ("spss",),
    "Salesforce": ("salesforce",),
    "Jira": ("jira",),
    "Confluence": ("confluence",),
    "Git": ("git",),
    "GitHub Actions": ("github actions",),
}

_YEARS_EXPERIENCE_CLAIM_RE = re.compile(
    r"\b(?:"
    r"(?:over|more\s+than|at\s+least|m[aá]s\s+de)\s+)?"
    r"(?:\d+\+?|\d+\s*[-–]\s*\d+|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|"
    r"un|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|"
    r"several|multiple|varios)\s+"
    r"(?:years?|yrs?|a[nñ]os?)\s+"
    r"(?:of\s+(?:hands-on\s+|practical\s+|relevant\s+|professional\s+)?)?"
    r"(?:experience|exp\.?|de\s+experiencia|working|in\b|en\b)",
    re.IGNORECASE,
)

_SPANISH_CV_LEAK_TERMS: tuple[str, ...] = (
    "experiencia",
    "gestion",
    "analisis",
    "analista",
    "herramientas",
    "desarrollo",
    "mediante",
    "conocimientos",
    "cuadros de mando",
    "controles internos",
    "control interno",
    "automatizacion",
    "riesgos",
    "proteccion de datos",
    "calidad del dato",
    "gobierno del dato",
    "cumplimiento",
    "auditoria",
    "proyectos",
    "datos",
    "banca",
    "entorno",
    "enfocado",
    "orientado",
    "modelado",
    "segmentacion",
    "validacion",
    "pruebas unitarias",
    "anios",
    "anos",
    "disene",
    "implemente",
    "desarrolle",
    "construi",
    "colabore",
    "automatice",
    "evalue",
    "realice",
    "reduciendo",
    "mejorando",
    "apoyando",
    "para",
    "segun",
    "sobre",
    "con",
    "del",
    "los",
    "las",
)

_SPANISH_DIACRITIC_RE = re.compile(r"[áéíóúüñ¿¡]", re.IGNORECASE)

_BULLET_PREFIX_RE = re.compile(r"^(?P<prefix>[^:.\n]{2,64}):\s+(?P<body>.+)$")

_FORBIDDEN_META_LABELS: tuple[str, ...] = (
    "Topic Lead:",
    "Topic:",
    "Label:",
    "Prefix:",
    "Category:",
    "Theme:",
    "Focus Area:",
    "Focus:",
)

_META_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        label,
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(label[:-1])}\s*:", re.IGNORECASE),
    )
    for label in _FORBIDDEN_META_LABELS
)

_SENIORITY_LEADERSHIP_TITLES: tuple[str, ...] = (
    "Topic Lead",
    "Team Lead",
    "Tech Lead",
    "Head of",
    "Lead",
    "Senior",
    "Manager",
    "Director",
)

_EMPLOYER_PREPOSITION_RE = re.compile(
    r"\b(?:en|at|for|para)\s+([A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑ0-9&\-]+(?:\s+[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑ0-9&\-]+){0,2})"
)

_SAFE_CAPITALIZED_TERMS: frozenset[str] = frozenset(
    {
        "sql",
        "python",
        "power",
        "bi",
        "power bi",
        "power query",
        "power automate",
        "excel",
        "vba",
        "dax",
        "etl",
        "elt",
        "kpi",
        "kpis",
        "kri",
        "kris",
        "sla",
        "slas",
        "git",
        "api",
        "apis",
        "rest",
        "data",
        "risk",
        "audit",
        "analytics",
        "reporting",
        "business",
        "intelligence",
        "business intelligence",
        "operations",
        "automation",
        "ai",
        "genai",
        "llm",
        "llms",
        "grc",
        "erp",
        "crm",
        "cloud",
        "azure",
        "aws",
        "gcp",
        "tableau",
        "looker",
        "snowflake",
        "spark",
        "airflow",
        "dbt",
        "postgresql",
        "postgres",
        "sql server",
        "mysql",
        "oracle",
        "pandas",
        "numpy",
        "pytest",
        "madrid",
        "espana",
        "spain",
        "europa",
        "europe",
        "latam",
        "emea",
        "ene",
        "feb",
        "mar",
        "abr",
        "may",
        "jun",
        "jul",
        "ago",
        "sep",
        "oct",
        "nov",
        "dic",
        "jan",
        "apr",
        "aug",
        "dec",
    }
)


def normalize_numeric_token(raw_number: str, percent: str = "") -> str:
    """Normalize numeric tokens so thousand separators unify (7.000 == 7,000 == 7000)."""
    token = raw_number.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        canonical = token.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
        canonical = token.replace(",", "")
    else:
        canonical = token.replace(",", ".")
        if "." in canonical:
            canonical = canonical.rstrip("0").rstrip(".") or "0"
    canonical = canonical.lstrip("0") or "0"
    return f"{canonical}%" if percent else canonical


def extract_normalized_numbers(text: str) -> set[str]:
    """Extract normalized numeric metrics from text (handling thousand separators and %)."""
    found: set[str] = set()
    for match in _NUMBER_TOKEN_RE.finditer(text or ""):
        num_part, pct = match.group(1), match.group(2)
        found.add(normalize_numeric_token(num_part, pct))
    return found


def _contains_boundary_term(norm_text: str, term: str) -> bool:
    norm_term = normalize_text(term)
    if not norm_term:
        return False
    escaped = re.escape(norm_term).replace(r"\ ", r"\s+")
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", norm_text) is not None


def _build_master_cv_verified_corpus(master_cv: dict[str, Any]) -> str:
    parts: list[str] = []
    for mapping_key in ("headlines", "summaries"):
        mapping = master_cv.get(mapping_key) or {}
        if isinstance(mapping, dict):
            parts.extend(str(v) for v in mapping.values())
    for exp in master_cv.get("experiences") or []:
        if not isinstance(exp, dict):
            continue
        parts.extend(str(exp.get(k) or "") for k in ("role", "company", "period"))
        for ach in exp.get("achievements") or []:
            if isinstance(ach, dict):
                parts.append(str(ach.get("text") or ""))
                parts.extend(str(t) for t in (ach.get("tags") or []))
    for proj in master_cv.get("projects") or []:
        if not isinstance(proj, dict):
            continue
        parts.extend(str(proj.get(k) or "") for k in ("name", "context", "period"))
        for ach in proj.get("achievements") or []:
            if isinstance(ach, dict):
                parts.append(str(ach.get("text") or ""))
                parts.extend(str(t) for t in (ach.get("tags") or []))
    skills_by_cat = master_cv.get("skills_by_category") or {}
    if isinstance(skills_by_cat, dict):
        for cat, items in skills_by_cat.items():
            parts.append(str(cat))
            parts.extend(str(i) for i in (items or []))
    for edu in master_cv.get("education") or []:
        if isinstance(edu, dict):
            parts.extend(str(edu.get(k) or "") for k in ("degree", "institution", "period", "details"))
    parts.extend(str(c) for c in (master_cv.get("certifications") or []))
    parts.extend(str(l) for l in (master_cv.get("languages") or []))
    return normalize_text(" ".join(parts))


def _collect_unverified_technologies(
    master_cv_norm: str,
    result: EvaluationResult,
    profile: CandidateProfile | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build catalog of technologies NOT verified anywhere in master_cv."""
    catalog: dict[str, list[str]] = {}

    def _add(label: str, aliases: tuple[str, ...] | list[str]) -> None:
        bucket = catalog.setdefault(label, [])
        for alias in aliases:
            cleaned = normalize_text(alias)
            if cleaned and cleaned not in bucket:
                bucket.append(cleaned)

    for label, aliases in DEFAULT_MARKET_SKILLS.items():
        _add(label, aliases)
    for label, aliases in _EXTRA_TECH_CATALOG.items():
        _add(label, aliases)
    if profile is not None:
        for label, aliases in profile.core_skills.items():
            _add(label, aliases)
        for label, aliases in profile.secondary_skills.items():
            _add(label, aliases)
    for missing in result.missing_skills:
        norm_missing = normalize_text(missing)
        if norm_missing and missing not in catalog:
            _add(missing, (missing,))

    unverified: dict[str, tuple[str, ...]] = {}
    for label, aliases in catalog.items():
        if not any(_contains_boundary_term(master_cv_norm, alias) for alias in aliases):
            # Ignore overly generic single-letter aliases (e.g., standalone "r" is checked via "lenguaje r"/"rstudio")
            safe_aliases = tuple(a for a in aliases if len(a) >= 2)
            if safe_aliases:
                unverified[label] = safe_aliases
    return unverified


def _find_unverified_technologies(
    text: str,
    unverified_tech: dict[str, tuple[str, ...]],
) -> list[str]:
    norm_text = normalize_text(text)
    hits: list[str] = []
    for label, aliases in unverified_tech.items():
        if any(_contains_boundary_term(norm_text, alias) for alias in aliases):
            hits.append(label)
    return hits


def _build_verified_and_forbidden_companies(
    master_cv: dict[str, Any],
    result: EvaluationResult,
    profile: CandidateProfile | None = None,
) -> tuple[set[str], set[str]]:
    verified: set[str] = set()
    for exp in master_cv.get("experiences") or []:
        if isinstance(exp, dict):
            norm_co = normalize_company_name(str(exp.get("company") or ""))
            if norm_co:
                verified.add(norm_co)
    for edu in master_cv.get("education") or []:
        if isinstance(edu, dict):
            norm_inst = normalize_company_name(str(edu.get("institution") or ""))
            if norm_inst:
                verified.add(norm_inst)

    forbidden: set[str] = set()
    target_co = normalize_company_name(result.offer.company)
    if target_co and len(target_co) >= 3 and target_co not in verified:
        forbidden.add(target_co)

    if profile is not None:
        for group in (
            profile.preferred_companies,
            profile.whitelisted_consultancies,
            profile.blocked_consultancies,
        ):
            for name in group:
                norm_name = normalize_company_name(name)
                if norm_name and len(norm_name) >= 3 and norm_name not in verified:
                    forbidden.add(norm_name)

    return verified, forbidden


def _find_unverified_company_in_bullet(
    bullet_text: str,
    original_text: str,
    *,
    verified_companies: set[str],
    forbidden_companies: set[str],
) -> str | None:
    """Detect unverified employer mentions in a tailored bullet without false positives on tech/business terms."""
    norm_bullet = normalize_text(bullet_text)
    norm_original = normalize_text(original_text)

    # 1. Explicit check against target offer company & known external companies
    for comp in forbidden_companies:
        if _contains_boundary_term(norm_bullet, comp) and not _contains_boundary_term(norm_original, comp):
            return comp

    # 2. Check new capitalized entity introduced after "en / at / for / para"
    for match in _EMPLOYER_PREPOSITION_RE.finditer(bullet_text or ""):
        phrase = match.group(1).strip()
        norm_phrase = normalize_company_name(phrase)
        if not norm_phrase or len(norm_phrase) < 3:
            continue
        if any(norm_phrase == vc or norm_phrase in vc for vc in verified_companies):
            continue
        if _contains_boundary_term(norm_original, norm_phrase):
            continue
        # Avoid false positives on known technical/business terms or all-safe tokens
        tokens = norm_phrase.split()
        if norm_phrase in _SAFE_CAPITALIZED_TERMS or all(tok in _SAFE_CAPITALIZED_TERMS for tok in tokens):
            continue
        # Only flag if phrase looks like a newly injected proper-noun organization (not in original bullet)
        return phrase

    return None


def _collect_verified_proper_nouns(master_cv: dict[str, Any]) -> tuple[str, ...]:
    nouns: list[str] = []
    for edu in master_cv.get("education") or []:
        if isinstance(edu, dict):
            inst = str(edu.get("institution") or "").strip()
            if inst:
                nouns.append(inst)
    for exp in master_cv.get("experiences") or []:
        if isinstance(exp, dict):
            comp = str(exp.get("company") or "").strip()
            if comp:
                nouns.append(comp)
    return tuple(sorted(set(nouns), key=len, reverse=True))


def _strip_proper_nouns(text: str, proper_nouns: tuple[str, ...]) -> str:
    cleaned = str(text or "")
    for noun in proper_nouns:
        if len(noun) >= 3:
            cleaned = re.sub(re.escape(noun), " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def _contains_spanish_cv_leak(text: str, proper_nouns: tuple[str, ...] = ()) -> bool:
    """Return True if generated CV text leaks Spanish prose/diacritics under the English-only policy."""
    stripped = _strip_proper_nouns(text, proper_nouns)
    if _SPANISH_DIACRITIC_RE.search(stripped):
        return True
    norm = normalize_text(stripped)
    if not norm:
        return False
    hits = [term for term in _SPANISH_CV_LEAK_TERMS if _contains_boundary_term(norm, term)]
    # Single strong Spanish domain/verb hit or >=2 function-word hits triggers rejection
    strong_hits = [h for h in hits if h not in ("para", "con", "del", "los", "las", "sobre")]
    return bool(strong_hits) or len(hits) >= 2


def _find_unverified_years_claim(text: str, source_norm: str) -> str | None:
    """Reject invented years-of-experience claims (numeric or spelled out) absent from verified source."""
    for match in _YEARS_EXPERIENCE_CLAIM_RE.finditer(text or ""):
        claim = match.group(0).strip()
        norm_claim = normalize_text(claim)
        if norm_claim and norm_claim not in source_norm:
            return claim
    return None


def _find_forbidden_meta_labels(text: str) -> list[str]:
    """Detect literal meta-labels (e.g. 'Topic Lead:', 'Label:', 'Category:') in generated CV text."""
    hits: list[str] = []
    for label, pattern in _META_LABEL_PATTERNS:
        if pattern.search(text or ""):
            hits.append(label)
    return hits


def _find_unverified_seniority_titles(text: str, master_cv_norm: str) -> list[str]:
    """Detect seniority/leadership titles not verified in master_cv.json."""
    norm_text = normalize_text(text)
    if not norm_text:
        return []
    remaining = norm_text
    hits: list[str] = []
    for title in _SENIORITY_LEADERSHIP_TITLES:
        norm_title = normalize_text(title)
        if not norm_title:
            continue
        escaped = re.escape(norm_title).replace(r"\ ", r"\s+")
        pattern = re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])")
        if pattern.search(remaining):
            if not _contains_boundary_term(master_cv_norm, norm_title):
                hits.append(title)
            remaining = pattern.sub(" ", remaining)
    return hits


def _validate_and_normalize_bullet_prefix(
    new_text: str,
    orig_text: str,
) -> tuple[str, list[str]]:
    """Enforce exact original '<Prefix>:' preservation (case-insensitive, normalized) and block double prefixes."""
    issues: list[str] = []
    orig_match = _BULLET_PREFIX_RE.match(orig_text)
    new_match = _BULLET_PREFIX_RE.match(new_text)

    if orig_match:
        orig_prefix = orig_match.group("prefix").strip()
        orig_body = orig_match.group("body").strip()
        orig_body_has_prefix = _BULLET_PREFIX_RE.match(orig_body) is not None

        if not new_match:
            issues.append(f"prefijo verificado ausente (se esperaba '{orig_prefix}:')")
            return new_text, issues

        new_prefix = new_match.group("prefix").strip()
        new_body = new_match.group("body").strip()

        norm_orig_prefix = re.sub(r"\s+", " ", orig_prefix).lower()
        norm_new_prefix = re.sub(r"\s+", " ", new_prefix).lower()
        if norm_new_prefix != norm_orig_prefix:
            issues.append(f"prefijo alterado ('{new_prefix}:' != '{orig_prefix}:')")

        if not orig_body_has_prefix and _BULLET_PREFIX_RE.match(new_body):
            issues.append("doble prefijo no permitido")

        if not issues:
            return f"{orig_prefix}: {new_body}", issues
        return new_text, issues

    if new_match and _BULLET_PREFIX_RE.match(new_match.group("body").strip()):
        issues.append("doble prefijo no permitido")

    return new_text, issues


def validate_ai_headline(
    raw_headline: str | None,
    *,
    master_cv: dict[str, Any],
    result: EvaluationResult,
    profile: CandidateProfile | None = None,
) -> tuple[str | None, list[str]]:
    """Validate tailored_headline strictly against verified master_cv facts and English-only policy."""
    warnings: list[str] = []
    cleaned = " ".join(str(raw_headline or "").split()).strip()
    if not cleaned:
        return None, warnings

    master_cv_norm = _build_master_cv_verified_corpus(master_cv)
    master_cv_numbers = extract_normalized_numbers(master_cv_norm)
    unverified_tech = _collect_unverified_technologies(master_cv_norm, result, profile=profile)
    verified_companies, forbidden_companies = _build_verified_and_forbidden_companies(
        master_cv, result, profile=profile
    )
    proper_nouns = _collect_verified_proper_nouns(master_cv)

    issues: list[str] = []
    if _contains_spanish_cv_leak(cleaned, proper_nouns):
        issues.append("texto en español no permitido (política English-only)")

    meta_hits = _find_forbidden_meta_labels(cleaned)
    if meta_hits:
        issues.append(f"etiquetas meta prohibidas ({', '.join(meta_hits)})")

    title_hits = _find_unverified_seniority_titles(cleaned, master_cv_norm)
    if title_hits:
        issues.append(f"títulos de seniority/liderazgo no verificados ({', '.join(title_hits)})")

    tech_hits = _find_unverified_technologies(cleaned, unverified_tech)
    if tech_hits:
        issues.append(f"tecnologías no verificadas ({', '.join(tech_hits)})")

    years_claim = _find_unverified_years_claim(cleaned, master_cv_norm)
    if years_claim:
        issues.append(f"años de experiencia no verificados ('{years_claim}')")

    headline_numbers = extract_normalized_numbers(cleaned)
    extra_nums = sorted(headline_numbers - master_cv_numbers)
    if extra_nums:
        issues.append(f"cifras no verificadas ({', '.join(extra_nums)})")

    bad_company = _find_unverified_company_in_bullet(
        cleaned,
        "",
        verified_companies=verified_companies,
        forbidden_companies=forbidden_companies,
    )
    if bad_company:
        issues.append(f"empresa no verificada ('{bad_company}')")

    if len(cleaned) > 125:
        issues.append(f"longitud excesiva ({len(cleaned)} chars)")

    if issues:
        warnings.append(
            f"Guardrail descartó tailored_headline por {', '.join(issues)}; "
            "se conserva el titular determinista verificado."
        )
        return None, warnings

    return cleaned, warnings


def validate_ai_cv_adaptations(
    insights: OfferAIInsights,
    *,
    master_cv: dict[str, Any],
    result: EvaluationResult,
    selected_achievements: list[dict[str, Any]],
    profile: CandidateProfile | None = None,
) -> tuple[str | None, dict[str, str], list[str]]:
    """Validate tailored summary & bullets strictly against verified master_cv facts (English-only).

    Returns (validated_summary_or_None, validated_bullet_overrides_by_id, guardrail_warnings).
    """
    warnings: list[str] = []
    master_cv_norm = _build_master_cv_verified_corpus(master_cv)
    master_cv_numbers = extract_normalized_numbers(master_cv_norm)
    unverified_tech = _collect_unverified_technologies(master_cv_norm, result, profile=profile)
    verified_companies, forbidden_companies = _build_verified_and_forbidden_companies(
        master_cv, result, profile=profile
    )
    proper_nouns = _collect_verified_proper_nouns(master_cv)

    # 1. Validate tailored_cv_summary
    validated_summary: str | None = None
    raw_summary = (insights.tailored_cv_summary or "").strip()
    if raw_summary:
        summary_issues: list[str] = []
        if _contains_spanish_cv_leak(raw_summary, proper_nouns):
            summary_issues.append("texto en español no permitido (política English-only)")

        meta_hits = _find_forbidden_meta_labels(raw_summary)
        if meta_hits:
            summary_issues.append(f"etiquetas meta prohibidas ({', '.join(meta_hits)})")

        title_hits = _find_unverified_seniority_titles(raw_summary, master_cv_norm)
        if title_hits:
            summary_issues.append(
                f"títulos de seniority/liderazgo no verificados ({', '.join(title_hits)})"
            )

        tech_hits = _find_unverified_technologies(raw_summary, unverified_tech)
        if tech_hits:
            summary_issues.append(f"tecnologías no verificadas ({', '.join(tech_hits)})")

        years_claim = _find_unverified_years_claim(raw_summary, master_cv_norm)
        if years_claim:
            summary_issues.append(f"años de experiencia no verificados ('{years_claim}')")

        summary_numbers = extract_normalized_numbers(raw_summary)
        extra_nums = sorted(summary_numbers - master_cv_numbers)
        if extra_nums:
            summary_issues.append(f"cifras no verificadas ({', '.join(extra_nums)})")

        if len(raw_summary) > 550:
            summary_issues.append(f"longitud excesiva ({len(raw_summary)} chars)")

        if summary_issues:
            warnings.append(
                f"Guardrail descartó tailored_cv_summary por {', '.join(summary_issues)}; "
                "se conserva el resumen determinista verificado."
            )
        else:
            validated_summary = raw_summary

    # 2. Validate tailored_bullets per achievement_id
    source_by_id: dict[str, str] = {
        str(item.get("id") or "").strip(): str(item.get("text") or "").strip()
        for item in selected_achievements
        if str(item.get("id") or "").strip() and str(item.get("text") or "").strip()
    }

    validated_bullets: dict[str, str] = {}
    for item in insights.tailored_bullets:
        aid = (item.achievement_id or "").strip()
        new_text = " ".join((item.text or "").split()).strip()
        if not aid or aid not in source_by_id:
            warnings.append(
                f"Guardrail descartó bullet con achievement_id desconocido ('{aid}')."
            )
            continue
        if not new_text:
            continue

        orig_text = source_by_id[aid]
        orig_norm = normalize_text(orig_text)
        issues: list[str] = []

        if _contains_spanish_cv_leak(new_text, proper_nouns):
            issues.append("texto en español no permitido (política English-only)")

        meta_hits = _find_forbidden_meta_labels(new_text)
        if meta_hits:
            issues.append(f"etiquetas meta prohibidas ({', '.join(meta_hits)})")

        title_hits = _find_unverified_seniority_titles(new_text, master_cv_norm)
        if title_hits:
            issues.append(
                f"títulos de seniority/liderazgo no verificados ({', '.join(title_hits)})"
            )

        normalized_text, prefix_issues = _validate_and_normalize_bullet_prefix(new_text, orig_text)
        if prefix_issues:
            issues.extend(prefix_issues)
        else:
            new_text = normalized_text

        # Per-achievement metric check (with thousand-separator normalization)
        orig_nums = extract_normalized_numbers(orig_text)
        new_nums = extract_normalized_numbers(new_text)
        extra_nums = sorted(new_nums - orig_nums)
        if extra_nums:
            issues.append(f"métricas no presentes en el logro origen ({', '.join(extra_nums)})")

        # Years-of-experience anti-invention check
        years_claim = _find_unverified_years_claim(new_text, orig_norm)
        if years_claim:
            issues.append(f"años de experiencia no verificados ('{years_claim}')")

        # Unverified tech check
        tech_hits = _find_unverified_technologies(new_text, unverified_tech)
        if tech_hits:
            issues.append(f"tecnologías no verificadas ({', '.join(tech_hits)})")

        # Unverified external company check (focused on tailored_bullets)
        bad_company = _find_unverified_company_in_bullet(
            new_text,
            orig_text,
            verified_companies=verified_companies,
            forbidden_companies=forbidden_companies,
        )
        if bad_company:
            issues.append(f"empresa no verificada ('{bad_company}')")

        # Reasonable length guard: prevent overflow AND prevent destructive shortening
        max_len = max(int(len(orig_text) * 1.30), len(orig_text) + 50)
        if len(new_text) > max_len:
            issues.append(f"longitud inflada ({len(new_text)} > {max_len} chars)")
        if len(orig_text) >= 90:
            min_len = max(60, int(len(orig_text) * 0.65))
            if len(new_text) < min_len:
                issues.append(f"recorte excesivo ({len(new_text)} < {min_len} chars)")

        if issues:
            warnings.append(
                f"Guardrail descartó bullet '{aid}' por {', '.join(issues)}; "
                "se conserva el logro original verificado."
            )
        else:
            validated_bullets[aid] = new_text

    return validated_summary, validated_bullets, warnings


# ---------------------------------------------------------------------------
# Injectable Advisor Protocol & Gemini Implementation (google-genai 3.x)
# ---------------------------------------------------------------------------


class OfferAIAdvisor(Protocol):
    """Injectable AI advisor interface for offline testing and hybrid orchestration."""

    def advise(
        self,
        result: EvaluationResult,
        master_cv: dict[str, Any],
        selected_achievements: list[dict[str, Any]],
        *,
        profile: CandidateProfile | None = None,
    ) -> AIAdvisoryReport:
        ...


_SYSTEM_INSTRUCTION = """Eres un asistente técnico de candidaturas laborales (career-ops) con política estricta CERO ALUCINACIONES y política de CV 100% EN INGLÉS (English-only).
Reglas obligatorias:
1. Recibes una oferta de empleo, el diagnóstico determinista de Python y un CV sanitizado (sin datos personales) con logros y skills verificados.
2. NUNCA inventes experiencia laboral, años de experiencia (ej. '1 year', '2+ years', 'two years'), empresas, fechas, tecnologías, herramientas, certificaciones, métricas/cifras ni títulos de seniority o liderazgo que no figuren explícitamente en el CV sanitizado.
3. POLÍTICA ENGLISH-ONLY ESTRICTA PARA EL CV: `tailored_headline`, `tailored_cv_summary` y `tailored_bullets` DEBEN redactarse SIEMPRE 100% en inglés profesional, INCLUSO cuando la oferta de empleo esté en español u otro idioma. Si la oferta está en español, adapta/traduce únicamente las keywords verificadas al equivalente profesional estándar en inglés, sin mezclar jamás palabras en español e inglés.
4. En `tailored_headline`, genera un titular conciso (máx. 110 caracteres, 2-3 pilares separados por ' · ') priorizando las keywords reales de la oferta estrictamente respaldadas por el CV sanitizado, sin añadir títulos de seniority o liderazgo no verificados.
5. En `tailored_bullets`, reformula los logros recibidos conservando su `achievement_id` exacto, su nivel de detalle técnico (no los recortes ni empobrezcas) y EXACTAMENTE las mismas cifras/métricas y tecnologías verificadas del logro original. Cuando una viñeta original tenga formato `<Prefijo>: <cuerpo>`, DEBES conservar exactamente el mismo `<Prefijo>:` literal al inicio sin añadir nada delante, sin sustituir el prefijo y sin crear dobles dos puntos. NUNCA antepongas etiquetas meta artificiales delante de las viñetas, del titular ni del resumen.
6. En `hitl_hints`, aporta citas breves y pistas del texto del anuncio para ayudar al humano, sin anular alertas rojas ni dudas obligatorias del motor determinista.
7. En `interview_prep.form_answers`, genera entre 2 y 3 respuestas cortas (2-4 frases cada una), honestas y listas para copiar en formularios de aplicación.
8. En `interview_prep.gap_defenses`, explica cómo defender honestamente los gaps reales apoyándote únicamente en logros o fundamentos verificados.
9. Redacta `semantic_summary`, `hitl_hints` e `interview_prep` en español claro para la ficha de preparación interna del candidato."""


_BLOCKED_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "SAFETY",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "RECITATION",
        "IMAGE_SAFETY",
    }
)


def _extract_finish_reason_name(value: Any) -> str:
    if value is None:
        return ""
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name.upper()
    raw = str(value).strip().upper()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


def _extract_usage_tokens(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None, None, None
    in_tok = getattr(usage, "prompt_token_count", None)
    out_tok = getattr(usage, "candidates_token_count", None)
    tot_tok = getattr(usage, "total_token_count", None)
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = int(in_tok) + int(out_tok)
    return (
        int(in_tok) if in_tok is not None else None,
        int(out_tok) if out_tok is not None else None,
        int(tot_tok) if tot_tok is not None else None,
    )


DEFAULT_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0)


def _is_transient_503_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 503:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if "UNAVAILABLE" in status:
        return True
    lowered = f"{type(exc).__name__}: {exc}".lower()
    return "503" in lowered or "unavailable" in lowered


def _is_rate_limit_429_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if "RESOURCE_EXHAUSTED" in status:
        return True
    lowered = f"{type(exc).__name__}: {exc}".lower()
    return "429" in lowered or "resource_exhausted" in lowered or "quota" in lowered or "rate" in lowered


def _sanitize_error_reason(exc: Exception, api_key: str | None = None) -> str:
    msg = f"{type(exc).__name__}: {exc}".strip()
    if api_key and api_key in msg:
        msg = msg.replace(api_key, "[REDACTED_KEY]")
    lowered = msg.lower()
    if _is_transient_503_error(exc):
        return "Servicio Gemini temporalmente no disponible (HTTP 503 / UNAVAILABLE)."
    if _is_rate_limit_429_error(exc):
        return "Límite de cuota / rate limit en Gemini API (HTTP 429)."
    if "timeout" in lowered or "timed out" in lowered or isinstance(exc, TimeoutError):
        return "Timeout esperando respuesta de Gemini API."
    if isinstance(exc, ValidationError):
        if any(err.get("type") == "json_invalid" for err in exc.errors()):
            return "Respuesta JSON malformada desde Gemini API."
        return "Salida estructurada de Gemini inválida según esquema Pydantic."
    if isinstance(exc, json.JSONDecodeError):
        return "Respuesta JSON malformada desde Gemini API."
    # Keep concise, clean reason
    return msg[:220]


def _build_user_prompt(
    result: EvaluationResult,
    sanitized_cv: dict[str, Any],
) -> str:
    offer = result.offer
    context_payload = {
        "offer": {
            "title": offer.title,
            "company": offer.company,
            "location": offer.location,
            "modality": offer.modality,
            "source": offer.source,
            "raw_text": offer.raw_text[:12000],
        },
        "deterministic_evaluation": {
            "score": result.score,
            "recommendation": result.recommendation,
            "company_type": result.company_type,
            "primary_track": result.primary_track,
            "matched_roles": result.matched_roles,
            "matched_skills": result.matched_skills,
            "missing_skills": result.missing_skills,
            "missing_core_skills": result.missing_core_skills,
            "red_flags": result.red_flags,
            "warnings": result.warnings,
            "clarification_questions": result.clarification_questions,
        },
        "sanitized_master_cv": sanitized_cv,
    }
    return (
        "Analiza la siguiente oferta junto con el diagnóstico determinista y el CV sanitizado verificado. "
        "Devuelve estrictamente el objeto JSON del esquema configurado.\n\n"
        + json.dumps(context_payload, ensure_ascii=False, indent=2)
    )


class GeminiOfferAdvisor:
    """Gemini API structured-output advisor with retries, fallback model, and deterministic fallback."""

    def __init__(
        self,
        settings: AISettings | None = None,
        *,
        generate_fn: Callable[[str, str, str], Any] | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
        retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
    ) -> None:
        self.settings = settings or AISettings(
            api_key=None,
            model=DEFAULT_GEMINI_MODEL,
            enabled=True,
        )
        self._generate_fn = generate_fn
        self._sleep_fn = sleep_fn if sleep_fn is not None else time.sleep
        self._retry_delays = tuple(float(d) for d in retry_delays)

    def _call_gemini(self, model: str, system_instruction: str, user_prompt: str) -> Any:
        if self._generate_fn is not None:
            return self._generate_fn(model, system_instruction, user_prompt)

        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.settings.api_key,
            http_options=types.HttpOptions(timeout=self.settings.timeout_ms),
        )
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=OfferAIInsights,
        )
        return client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )

    def _check_safety_or_block(self, response: Any) -> str | None:
        prompt_fb = getattr(response, "prompt_feedback", None)
        if prompt_fb is not None:
            block_reason = _extract_finish_reason_name(getattr(prompt_fb, "block_reason", None))
            if block_reason and block_reason not in ("NONE", "BLOCK_REASON_UNSPECIFIED"):
                return f"Prompt bloqueado por filtros de seguridad ({block_reason})."

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            finish_reason = _extract_finish_reason_name(getattr(candidates[0], "finish_reason", None))
            if finish_reason in _BLOCKED_FINISH_REASONS:
                return f"Respuesta bloqueada por filtros de seguridad ({finish_reason})."
        return None

    def _parse_response(self, response: Any) -> OfferAIInsights:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, OfferAIInsights):
            return parsed
        if isinstance(parsed, dict):
            return OfferAIInsights.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if isinstance(raw_text, str) and raw_text.strip():
            return OfferAIInsights.model_validate_json(raw_text)

        raise ValueError("Respuesta vacía del modelo Gemini.")

    def _call_with_retries_and_fallback(
        self,
        primary_model: str,
        user_prompt: str,
    ) -> tuple[Any | None, str, list[str], str | None]:
        """Call primary model with short 503 retries and optional fallback model on 503/429."""
        attempted_models: list[str] = [primary_model]
        primary_exc: Exception | None = None

        for attempt_idx in range(len(self._retry_delays) + 1):
            if attempt_idx > 0:
                self._sleep_fn(self._retry_delays[attempt_idx - 1])
            try:
                response = self._call_gemini(primary_model, _SYSTEM_INSTRUCTION, user_prompt)
                return response, primary_model, attempted_models, None
            except Exception as exc:
                primary_exc = exc
                if not _is_transient_503_error(exc):
                    break

        assert primary_exc is not None
        primary_reason = _sanitize_error_reason(primary_exc, self.settings.api_key)

        raw_fallback = (self.settings.fallback_model or "").strip()
        fallback_model = raw_fallback if raw_fallback and raw_fallback != primary_model else None

        if fallback_model and (
            _is_transient_503_error(primary_exc) or _is_rate_limit_429_error(primary_exc)
        ):
            attempted_models.append(fallback_model)
            try:
                response = self._call_gemini(fallback_model, _SYSTEM_INSTRUCTION, user_prompt)
                return response, fallback_model, attempted_models, None
            except Exception as fallback_exc:
                fallback_reason = _sanitize_error_reason(fallback_exc, self.settings.api_key)
                combined_reason = (
                    f"Fallo en modelo principal ({primary_model}): {primary_reason} "
                    f"Fallo en modelo de respaldo ({fallback_model}): {fallback_reason}"
                )
                return None, fallback_model, attempted_models, combined_reason

        return None, primary_model, attempted_models, primary_reason

    def advise(
        self,
        result: EvaluationResult,
        master_cv: dict[str, Any],
        selected_achievements: list[dict[str, Any]],
        *,
        profile: CandidateProfile | None = None,
    ) -> AIAdvisoryReport:
        model_name = self.settings.model or DEFAULT_GEMINI_MODEL

        if not self.settings.enabled:
            return AIAdvisoryReport(
                status=AI_STATUS_DISABLED,
                model="",
                reason="Capa IA desactivada (--no-ai).",
            )

        if not self.settings.api_key and self._generate_fn is None:
            return AIAdvisoryReport(
                status=AI_STATUS_FALLBACK,
                model=model_name,
                reason="GEMINI_API_KEY no configurada; se usa modo determinista.",
            )

        selected_ids = {
            str(a.get("id") or "").strip()
            for a in selected_achievements
            if str(a.get("id") or "").strip()
        }
        sanitized_cv = sanitize_master_cv_for_llm(
            master_cv,
            selected_achievement_ids=selected_ids or None,
        )
        user_prompt = _build_user_prompt(result, sanitized_cv)

        response, responding_model, attempted_models, call_error = (
            self._call_with_retries_and_fallback(model_name, user_prompt)
        )
        failed_model_label = " -> ".join(attempted_models)
        if call_error is not None or response is None:
            return AIAdvisoryReport(
                status=AI_STATUS_FALLBACK,
                model=failed_model_label,
                reason=call_error or "Error desconocido al invocar Gemini API.",
            )

        in_tokens, out_tokens, total_tokens = _extract_usage_tokens(response)

        block_msg = self._check_safety_or_block(response)
        if block_msg:
            return AIAdvisoryReport(
                status=AI_STATUS_FALLBACK,
                model=failed_model_label,
                reason=block_msg,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                total_tokens=total_tokens,
            )

        try:
            insights = self._parse_response(response)
        except Exception as exc:
            return AIAdvisoryReport(
                status=AI_STATUS_FALLBACK,
                model=failed_model_label,
                reason=_sanitize_error_reason(exc, self.settings.api_key),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                total_tokens=total_tokens,
            )

        # Tolerant post-processing for form_answers (target 2-3, never fail on 1 or 4+)
        clean_form_answers = [
            {
                "question": ans.question.strip(),
                "suggested_answer": ans.suggested_answer.strip(),
            }
            for ans in insights.interview_prep.form_answers
            if ans.question.strip() and ans.suggested_answer.strip()
        ][:3]

        validated_headline, headline_warnings = validate_ai_headline(
            insights.tailored_headline,
            master_cv=master_cv,
            result=result,
            profile=profile,
        )
        validated_summary, validated_bullets, body_warnings = validate_ai_cv_adaptations(
            insights,
            master_cv=master_cv,
            result=result,
            selected_achievements=selected_achievements,
            profile=profile,
        )
        guardrail_warnings = [*headline_warnings, *body_warnings]

        return AIAdvisoryReport(
            status=AI_STATUS_OK,
            model=responding_model,
            reason="ok",
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=total_tokens,
            semantic_summary={
                "executive_summary": insights.semantic_summary.executive_summary.strip(),
                "mandatory_requirements": [
                    r.strip() for r in insights.semantic_summary.mandatory_requirements if r.strip()
                ],
                "nice_to_have_requirements": [
                    r.strip() for r in insights.semantic_summary.nice_to_have_requirements if r.strip()
                ],
            },
            hitl_hints=[
                {
                    "topic": h.topic.strip(),
                    "evidence_quote": h.evidence_quote.strip(),
                    "guidance": h.guidance.strip(),
                }
                for h in insights.hitl_hints
                if h.topic.strip() or h.guidance.strip()
            ],
            tailored_headline=validated_headline,
            tailored_cv_summary=validated_summary,
            tailored_bullets=validated_bullets,
            interview_prep={
                "gap_defenses": [
                    {
                        "gap": g.gap.strip(),
                        "defense_strategy": g.defense_strategy.strip(),
                    }
                    for g in insights.interview_prep.gap_defenses
                    if g.gap.strip() and g.defense_strategy.strip()
                ],
                "form_answers": clean_form_answers,
            },
            guardrail_warnings=guardrail_warnings,
        )
