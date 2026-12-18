"""Verified Master CV selector and 1-page A4 ATS-friendly HTML generator."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
import re
from typing import Any, Protocol
import unicodedata

from career_ops.models import REC_DISCARD, BuiltCV, EvaluationResult
from career_ops.parser import normalize_text


@dataclass(frozen=True)
class CVPageBudget:
    """Strict 1-page A4 content budget to prevent multi-page overflow."""

    max_total_bullets: int = 8
    max_bullets_per_experience: int = 3
    max_bullets_per_project: int = 2
    max_total_chars: int = 1650


class PdfExporter(Protocol):
    """Phase 2 adapter interface to convert ATS HTML CVs to PDF (e.g., Playwright/WeasyPrint)."""

    def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
        ...


def export_cv_to_pdf(
    html_path: Path,
    pdf_path: Path | None = None,
    *,
    exporter: PdfExporter | None = None,
) -> Path:
    """Export a generated HTML CV to PDF using a pluggable Phase 2 PdfExporter."""
    if not html_path.is_file():
        raise FileNotFoundError(f"HTML CV not found: '{html_path}'")
    target_pdf = pdf_path or html_path.with_suffix(".pdf")
    if exporter is None:
        raise NotImplementedError(
            "PDF conversion requires a Phase 2 PdfExporter adapter "
            "(e.g. Playwright or WeasyPrint) passed via exporter=..."
        )
    return exporter.export_pdf(html_path, target_pdf)


def _tag_matches_text(tag: str, norm_text: str) -> bool:
    norm_tag = normalize_text(tag)
    if not norm_tag:
        return False
    escaped = re.escape(norm_tag).replace(r"\ ", r"\s+")
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", norm_text) is not None


def _score_achievement(
    achievement: dict[str, Any],
    result: EvaluationResult,
) -> tuple[int, int]:
    """Deterministically rank a verified achievement against an EvaluationResult."""
    tags = [str(t) for t in achievement.get("tags", [])]
    offer_norm = result.offer.normalized_text
    matched_skills_norm = " ".join(normalize_text(s) for s in result.matched_skills)
    matched_roles_norm = " ".join(normalize_text(r) for r in result.matched_roles)

    relevance = 0
    for tag in tags:
        if _tag_matches_text(tag, offer_norm):
            relevance += 3
        if matched_skills_norm and _tag_matches_text(tag, matched_skills_norm):
            relevance += 2
        if matched_roles_norm and _tag_matches_text(tag, matched_roles_norm):
            relevance += 2

    priority = int(achievement.get("priority", 0))
    return relevance, priority


def _select_verified_sections(
    master_cv: dict[str, Any],
    result: EvaluationResult,
    budget: CVPageBudget,
    base_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Select verified achievements strictly within bullet and character budgets."""
    exp_candidates: list[tuple[int, int, int, int, dict[str, Any], dict[str, Any]]] = []
    for exp_idx, exp in enumerate(master_cv.get("experiences", [])):
        for ach_idx, ach in enumerate(exp.get("achievements", [])):
            rel, prio = _score_achievement(ach, result)
            exp_candidates.append((rel, prio, -exp_idx, -ach_idx, exp, ach))

    proj_candidates: list[tuple[int, int, int, int, dict[str, Any], dict[str, Any]]] = []
    for proj_idx, proj in enumerate(master_cv.get("projects", [])):
        for ach_idx, ach in enumerate(proj.get("achievements", [])):
            rel, prio = _score_achievement(ach, result)
            proj_candidates.append((rel, prio, -proj_idx, -ach_idx, proj, ach))

    exp_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    proj_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    selected_exp_map: dict[str, list[dict[str, Any]]] = {}
    selected_proj_map: dict[str, list[dict[str, Any]]] = {}
    used_bullets = 0
    used_chars = base_chars

    # Reserve at least 1-2 slots for projects when projects exist and total budget allows
    has_projects = bool(proj_candidates)
    exp_bullet_cap = (
        max(1, budget.max_total_bullets - min(2, budget.max_bullets_per_project))
        if has_projects and budget.max_total_bullets >= 4
        else budget.max_total_bullets
    )

    # 1. Pick highest-relevance verified experience achievements
    for rel, prio, _, _, exp, ach in exp_candidates:
        if used_bullets >= exp_bullet_cap:
            break
        exp_id = str(exp.get("id") or exp.get("role"))
        current_for_exp = selected_exp_map.setdefault(exp_id, [])
        if len(current_for_exp) >= budget.max_bullets_per_experience:
            continue
        text = str(ach.get("text", "")).strip()
        if not text:
            continue
        if used_chars + len(text) > budget.max_total_chars:
            continue
        current_for_exp.append(
            {
                "id": ach.get("id", ""),
                "text": text,
                "tags": list(ach.get("tags", [])),
                "relevance": rel,
                "priority": prio,
            }
        )
        used_bullets += 1
        used_chars += len(text)

    # 2. Pick highest-relevance verified project achievements
    for rel, prio, _, _, proj, ach in proj_candidates:
        if used_bullets >= budget.max_total_bullets:
            break
        proj_id = str(proj.get("id") or proj.get("name"))
        current_for_proj = selected_proj_map.setdefault(proj_id, [])
        if len(current_for_proj) >= budget.max_bullets_per_project:
            continue
        text = str(ach.get("text", "")).strip()
        if not text:
            continue
        if used_chars + len(text) > budget.max_total_chars:
            continue
        current_for_proj.append(
            {
                "id": ach.get("id", ""),
                "text": text,
                "tags": list(ach.get("tags", [])),
                "relevance": rel,
                "priority": prio,
            }
        )
        used_bullets += 1
        used_chars += len(text)

    # 3. Preserve original chronological experience/project ordering
    selected_experiences: list[dict[str, Any]] = []
    for exp in master_cv.get("experiences", []):
        exp_id = str(exp.get("id") or exp.get("role"))
        bullets = selected_exp_map.get(exp_id, [])
        if bullets:
            selected_experiences.append(
                {
                    "id": exp_id,
                    "role": exp.get("role", ""),
                    "company": exp.get("company", ""),
                    "location": exp.get("location", ""),
                    "period": exp.get("period", ""),
                    "bullets": bullets,
                }
            )

    selected_projects: list[dict[str, Any]] = []
    for proj in master_cv.get("projects", []):
        proj_id = str(proj.get("id") or proj.get("name"))
        bullets = selected_proj_map.get(proj_id, [])
        if bullets:
            selected_projects.append(
                {
                    "id": proj_id,
                    "name": proj.get("name", ""),
                    "context": proj.get("context", ""),
                    "period": proj.get("period", ""),
                    "bullets": bullets,
                }
            )

    return selected_experiences, selected_projects, used_bullets, used_chars


DEFAULT_CV_LANGUAGE = "en"

_CV_OFFER_ID_META_RE = re.compile(
    r'<meta\s+name="career-ops-offer-id"\s+content="([^"]+)"\s*/?>',
    re.IGNORECASE,
)

_CORPORATE_SUFFIX_RE = re.compile(
    r"(?:[\s,.\-]+)(?:"
    r"s\.?\s*a\.?\s*u\.?|"
    r"s\.?\s*a\.?\s*s\.?|"
    r"s\.?\s*a\.?|"
    r"s\.?\s*l\.?\s*u\.?|"
    r"s\.?\s*l\.?\s*n\.?\s*e\.?|"
    r"s\.?\s*l\.?|"
    r"s\.?\s*r\.?\s*l\.?|"
    r"s\.?\s*c\.?|"
    r"s\.?\s*p\.?\s*a\.?|"
    r"inc\.?|incorporated|"
    r"ltd\.?|limited|"
    r"l\.?\s*l\.?\s*c\.?|"
    r"l\.?\s*l\.?\s*p\.?|"
    r"corp\.?|corporation|"
    r"gmbh|"
    r"b\.?\s*v\.?|"
    r"n\.?\s*v\.?|"
    r"p\.?\s*l\.?\s*c\.?|"
    r"sarl|"
    r"ag|"
    r"se"
    r")\.?$",
    re.IGNORECASE,
)

_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "de",
        "del",
        "la",
        "las",
        "los",
        "el",
        "en",
        "y",
        "e",
        "o",
        "a",
        "al",
        "para",
        "por",
        "con",
        "of",
        "in",
        "for",
        "and",
        "or",
        "the",
        "to",
        "with",
        "at",
        "on",
    }
)

_EXTRA_ASCII_MAP: dict[str, str] = {
    "ß": "ss",
    "ø": "o",
    "Ø": "O",
    "ł": "l",
    "Ł": "L",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "đ": "d",
    "Đ": "D",
}


def _to_ascii(text: str) -> str:
    """Convert text to clean ASCII (strips accents, converts ñ -> n, preserves case)."""
    translated = "".join(_EXTRA_ASCII_MAP.get(ch, ch) for ch in str(text or ""))
    decomposed = unicodedata.normalize("NFD", translated)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.encode("ascii", "ignore").decode("ascii")


def _format_filename_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", token)
    if not cleaned:
        return ""
    if cleaned.isupper() and len(cleaned) <= 6:
        return cleaned
    if any(ch.isupper() for ch in cleaned[1:]):
        return cleaned[0].upper() + cleaned[1:]
    return cleaned[0].upper() + cleaned[1:].lower()


def _extract_candidate_name_parts(
    master_cv: dict[str, Any],
    *,
    lang_code: str = DEFAULT_CV_LANGUAGE,
) -> list[str]:
    """Dynamically extract <Nombre> and <PrimerApellido> from master_cv.json without PII hardcoding."""
    raw_name = str(master_cv.get("candidate", {}).get("full_name") or "").strip()
    ascii_name = _to_ascii(raw_name)
    tokens = [_format_filename_token(t) for t in re.findall(r"[A-Za-z0-9]+", ascii_name)]
    tokens = [t for t in tokens if t]
    if not tokens:
        return [_CV_LABELS[lang_code]["default_candidate"]]
    return tokens[:2]


def _clean_company_for_filename(company: str) -> str:
    """ASCII-normalize company name and strip corporate suffixes (S.A., S.L., Inc., etc.)."""
    ascii_company = _to_ascii(company).strip()
    while ascii_company:
        match = _CORPORATE_SUFFIX_RE.search(ascii_company)
        if not match:
            break
        candidate = ascii_company[: match.start()].strip(" ,.-")
        if not candidate:
            break
        ascii_company = candidate

    tokens = [_format_filename_token(t) for t in re.findall(r"[A-Za-z0-9]+", ascii_company)]
    tokens = [t for t in tokens if t]
    if not tokens:
        return "Company"
    return "_".join(tokens[:4])


def _extract_title_words_for_filename(title: str) -> list[str]:
    """Extract clean ASCII words from the offer title for the CV filename."""
    ascii_title = _to_ascii(title)
    raw_tokens = [t for t in re.findall(r"[A-Za-z0-9]+", ascii_title) if t]
    meaningful = [t for t in raw_tokens if t.lower() not in _TITLE_STOPWORDS]
    chosen = meaningful if len(meaningful) >= 2 else (meaningful or raw_tokens)
    formatted = [_format_filename_token(t) for t in chosen]
    formatted = [t for t in formatted if t]
    return formatted or ["Role"]


def build_clean_cv_stem(
    master_cv: dict[str, Any],
    *,
    company: str,
    title: str,
    title_word_count: int = 2,
    language: str | None = None,
) -> tuple[str, list[str]]:
    """Build ASCII Windows/ATS-safe CV filename stem: <Nombre>_<PrimerApellido>_CV_<Empresa>_<P1>_<P2>."""
    lang_code = _resolve_language(master_cv, language=language)
    name_parts = _extract_candidate_name_parts(master_cv, lang_code=lang_code)
    clean_company = _clean_company_for_filename(company)
    title_words = _extract_title_words_for_filename(title)
    selected_title_words = title_words[: max(1, title_word_count)]
    stem = "_".join([*name_parts, "CV", clean_company, *selected_title_words])
    return stem, title_words


def _read_existing_cv_offer_id(html_path: Path) -> str | None:
    try:
        head = html_path.read_text(encoding="utf-8")[:2048]
    except OSError:
        return None
    match = _CV_OFFER_ID_META_RE.search(head)
    if match:
        return match.group(1).strip()
    return None


def resolve_cv_stem_and_path(
    result: EvaluationResult,
    master_cv: dict[str, Any],
    *,
    output_dir: Path | None = None,
    language: str | None = None,
) -> tuple[str, Path | None]:
    """Resolve clean CV filename stem and path, idempotent per offer_id with collision handling."""
    base_stem, title_words = build_clean_cv_stem(
        master_cv,
        company=result.offer.company,
        title=result.offer.title,
        title_word_count=2,
        language=language,
    )
    if output_dir is None:
        return base_stem, None

    target_offer_id = result.offer.offer_id
    candidates: list[str] = [base_stem]
    if len(title_words) >= 3:
        third_stem = f"{base_stem}_{title_words[2]}"
        if third_stem not in candidates:
            candidates.append(third_stem)

    for stem in candidates:
        candidate_path = output_dir / f"{stem}.html"
        if not candidate_path.exists():
            return stem, candidate_path
        existing_oid = _read_existing_cv_offer_id(candidate_path)
        if existing_oid == target_offer_id:
            return stem, candidate_path

    counter = 2
    while True:
        numbered_stem = f"{base_stem}_{counter}"
        candidate_path = output_dir / f"{numbered_stem}.html"
        if not candidate_path.exists():
            return numbered_stem, candidate_path
        existing_oid = _read_existing_cv_offer_id(candidate_path)
        if existing_oid == target_offer_id:
            return numbered_stem, candidate_path
        counter += 1

_CV_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "lang": "en",
        "default_candidate": "Candidate",
        "summary": "Professional Summary",
        "experience": "Experience",
        "projects": "Relevant Projects",
        "skills": "Technical Skills",
        "education": "Education",
        "certs_and_langs": "Certifications & Languages",
        "certifications": "Certifications",
        "languages": "Languages",
    },
    "es": {
        "lang": "es",
        "default_candidate": "Candidato",
        "summary": "Perfil Profesional",
        "experience": "Experiencia",
        "projects": "Proyectos Relevantes",
        "skills": "Skills Técnicas",
        "education": "Educación",
        "certs_and_langs": "Certificaciones e Idiomas",
        "certifications": "Certificaciones",
        "languages": "Idiomas",
    },
}


def _resolve_language(master_cv: dict[str, Any], language: str | None = None) -> str:
    """Resolve CV HTML language ('en' or 'es'), defaulting to 'en'."""
    raw = (
        language
        if language is not None and str(language).strip()
        else master_cv.get("language")
    )
    if isinstance(raw, str):
        normalized = raw.strip().lower().replace("_", "-")
        primary = normalized.split("-", 1)[0]
        if primary in _CV_LABELS:
            return primary
    return DEFAULT_CV_LANGUAGE


def render_ats_html(
    master_cv: dict[str, Any],
    *,
    offer_id: str,
    headline: str,
    summary: str,
    selected_experiences: list[dict[str, Any]],
    selected_projects: list[dict[str, Any]],
    language: str | None = None,
    document_title: str | None = None,
) -> str:
    """Render a sober, single-column ATS-compliant 1-page A4 HTML resume."""
    lang_code = _resolve_language(master_cv, language=language)
    labels = _CV_LABELS[lang_code]

    cand = master_cv.get("candidate", {})
    raw_full_name = str(cand.get("full_name") or "").strip() or labels["default_candidate"]
    full_name = escape(raw_full_name)
    contact_parts = [
        str(cand.get(k, "")).strip()
        for k in ("location", "email", "phone", "linkedin", "github")
        if str(cand.get(k, "")).strip()
    ]
    contact_line = " &middot; ".join(escape(part) for part in contact_parts)

    exp_blocks: list[str] = []
    for exp in selected_experiences:
        bullets_html = "\n".join(
            f"          <li>{escape(b['text'])}</li>" for b in exp["bullets"]
        )
        meta_right = escape(str(exp.get("period", "")))
        loc = str(exp.get("location", "")).strip()
        company_line = escape(str(exp.get("company", "")))
        if loc:
            company_line += f" — {escape(loc)}"
        exp_blocks.append(
            f"""      <article class="entry">
        <div class="entry-header">
          <strong>{escape(str(exp.get("role", "")))}</strong>
          <span class="period">{meta_right}</span>
        </div>
        <div class="entry-sub">{company_line}</div>
        <ul>
{bullets_html}
        </ul>
      </article>"""
        )

    proj_blocks: list[str] = []
    for proj in selected_projects:
        bullets_html = "\n".join(
            f"          <li>{escape(b['text'])}</li>" for b in proj["bullets"]
        )
        proj_blocks.append(
            f"""      <article class="entry">
        <div class="entry-header">
          <strong>{escape(str(proj.get("name", "")))}</strong>
          <span class="period">{escape(str(proj.get("period", "")))}</span>
        </div>
        <div class="entry-sub">{escape(str(proj.get("context", "")))}</div>
        <ul>
{bullets_html}
        </ul>
      </article>"""
        )

    skills_items: list[str] = []
    for category, items in master_cv.get("skills_by_category", {}).items():
        joined = ", ".join(escape(str(i)) for i in items)
        skills_items.append(
            f"        <li><strong>{escape(str(category))}:</strong> {joined}</li>"
        )

    edu_blocks: list[str] = []
    for edu in master_cv.get("education", []):
        details = str(edu.get("details", "")).strip()
        details_html = f'<div class="edu-details">{escape(details)}</div>' if details else ""
        edu_blocks.append(
            f"""      <article class="entry">
        <div class="entry-header">
          <strong>{escape(str(edu.get("degree", "")))}</strong>
          <span class="period">{escape(str(edu.get("period", "")))}</span>
        </div>
        <div class="entry-sub">{escape(str(edu.get("institution", "")))}</div>
        {details_html}
      </article>"""
        )

    certs = [escape(str(c)) for c in master_cv.get("certifications", []) if str(c).strip()]
    langs = [escape(str(l)) for l in master_cv.get("languages", []) if str(l).strip()]

    certs_section = ""
    if certs or langs:
        extras: list[str] = []
        if certs and langs:
            certs_heading = labels["certs_and_langs"]
            extras.append(
                f"        <li><strong>{labels['certifications']}:</strong> {' · '.join(certs)}</li>"
            )
            extras.append(
                f"        <li><strong>{labels['languages']}:</strong> {' · '.join(langs)}</li>"
            )
        elif certs:
            certs_heading = labels["certifications"]
            extras.append(f"        <li>{' · '.join(certs)}</li>")
        else:
            certs_heading = labels["languages"]
            extras.append(f"        <li>{' · '.join(langs)}</li>")
        certs_section = f"""    <section>
      <h2>{certs_heading}</h2>
      <ul class="compact-list">
{chr(10).join(extras)}
      </ul>
    </section>"""

    projects_section = ""
    if proj_blocks:
        projects_section = f"""    <section>
      <h2>{labels["projects"]}</h2>
{chr(10).join(proj_blocks)}
    </section>"""

    title_text = (
        escape(document_title)
        if document_title
        else f"CV — {full_name} ({escape(offer_id)})"
    )

    return f"""<!DOCTYPE html>
<html lang="{labels['lang']}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="career-ops-offer-id" content="{escape(offer_id)}">
  <title>{title_text}</title>
  <style>
    @page {{
      size: A4;
      margin: 12mm 14mm;
    }}
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}
    body {{
      font-family: "Segoe UI", Arial, Helvetica, sans-serif;
      color: #1a1a1a;
      background: #ffffff;
      font-size: 9.5pt;
      line-height: 1.35;
      max-width: 210mm;
      margin: 0 auto;
      padding: 12mm 14mm;
    }}
    @media print {{
      body {{
        padding: 0;
        max-width: none;
      }}
    }}
    header {{
      border-bottom: 1.5px solid #1f2937;
      padding-bottom: 6px;
      margin-bottom: 10px;
    }}
    h1 {{
      font-size: 16pt;
      font-weight: 700;
      letter-spacing: 0.2px;
      color: #111827;
    }}
    .headline {{
      font-size: 10pt;
      font-weight: 600;
      color: #374151;
      margin-top: 2px;
    }}
    .contact {{
      font-size: 8.5pt;
      color: #4b5563;
      margin-top: 4px;
    }}
    section {{
      margin-bottom: 9px;
      page-break-inside: avoid;
    }}
    h2 {{
      font-size: 10pt;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: #111827;
      border-bottom: 1px solid #d1d5db;
      padding-bottom: 2px;
      margin-bottom: 5px;
    }}
    .summary {{
      text-align: left;
      color: #1f2937;
    }}
    .entry {{
      margin-bottom: 6px;
    }}
    .entry-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
    }}
    .period {{
      font-size: 8.5pt;
      color: #4b5563;
      white-space: nowrap;
    }}
    .entry-sub {{
      font-size: 9pt;
      color: #374151;
      font-style: italic;
      margin-bottom: 3px;
    }}
    .edu-details {{
      font-size: 8.8pt;
      color: #374151;
    }}
    ul {{
      margin-left: 16px;
      margin-top: 2px;
    }}
    li {{
      margin-bottom: 2px;
    }}
    .compact-list {{
      list-style: none;
      margin-left: 0;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{full_name}</h1>
      <div class="headline">{escape(headline)}</div>
      <div class="contact">{contact_line}</div>
    </header>

    <section>
      <h2>{labels["summary"]}</h2>
      <p class="summary">{escape(summary)}</p>
    </section>

    <section>
      <h2>{labels["experience"]}</h2>
{chr(10).join(exp_blocks)}
    </section>

{projects_section}

    <section>
      <h2>{labels["skills"]}</h2>
      <ul class="compact-list">
{chr(10).join(skills_items)}
      </ul>
    </section>

    <section>
      <h2>{labels["education"]}</h2>
{chr(10).join(edu_blocks)}
    </section>

{certs_section}
  </main>
</body>
</html>
"""


def build_tailored_cv(
    result: EvaluationResult,
    master_cv: dict[str, Any],
    *,
    budget: CVPageBudget | None = None,
    output_dir: Path | None = None,
    language: str | None = None,
) -> BuiltCV | None:
    """Build a 1-page ATS HTML CV strictly from verified master_cv items.

    Returns None for discarded offers (recommendation == DESCARTAR).
    Writes outputs/cv/<offer_id>.html only when output_dir is provided.
    """
    if result.recommendation == REC_DISCARD:
        return None

    active_budget = budget or CVPageBudget()
    headlines = master_cv.get("headlines", {})
    summaries = master_cv.get("summaries", {})

    headline = str(
        headlines.get(result.primary_track)
        or headlines.get("default")
        or "Data & Analytics Analyst"
    ).strip()
    summary = str(
        summaries.get(result.primary_track)
        or summaries.get("default")
        or ""
    ).strip()

    base_chars = len(headline) + len(summary)
    selected_exps, selected_projs, total_bullets, total_chars = _select_verified_sections(
        master_cv,
        result,
        active_budget,
        base_chars,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    cv_stem, html_path = resolve_cv_stem_and_path(
        result,
        master_cv,
        output_dir=output_dir,
        language=language,
    )

    html_content = render_ats_html(
        master_cv,
        offer_id=result.offer.offer_id,
        headline=headline,
        summary=summary,
        selected_experiences=selected_exps,
        selected_projects=selected_projs,
        language=language,
        document_title=cv_stem,
    )

    if html_path is not None:
        html_path.write_text(html_content, encoding="utf-8")

    return BuiltCV(
        offer_id=result.offer.offer_id,
        headline=headline,
        summary=summary,
        selected_experience_bullets=selected_exps,
        selected_project_bullets=selected_projs,
        total_bullets=total_bullets,
        total_chars=total_chars,
        html_content=html_content,
        html_path=html_path,
    )
