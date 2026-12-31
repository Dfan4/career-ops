"""Verified Master CV selector, dynamic tailoring engine, and 1-page A4 ATS HTML/PDF generator."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Iterable, Protocol
import unicodedata

from career_ops.config import detect_chrome_executable
from career_ops.models import REC_DISCARD, BuiltCV, EvaluationResult
from career_ops.parser import normalize_text


@dataclass(frozen=True)
class CVPageBudget:
    """Strict 1-page A4 content budget: full-page density without multi-page overflow."""

    max_total_bullets: int = 8
    max_bullets_per_experience: int = 4
    max_bullets_per_project: int = 2
    max_total_chars: int = 2800
    max_projects: int = 2
    max_estimated_lines: int = 66


@dataclass(frozen=True)
class _DensityStyle:
    name: str
    body_font_pt: float
    line_height: float
    h1_font_pt: float
    headline_font_pt: float
    contact_font_pt: float
    h2_font_pt: float
    entry_title_pt: float
    entry_meta_pt: float
    edu_details_pt: float
    header_pad_bottom_px: float
    header_margin_bottom_px: float
    section_margin_bottom_px: float
    h2_margin_bottom_px: float
    entry_margin_bottom_px: float
    li_margin_bottom_px: float


_DENSITY_SPACIOUS = _DensityStyle(
    name="spacious",
    body_font_pt=9.9,
    line_height=1.42,
    h1_font_pt=16.6,
    headline_font_pt=10.1,
    contact_font_pt=8.8,
    h2_font_pt=9.8,
    entry_title_pt=9.8,
    entry_meta_pt=8.9,
    edu_details_pt=9.3,
    header_pad_bottom_px=7.5,
    header_margin_bottom_px=11.0,
    section_margin_bottom_px=11.0,
    h2_margin_bottom_px=5.5,
    entry_margin_bottom_px=7.0,
    li_margin_bottom_px=3.8,
)

_DENSITY_BALANCED = _DensityStyle(
    name="balanced",
    body_font_pt=9.45,
    line_height=1.36,
    h1_font_pt=16.0,
    headline_font_pt=9.75,
    contact_font_pt=8.6,
    h2_font_pt=9.5,
    entry_title_pt=9.45,
    entry_meta_pt=8.65,
    edu_details_pt=9.0,
    header_pad_bottom_px=6.5,
    header_margin_bottom_px=9.5,
    section_margin_bottom_px=9.2,
    h2_margin_bottom_px=4.8,
    entry_margin_bottom_px=5.8,
    li_margin_bottom_px=2.9,
)

_DENSITY_COMPACT = _DensityStyle(
    name="compact",
    body_font_pt=8.9,
    line_height=1.27,
    h1_font_pt=15.0,
    headline_font_pt=9.3,
    contact_font_pt=8.2,
    h2_font_pt=9.1,
    entry_title_pt=8.95,
    entry_meta_pt=8.25,
    edu_details_pt=8.5,
    header_pad_bottom_px=5.0,
    header_margin_bottom_px=7.0,
    section_margin_bottom_px=6.5,
    h2_margin_bottom_px=3.5,
    entry_margin_bottom_px=4.2,
    li_margin_bottom_px=1.9,
)


class PdfExporter(Protocol):
    """Phase 2 adapter interface to convert ATS HTML CVs to PDF (e.g., Playwright/WeasyPrint)."""

    def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
        ...


class ChromePdfExportError(RuntimeError):
    """Raised when Chrome/Edge headless PDF export is unavailable or fails cleanly."""


class ChromePdfExporter:
    """Deterministic 1-page A4 PDF exporter powered by local headless Chrome or Edge."""

    def __init__(
        self,
        executable_path: str | Path | None = None,
        *,
        runner: Callable[..., Any] = subprocess.run,
        timeout_seconds: int = 30,
    ) -> None:
        self._explicit_executable = executable_path
        self._runner = runner
        self.timeout_seconds = max(5, int(timeout_seconds))

    def resolve_executable(self) -> Path | None:
        return detect_chrome_executable(explicit_path=self._explicit_executable)

    def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
        src_html = Path(html_path).resolve()
        if not src_html.is_file():
            raise FileNotFoundError(f"HTML CV not found: '{src_html}'")

        exe = self.resolve_executable()
        if exe is None:
            raise ChromePdfExportError(
                "Chrome/Edge no detectado en el sistema (define CHROME_PATH en .env para habilitar PDF)."
            )

        dst_pdf = Path(pdf_path).resolve()
        dst_pdf.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(exe),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={dst_pdf}",
            src_html.as_uri(),
        ]
        try:
            proc = self._runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ChromePdfExportError(
                f"Timeout ({self.timeout_seconds}s) generando PDF con '{exe.name}'."
            ) from exc
        except OSError as exc:
            raise ChromePdfExportError(
                f"No se pudo ejecutar '{exe.name}' para exportar PDF: {exc}"
            ) from exc

        returncode = getattr(proc, "returncode", 1)
        if returncode != 0:
            stderr_preview = " ".join(str(getattr(proc, "stderr", "") or "").split())[:180]
            detail = f" ({stderr_preview})" if stderr_preview else ""
            raise ChromePdfExportError(
                f"'{exe.name}' finalizó con código {returncode} al generar el PDF{detail}."
            )

        if not dst_pdf.is_file() or dst_pdf.stat().st_size == 0:
            raise ChromePdfExportError(
                f"'{exe.name}' no generó un archivo PDF válido en '{dst_pdf}'."
            )

        return dst_pdf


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
            "(e.g. ChromePdfExporter, Playwright or WeasyPrint) passed via exporter=..."
        )
    return exporter.export_pdf(html_path, target_pdf)


# ---------------------------------------------------------------------------
# Bilingual Offer Signal Expansion & Deterministic Ranking
# ---------------------------------------------------------------------------

_BILINGUAL_SIGNAL_MAP: tuple[tuple[str, str], ...] = (
    ("cuadros de mando", "dashboards bi business intelligence reporting"),
    ("visualizacion de datos", "dashboards bi business intelligence looker studio power bi"),
    ("inteligencia de negocio", "bi business intelligence dashboards reporting"),
    ("analista de datos", "data analyst analytics python sql"),
    ("ciencia de datos", "data science machine learning python clustering"),
    ("aprendizaje automatico", "machine learning clustering k-means scikit-learn"),
    ("segmentacion", "clustering k-means pca segmentation"),
    ("analitica de personas", "people analytics workforce metrics"),
    ("gestion de riesgos", "risk management risk analytics rca bcbs"),
    ("riesgo operacional", "risk operational risk rca bcbs internal controls"),
    ("riesgo de credito", "risk credit risk banking analytics"),
    ("riesgos", "risk risk management risk analytics"),
    ("auditoria", "audit risk audit internal controls rca"),
    ("controles internos", "internal controls control reviews rca audit"),
    ("control interno", "internal controls control reviews rca audit"),
    ("cumplimiento normativo", "compliance regulatory bcbs eu ai act governance"),
    ("cumplimiento", "compliance regulatory governance"),
    ("basilea", "basel bcbs compliance risk"),
    ("proteccion de datos", "personal data protection data privacy gdpr governance"),
    ("privacidad", "data privacy personal data protection gdpr"),
    ("calidad del dato", "data quality data governance etl"),
    ("gobierno del dato", "data governance data quality privacy"),
    ("ia generativa", "genai generative ai llm gemini ai"),
    ("inteligencia artificial", "ai applied ai genai llm eu ai act"),
    ("agentes ia", "ai agents automation llm workflows"),
    ("automatizacion", "automation workflows python ci/cd"),
    ("modelado de datos", "data modeling star schema sql postgresql"),
    ("banca", "banking finance financial"),
    ("estadistica", "statistics scipy analytics"),
    ("pruebas unitarias", "pytest testing ci/cd"),
    ("integracion continua", "ci/cd github actions"),
)

_DOMAIN_TERMS: tuple[str, ...] = (
    "python",
    "pandas",
    "scikit-learn",
    "scipy",
    "pytest",
    "sql",
    "postgresql",
    "power bi",
    "dax",
    "looker studio",
    "looker",
    "excel",
    "git",
    "github actions",
    "github",
    "ci/cd",
    "aws",
    "cloud",
    "lseg",
    "people analytics",
    "machine learning",
    "k-means",
    "clustering",
    "pca",
    "star schema",
    "etl",
    "dashboards",
    "reporting",
    "kpi",
    "kpis",
    "kri",
    "kris",
    "fte",
    "risk",
    "risk audit",
    "rca",
    "bcbs",
    "basel",
    "internal controls",
    "control reviews",
    "compliance",
    "regulatory",
    "data governance",
    "data quality",
    "data privacy",
    "personal data protection",
    "gdpr",
    "eu ai act",
    "ai governance",
    "genai",
    "generative ai",
    "llm",
    "gemini",
    "pydantic",
    "human-in-the-loop",
    "automation",
    "workflows",
    "telegram",
    "banking",
    "power automate",
    "power query",
    "tableau",
    "vba",
)


def _tag_matches_text(tag: str, norm_text: str) -> bool:
    norm_tag = normalize_text(tag)
    if not norm_tag:
        return False
    escaped = re.escape(norm_tag).replace(r"\ ", r"\s+")
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", norm_text) is not None


def _build_offer_signal_bundle(result: EvaluationResult) -> dict[str, str]:
    """Build normalized offer search strings with bilingual ES->EN signal expansion."""
    offer_norm = result.offer.normalized_text
    title_norm = normalize_text(result.offer.title)
    matched_skills_norm = " ".join(normalize_text(s) for s in result.matched_skills)
    matched_roles_norm = " ".join(normalize_text(r) for r in result.matched_roles)

    expanded_parts = [offer_norm, title_norm, matched_skills_norm, matched_roles_norm]
    base_blob = " ".join(p for p in expanded_parts if p)
    for es_phrase, en_expansion in _BILINGUAL_SIGNAL_MAP:
        if _tag_matches_text(es_phrase, base_blob):
            expanded_parts.append(en_expansion)

    return {
        "offer_norm": offer_norm,
        "title_norm": title_norm,
        "matched_skills_norm": matched_skills_norm,
        "matched_roles_norm": matched_roles_norm,
        "expanded_norm": " ".join(p for p in expanded_parts if p),
    }


def _score_text_against_signals(text: str, signals: dict[str, str]) -> int:
    norm_item = normalize_text(text)
    if not norm_item:
        return 0
    score = 0
    for term in _DOMAIN_TERMS:
        if not _tag_matches_text(term, norm_item):
            continue
        if _tag_matches_text(term, signals["title_norm"]):
            score += 4
        elif _tag_matches_text(term, signals["expanded_norm"]):
            score += 2
        if signals["matched_skills_norm"] and _tag_matches_text(term, signals["matched_skills_norm"]):
            score += 2
    return score


def _score_achievement(
    achievement: dict[str, Any],
    result: EvaluationResult,
    signals: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Deterministically rank a verified achievement against an EvaluationResult."""
    sig = signals or _build_offer_signal_bundle(result)
    tags = [str(t) for t in achievement.get("tags", [])]

    relevance = 0
    for tag in tags:
        if _tag_matches_text(tag, sig["title_norm"]):
            relevance += 5
        elif _tag_matches_text(tag, sig["offer_norm"]):
            relevance += 3
        elif _tag_matches_text(tag, sig["expanded_norm"]):
            relevance += 2
        if sig["matched_skills_norm"] and _tag_matches_text(tag, sig["matched_skills_norm"]):
            relevance += 2
        if sig["matched_roles_norm"] and _tag_matches_text(tag, sig["matched_roles_norm"]):
            relevance += 2

    relevance += _score_text_against_signals(str(achievement.get("text", "")), sig)
    priority = int(achievement.get("priority", 0))
    return relevance, priority


def order_skills_for_offer(
    skills_by_category: dict[str, list[str]],
    result: EvaluationResult,
) -> list[tuple[str, list[str]]]:
    """Dynamically reorder skill categories and items by offer keyword match without adding skills."""
    if not isinstance(skills_by_category, dict):
        return []
    signals = _build_offer_signal_bundle(result)

    ranked_categories: list[tuple[int, int, int, str, list[str]]] = []
    for cat_idx, (category, raw_items) in enumerate(skills_by_category.items()):
        cat_name = str(category).strip()
        items = [str(item).strip() for item in (raw_items or []) if str(item).strip()]
        if not cat_name or not items:
            continue

        scored_items: list[tuple[int, int, str]] = []
        for item_idx, item in enumerate(items):
            item_score = _score_text_against_signals(item, signals)
            if _tag_matches_text(item, signals["expanded_norm"]):
                item_score += 3
            scored_items.append((item_score, -item_idx, item))

        scored_items.sort(key=lambda t: (t[0], t[1]), reverse=True)
        ordered_items = [item for _, _, item in scored_items]
        cat_title_score = _score_text_against_signals(cat_name, signals)
        total_score = cat_title_score + sum(s for s, _, _ in scored_items)
        max_item_score = max(s for s, _, _ in scored_items)
        ranked_categories.append((total_score, max_item_score, -cat_idx, cat_name, ordered_items))

    ranked_categories.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return [(cat_name, ordered_items) for _, _, _, cat_name, ordered_items in ranked_categories]


def adapt_deterministic_headline(
    master_cv: dict[str, Any],
    result: EvaluationResult,
) -> str:
    """Select verified track headline and reorder its verified pillars to lead with offer priorities."""
    headlines = master_cv.get("headlines", {}) or {}
    base_headline = str(
        headlines.get(result.primary_track)
        or headlines.get("default")
        or "Data & Risk Analytics Analyst"
    ).strip()
    if not base_headline:
        return "Data & Risk Analytics Analyst"

    delimiter = " · " if " · " in base_headline else (" | " if " | " in base_headline else None)
    if not delimiter:
        return base_headline

    pillars = [p.strip() for p in base_headline.split(delimiter) if p.strip()]
    if len(pillars) <= 1:
        return base_headline

    signals = _build_offer_signal_bundle(result)
    scored: list[tuple[int, int, str]] = []
    for idx, pillar in enumerate(pillars):
        score = _score_text_against_signals(pillar, signals)
        scored.append((score, -idx, pillar))

    if max(s for s, _, _ in scored) <= 0:
        return base_headline

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return delimiter.join(pillar for _, _, pillar in scored)


def _estimate_wrapped_lines(text: str, chars_per_line: int) -> int:
    clean = " ".join(str(text or "").split())
    if not clean:
        return 0
    return max(1, math.ceil(len(clean) / max(30, chars_per_line)))


def estimate_cv_lines(
    master_cv: dict[str, Any],
    *,
    headline: str,
    summary: str,
    selected_experiences: list[dict[str, Any]],
    selected_projects: list[dict[str, Any]],
    ordered_skills: list[tuple[str, list[str]]] | None = None,
    chars_per_line: int = 104,
) -> float:
    """Estimate vertical line consumption on an A4 page (186mm printable width) for density control."""
    lines = 4.2  # Header (name + headline + contact + divider)
    if len(headline) > 95:
        lines += 1.0

    # Professional Summary
    if summary.strip():
        lines += 1.9 + _estimate_wrapped_lines(summary, chars_per_line)

    # Professional Experience
    if selected_experiences:
        lines += 1.8
        for exp in selected_experiences:
            lines += 2.3  # role|company + meta
            for b in exp.get("bullets", []):
                lines += _estimate_wrapped_lines(str(b.get("text", "")), chars_per_line - 4) + 0.18

    # Featured Projects
    if selected_projects:
        lines += 1.8
        for proj in selected_projects:
            lines += 2.3  # project title + context/url
            for b in proj.get("bullets", []):
                lines += _estimate_wrapped_lines(str(b.get("text", "")), chars_per_line - 4) + 0.18

    # Education
    education = master_cv.get("education", []) or []
    if education:
        lines += 1.8
        for edu in education:
            lines += 2.1
            details = str(edu.get("details", "")).strip()
            if details:
                lines += _estimate_wrapped_lines(details, chars_per_line) + 0.15

    # Skills
    skills_pairs = (
        ordered_skills
        if ordered_skills is not None
        else [
            (str(cat), [str(i) for i in (items or [])])
            for cat, items in (master_cv.get("skills_by_category") or {}).items()
        ]
    )
    if skills_pairs:
        lines += 1.8
        for cat, items in skills_pairs:
            line_text = f"{cat}: {', '.join(items)}"
            lines += _estimate_wrapped_lines(line_text, chars_per_line) + 0.12

    # Certifications & Languages
    certs = [str(c).strip() for c in (master_cv.get("certifications") or []) if str(c).strip()]
    langs = [str(l).strip() for l in (master_cv.get("languages") or []) if str(l).strip()]
    if certs or langs:
        lines += 1.8
        if certs:
            lines += _estimate_wrapped_lines("Certifications: " + " | ".join(certs), chars_per_line)
        if langs:
            lines += _estimate_wrapped_lines("Languages: " + " | ".join(langs), chars_per_line)

    return round(lines, 2)


def _select_density_style(estimated_lines: float) -> _DensityStyle:
    """Choose typography/spacing preset so 1-page A4 looks balanced and never overflows."""
    if estimated_lines <= 52.0:
        return _DENSITY_SPACIOUS
    if estimated_lines <= 64.0:
        return _DENSITY_BALANCED
    return _DENSITY_COMPACT


def _select_verified_sections(
    master_cv: dict[str, Any],
    result: EvaluationResult,
    budget: CVPageBudget,
    base_chars: int,
    *,
    headline: str = "",
    summary: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Select and dynamically rank verified experiences and projects strictly within 1-page A4 budget."""
    signals = _build_offer_signal_bundle(result)

    # 1. Score all experience achievements
    exp_candidates: list[tuple[int, int, int, int, dict[str, Any], dict[str, Any]]] = []
    for exp_idx, exp in enumerate(master_cv.get("experiences", [])):
        for ach_idx, ach in enumerate(exp.get("achievements", [])):
            rel, prio = _score_achievement(ach, result, signals)
            exp_candidates.append((rel, prio, -exp_idx, -ach_idx, exp, ach))
    exp_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    # 2. Score each project holistically and sort projects by offer relevance descending
    ranked_projects: list[
        tuple[int, int, int, int, dict[str, Any], list[tuple[int, int, int, dict[str, Any]]]]
    ] = []
    for proj_idx, proj in enumerate(master_cv.get("projects", [])):
        ach_scored: list[tuple[int, int, int, dict[str, Any]]] = []
        for ach_idx, ach in enumerate(proj.get("achievements", [])):
            rel, prio = _score_achievement(ach, result, signals)
            ach_scored.append((rel, prio, -ach_idx, ach))
        ach_scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        if not ach_scored:
            continue

        top_k = ach_scored[: max(1, budget.max_bullets_per_project)]
        header_blob = f"{proj.get('name', '')} {proj.get('context', '')}"
        header_rel = _score_text_against_signals(header_blob, signals)
        proj_rel = header_rel + sum(item[0] for item in top_k)
        max_bullet_rel = top_k[0][0]
        sum_prio = sum(item[1] for item in top_k)
        ranked_projects.append((proj_rel, max_bullet_rel, sum_prio, -proj_idx, proj, ach_scored))

    ranked_projects.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    selected_exp_map: dict[str, list[dict[str, Any]]] = {}
    used_bullets = 0
    used_chars = base_chars

    has_projects = bool(ranked_projects)
    min_project_slots = min(2, budget.max_bullets_per_project) if has_projects else 0
    exp_bullet_cap = (
        max(1, budget.max_total_bullets - min_project_slots)
        if has_projects and budget.max_total_bullets >= 3
        else budget.max_total_bullets
    )

    # 3. Pick highest-relevance verified experience achievements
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

    # Preserve chronological ordering for experiences (with bullets inside each ranked by relevance)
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
                    "modality": exp.get("modality", ""),
                    "period": exp.get("period", ""),
                    "bullets": bullets,
                }
            )

    # 4. Dynamically pick the best 1 (or 2 if they fit cleanly on 1 A4 page) projects in relevance order
    ordered_skills = order_skills_for_offer(master_cv.get("skills_by_category") or {}, result)
    selected_projects: list[dict[str, Any]] = []
    max_projects = max(1, int(getattr(budget, "max_projects", 2)))
    max_est_lines = float(getattr(budget, "max_estimated_lines", 66))

    for proj_rank_idx, (_, _, _, _, proj, ach_scored) in enumerate(ranked_projects):
        if len(selected_projects) >= max_projects:
            break
        if used_bullets >= budget.max_total_bullets:
            break

        proj_id = str(proj.get("id") or proj.get("name"))
        chosen_bullets: list[dict[str, Any]] = []
        proj_chars_added = 0

        for rel, prio, _, ach in ach_scored:
            if len(chosen_bullets) >= budget.max_bullets_per_project:
                break
            if used_bullets + len(chosen_bullets) >= budget.max_total_bullets:
                break
            text = str(ach.get("text", "")).strip()
            if not text:
                continue
            if used_chars + proj_chars_added + len(text) > budget.max_total_chars:
                continue

            candidate_bullet = {
                "id": ach.get("id", ""),
                "text": text,
                "tags": list(ach.get("tags", [])),
                "relevance": rel,
                "priority": prio,
            }
            candidate_proj = {
                "id": proj_id,
                "name": proj.get("name", ""),
                "context": proj.get("context", ""),
                "period": proj.get("period", ""),
                "link": proj.get("link", ""),
                "url": proj.get("url", ""),
                "label": proj.get("label", ""),
                "bullets": [*chosen_bullets, candidate_bullet],
            }
            projected_lines = estimate_cv_lines(
                master_cv,
                headline=headline,
                summary=summary,
                selected_experiences=selected_experiences,
                selected_projects=[*selected_projects, candidate_proj],
                ordered_skills=ordered_skills,
            )
            # Always allow at least 1 bullet of the #1 project if chars allow; enforce strict A4 line cap afterwards
            if (proj_rank_idx > 0 or chosen_bullets) and projected_lines > max_est_lines:
                break

            chosen_bullets.append(candidate_bullet)
            proj_chars_added += len(text)

        if chosen_bullets:
            selected_projects.append(
                {
                    "id": proj_id,
                    "name": proj.get("name", ""),
                    "context": proj.get("context", ""),
                    "period": proj.get("period", ""),
                    "link": proj.get("link", ""),
                    "url": proj.get("url", ""),
                    "label": proj.get("label", ""),
                    "bullets": chosen_bullets,
                }
            )
            used_bullets += len(chosen_bullets)
            used_chars += proj_chars_added

    return selected_experiences, selected_projects, used_bullets, used_chars


# ---------------------------------------------------------------------------
# English-Only Normalization & ATS Filenames
# ---------------------------------------------------------------------------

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

_ES_TO_EN_METADATA_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bactualidad\b", re.IGNORECASE), "Present"),
    (re.compile(r"\bpresente\b", re.IGNORECASE), "Present"),
    (re.compile(r"\benero\b", re.IGNORECASE), "January"),
    (re.compile(r"\bfebrero\b", re.IGNORECASE), "February"),
    (re.compile(r"\bmarzo\b", re.IGNORECASE), "March"),
    (re.compile(r"\babril\b", re.IGNORECASE), "April"),
    (re.compile(r"\bmayo\b", re.IGNORECASE), "May"),
    (re.compile(r"\bjunio\b", re.IGNORECASE), "June"),
    (re.compile(r"\bjulio\b", re.IGNORECASE), "July"),
    (re.compile(r"\bagosto\b", re.IGNORECASE), "August"),
    (re.compile(r"\bseptiembre\b", re.IGNORECASE), "September"),
    (re.compile(r"\boctubre\b", re.IGNORECASE), "October"),
    (re.compile(r"\bnoviembre\b", re.IGNORECASE), "November"),
    (re.compile(r"\bdiciembre\b", re.IGNORECASE), "December"),
    (re.compile(r"\bene\b", re.IGNORECASE), "Jan"),
    (re.compile(r"\babr\b", re.IGNORECASE), "Apr"),
    (re.compile(r"\bago\b", re.IGNORECASE), "Aug"),
    (re.compile(r"\bdic\b", re.IGNORECASE), "Dec"),
    (re.compile(r"\bh[ií]brid[oa]\b", re.IGNORECASE), "Hybrid"),
    (re.compile(r"\bremot[eo]\b", re.IGNORECASE), "Remote"),
    (re.compile(r"\bteletrabajo\b", re.IGNORECASE), "Remote"),
    (re.compile(r"\bpresencial\b", re.IGNORECASE), "On-site"),
    (re.compile(r"\bespa[nñ]a\b", re.IGNORECASE), "Spain"),
)


def _normalize_english_metadata(text: str) -> str:
    """Enforce English-only dates, locations, and work-modality tokens in CV metadata."""
    out = str(text or "").strip()
    if not out:
        return ""
    for pattern, repl in _ES_TO_EN_METADATA_REPLACEMENTS:
        out = pattern.sub(repl, out)
    return out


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
        return [_CV_LABELS[DEFAULT_CV_LANGUAGE]["default_candidate"]]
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
    """Resolve clean CV filename stem and HTML path (outputs/cv/html/<stem>.html), idempotent per offer_id."""
    base_stem, title_words = build_clean_cv_stem(
        master_cv,
        company=result.offer.company,
        title=result.offer.title,
        title_word_count=2,
        language=language,
    )
    if output_dir is None:
        return base_stem, None

    html_dir = output_dir / "html"
    target_offer_id = result.offer.offer_id
    candidates: list[str] = [base_stem]
    if len(title_words) >= 3:
        third_stem = f"{base_stem}_{title_words[2]}"
        if third_stem not in candidates:
            candidates.append(third_stem)

    def _matches_or_free(stem: str) -> Path | None:
        candidate_path = html_dir / f"{stem}.html"
        if candidate_path.exists():
            existing_oid = _read_existing_cv_offer_id(candidate_path)
            return candidate_path if existing_oid == target_offer_id else None
        legacy_path = output_dir / f"{stem}.html"
        if legacy_path.exists():
            legacy_oid = _read_existing_cv_offer_id(legacy_path)
            if legacy_oid is not None and legacy_oid != target_offer_id:
                return None
        return candidate_path

    for stem in candidates:
        resolved = _matches_or_free(stem)
        if resolved is not None:
            return stem, resolved

    counter = 2
    while True:
        numbered_stem = f"{base_stem}_{counter}"
        resolved = _matches_or_free(numbered_stem)
        if resolved is not None:
            return numbered_stem, resolved
        counter += 1


_CV_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "lang": "en",
        "default_candidate": "Candidate",
        "summary": "Professional Summary",
        "experience": "Professional Experience",
        "projects": "Featured Projects",
        "skills": "Technical & Business Skills",
        "education": "Education",
        "certs_and_langs": "Certifications & Languages",
        "certifications": "Certifications",
        "languages": "Languages",
    },
}


def _resolve_language(master_cv: dict[str, Any], language: str | None = None) -> str:
    """Enforce English-only CV generation across all offers and templates."""
    _ = (master_cv, language)
    return DEFAULT_CV_LANGUAGE


_MODALITY_PAREN_RE = re.compile(r"^(?P<loc>.*?)\s*\(\s*(?P<mod>[^()]+?)\s*\)\s*$")
_KNOWN_MODALITY_RE = re.compile(
    r"^(?:100%\s*)?(?:"
    r"h[ií]brid[oa]|hybrid|"
    r"remot[eo]|remote|full\s+remote|teletrabajo|"
    r"presencial|semi[\s-]?presencial|"
    r"on[\s-]?site|in[\s-]?person"
    r")$",
    re.IGNORECASE,
)

_LEAD_LABEL_RE = re.compile(r"^(?P<lead>[^:.\n]{2,64}):\s+(?P<body>.+)$")
_FORBIDDEN_META_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Topic\s+Lead|Topic|Label|Prefix|Category|Theme|Focus\s+Area|Focus)\s*:",
    re.IGNORECASE,
)
_LEADING_META_LABEL_RE = re.compile(
    r"^(?:Topic\s+Lead|Topic|Label|Prefix|Category|Theme|Focus\s+Area|Focus)\s*:\s*",
    re.IGNORECASE,
)
_URL_LIKE_RE = re.compile(
    r"^(?:https?://|www\.|(?:github|gitlab|linkedin|bitbucket)\.com/|[\w.-]+\.(?:com|io|dev|org|net)/)",
    re.IGNORECASE,
)


def _join_pipe(parts: Iterable[str]) -> str:
    """Join non-empty inline HTML fragments with a literal DOM ' | ' text separator."""
    cleaned = [part for part in parts if part]
    return ' <span class="sep">|</span> '.join(cleaned)


def _split_location_and_modality(raw_location: str, raw_modality: str = "") -> tuple[str, str]:
    """Separate trailing parenthetical work modality (e.g. 'Madrid (Hybrid)') into clean English fields."""
    loc = str(raw_location or "").strip()
    mod = str(raw_modality or "").strip()
    if loc:
        match = _MODALITY_PAREN_RE.match(loc)
        if match:
            candidate_mod = match.group("mod").strip()
            if _KNOWN_MODALITY_RE.match(candidate_mod):
                loc = match.group("loc").strip()
                if not mod:
                    mod = candidate_mod
    return _normalize_english_metadata(loc), _normalize_english_metadata(mod)


def _is_url_like(value: str) -> bool:
    return bool(_URL_LIKE_RE.match(str(value or "").strip()))


def _normalize_external_href(raw_url: str) -> str:
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return ""
    if re.match(r"^https?://", cleaned, re.IGNORECASE):
        return cleaned
    return f"https://{cleaned.lstrip('/')}"


def _clean_url_label(raw_url: str) -> str:
    cleaned = str(raw_url or "").strip()
    cleaned = re.sub(r"^https?://", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^www\.", "", cleaned, flags=re.IGNORECASE)
    return cleaned.rstrip("/")


def _render_clickable_link(raw_url: str, *, css_class: str = "") -> str:
    href = _normalize_external_href(raw_url)
    label = _clean_url_label(raw_url)
    if not href or not label:
        return ""
    cls_attr = f' class="{escape(css_class)}"' if css_class else ""
    return f'<a{cls_attr} href="{escape(href)}">{escape(label)}</a>'


def _sanitize_labeled_text_for_render(text: str) -> str:
    """Defense-in-depth sanitizer preventing literal meta-labels or duplicated prefixes from rendering."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return ""
    while True:
        stripped = _LEADING_META_LABEL_RE.sub("", clean, count=1).strip()
        if stripped == clean or not stripped:
            break
        clean = stripped
    while True:
        match = _LEAD_LABEL_RE.match(clean)
        if not match:
            break
        lead = match.group("lead").strip()
        body = match.group("body").strip()
        nested = _LEAD_LABEL_RE.match(body)
        if not nested:
            break
        nested_lead = nested.group("lead").strip()
        nested_body = nested.group("body").strip()
        if re.sub(r"\s+", " ", lead).lower() == re.sub(r"\s+", " ", nested_lead).lower():
            clean = f"{lead}: {nested_body}"
        else:
            # Drop the outer duplicated/spurious prefix so two prefixes never render back-to-back
            clean = f"{nested_lead}: {nested_body}"
    return clean


def _is_safe_bullet_override(candidate_text: str, original_text: str) -> bool:
    """Reject bullet overrides with literal meta-labels, double prefixes, or altered verified prefixes."""
    if _FORBIDDEN_META_LABEL_RE.search(candidate_text):
        return False
    orig_match = _LEAD_LABEL_RE.match(original_text)
    cand_match = _LEAD_LABEL_RE.match(candidate_text)
    if orig_match:
        if not cand_match:
            return False
        orig_lead = re.sub(r"\s+", " ", orig_match.group("lead").strip()).lower()
        cand_lead = re.sub(r"\s+", " ", cand_match.group("lead").strip()).lower()
        if cand_lead != orig_lead:
            return False
        orig_body_has_prefix = _LEAD_LABEL_RE.match(orig_match.group("body").strip()) is not None
        if not orig_body_has_prefix and _LEAD_LABEL_RE.match(cand_match.group("body").strip()):
            return False
    elif cand_match and _LEAD_LABEL_RE.match(cand_match.group("body").strip()):
        return False
    return True


def _format_labeled_html(text: str) -> str:
    """Format '<Prefix>: <description>' with clean <strong> lead-in while preserving ATS plain text."""
    clean = _sanitize_labeled_text_for_render(text)
    match = _LEAD_LABEL_RE.match(clean)
    if match:
        lead = match.group("lead").strip()
        body = match.group("body").strip()
        return f"<strong>{escape(lead)}:</strong> {escape(body)}"
    return escape(clean)


def render_ats_html(
    master_cv: dict[str, Any],
    *,
    offer_id: str,
    headline: str,
    summary: str,
    selected_experiences: list[dict[str, Any]],
    selected_projects: list[dict[str, Any]],
    ordered_skills: list[tuple[str, list[str]]] | None = None,
    language: str | None = None,
    document_title: str | None = None,
) -> str:
    """Render an English-only, neutral dark-gray, single-column ATS 1-page A4 HTML resume."""
    lang_code = _resolve_language(master_cv, language=language)
    labels = _CV_LABELS[lang_code]

    skills_pairs: list[tuple[str, list[str]]] = (
        ordered_skills
        if ordered_skills is not None
        else [
            (str(cat), [str(i) for i in (items or []) if str(i).strip()])
            for cat, items in (master_cv.get("skills_by_category") or {}).items()
            if str(cat).strip()
        ]
    )

    estimated_lines = estimate_cv_lines(
        master_cv,
        headline=headline,
        summary=summary,
        selected_experiences=selected_experiences,
        selected_projects=selected_projects,
        ordered_skills=skills_pairs,
    )
    style = _select_density_style(estimated_lines)

    cand = master_cv.get("candidate", {}) or {}
    raw_full_name = str(cand.get("full_name") or "").strip() or labels["default_candidate"]
    full_name = escape(raw_full_name)

    contact_fragments: list[str] = []
    loc_val = _normalize_english_metadata(str(cand.get("location") or "").strip())
    phone_val = str(cand.get("phone") or "").strip()
    email_val = str(cand.get("email") or "").strip()
    linkedin_val = str(cand.get("linkedin") or "").strip()
    github_val = str(cand.get("github") or "").strip()

    if loc_val:
        contact_fragments.append(escape(loc_val))
    if phone_val:
        contact_fragments.append(escape(phone_val))
    if email_val:
        contact_fragments.append(
            f'<a href="mailto:{escape(email_val)}">{escape(email_val)}</a>'
        )
    if linkedin_val:
        contact_fragments.append(_render_clickable_link(linkedin_val))
    if github_val:
        contact_fragments.append(_render_clickable_link(github_val))

    contact_line = _join_pipe(contact_fragments)

    header_lines = [f"      <h1>{full_name}</h1>"]
    clean_headline = str(headline or "").strip()
    if clean_headline:
        header_lines.append(f'      <div class="headline">{escape(clean_headline)}</div>')
    if contact_line:
        header_lines.append(f'      <div class="contact">{contact_line}</div>')

    exp_blocks: list[str] = []
    for exp in selected_experiences:
        role = str(exp.get("role", "")).strip()
        company = str(exp.get("company", "")).strip()
        period = _normalize_english_metadata(str(exp.get("period", "")).strip())
        loc, modality = _split_location_and_modality(
            str(exp.get("location", "")),
            str(exp.get("modality", "")),
        )

        title_parts: list[str] = []
        if role:
            title_parts.append(f"<strong>{escape(role)}</strong>")
        if company:
            title_parts.append(f'<span class="entry-org">{escape(company)}</span>')

        meta_parts: list[str] = []
        if period:
            meta_parts.append(f'<span class="period">{escape(period)}</span>')
        if loc:
            meta_parts.append(f'<span class="entry-location">{escape(loc)}</span>')
        if modality:
            meta_parts.append(f'<span class="entry-modality">{escape(modality)}</span>')

        bullets_html = "\n".join(
            f"          <li>{_format_labeled_html(b['text'])}</li>" for b in exp["bullets"]
        )
        entry_lines: list[str] = []
        if title_parts:
            entry_lines.append(f'        <div class="entry-title">{_join_pipe(title_parts)}</div>')
        if meta_parts:
            entry_lines.append(f'        <div class="entry-meta">{_join_pipe(meta_parts)}</div>')
        entry_lines.append(f"        <ul>\n{bullets_html}\n        </ul>")

        exp_blocks.append(
            '      <article class="entry">\n'
            + "\n".join(entry_lines)
            + "\n      </article>"
        )

    proj_blocks: list[str] = []
    for proj in selected_projects:
        name = str(proj.get("name", "")).strip()
        raw_url = str(proj.get("url") or "").strip()
        raw_link = str(proj.get("link") or "").strip()
        raw_label = str(proj.get("label") or "").strip()
        period = _normalize_english_metadata(str(proj.get("period", "")).strip())
        context = str(proj.get("context", "")).strip()

        clickable_url = raw_url or (raw_link if _is_url_like(raw_link) else "")
        inline_label = ""
        if not clickable_url and (raw_link or raw_label):
            inline_label = raw_link or raw_label

        title_parts = []
        if name:
            title_parts.append(f"<strong>{escape(name)}</strong>")
        if inline_label:
            title_parts.append(f'<span class="entry-link">{escape(inline_label)}</span>')
        if period:
            title_parts.append(f'<span class="period">{escape(period)}</span>')

        meta_parts = []
        if context:
            meta_parts.append(escape(context))
        if clickable_url:
            meta_parts.append(_render_clickable_link(clickable_url, css_class="entry-link"))

        bullets_html = "\n".join(
            f"          <li>{_format_labeled_html(b['text'])}</li>" for b in proj["bullets"]
        )
        entry_lines = []
        if title_parts:
            entry_lines.append(f'        <div class="entry-title">{_join_pipe(title_parts)}</div>')
        if meta_parts:
            entry_lines.append(f'        <div class="entry-meta">{_join_pipe(meta_parts)}</div>')
        entry_lines.append(f"        <ul>\n{bullets_html}\n        </ul>")

        proj_blocks.append(
            '      <article class="entry">\n'
            + "\n".join(entry_lines)
            + "\n      </article>"
        )

    skills_items: list[str] = []
    for category, items in skills_pairs:
        joined = ", ".join(escape(str(i)) for i in items)
        skills_items.append(
            f"        <li><strong>{escape(str(category))}:</strong> {joined}</li>"
        )

    edu_blocks: list[str] = []
    for edu in master_cv.get("education", []):
        institution = str(edu.get("institution", "")).strip()
        degree = str(edu.get("degree", "")).strip()
        period = _normalize_english_metadata(str(edu.get("period", "")).strip())
        loc, modality = _split_location_and_modality(
            str(edu.get("location", "")),
            str(edu.get("modality", "")),
        )
        details = str(edu.get("details", "")).strip()

        title_parts = []
        if institution:
            title_parts.append(f"<strong>{escape(institution)}</strong>")
        if degree:
            title_parts.append(f'<span class="entry-degree">{escape(degree)}</span>')

        meta_parts = []
        if period:
            meta_parts.append(f'<span class="period">{escape(period)}</span>')
        if loc:
            meta_parts.append(f'<span class="entry-location">{escape(loc)}</span>')
        if modality:
            meta_parts.append(f'<span class="entry-modality">{escape(modality)}</span>')

        entry_lines = []
        if title_parts:
            entry_lines.append(f'        <div class="entry-title">{_join_pipe(title_parts)}</div>')
        if meta_parts:
            entry_lines.append(f'        <div class="entry-meta">{_join_pipe(meta_parts)}</div>')
        if details:
            entry_lines.append(f'        <div class="edu-details">{_format_labeled_html(details)}</div>')

        edu_blocks.append(
            '      <article class="entry">\n'
            + "\n".join(entry_lines)
            + "\n      </article>"
        )

    certs = [escape(str(c).strip()) for c in master_cv.get("certifications", []) if str(c).strip()]
    langs = [escape(str(l).strip()) for l in master_cv.get("languages", []) if str(l).strip()]

    certs_section = ""
    if certs or langs:
        extras: list[str] = []
        if certs and langs:
            certs_heading = labels["certs_and_langs"]
            extras.append(
                f"        <li><strong>{labels['certifications']}:</strong> {_join_pipe(certs)}</li>"
            )
            extras.append(
                f"        <li><strong>{labels['languages']}:</strong> {_join_pipe(langs)}</li>"
            )
        elif certs:
            certs_heading = labels["certifications"]
            extras.append(f"        <li>{_join_pipe(certs)}</li>")
        else:
            certs_heading = labels["languages"]
            extras.append(f"        <li>{_join_pipe(langs)}</li>")
        certs_section = f"""    <section>
      <h2>{escape(certs_heading)}</h2>
      <ul class="compact-list">
{chr(10).join(extras)}
      </ul>
    </section>"""

    projects_section = ""
    if proj_blocks:
        projects_section = f"""    <section>
      <h2>{escape(labels["projects"])}</h2>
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
  <meta name="career-ops-density" content="{style.name}">
  <title>{title_text}</title>
  <style>
    @page {{
      size: A4;
      margin: 10mm 12mm;
    }}
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}
    body {{
      font-family: "Segoe UI", Arial, Helvetica, sans-serif;
      color: #18181b;
      background: #ffffff;
      font-size: {style.body_font_pt}pt;
      line-height: {style.line_height};
      max-width: 210mm;
      margin: 0 auto;
      padding: 10mm 12mm;
    }}
    @media print {{
      html, body {{
        width: 100%;
        padding: 0;
        margin: 0;
        max-width: none;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }}
    }}
    a,
    a:link,
    a:visited,
    a:hover,
    a:active {{
      color: inherit;
      text-decoration: none;
    }}
    header {{
      display: block;
      border-bottom: 1.5px solid #262626;
      padding-bottom: {style.header_pad_bottom_px}px;
      margin-bottom: {style.header_margin_bottom_px}px;
    }}
    h1 {{
      display: block;
      font-size: {style.h1_font_pt}pt;
      font-weight: 700;
      letter-spacing: 0.2px;
      color: #171717;
    }}
    .headline {{
      display: block;
      font-size: {style.headline_font_pt}pt;
      font-weight: 600;
      color: #3f3f46;
      margin-top: 2px;
    }}
    .contact {{
      display: block;
      font-size: {style.contact_font_pt}pt;
      color: #52525b;
      margin-top: 3px;
    }}
    section {{
      display: block;
      margin-bottom: {style.section_margin_bottom_px}px;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    h2 {{
      display: block;
      font-size: {style.h2_font_pt}pt;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: #18181b;
      border-bottom: 1px solid #d4d4d8;
      padding-bottom: 2px;
      margin-bottom: {style.h2_margin_bottom_px}px;
    }}
    .summary {{
      display: block;
      text-align: left;
      color: #27272a;
    }}
    .entry {{
      display: block;
      margin-bottom: {style.entry_margin_bottom_px}px;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .entry-title {{
      display: block;
      font-size: {style.entry_title_pt}pt;
      color: #18181b;
      line-height: 1.28;
    }}
    .entry-org,
    .entry-degree,
    .entry-link {{
      font-weight: 600;
      color: #27272a;
    }}
    .entry-meta {{
      display: block;
      font-size: {style.entry_meta_pt}pt;
      color: #52525b;
      margin-top: 1px;
      margin-bottom: 2.5px;
    }}
    .period {{
      color: #52525b;
    }}
    .sep {{
      color: #71717a;
      font-weight: 400;
    }}
    .edu-details {{
      display: block;
      font-size: {style.edu_details_pt}pt;
      color: #27272a;
      margin-top: 2px;
    }}
    ul {{
      margin-left: 16px;
      margin-top: 2px;
    }}
    li {{
      margin-bottom: {style.li_margin_bottom_px}px;
      color: #27272a;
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
{chr(10).join(header_lines)}
    </header>

    <section>
      <h2>{escape(labels["summary"])}</h2>
      <p class="summary">{escape(summary)}</p>
    </section>

    <section>
      <h2>{escape(labels["experience"])}</h2>
{chr(10).join(exp_blocks)}
    </section>

{projects_section}

    <section>
      <h2>{escape(labels["education"])}</h2>
{chr(10).join(edu_blocks)}
    </section>

    <section>
      <h2>{escape(labels["skills"])}</h2>
      <ul class="compact-list">
{chr(10).join(skills_items)}
      </ul>
    </section>

{certs_section}
  </main>
</body>
</html>
"""


def select_verified_achievements_for_offer(
    result: EvaluationResult,
    master_cv: dict[str, Any],
    *,
    budget: CVPageBudget | None = None,
    allow_discarded: bool = False,
) -> list[dict[str, Any]]:
    """Return flat list of verified achievements selected deterministically within CVPageBudget."""
    if not allow_discarded and result.recommendation == REC_DISCARD:
        return []

    active_budget = budget or CVPageBudget()
    summaries = master_cv.get("summaries", {})
    headline = adapt_deterministic_headline(master_cv, result)
    summary = str(
        summaries.get(result.primary_track)
        or summaries.get("default")
        or ""
    ).strip()
    base_chars = len(headline) + len(summary)
    selected_exps, selected_projs, _, _ = _select_verified_sections(
        master_cv,
        result,
        active_budget,
        base_chars,
        headline=headline,
        summary=summary,
    )
    selected: list[dict[str, Any]] = []
    for section in (*selected_exps, *selected_projs):
        for bullet in section.get("bullets", []):
            selected.append(dict(bullet))
    return selected


def build_tailored_cv(
    result: EvaluationResult,
    master_cv: dict[str, Any],
    *,
    budget: CVPageBudget | None = None,
    output_dir: Path | None = None,
    language: str | None = None,
    headline_override: str | None = None,
    summary_override: str | None = None,
    bullet_overrides: dict[str, str] | None = None,
    pdf_exporter: PdfExporter | None = None,
    allow_discarded: bool = False,
) -> BuiltCV | None:
    """Build an English-only 1-page ATS HTML CV strictly from verified master_cv items (and optional PDF).

    Returns None for discarded offers (recommendation == DESCARTAR) unless allow_discarded=True.
    Writes outputs/cv/html/<stem>.html (and outputs/cv/<stem>.pdf when pdf_exporter is provided)
    only when output_dir is given.
    """
    if not allow_discarded and result.recommendation == REC_DISCARD:
        return None

    active_budget = budget or CVPageBudget()
    summaries = master_cv.get("summaries", {})

    headline = adapt_deterministic_headline(master_cv, result)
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
        headline=headline,
        summary=summary,
    )

    # Apply guardrail-validated AI headline override while respecting 1-page budget
    if headline_override and headline_override.strip():
        candidate_headline = " ".join(headline_override.split()).strip()
        delta = len(candidate_headline) - len(headline)
        if (
            not _FORBIDDEN_META_LABEL_RE.search(candidate_headline)
            and len(candidate_headline) <= 130
            and total_chars + delta <= active_budget.max_total_chars
        ):
            headline = candidate_headline
            total_chars += delta

    # Apply guardrail-validated AI summary override while strictly respecting 1-page budget
    if summary_override and summary_override.strip():
        candidate_summary = " ".join(summary_override.split()).strip()
        delta = len(candidate_summary) - len(summary)
        if (
            not _FORBIDDEN_META_LABEL_RE.search(candidate_summary)
            and total_chars + delta <= active_budget.max_total_chars
        ):
            summary = candidate_summary
            total_chars += delta

    # Apply guardrail-validated AI bullet rewrites while strictly respecting 1-page budget
    if bullet_overrides:
        for section in (*selected_exps, *selected_projs):
            for bullet in section.get("bullets", []):
                bid = str(bullet.get("id") or "").strip()
                if bid and bid in bullet_overrides:
                    candidate_text = " ".join(str(bullet_overrides[bid]).split()).strip()
                    if not candidate_text:
                        continue
                    old_text = str(bullet.get("text") or "")
                    if not _is_safe_bullet_override(candidate_text, old_text):
                        continue
                    orig_match = _LEAD_LABEL_RE.match(old_text)
                    cand_match = _LEAD_LABEL_RE.match(candidate_text)
                    if orig_match and cand_match:
                        candidate_text = (
                            f"{orig_match.group('lead').strip()}: {cand_match.group('body').strip()}"
                        )
                    delta = len(candidate_text) - len(old_text)
                    if total_chars + delta <= active_budget.max_total_chars:
                        bullet["text"] = candidate_text
                        total_chars += delta

    ordered_skills = order_skills_for_offer(master_cv.get("skills_by_category") or {}, result)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "html").mkdir(parents=True, exist_ok=True)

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
        ordered_skills=ordered_skills,
        language=language,
        document_title=cv_stem,
    )

    pdf_path: Path | None = None
    pdf_warning: str | None = None
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_content, encoding="utf-8")
        if pdf_exporter is not None:
            pdf_target = (
                output_dir / f"{cv_stem}.pdf"
                if output_dir is not None
                else html_path.with_suffix(".pdf")
            )
            try:
                pdf_path = export_cv_to_pdf(
                    html_path,
                    pdf_target,
                    exporter=pdf_exporter,
                )
            except (ChromePdfExportError, OSError, FileNotFoundError, RuntimeError) as exc:
                pdf_path = None
                pdf_warning = f"PDF no generado (HTML conservado): {exc}"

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
        pdf_path=pdf_path,
        pdf_warning=pdf_warning,
    )
