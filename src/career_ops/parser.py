"""Deterministic Markdown/text offer parser and offer_id generator."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

from career_ops.models import OfferData, OfferInput

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_INLINE_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ_ ]{2,24})(?:\*\*)?\s*:\s*(.+?)\s*$"
)

_KEY_ALIASES: dict[str, str] = {
    "title": "title",
    "titulo": "title",
    "puesto": "title",
    "rol": "title",
    "role": "title",
    "company": "company",
    "empresa": "company",
    "compania": "company",
    "location": "location",
    "ubicacion": "location",
    "ciudad": "location",
    "localizacion": "location",
    "modality": "modality",
    "modalidad": "modality",
    "work_mode": "modality",
    "url": "url",
    "enlace": "url",
    "link": "url",
    "source": "source",
    "fuente": "source",
}


def normalize_text(text: str) -> str:
    """Lowercase, strip accents/diacritics, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    lowered = stripped.lower()
    return re.sub(r"\s+", " ", lowered).strip()


def slugify(text: str, max_length: int = 36) -> str:
    """Create a Windows-safe deterministic ASCII slug."""
    norm = normalize_text(text)
    slug = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")
    if not slug:
        slug = "offer"
    return slug[:max_length].rstrip("-") or "offer"


_ENTITY_CORPORATE_SUFFIX_RE = re.compile(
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

_ENTITY_TITLE_GENDER_TAG_RE = re.compile(
    r"\(\s*(?:[hmfwnxd]\s*[/\\\-]\s*){1,3}[hmfwnxd]\s*\)",
    re.IGNORECASE,
)


def normalize_company_name(company: str) -> str:
    """Normalize a company name for cross-source entity resolution (strips accents, suffixes, punctuation)."""
    text = normalize_text(company or "")
    while text:
        match = _ENTITY_CORPORATE_SUFFIX_RE.search(text)
        if not match:
            break
        candidate = text[: match.start()].strip(" ,.-")
        if not candidate:
            break
        text = candidate
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def normalize_title_for_dedup(title: str) -> str:
    """Normalize a job title for cross-source deduplication without dropping distinguishing role words."""
    text = normalize_text(title or "")
    text = _ENTITY_TITLE_GENDER_TAG_RE.sub(" ", text)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def canonical_entity_key(company: str, title: str) -> tuple[str, str] | None:
    """Return canonical (normalized_company, normalized_title) key for cross-source deduplication."""
    norm_company = normalize_company_name(company)
    norm_title = normalize_title_for_dedup(title)
    if not norm_company or not norm_title:
        return None
    return (norm_company, norm_title)


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        line_stripped = line.strip()
        if not line_stripped or line_stripped.startswith("#") or ":" not in line_stripped:
            continue
        key, val = line_stripped.split(":", 1)
        canonical = _KEY_ALIASES.get(normalize_text(key), normalize_text(key))
        cleaned_val = val.strip().strip('"').strip("'")
        if cleaned_val:
            meta[canonical] = cleaned_val

    body = raw_text[match.end():]
    return meta, body


def _parse_inline_fields(body: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in body.splitlines():
        match = _INLINE_LINE_RE.match(line)
        if not match:
            continue
        raw_key = normalize_text(match.group(1))
        canonical = _KEY_ALIASES.get(raw_key)
        if not canonical:
            continue
        value = match.group(2).strip().strip("*").strip()
        if canonical not in found and value:
            found[canonical] = value
    return found


def _extract_heading_title_company(body: str) -> tuple[str, str]:
    match = _HEADING_RE.search(body)
    if not match:
        return "", ""
    heading = match.group(1).strip()
    for sep in (" — ", " – ", " - ", " | ", " @ ", " en "):
        if sep in heading:
            left, right = heading.split(sep, 1)
            return left.strip(), right.strip()
    return heading, ""


def compute_offer_id(
    *,
    company: str,
    title: str,
    location: str,
    normalized_text: str,
    source_name: str = "offer",
) -> str:
    """Compute a deterministic, filesystem-safe offer_id."""
    norm_company = normalize_text(company)
    norm_title = normalize_text(title)
    norm_location = normalize_text(location)

    if norm_company or norm_title:
        canonical = f"{norm_company}|{norm_title}|{norm_location}"
        slug_base = f"{norm_company}-{norm_title}".strip("-")
    else:
        canonical = normalized_text
        slug_base = source_name

    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]
    slug = slugify(slug_base, max_length=36)
    return f"{slug}-{digest}"


def parse_offer(offer_input: OfferInput) -> OfferData:
    """Parse raw Markdown or plain-text job offer into structured OfferData."""
    raw_text = offer_input.raw_text
    frontmatter, body = _parse_frontmatter(raw_text)
    inline_fields = _parse_inline_fields(body)
    heading_title, heading_company = _extract_heading_title_company(body)

    merged: dict[str, str] = {}
    merged.update(inline_fields)
    merged.update(frontmatter)
    for key, val in offer_input.metadata_overrides.items():
        canonical = _KEY_ALIASES.get(normalize_text(key), normalize_text(key))
        if val:
            merged[canonical] = str(val).strip()

    title = merged.get("title") or heading_title
    company = merged.get("company") or heading_company
    location = merged.get("location", "")
    modality = merged.get("modality", "")
    url = merged.get("url", "")
    source = merged.get("source") or offer_input.source_name

    normalized_text = normalize_text(raw_text)
    offer_id = compute_offer_id(
        company=company,
        title=title,
        location=location,
        normalized_text=normalized_text,
        source_name=offer_input.source_name,
    )

    return OfferData(
        offer_id=offer_id,
        title=title,
        company=company,
        location=location,
        modality=modality,
        url=url,
        source=source,
        raw_text=raw_text,
        normalized_text=normalized_text,
        metadata=merged,
    )


def parse_offer_file(path: Path) -> OfferData:
    """Read and parse a Markdown offer file from disk."""
    raw_text = path.read_text(encoding="utf-8")
    return parse_offer(OfferInput(raw_text=raw_text, source_name=path.name))
