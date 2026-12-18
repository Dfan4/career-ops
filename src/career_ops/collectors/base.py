"""Base Adapter interface and normalization utilities for offer collectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
import re
from typing import Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from career_ops.models import CollectedOffer, CollectorBatchResult, CollectorsConfig
from career_ops.parser import normalize_text

_TRACKING_QUERY_PREFIXES: tuple[str, ...] = ("utm_",)
_TRACKING_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "trk",
        "trkinfo",
        "trackingid",
        "ref",
        "refid",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "li_fat_id",
        "ebp",
        "recommendedflavor",
        "from",
        "vjs",
        "advn",
        "tk",
    }
)

# Canonical geographic allowlist & blocklist constants shared across collectors and scorer.
MADRID_LOCATION_TERMS: tuple[str, ...] = (
    "madrid",
    "comunidad de madrid",
    "pozuelo",
    "pozuelo de alarcon",
    "boadilla",
    "boadilla del monte",
    "alcobendas",
    "las rozas",
    "las rozas de madrid",
    "tres cantos",
    "getafe",
    "majadahonda",
    "leganes",
    "alcorcon",
    "mostoles",
    "fuenlabrada",
    "alcala de henares",
    "torrejon de ardoz",
    "coslada",
    "san sebastian de los reyes",
    "rivas",
    "rivas vaciamadrid",
    "villaviciosa de odon",
    "pinto",
    "valdemoro",
    "collado villalba",
    "arganda del rey",
    "parla",
    "colmenar viejo",
    "san fernando de henares",
    "aravaca",
)

SPAIN_REMOTE_GEO_TERMS: tuple[str, ...] = (
    "spain",
    "espana",
    "emea-spain",
    "emea spain",
)

REMOTE_MODALITY_TERMS: tuple[str, ...] = (
    "100% remoto",
    "full remote",
    "fully remote",
    "teletrabajo 100%",
    "teletrabajo total",
    "remoto",
    "remote",
    "teletrabajo",
    "work from home",
    "wfh",
)

NON_REMOTE_MODALITY_TERMS: tuple[str, ...] = (
    "hibrido",
    "hibrida",
    "hybrid",
    "presencial",
    "onsite",
    "on-site",
    "on site",
)

NON_MADRID_GEO_TERMS: tuple[str, ...] = (
    # Spanish cities & regions outside Comunidad de Madrid
    "barcelona",
    "valencia",
    "sevilla",
    "seville",
    "bilbao",
    "malaga",
    "zaragoza",
    "alicante",
    "murcia",
    "palma de mallorca",
    "mallorca",
    "a coruna",
    "coruna",
    "vigo",
    "valladolid",
    "granada",
    "oviedo",
    "gijon",
    "pamplona",
    "santander",
    "san sebastian",
    "donostia",
    "tarragona",
    "girona",
    "cordoba",
    "cadiz",
    "tenerife",
    "las palmas",
    "salamanca",
    "burgos",
    "toledo",
    "segovia",
    "guadalajara",
    "castellon",
    "cataluna",
    "catalonia",
    "pais vasco",
    "basque country",
    "andalucia",
    "galicia",
    "asturias",
    "cantabria",
    "navarra",
    "aragon",
    "canarias",
    "baleares",
    # Europe
    "berlin",
    "munich",
    "munchen",
    "frankfurt",
    "hamburg",
    "cologne",
    "koln",
    "dusseldorf",
    "stuttgart",
    "germany",
    "alemania",
    "deutschland",
    "amsterdam",
    "rotterdam",
    "utrecht",
    "eindhoven",
    "netherlands",
    "paises bajos",
    "holanda",
    "holland",
    "london",
    "londres",
    "manchester",
    "edinburgh",
    "birmingham",
    "bristol",
    "united kingdom",
    "reino unido",
    "england",
    "scotland",
    "dublin",
    "cork",
    "ireland",
    "irlanda",
    "paris",
    "lyon",
    "marseille",
    "toulouse",
    "bordeaux",
    "france",
    "francia",
    "zurich",
    "geneva",
    "ginebra",
    "basel",
    "switzerland",
    "suiza",
    "lisboa",
    "lisbon",
    "porto",
    "oporto",
    "portugal",
    "milan",
    "milano",
    "rome",
    "roma",
    "turin",
    "italy",
    "italia",
    "brussels",
    "bruselas",
    "antwerp",
    "belgium",
    "belgica",
    "luxembourg",
    "luxemburgo",
    "vienna",
    "viena",
    "austria",
    "warsaw",
    "varsovia",
    "krakow",
    "cracovia",
    "wroclaw",
    "gdansk",
    "poland",
    "polonia",
    "prague",
    "praga",
    "czechia",
    "czech republic",
    "budapest",
    "hungary",
    "bucharest",
    "romania",
    "sofia",
    "bulgaria",
    "athens",
    "greece",
    "stockholm",
    "estocolmo",
    "sweden",
    "suecia",
    "oslo",
    "norway",
    "noruega",
    "copenhagen",
    "copenhague",
    "denmark",
    "dinamarca",
    "helsinki",
    "finland",
    "finlandia",
    "tallinn",
    "estonia",
    "belgrade",
    "zagreb",
    "bratislava",
    "ljubljana",
    # Americas
    "sao paulo",
    "rio de janeiro",
    "belo horizonte",
    "curitiba",
    "brasilia",
    "brazil",
    "brasil",
    "mexico city",
    "ciudad de mexico",
    "cdmx",
    "monterrey",
    "mexico",
    "bogota",
    "medellin",
    "colombia",
    "buenos aires",
    "argentina",
    "santiago",
    "chile",
    "lima",
    "peru",
    "montevideo",
    "uruguay",
    "new york",
    "san francisco",
    "chicago",
    "austin",
    "seattle",
    "boston",
    "los angeles",
    "miami",
    "atlanta",
    "dallas",
    "denver",
    "washington",
    "california",
    "texas",
    "united states",
    "estados unidos",
    "toronto",
    "vancouver",
    "montreal",
    "canada",
    # APAC & MEA
    "singapore",
    "singapur",
    "tokyo",
    "tokio",
    "japan",
    "japon",
    "sydney",
    "melbourne",
    "australia",
    "bangalore",
    "bengaluru",
    "mumbai",
    "delhi",
    "hyderabad",
    "pune",
    "india",
    "shanghai",
    "beijing",
    "hong kong",
    "china",
    "seoul",
    "korea",
    "dubai",
    "abu dhabi",
    "riyadh",
    "tel aviv",
    "israel",
    "cairo",
    "johannesburg",
    "cape town",
    "south africa",
    "istanbul",
    "turkey",
    "turquia",
    "manila",
    "philippines",
    "jakarta",
    "indonesia",
    "kuala lumpur",
    "malaysia",
    "bangkok",
    "thailand",
    "taipei",
    "taiwan",
    "auckland",
    "new zealand",
)

# Short country codes safe to match in concise location metadata fields (never in long prose).
NON_MADRID_SHORT_LOCATION_CODES: tuple[str, ...] = (
    "us",
    "usa",
    "u.s.",
    "u.s.a.",
    "uk",
    "u.k.",
    "uae",
)

_GENERIC_LOCATION_CONFIG_TOKENS: frozenset[str] = frozenset(
    {
        "spain",
        "espana",
        "emea",
        "emea-spain",
        "emea spain",
        "remote",
        "remoto",
        "teletrabajo",
    }
)


def render_offer_markdown(offer: CollectedOffer) -> str:
    """Serialize any CollectedOffer into the YAML-frontmatter .md format expected by data/inbox/."""
    return offer.to_markdown()


def normalize_url(url: str) -> str:
    """Return a canonical URL for deduplication, stripping tracking parameters and fragments."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw.lower()

    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    if not netloc and parts.path:
        # Handle bare URLs without scheme if any
        return raw.lower().rstrip("/")

    if (scheme == "http" and netloc.endswith(":80")) or (
        scheme == "https" and netloc.endswith(":443")
    ):
        netloc = netloc.rsplit(":", 1)[0]

    path = re.sub(r"/{2,}", "/", parts.path or "").rstrip("/")

    kept_params: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=False):
        lower_key = key.strip().lower()
        if not lower_key:
            continue
        if lower_key in _TRACKING_QUERY_KEYS or any(
            lower_key.startswith(prefix) for prefix in _TRACKING_QUERY_PREFIXES
        ):
            continue
        kept_params.append((lower_key, value.strip()))
    kept_params.sort()
    query = urlencode(kept_params)

    return urlunsplit((scheme, netloc, path, query, ""))


def contains_boundary_keyword(text: str, keywords: Sequence[str]) -> bool:
    """Match any keyword against normalized text using alphanumeric word boundaries."""
    norm_text = normalize_text(text)
    if not norm_text:
        return False
    for kw in keywords:
        norm_kw = normalize_text(kw)
        if not norm_kw:
            continue
        escaped = re.escape(norm_kw).replace(r"\ ", r"\s+")
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        if re.search(pattern, norm_text) is not None:
            return True
    return False


def is_ignored_company(company: str, ignore_companies: Sequence[str]) -> bool:
    """Case- and accent-insensitive partial match to drop excluded companies at ingestion."""
    norm_company = normalize_text(company)
    if not norm_company:
        return False
    for pattern in ignore_companies:
        norm_pattern = normalize_text(pattern)
        if norm_pattern and norm_pattern in norm_company:
            return True
    return False


def strip_madrid_overlap_terms(norm_text: str) -> str:
    """Remove Madrid municipality names that contain a non-Madrid city substring (e.g. San Sebastián de los Reyes)."""
    return re.sub(
        r"(?<![a-z0-9])san\s+sebastian\s+de\s+los\s+reyes(?![a-z0-9])",
        " ",
        norm_text,
    )


def find_non_madrid_locations(
    text: str,
    *,
    include_short_codes: bool = False,
) -> list[str]:
    """Return any non-Madrid cities or non-Spain countries found in text."""
    norm = strip_madrid_overlap_terms(normalize_text(text or ""))
    if not norm:
        return []
    terms: tuple[str, ...] = (
        NON_MADRID_GEO_TERMS + NON_MADRID_SHORT_LOCATION_CODES
        if include_short_codes
        else NON_MADRID_GEO_TERMS
    )
    hits: list[str] = []
    for term in terms:
        if contains_boundary_keyword(norm, (term,)):
            hits.append(term)
    return hits


def matches_location(
    location: str,
    location_keywords: Sequence[str],
    *,
    fallback_text: str = "",
) -> bool:
    """Strict geographic allowlist for Madrid / Comunidad de Madrid or explicit Remote Spain.

    A posting is accepted ONLY if:
    1. Its `location` field explicitly names Madrid / Comunidad de Madrid (or a Madrid municipality), OR
    2. Its `location` field names Spain / España / EMEA-Spain (without any non-Madrid city or foreign
       country) AND indicates full remote (in `location` or `fallback_text`, not hybrid/onsite).

    Remote or hybrid roles tied to any other city/country (Berlin, Amsterdam, São Paulo, London, US,
    Barcelona, etc.), or bare 'Remote' / 'EMEA' without Spain, are always rejected.
    """
    if not location_keywords:
        return True

    norm_loc = normalize_text(location or "")
    if not norm_loc:
        return False
    norm_fallback = normalize_text(fallback_text or "")

    norm_cfg_keywords = tuple(
        normalize_text(k) for k in location_keywords if normalize_text(k)
    )
    extra_city_keywords = tuple(
        k for k in norm_cfg_keywords if k not in _GENERIC_LOCATION_CONFIG_TOKENS
    )

    # 1. Explicit Madrid / Comunidad de Madrid / Madrid municipalities in `location`
    madrid_terms = (
        MADRID_LOCATION_TERMS + extra_city_keywords
        if any(k in MADRID_LOCATION_TERMS for k in norm_cfg_keywords)
        else extra_city_keywords
    )
    if madrid_terms and contains_boundary_keyword(norm_loc, madrid_terms):
        return True

    # 2. Reject any location tied to another city or foreign country (even if remote/hybrid)
    if find_non_madrid_locations(norm_loc, include_short_codes=True):
        return False

    # 3. Allow ONLY explicit remote valid in Spain / España / EMEA-Spain
    allows_remote_spain = any(
        k in ("spain", "espana", "emea-spain", "emea spain", "remote", "remoto")
        for k in norm_cfg_keywords
    )
    if not allows_remote_spain:
        return False

    has_spain_in_loc = contains_boundary_keyword(norm_loc, SPAIN_REMOTE_GEO_TERMS)
    if not has_spain_in_loc:
        return False

    loc_is_hybrid_or_onsite = contains_boundary_keyword(
        norm_loc, NON_REMOTE_MODALITY_TERMS
    )
    fallback_is_hybrid_or_onsite = contains_boundary_keyword(
        norm_fallback, NON_REMOTE_MODALITY_TERMS
    )
    if loc_is_hybrid_or_onsite or fallback_is_hybrid_or_onsite:
        return False

    has_remote_signal = contains_boundary_keyword(
        norm_loc, REMOTE_MODALITY_TERMS
    ) or contains_boundary_keyword(norm_fallback, REMOTE_MODALITY_TERMS)
    return has_remote_signal


def matches_title_keywords(title: str, title_keywords: Sequence[str]) -> bool:
    """Pre-filter ATS job titles against target profile keywords to drop unrelated roles."""
    if not title_keywords:
        return True
    return contains_boundary_keyword(title or "", title_keywords)


def infer_modality(text: str, *, is_remote: bool | None = None) -> str:
    """Normalize work modality from structured flags or textual cues."""
    norm = normalize_text(text or "")
    if any(tok in norm for tok in ("hibrid", "hybrid")):
        return "Híbrido"
    if is_remote is True or any(
        tok in norm for tok in ("remote", "remoto", "teletrabajo", "work from home")
    ):
        return "Remoto"
    if any(tok in norm for tok in ("onsite", "on-site", "on site", "presencial")):
        return "Presencial"
    return ""


class BaseCollector(ABC):
    """Common Adapter interface implemented by every offer ingestion source."""

    name: str = "base"

    @abstractmethod
    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        """Fetch raw postings from the underlying source and return normalized offers + partial errors."""
        raise NotImplementedError
