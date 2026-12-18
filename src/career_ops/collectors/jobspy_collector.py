"""JobSpy Adapter (Indeed Spain + public LinkedIn) with rate-limiting and NaN sanitization."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable, Mapping

from career_ops.collectors.base import BaseCollector, infer_modality
from career_ops.models import (
    CollectedOffer,
    CollectorBatchResult,
    CollectorError,
    CollectorsConfig,
)

_NULL_STRINGS: frozenset[str] = frozenset(
    {"nan", "none", "null", "n/a", "na", "<na>", "nat"}
)
_HTTP_STATUS_RE = re.compile(r"\b(4\d{2}|5\d{2})\b")


def sanitize_cell(value: Any, default: str = "") -> str:
    """Defensively convert Pandas/NumPy NaN, NA, None, or literal 'nan' strings to default."""
    if value is None:
        return default

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return default
        if value.is_integer():
            return str(int(value))
        return str(value)

    # Catch NumPy / Pandas scalar NaN / pd.NA / pd.NaT without requiring pandas at import time
    try:
        if value != value:  # NaN != NaN
            return default
    except Exception:
        # pd.NA raises TypeError on boolean evaluation of `value != value`
        return default

    # Additional check for pandas.isna if available on scalar values
    type_name = type(value).__name__.lower()
    if type_name in {"natype", "nattype"}:
        return default

    text = str(value).strip()
    if not text or text.lower() in _NULL_STRINGS:
        return default
    return text


def sanitize_bool(value: Any) -> bool | None:
    """Convert Pandas/Python truthy flags safely while ignoring NaN/None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    cleaned = sanitize_cell(value)
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in {"true", "1", "yes", "si", "sí"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    return None


def _extract_status_code(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    direct_code = getattr(exc, "status_code", None)
    if isinstance(direct_code, int):
        return direct_code
    match = _HTTP_STATUS_RE.search(str(exc))
    if match:
        return int(match.group(1))
    return None


def _iter_rows(result: Any) -> list[Mapping[str, Any]]:
    """Normalize a Pandas DataFrame or list of dicts into a list of row mappings."""
    if result is None:
        return []
    if hasattr(result, "to_dict"):
        try:
            records = result.to_dict(orient="records")
            if isinstance(records, list):
                return records
        except TypeError:
            pass
    if isinstance(result, list):
        return [r for r in result if isinstance(r, Mapping)]
    return []


def _row_to_collected_offer(
    row: Mapping[str, Any],
    *,
    site: str,
    default_location: str,
) -> CollectedOffer | None:
    title = sanitize_cell(row.get("title"))
    company = sanitize_cell(row.get("company"))
    location = sanitize_cell(row.get("location"), default=default_location)
    url = sanitize_cell(row.get("job_url")) or sanitize_cell(row.get("job_url_direct"))
    description = sanitize_cell(row.get("description"))
    published_at = sanitize_cell(row.get("date_posted"))
    work_mode_raw = sanitize_cell(row.get("work_from_home_type")) or sanitize_cell(
        row.get("job_type")
    )
    is_remote = sanitize_bool(row.get("is_remote"))

    if not title and not description:
        return None

    modality = infer_modality(
        f"{work_mode_raw} {location}",
        is_remote=is_remote,
    )
    if not modality:
        modality = infer_modality(description, is_remote=is_remote)

    row_site = sanitize_cell(row.get("site"), default=site).lower()
    return CollectedOffer(
        title=title,
        company=company,
        location=location,
        modality=modality,
        url=url,
        source=f"jobspy:{row_site}",
        description=description,
        published_at=published_at,
    )


class JobSpyCollector(BaseCollector):
    """Collects job postings from Indeed Spain and public LinkedIn via python-jobspy."""

    name = "jobspy"

    def __init__(
        self,
        *,
        scrape_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._scrape_fn = scrape_fn
        self._sleep_fn = sleep_fn or time.sleep

    def _get_scrape_fn(self) -> Callable[..., Any]:
        if self._scrape_fn is not None:
            return self._scrape_fn
        from jobspy import scrape_jobs

        return scrape_jobs

    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        offers: list[CollectedOffer] = []
        errors: list[CollectorError] = []

        if not config.jobspy_queries:
            return CollectorBatchResult(offers=offers, errors=errors)

        try:
            scrape_fn = self._get_scrape_fn()
        except Exception as exc:  # pragma: no cover - defensive import failure
            errors.append(
                CollectorError(
                    source="jobspy",
                    target="import",
                    message=f"No se pudo importar python-jobspy: {exc}",
                )
            )
            return CollectorBatchResult(offers=offers, errors=errors)

        tasks = [
            (site, query)
            for site in config.jobspy.sites
            for query in config.jobspy_queries
        ]

        for idx, (site, query) in enumerate(tasks):
            if idx > 0:
                pause = (
                    config.jobspy.linkedin_pause_seconds
                    if site == "linkedin" and config.jobspy.linkedin_pause_seconds is not None
                    else config.jobspy.pause_seconds
                )
                if pause > 0:
                    self._sleep_fn(pause)

            base_results = query.results_wanted or config.jobspy.results_wanted
            if site == "linkedin" and config.jobspy.linkedin_results_wanted is not None:
                effective_results = (
                    min(query.results_wanted, config.jobspy.linkedin_results_wanted)
                    if query.results_wanted is not None
                    else config.jobspy.linkedin_results_wanted
                )
            else:
                effective_results = base_results

            kwargs: dict[str, Any] = {
                "site_name": [site],
                "search_term": query.search_term,
                "location": query.location,
                "results_wanted": effective_results,
                "hours_old": query.hours_old or config.jobspy.hours_old,
                "country_indeed": config.jobspy.country_indeed,
            }
            if site == "linkedin":
                kwargs["linkedin_fetch_description"] = (
                    config.jobspy.linkedin_fetch_description
                )

            try:
                raw_result = scrape_fn(**kwargs)
            except Exception as exc:
                errors.append(
                    CollectorError(
                        source=f"jobspy:{site}",
                        target=query.name,
                        message=str(exc),
                        status_code=_extract_status_code(exc),
                    )
                )
                continue

            for row in _iter_rows(raw_result):
                offer = _row_to_collected_offer(
                    row,
                    site=site,
                    default_location=query.location,
                )
                if offer is not None:
                    offers.append(offer)

        return CollectorBatchResult(offers=offers, errors=errors)
