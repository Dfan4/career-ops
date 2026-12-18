"""Direct public JSON HTTP Adapter for Greenhouse and Lever ATS boards."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import re
from typing import Any, Callable

from bs4 import BeautifulSoup
import requests

from career_ops.collectors.base import (
    BaseCollector,
    contains_boundary_keyword,
    infer_modality,
    matches_location,
    matches_title_keywords,
)
from career_ops.models import (
    ATSBoardSpec,
    CollectedOffer,
    CollectorBatchResult,
    CollectorError,
    CollectorsConfig,
)

GREENHOUSE_BOARD_URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"
LEVER_BOARD_URL = "https://api.lever.co/v0/postings/{token}?mode=json"
_DEFAULT_HEADERS = {
    "User-Agent": "career-ops-collector/1.0 (local deterministic job assistant)",
    "Accept": "application/json",
}


def _html_to_clean_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    soup = BeautifulSoup(unescaped, "html.parser")
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    compact = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", compact).strip()


def _epoch_ms_to_iso(raw_ts: Any) -> str:
    if raw_ts is None:
        return ""
    try:
        ms = float(raw_ts)
        dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
        return dt.date().isoformat()
    except (ValueError, TypeError, OSError):
        return ""


def _parse_greenhouse_jobs(
    payload: Any,
    board: ATSBoardSpec,
    config: CollectorsConfig,
) -> list[CollectedOffer]:
    if not isinstance(payload, dict):
        return []
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        return []

    results: list[CollectedOffer] = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        title = str(job.get("title") or "").strip()
        if not title or not matches_title_keywords(title, config.ats_title_keywords):
            continue

        loc_obj = job.get("location")
        location = (
            str(loc_obj.get("name") or "").strip()
            if isinstance(loc_obj, dict)
            else str(loc_obj or "").strip()
        )
        description = _html_to_clean_text(str(job.get("content") or ""))
        location_modality = infer_modality(location)
        modality = location_modality or infer_modality(description)
        explicit_full_remote_hint = (
            "Remoto"
            if (
                not location_modality
                and contains_boundary_keyword(
                    description,
                    (
                        "100% remoto",
                        "full remote",
                        "fully remote",
                        "teletrabajo 100%",
                        "teletrabajo total",
                        "remote-first",
                        "remote first",
                    ),
                )
            )
            else ""
        )

        if not matches_location(
            location,
            config.location_keywords,
            fallback_text=location_modality or explicit_full_remote_hint,
        ):
            continue

        url = str(job.get("absolute_url") or "").strip()
        published_at = str(
            job.get("updated_at") or job.get("first_published") or ""
        ).strip()

        results.append(
            CollectedOffer(
                title=title,
                company=board.company,
                location=location,
                modality=modality,
                url=url,
                source=f"ats:greenhouse:{board.board_token}",
                description=description,
                published_at=published_at,
            )
        )
    return results


def _parse_lever_jobs(
    payload: Any,
    board: ATSBoardSpec,
    config: CollectorsConfig,
) -> list[CollectedOffer]:
    if not isinstance(payload, list):
        return []

    results: list[CollectedOffer] = []
    for job in payload:
        if not isinstance(job, dict):
            continue
        title = str(job.get("text") or "").strip()
        if not title or not matches_title_keywords(title, config.ats_title_keywords):
            continue

        categories = job.get("categories") if isinstance(job.get("categories"), dict) else {}
        primary_loc = str(categories.get("location") or "").strip()
        all_locs_raw = categories.get("allLocations")
        if isinstance(all_locs_raw, list) and all_locs_raw:
            all_locs = ", ".join(str(x).strip() for x in all_locs_raw if str(x).strip())
            location = all_locs or primary_loc
        else:
            location = primary_loc

        workplace_type = str(job.get("workplaceType") or "").strip()
        modality = infer_modality(f"{workplace_type} {location}")

        if not matches_location(location, config.location_keywords, fallback_text=modality):
            continue

        desc_parts: list[str] = []
        intro = str(job.get("descriptionPlain") or "").strip() or _html_to_clean_text(
            str(job.get("description") or "")
        )
        if intro:
            desc_parts.append(intro)

        for section in job.get("lists") or []:
            if not isinstance(section, dict):
                continue
            heading = str(section.get("text") or "").strip()
            content = _html_to_clean_text(str(section.get("content") or ""))
            if heading and content:
                desc_parts.append(f"## {heading}\n{content}")
            elif content:
                desc_parts.append(content)

        additional = str(job.get("additionalPlain") or "").strip() or _html_to_clean_text(
            str(job.get("additional") or "")
        )
        if additional:
            desc_parts.append(additional)

        description = "\n\n".join(desc_parts).strip()
        if not modality:
            modality = infer_modality(description)

        url = str(job.get("hostedUrl") or job.get("applyUrl") or "").strip()
        published_at = _epoch_ms_to_iso(job.get("createdAt"))

        results.append(
            CollectedOffer(
                title=title,
                company=board.company,
                location=location,
                modality=modality,
                url=url,
                source=f"ats:lever:{board.board_token}",
                description=description,
                published_at=published_at,
            )
        )
    return results


class ATSCollector(BaseCollector):
    """Collects job postings directly from public Greenhouse and Lever JSON APIs."""

    name = "ats"

    def __init__(
        self,
        *,
        http_get: Callable[..., Any] | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._http_get = http_get or requests.get
        self._timeout_seconds = timeout_seconds

    def _fetch_board(
        self,
        board: ATSBoardSpec,
        config: CollectorsConfig,
    ) -> tuple[list[CollectedOffer], CollectorError | None]:
        provider = board.provider.strip().lower()
        if provider == "greenhouse":
            endpoint = GREENHOUSE_BOARD_URL.format(token=board.board_token)
            parser_fn = _parse_greenhouse_jobs
        elif provider == "lever":
            endpoint = LEVER_BOARD_URL.format(token=board.board_token)
            parser_fn = _parse_lever_jobs
        else:
            return [], CollectorError(
                source=f"ats:{provider}",
                target=board.board_token,
                message=f"Proveedor ATS no soportado: '{board.provider}'.",
            )

        try:
            response = self._http_get(
                endpoint,
                timeout=self._timeout_seconds,
                headers=_DEFAULT_HEADERS,
            )
        except Exception as exc:
            return [], CollectorError(
                source=f"ats:{provider}",
                target=board.board_token,
                message=str(exc),
            )

        status_code = getattr(response, "status_code", 200)
        if status_code >= 400:
            return [], CollectorError(
                source=f"ats:{provider}",
                target=board.board_token,
                message=f"HTTP {status_code} al consultar '{endpoint}'.",
                status_code=status_code,
            )

        try:
            payload = response.json()
        except Exception as exc:
            return [], CollectorError(
                source=f"ats:{provider}",
                target=board.board_token,
                message=f"Respuesta JSON inválida en '{endpoint}': {exc}",
                status_code=status_code,
            )

        return parser_fn(payload, board, config), None

    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        offers: list[CollectedOffer] = []
        errors: list[CollectorError] = []

        for board in config.ats_boards:
            board_offers, err = self._fetch_board(board, config)
            if err is not None:
                errors.append(err)
            else:
                offers.extend(board_offers)

        return CollectorBatchResult(offers=offers, errors=errors)
