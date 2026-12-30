"""Offline tests for collector config, BaseCollector helpers, and ATSCollector (Greenhouse/Lever)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from career_ops.collectors import (
    ATSCollector,
    is_ignored_company,
    matches_location,
    matches_title_keywords,
    normalize_url,
    render_offer_markdown,
)
from career_ops.config import load_collectors_config, resolve_collectors_config_path
from career_ops.models import ATSBoardSpec, CollectedOffer, CollectorsConfig, OfferInput
from career_ops.parser import parse_offer

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockResponse:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_example_collectors_config_loads_expected_defaults(isolated_workspace: Path) -> None:
    cfg_path = resolve_collectors_config_path(isolated_workspace)
    assert cfg_path.name == "collectors_config.example.json"

    cfg = load_collectors_config(cfg_path)
    assert "current employer inc." in [c.lower() for c in cfg.ignore_companies]
    assert CollectorsConfig().ignore_companies == ()
    assert CollectorsConfig.from_dict({}).ignore_companies == ()
    assert cfg.daily_top_k == 3
    assert cfg.min_score == 70
    assert cfg.jobspy.hours_old == 72
    assert cfg.jobspy.results_wanted == 15
    assert cfg.jobspy.pause_seconds == 2.0
    assert cfg.jobspy.linkedin_results_wanted == 5
    assert cfg.jobspy.linkedin_pause_seconds == 6.0
    assert len(cfg.jobspy_queries) == 6
    assert all(q.location == "Madrid" for q in cfg.jobspy_queries)
    query_terms = " ".join(q.search_term.lower() for q in cfg.jobspy_queries)
    assert "risk" in query_terms
    assert "grc" in query_terms
    assert "ai" in query_terms
    assert "automation" in query_terms
    assert all(
        q.search_term.lower() != "junior data analyst power bi sql"
        for q in cfg.jobspy_queries
    )
    tokens = {(b.provider, b.board_token) for b in cfg.ats_boards}
    assert tokens == {
        ("greenhouse", "example-fintech"),
        ("greenhouse", "horizon-payments"),
        ("greenhouse", "meridian-bank"),
    }
    assert ("lever", "revolut") not in tokens
    assert ("lever", "cabify") not in tokens
    assert "data" in cfg.ats_title_keywords
    assert "risk" in cfg.ats_title_keywords
    assert "grc" in cfg.ats_title_keywords


def test_collected_offer_markdown_round_trips_through_parser() -> None:
    offer = CollectedOffer(
        title="Junior Data & BI Analyst",
        company="Roche Farma España",
        location="Madrid",
        modality="Híbrido",
        url="https://example.invalid/jobs/123?utm_source=indeed",
        source="jobspy:indeed",
        description="Requisitos: SQL, Python, Power BI y Excel. 0-2 años de experiencia.",
        published_at="2026-12-18",
    )
    md = render_offer_markdown(offer)
    parsed = parse_offer(OfferInput(raw_text=md, source_name="test.md"))

    assert parsed.title == "Junior Data & BI Analyst"
    assert parsed.company == "Roche Farma España"
    assert parsed.location == "Madrid"
    assert parsed.modality == "Híbrido"
    assert parsed.url == "https://example.invalid/jobs/123?utm_source=indeed"
    assert parsed.source == "jobspy:indeed"
    assert "power bi" in parsed.normalized_text


def test_normalize_url_strips_tracking_params_and_preserves_job_ids() -> None:
    url_a = "HTTPS://ES.Indeed.com/viewjob/?jk=abc123&utm_source=email&trk=foo#top"
    url_b = "https://es.indeed.com/viewjob?jk=abc123&ref=alert"
    assert normalize_url(url_a) == "https://es.indeed.com/viewjob?jk=abc123"
    assert normalize_url(url_a) == normalize_url(url_b)

    li_a = "https://www.linkedin.com/jobs/view/999888/?trackingId=xyz&utm_medium=social"
    li_b = "https://www.linkedin.com/jobs/view/999888/"
    assert normalize_url(li_a) == normalize_url(li_b)


def test_is_ignored_company_partial_case_and_accent_insensitive() -> None:
    ignored = ("current employer",)
    assert is_ignored_company("Current Employer Inc.", ignored) is True
    assert is_ignored_company("Current Employer Technology", ignored) is True
    assert is_ignored_company("current employer españa", ignored) is True
    assert is_ignored_company("Example Global Bank", ignored) is False
    assert is_ignored_company("Nova Health Systems", ignored) is False


def test_ats_title_keyword_prefilter_rejects_unrelated_roles_and_avoids_false_substrings() -> None:
    cfg = load_collectors_config(REPO_ROOT / "data" / "collectors_config.example.json")
    assert matches_title_keywords("Junior Data & BI Analyst", cfg.ats_title_keywords) is True
    assert matches_title_keywords("Business Risk Audit Analyst", cfg.ats_title_keywords) is True
    assert matches_title_keywords("Operations & Automation Specialist", cfg.ats_title_keywords) is True
    assert matches_title_keywords("AI Consultant (Early Careers)", cfg.ats_title_keywords) is True

    # Must reject HR, Sales, Legal, and words merely containing 'ai' or 'bi' substrings
    assert matches_title_keywords("HR People Partner", cfg.ats_title_keywords) is False
    assert matches_title_keywords("Senior Account Executive - Sales", cfg.ats_title_keywords) is False
    assert matches_title_keywords("Corporate Legal Counsel", cfg.ats_title_keywords) is False
    assert matches_title_keywords("Retail Store Manager", cfg.ats_title_keywords) is False
    assert matches_title_keywords("Billing Coordinator", cfg.ats_title_keywords) is False


def test_ats_collector_parses_greenhouse_and_lever_with_location_title_filters_and_partial_errors() -> None:
    gh_payload = {
        "jobs": [
            {
                "title": "Junior Data Analyst",
                "location": {"name": "Madrid, Spain"},
                "absolute_url": "https://boards.greenhouse.io/stripe/jobs/101",
                "content": "&lt;p&gt;Hybrid role in Madrid using SQL, Python and Power BI.&lt;/p&gt;",
                "updated_at": "2026-12-17T10:00:00Z",
            },
            {
                # Unrelated title in Madrid -> MUST be dropped by ats_title_keywords
                "title": "Corporate Legal Counsel",
                "location": {"name": "Madrid, Spain"},
                "absolute_url": "https://boards.greenhouse.io/stripe/jobs/102",
                "content": "<p>Legal team in Madrid.</p>",
            },
            {
                # Relevant title outside Spain/Remote -> MUST be dropped by location filter
                "title": "Junior Data Analyst",
                "location": {"name": "Dublin, Ireland"},
                "absolute_url": "https://boards.greenhouse.io/stripe/jobs/103",
                "content": "<p>Onsite in Dublin.</p>",
            },
        ]
    }
    lever_payload = [
        {
            "text": "Risk Analytics Associate",
            "categories": {"location": "Remote - España"},
            "workplaceType": "remote",
            "hostedUrl": "https://jobs.lever.co/revolut/201",
            "descriptionPlain": "Risk analytics team using SQL, Python and dashboards.",
            "lists": [
                {
                    "text": "Requirements",
                    "content": "<li>0-2 years experience</li><li>SQL and Python</li>",
                }
            ],
            "createdAt": 1765929600000,
        },
        {
            # Unrelated Sales role -> dropped
            "text": "Enterprise Sales Manager",
            "categories": {"location": "Madrid"},
            "workplaceType": "hybrid",
            "hostedUrl": "https://jobs.lever.co/revolut/202",
            "descriptionPlain": "Manage enterprise sales pipeline.",
        },
    ]

    def fake_http_get(url: str, timeout: float = 15.0, headers: dict | None = None) -> _MockResponse:
        if "greenhouse.io/v1/boards/stripe" in url:
            return _MockResponse(200, gh_payload)
        if "greenhouse.io/v1/boards/broken404" in url:
            return _MockResponse(404, {})
        if "lever.co/v0/postings/revolut" in url:
            return _MockResponse(200, lever_payload)
        if "lever.co/v0/postings/ratelimited" in url:
            return _MockResponse(429, {})
        raise AssertionError(f"Unexpected URL: {url}")

    config = CollectorsConfig(
        ats_boards=(
            ATSBoardSpec(company="Stripe", provider="greenhouse", board_token="stripe"),
            ATSBoardSpec(company="MissingCo", provider="greenhouse", board_token="broken404"),
            ATSBoardSpec(company="Revolut", provider="lever", board_token="revolut"),
            ATSBoardSpec(company="BusyCo", provider="lever", board_token="ratelimited"),
        )
    )

    collector = ATSCollector(http_get=fake_http_get)
    batch = collector.collect(config)

    assert len(batch.offers) == 2
    titles = {o.title for o in batch.offers}
    assert titles == {"Junior Data Analyst", "Risk Analytics Associate"}

    stripe_offer = next(o for o in batch.offers if o.company == "Stripe")
    assert stripe_offer.source == "ats:greenhouse:stripe"
    assert stripe_offer.modality == "Híbrido"
    assert "<p>" not in stripe_offer.description
    assert "SQL, Python and Power BI" in stripe_offer.description

    revolut_offer = next(o for o in batch.offers if o.company == "Revolut")
    assert revolut_offer.source == "ats:lever:revolut"
    assert revolut_offer.modality == "Remoto"
    assert "Requirements" in revolut_offer.description
    assert "0-2 years experience" in revolut_offer.description

    # 404 and 429 boards recorded as partial errors without breaking valid boards
    assert len(batch.errors) == 2
    status_codes = {e.status_code for e in batch.errors}
    assert status_codes == {404, 429}


def test_matches_location_enforces_madrid_or_explicit_remote_spain() -> None:
    kws = ("madrid", "spain", "espana", "emea-spain", "remote", "remoto")
    # Valid Madrid / Comunidad de Madrid / municipalities
    assert matches_location("Madrid, Comunidad de Madrid", kws) is True
    assert matches_location("Madrid, Spain", kws) is True
    assert matches_location("Pozuelo de Alarcón", kws) is True
    assert matches_location("Boadilla del Monte", kws) is True
    assert matches_location("Alcobendas, Spain", kws) is True
    assert matches_location("Las Rozas", kws) is True
    assert matches_location("San Sebastián de los Reyes", kws) is True

    # Valid explicit Remote in Spain / España / EMEA-Spain
    assert matches_location("Remote - España", kws) is True
    assert matches_location("Remote, Spain", kws) is True
    assert matches_location("EMEA-Spain (Remote)", kws) is True
    assert matches_location("Spain", kws, fallback_text="Remoto") is True

    # Invalid: foreign or non-Madrid cities even with remote/hybrid mentions
    assert matches_location("Berlin, Germany", kws, fallback_text="Remoto") is False
    assert matches_location("Berlin (Remote)", kws) is False
    assert matches_location("Berlin (Hybrid)", kws) is False
    assert matches_location("Amsterdam, Netherlands", kws, fallback_text="Remoto") is False
    assert matches_location("Amsterdam (Hybrid)", kws) is False
    assert matches_location("São Paulo, Brazil", kws, fallback_text="Remoto") is False
    assert matches_location("São Paulo (Hybrid)", kws) is False
    assert matches_location("London, UK (Remote)", kws) is False
    assert matches_location("Remote - US", kws) is False
    assert matches_location("Barcelona, Spain (Remote)", kws) is False
    assert matches_location("Paris, France", kws) is False

    # Invalid: generic Spain without remote, or bare Remote/EMEA without Spain
    assert matches_location("España (Híbrido)", kws) is False
    assert matches_location("Spain", kws) is False
    assert matches_location("Remoto", kws) is False
    assert matches_location("Remote - EMEA", kws) is False


def test_ats_collector_blocks_berlin_sao_paulo_amsterdam_even_when_description_mentions_remote() -> None:
    gh_payload = {
        "jobs": [
            {
                "title": "Junior Data Analyst",
                "location": {"name": "Berlin, Germany"},
                "absolute_url": "https://boards.greenhouse.io/n26/jobs/1",
                "content": "<p>Flexible remote work policy in Berlin. SQL, Python, Power BI.</p>",
            },
            {
                "title": "Risk Analytics Analyst",
                "location": {"name": "São Paulo"},
                "absolute_url": "https://boards.greenhouse.io/adyen/jobs/2",
                "content": "<p>Hybrid / remote flexibility. Global offices in Madrid and Amsterdam.</p>",
            },
            {
                "title": "BI & Reporting Analyst",
                "location": {"name": "Amsterdam"},
                "absolute_url": "https://boards.greenhouse.io/adyen/jobs/3",
                "content": "<p>Remote friendly role in Amsterdam using SQL and Power BI.</p>",
            },
            {
                "title": "Junior Data Analyst",
                "location": {"name": "Alcobendas, Madrid"},
                "absolute_url": "https://boards.greenhouse.io/adyen/jobs/4",
                "content": "<p>Hybrid role in Madrid using SQL, Python and Power BI.</p>",
            },
        ]
    }

    collector = ATSCollector(http_get=lambda *a, **kw: _MockResponse(200, gh_payload))
    config = CollectorsConfig(
        ats_boards=(ATSBoardSpec(company="Adyen", provider="greenhouse", board_token="adyen"),)
    )
    batch = collector.collect(config)

    assert len(batch.offers) == 1
    assert batch.offers[0].location == "Alcobendas, Madrid"
