"""Offline tests for JobSpyCollector: NaN sanitization, rate-limit pauses, and partial failure tolerance."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from career_ops.collectors.jobspy_collector import JobSpyCollector, sanitize_cell
from career_ops.models import CollectorsConfig, JobSpyQuerySpec, JobSpySettings


def test_sanitize_cell_eliminates_nan_none_pd_na_and_literal_nan_strings() -> None:
    assert sanitize_cell(None) == ""
    assert sanitize_cell(float("nan")) == ""
    assert sanitize_cell(math.nan, default="Madrid") == "Madrid"
    assert sanitize_cell(pd.NA) == ""
    assert sanitize_cell(pd.NaT) == ""
    assert sanitize_cell("nan") == ""
    assert sanitize_cell("NaN") == ""
    assert sanitize_cell("  None ") == ""
    assert sanitize_cell("Madrid") == "Madrid"


def test_jobspy_collector_sanitizes_pandas_nan_so_markdown_never_contains_nan() -> None:
    df = pd.DataFrame(
        [
            {
                "site": "indeed",
                "title": "Junior Data Analyst",
                "company": "Amadeus",
                "location": float("nan"),
                "job_url": "https://es.indeed.com/viewjob?jk=abc999",
                "description": "SQL, Python, Power BI y Excel en Madrid híbrido.",
                "date_posted": pd.NaT,
                "is_remote": float("nan"),
                "work_from_home_type": pd.NA,
            },
            {
                "site": "indeed",
                "title": "BI & Reporting Analyst",
                "company": "Santander",
                "location": "Madrid",
                "job_url": "nan",
                "job_url_direct": "https://santander.example.invalid/jobs/bi-1",
                "description": float("nan"),
                "date_posted": "NaN",
                "is_remote": True,
                "work_from_home_type": "None",
            },
        ]
    )

    def fake_scrape(**kwargs: Any) -> pd.DataFrame:
        return df

    sleeps: list[float] = []
    config = CollectorsConfig(
        jobspy=JobSpySettings(
            sites=("indeed",),
            hours_old=72,
            results_wanted=10,
            pause_seconds=1.5,
        ),
        jobspy_queries=(
            JobSpyQuerySpec(
                name="data_bi",
                search_term="Junior Data Analyst",
                location="Madrid",
            ),
        ),
    )

    collector = JobSpyCollector(scrape_fn=fake_scrape, sleep_fn=sleeps.append)
    batch = collector.collect(config)

    assert batch.errors == []
    assert len(batch.offers) == 2

    first = batch.offers[0]
    assert first.location == "Madrid"  # fallback from query.location when NaN
    assert first.published_at == ""
    assert first.modality == "Híbrido"

    second = batch.offers[1]
    assert second.url == "https://santander.example.invalid/jobs/bi-1"
    assert second.description == ""
    assert second.modality == "Remoto"

    for offer in batch.offers:
        md = offer.to_markdown()
        assert "nan" not in md.lower().split()
        assert ": nan" not in md.lower()
        assert "\nnan\n" not in md.lower()
        assert "<na>" not in md.lower()


def test_jobspy_collector_handles_partial_http_429_failure_and_applies_prudent_batches() -> None:
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    def fake_scrape(**kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        site = kwargs["site_name"][0]
        if site == "indeed":
            raise RuntimeError("HTTP 429 Too Many Requests from Indeed")
        return pd.DataFrame(
            [
                {
                    "site": "linkedin",
                    "title": "Risk Analytics Junior",
                    "company": "ING España",
                    "location": "Madrid",
                    "job_url": "https://www.linkedin.com/jobs/view/777001",
                    "description": "0-2 años. SQL, Python, Power BI, risk analytics en Madrid híbrido.",
                    "is_remote": False,
                }
            ]
        )

    config = CollectorsConfig(
        jobspy=JobSpySettings(
            sites=("indeed", "linkedin"),
            country_indeed="Spain",
            hours_old=72,
            results_wanted=12,
            pause_seconds=2.5,
            linkedin_fetch_description=True,
        ),
        jobspy_queries=(
            JobSpyQuerySpec(name="risk_analytics", search_term="Risk Analytics", location="Madrid"),
            JobSpyQuerySpec(name="data_bi", search_term="Data Analyst", location="Madrid"),
        ),
    )

    collector = JobSpyCollector(scrape_fn=fake_scrape, sleep_fn=sleeps.append)
    batch = collector.collect(config)

    # 2 sites x 2 queries = 4 calls, 3 pauses between them
    assert len(calls) == 4
    assert sleeps == [2.5, 2.5, 2.5]

    for call in calls:
        assert call["hours_old"] == 72
        assert call["results_wanted"] == 12
        assert call["country_indeed"] == "Spain"

    linkedin_calls = [c for c in calls if c["site_name"] == ["linkedin"]]
    assert all(c["linkedin_fetch_description"] is True for c in linkedin_calls)

    # Indeed failed with 429 on both queries, LinkedIn succeeded on both
    assert len(batch.errors) == 2
    assert all(e.source == "jobspy:indeed" for e in batch.errors)
    assert all(e.status_code == 429 for e in batch.errors)
    assert len(batch.offers) == 2
    assert all(o.source == "jobspy:linkedin" for o in batch.offers)


def test_jobspy_collector_applies_linkedin_specific_rate_limit_while_keeping_indeed_agile() -> None:
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    def fake_scrape(**kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return pd.DataFrame([])

    config = CollectorsConfig(
        jobspy=JobSpySettings(
            sites=("indeed", "linkedin"),
            country_indeed="Spain",
            hours_old=72,
            results_wanted=15,
            pause_seconds=2.0,
            linkedin_fetch_description=True,
            linkedin_results_wanted=5,
            linkedin_pause_seconds=6.0,
        ),
        jobspy_queries=(
            JobSpyQuerySpec(name="q1", search_term="Data Analyst", location="Madrid"),
            JobSpyQuerySpec(name="q2", search_term="Risk Analytics", location="Madrid"),
        ),
    )

    collector = JobSpyCollector(scrape_fn=fake_scrape, sleep_fn=sleeps.append)
    collector.collect(config)

    assert len(calls) == 4
    indeed_calls = [c for c in calls if c["site_name"] == ["indeed"]]
    linkedin_calls = [c for c in calls if c["site_name"] == ["linkedin"]]
    assert all(c["results_wanted"] == 15 for c in indeed_calls)
    assert all(c["results_wanted"] == 5 for c in linkedin_calls)
    # Task 0 (indeed q1): no pause; Task 1 (indeed q2): 2.0s; Task 2 (linkedin q1): 6.0s; Task 3 (linkedin q2): 6.0s
    assert sleeps == [2.0, 6.0, 6.0]
