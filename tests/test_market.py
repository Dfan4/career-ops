"""Unit tests for market skill demand and gap ranking."""

from __future__ import annotations

from pathlib import Path

from career_ops.market import analyze_market_from_results, analyze_market_from_tracker
from career_ops.models import CandidateProfile, OfferInput
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.tracker import upsert_evaluation


def test_market_ranking_of_demanded_skills_and_gaps(
    tmp_path: Path, sample_profile: CandidateProfile
) -> None:
    offers = [
        """---
title: Junior Data Analyst
company: Empresa A
location: Madrid
modality: Híbrido
---
0-2 años. Requisitos: SQL, Python, Power BI, dbt y Snowflake.
""",
        """---
title: BI & Reporting Analyst
company: Empresa B
location: Madrid
modality: Híbrido
---
0-2 años. Requisitos: SQL, Power BI, Excel y dbt.
""",
        """---
title: Risk Analytics Junior
company: Empresa C
location: Madrid
modality: Híbrido
---
0-2 años. Requisitos: SQL, Python, Airflow y dbt.
""",
    ]

    tracker_path = tmp_path / "applications.csv"
    results = []
    for raw in offers:
        res = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
        results.append(res)
        upsert_evaluation(res, tracker_path)

    report_mem = analyze_market_from_results(results, top_n=10)
    report_csv = analyze_market_from_tracker(tracker_path, top_n=10)

    assert report_mem.total_offers == 3
    assert report_csv.total_offers == 3

    # SQL and dbt appear in all 3 offers (100%)
    demanded_map = {item.skill: item.count for item in report_csv.top_demanded_skills}
    assert demanded_map["SQL"] == 3
    assert demanded_map["dbt"] == 3
    assert demanded_map["Python"] == 2
    assert demanded_map["Power BI"] == 2

    # Top missing gap is dbt (3/3), followed by Airflow (1) and Snowflake (1)
    assert report_csv.top_missing_skills[0].skill == "dbt"
    assert report_csv.top_missing_skills[0].count == 3
    assert report_csv.top_missing_skills[0].percentage == 100.0
