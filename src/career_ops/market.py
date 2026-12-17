"""Market intelligence report: top demanded skills and most frequent candidate gaps."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from career_ops.models import EvaluationResult, MarketReport, SkillFrequency
from career_ops.tracker import load_tracker_rows


def _split_skills(raw: str) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(";") if item.strip()]


def _build_ranking(counter: Counter[str], total_offers: int, top_n: int) -> list[SkillFrequency]:
    if total_offers <= 0:
        return []
    ordered = sorted(counter.items(), key=lambda pair: (-pair[1], pair[0].lower()))
    return [
        SkillFrequency(
            skill=skill,
            count=count,
            percentage=round((count / total_offers) * 100.0, 1),
        )
        for skill, count in ordered[:top_n]
    ]


def analyze_market_from_pairs(
    offer_skill_pairs: list[tuple[list[str], list[str]]],
    *,
    top_n: int = 15,
) -> MarketReport:
    """Compute demanded, missing, and matched skill rankings from (matched, missing) pairs."""
    total_offers = len(offer_skill_pairs)
    demanded_counter: Counter[str] = Counter()
    missing_counter: Counter[str] = Counter()
    matched_counter: Counter[str] = Counter()

    for matched, missing in offer_skill_pairs:
        unique_matched = set(matched)
        unique_missing = set(missing)
        unique_demanded = unique_matched | unique_missing

        matched_counter.update(unique_matched)
        missing_counter.update(unique_missing)
        demanded_counter.update(unique_demanded)

    return MarketReport(
        total_offers=total_offers,
        top_demanded_skills=_build_ranking(demanded_counter, total_offers, top_n),
        top_missing_skills=_build_ranking(missing_counter, total_offers, top_n),
        top_matched_skills=_build_ranking(matched_counter, total_offers, top_n),
    )


def analyze_market_from_results(
    results: list[EvaluationResult],
    *,
    top_n: int = 15,
) -> MarketReport:
    """Compute market report directly from in-memory EvaluationResult objects."""
    pairs = [(r.matched_skills, r.missing_skills) for r in results]
    return analyze_market_from_pairs(pairs, top_n=top_n)


def analyze_market_from_tracker(
    tracker_path: Path,
    *,
    top_n: int = 15,
) -> MarketReport:
    """Compute market report from historical records in applications.csv."""
    rows = load_tracker_rows(tracker_path)
    pairs = [
        (_split_skills(row.get("matched_skills", "")), _split_skills(row.get("missing_skills", "")))
        for row in rows
    ]
    return analyze_market_from_pairs(pairs, top_n=top_n)
