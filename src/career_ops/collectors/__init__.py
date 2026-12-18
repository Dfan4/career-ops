"""Adapter-based offer ingestion collectors (JobSpy + public ATS APIs)."""

from career_ops.collectors.ats_collector import ATSCollector
from career_ops.collectors.base import (
    BaseCollector,
    is_ignored_company,
    matches_location,
    matches_title_keywords,
    normalize_url,
    render_offer_markdown,
)
from career_ops.collectors.jobspy_collector import JobSpyCollector

__all__ = [
    "ATSCollector",
    "BaseCollector",
    "JobSpyCollector",
    "is_ignored_company",
    "matches_location",
    "matches_title_keywords",
    "normalize_url",
    "render_offer_markdown",
]
