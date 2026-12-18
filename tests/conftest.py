"""Shared offline pytest fixtures using tmp_path and repository example templates."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from career_ops.config import load_master_cv, load_profile
from career_ops.models import CandidateProfile

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def sample_profile() -> CandidateProfile:
    return load_profile(REPO_ROOT / "data" / "profile.example.json")


@pytest.fixture()
def sample_master_cv() -> dict:
    return load_master_cv(REPO_ROOT / "data" / "master_cv.example.json")


@pytest.fixture()
def isolated_workspace(tmp_path: Path) -> Path:
    """Create an isolated career-ops workspace with template profile & master CV."""
    (tmp_path / "data" / "inbox").mkdir(parents=True)
    (tmp_path / "data" / "archive").mkdir(parents=True)
    (tmp_path / "data" / "tracker").mkdir(parents=True)
    (tmp_path / "outputs" / "drafts").mkdir(parents=True)
    (tmp_path / "outputs" / "cv").mkdir(parents=True)

    shutil.copy2(
        REPO_ROOT / "data" / "profile.example.json",
        tmp_path / "data" / "profile.example.json",
    )
    shutil.copy2(
        REPO_ROOT / "data" / "master_cv.example.json",
        tmp_path / "data" / "master_cv.example.json",
    )
    shutil.copy2(
        REPO_ROOT / "data" / "collectors_config.example.json",
        tmp_path / "data" / "collectors_config.example.json",
    )
    return tmp_path
