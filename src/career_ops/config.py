"""Local configuration loading and workspace path resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from career_ops.models import CandidateProfile, CollectorsConfig


@dataclass(frozen=True)
class WorkspacePaths:
    base_dir: Path
    data_dir: Path
    inbox_dir: Path
    archive_dir: Path
    tracker_path: Path
    seen_offers_path: Path
    candidates_queue_path: Path
    outputs_dir: Path
    drafts_dir: Path
    cv_dir: Path

    @classmethod
    def from_base_dir(cls, base_dir: Path) -> "WorkspacePaths":
        root = base_dir.resolve()
        data_dir = root / "data"
        outputs_dir = root / "outputs"
        return cls(
            base_dir=root,
            data_dir=data_dir,
            inbox_dir=data_dir / "inbox",
            archive_dir=data_dir / "archive",
            tracker_path=data_dir / "tracker" / "applications.csv",
            seen_offers_path=data_dir / "tracker" / "seen_offers.jsonl",
            candidates_queue_path=data_dir / "tracker" / "candidates_queue.jsonl",
            outputs_dir=outputs_dir,
            drafts_dir=outputs_dir / "drafts",
            cv_dir=outputs_dir / "cv",
        )


def load_local_env(base_dir: Path | None = None) -> None:
    """Load local .env file if present, without overriding existing environment variables."""
    root = (base_dir or Path.cwd()).resolve()
    env_file = root / ".env"
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)


def resolve_profile_path(
    base_dir: Path | None = None,
    explicit_path: Path | None = None,
) -> Path:
    """Resolve candidate profile JSON path with safe fallback to profile.example.json."""
    if explicit_path is not None:
        return explicit_path.resolve()

    root = (base_dir or Path.cwd()).resolve()
    env_override = os.getenv("CAREER_OPS_PROFILE_PATH")
    if env_override:
        candidate = Path(env_override)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_file():
            return candidate.resolve()

    real_profile = root / "data" / "profile.json"
    if real_profile.is_file():
        return real_profile.resolve()

    example_profile = root / "data" / "profile.example.json"
    if example_profile.is_file():
        return example_profile.resolve()

    raise FileNotFoundError(
        f"No profile file found at '{real_profile}' or '{example_profile}'."
    )


def resolve_master_cv_path(
    base_dir: Path | None = None,
    explicit_path: Path | None = None,
) -> Path | None:
    """Resolve master CV JSON path with safe fallback to master_cv.example.json."""
    if explicit_path is not None:
        resolved = explicit_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Master CV file not found: '{resolved}'")
        return resolved

    root = (base_dir or Path.cwd()).resolve()
    env_override = os.getenv("CAREER_OPS_MASTER_CV_PATH")
    if env_override:
        candidate = Path(env_override)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_file():
            return candidate.resolve()

    real_cv = root / "data" / "master_cv.json"
    if real_cv.is_file():
        return real_cv.resolve()

    example_cv = root / "data" / "master_cv.example.json"
    if example_cv.is_file():
        return example_cv.resolve()

    return None


def load_profile(path: Path) -> CandidateProfile:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CandidateProfile.from_dict(raw)


def load_master_cv(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_collectors_config_path(
    base_dir: Path | None = None,
    explicit_path: Path | None = None,
) -> Path:
    """Resolve collectors config JSON path with safe fallback to collectors_config.example.json."""
    if explicit_path is not None:
        resolved = explicit_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Collectors config file not found: '{resolved}'")
        return resolved

    root = (base_dir or Path.cwd()).resolve()
    env_override = os.getenv("CAREER_OPS_COLLECTORS_CONFIG_PATH")
    if env_override:
        candidate = Path(env_override)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_file():
            return candidate.resolve()

    real_config = root / "data" / "collectors_config.json"
    if real_config.is_file():
        return real_config.resolve()

    example_config = root / "data" / "collectors_config.example.json"
    if example_config.is_file():
        return example_config.resolve()

    raise FileNotFoundError(
        f"No collectors config file found at '{real_config}' or '{example_config}'."
    )


def load_collectors_config(path: Path) -> CollectorsConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CollectorsConfig.from_dict(raw)
