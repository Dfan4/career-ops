"""Local configuration loading and workspace path resolution."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from career_ops.models import CandidateProfile, CollectorsConfig

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_MS = 30_000
DEFAULT_TELEGRAM_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class AISettings:
    """Runtime settings for the hybrid Gemini AI layer (never exposes API keys in repr)."""

    api_key: str | None = field(default=None, repr=False)
    model: str = DEFAULT_GEMINI_MODEL
    enabled: bool = True
    timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS
    fallback_model: str | None = None


@dataclass(frozen=True)
class TelegramSettings:
    """Runtime settings for the Telegram bot (never exposes bot_token in repr)."""

    bot_token: str | None = field(default=None, repr=False)
    chat_id: str | None = None
    enabled: bool = True

    @property
    def is_configured(self) -> bool:
        return bool(
            self.enabled
            and (self.bot_token or "").strip()
            and (self.chat_id or "").strip()
        )


@dataclass(frozen=True)
class WorkspacePaths:
    base_dir: Path
    data_dir: Path
    inbox_dir: Path
    archive_dir: Path
    tracker_path: Path
    seen_offers_path: Path
    candidates_queue_path: Path
    telegram_state_path: Path
    outputs_dir: Path
    drafts_dir: Path
    cv_dir: Path
    logs_dir: Path

    @property
    def cv_html_dir(self) -> Path:
        return self.cv_dir / "html"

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
            telegram_state_path=data_dir / "tracker" / "telegram_state.json",
            outputs_dir=outputs_dir,
            drafts_dir=outputs_dir / "drafts",
            cv_dir=outputs_dir / "cv",
            logs_dir=outputs_dir / "logs",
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


def load_ai_settings(
    base_dir: Path | None = None,
    *,
    use_ai: bool = True,
    model_override: str | None = None,
    fallback_model_override: str | None = None,
    timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS,
) -> AISettings:
    """Load Gemini API settings from environment/.env without ever logging secrets."""
    load_local_env(base_dir)
    raw_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    raw_model = (
        (model_override or "").strip()
        or (os.getenv("GEMINI_MODEL") or "").strip()
        or DEFAULT_GEMINI_MODEL
    )
    raw_fallback = (
        (fallback_model_override or "").strip()
        or (os.getenv("GEMINI_FALLBACK_MODEL") or "").strip()
    )
    return AISettings(
        api_key=raw_key or None,
        model=raw_model,
        enabled=bool(use_ai),
        timeout_ms=max(1_000, int(timeout_ms)),
        fallback_model=raw_fallback or None,
    )


def load_telegram_settings(
    base_dir: Path | None = None,
    *,
    enabled: bool = True,
) -> TelegramSettings:
    """Load Telegram Bot API settings from environment/.env without ever logging secrets."""
    load_local_env(base_dir)
    raw_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    raw_chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    return TelegramSettings(
        bot_token=raw_token or None,
        chat_id=raw_chat_id or None,
        enabled=bool(enabled and raw_token and raw_chat_id),
    )


def _windows_chrome_candidate_paths() -> list[Path]:
    """Return standard Windows installation paths for Google Chrome and Microsoft Edge."""
    roots: list[Path] = []
    for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        val = (os.getenv(env_var) or "").strip()
        if val:
            roots.append(Path(val))

    # Fallback default drive roots in case env vars are absent
    for fallback in (Path(r"C:\Program Files"), Path(r"C:\Program Files (x86)")):
        if fallback not in roots:
            roots.append(fallback)

    relative_binaries = (
        Path("Google") / "Chrome" / "Application" / "chrome.exe",
        Path("Microsoft") / "Edge" / "Application" / "msedge.exe",
    )
    candidates: list[Path] = []
    for root in roots:
        for rel in relative_binaries:
            candidate = root / rel
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def detect_chrome_executable(
    explicit_path: str | Path | None = None,
) -> Path | None:
    """Detect Chrome or Edge executable (explicit/CHROME_PATH override -> PATH -> Windows defaults)."""
    candidates_raw: list[str | Path] = []
    if explicit_path is not None and str(explicit_path).strip():
        candidates_raw.append(explicit_path)

    env_chrome = (os.getenv("CHROME_PATH") or "").strip()
    if env_chrome:
        candidates_raw.append(env_chrome)

    for raw in candidates_raw:
        path = Path(raw).expanduser()
        if path.is_file():
            return path.resolve()
        found_on_path = shutil.which(str(raw))
        if found_on_path:
            return Path(found_on_path).resolve()

    for cmd in ("chrome", "chrome.exe", "msedge", "msedge.exe", "google-chrome", "chromium"):
        found = shutil.which(cmd)
        if found:
            return Path(found).resolve()

    for win_path in _windows_chrome_candidate_paths():
        if win_path.is_file():
            return win_path.resolve()

    return None


def resolve_chrome_path(
    base_dir: Path | None = None,
    *,
    explicit_path: str | Path | None = None,
) -> Path | None:
    """Load local .env and resolve the Chrome/Edge executable path if available."""
    load_local_env(base_dir)
    return detect_chrome_executable(explicit_path=explicit_path)
