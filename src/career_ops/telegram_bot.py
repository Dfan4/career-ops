"""Lightweight injectable Telegram Bot API client, HTML formatter, and idempotent state store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Protocol

import requests

from career_ops.config import DEFAULT_TELEGRAM_TIMEOUT_SECONDS, TelegramSettings
from career_ops.models import (
    AI_STATUS_DISABLED,
    AI_STATUS_OK,
    CollectionReport,
    EvaluationResult,
    TelegramNotificationResult,
    TrackerStatus,
)

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_CALLBACK_DATA_BYTES = 64
MAX_MESSAGE_LENGTH = 4096
MAX_CAPTION_LENGTH = 1024

ACTION_APPLY = "apply"
ACTION_SKIP = "skip"
ACTION_DISCARD = "discard"

ACTION_TO_CODE: dict[str, str] = {
    ACTION_APPLY: "a",
    ACTION_SKIP: "s",
    ACTION_DISCARD: "d",
}
CODE_TO_ACTION: dict[str, str] = {v: k for k, v in ACTION_TO_CODE.items()}

_BOT_URL_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{6,}", re.IGNORECASE)
_RAW_BOT_TOKEN_RE = re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b")
_CV_COMMAND_HEADER_RE = re.compile(
    r"^/cv(?:@[A-Za-z0-9_]+)?(?:\s+(.*))?$",
    re.IGNORECASE,
)


def redact_telegram_token(text: str, bot_token: str | None = None) -> str:
    """Remove Telegram bot tokens from error strings and logs."""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    if bot_token:
        token = bot_token.strip()
        if token:
            cleaned = cleaned.replace(f"bot{token}", "bot[REDACTED_TOKEN]")
            cleaned = cleaned.replace(token, "[REDACTED_TOKEN]")
    cleaned = _BOT_URL_TOKEN_RE.sub("bot[REDACTED_TOKEN]", cleaned)
    cleaned = _RAW_BOT_TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned


class TelegramAPIError(RuntimeError):
    """Sanitized Telegram Bot API error that never exposes the bot token."""

    def __init__(self, message: str, *, bot_token: str | None = None) -> None:
        super().__init__(redact_telegram_token(message, bot_token=bot_token))


@dataclass
class TelegramState:
    """Persistent idempotency and polling state saved in data/tracker/telegram_state.json."""

    schema_version: int = 1
    last_update_id: int | None = None
    notified_offers: dict[str, dict[str, Any]] = field(default_factory=dict)
    callback_tokens: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "last_update_id": self.last_update_id,
            "notified_offers": self.notified_offers,
            "callback_tokens": self.callback_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TelegramState":
        raw_update_id = data.get("last_update_id")
        last_update_id: int | None = None
        if raw_update_id is not None:
            try:
                last_update_id = int(raw_update_id)
            except (TypeError, ValueError):
                last_update_id = None

        raw_notified = data.get("notified_offers")
        notified: dict[str, dict[str, Any]] = {}
        if isinstance(raw_notified, dict):
            for k, v in raw_notified.items():
                key = str(k).strip()
                if key and isinstance(v, dict):
                    notified[key] = dict(v)

        raw_tokens = data.get("callback_tokens")
        tokens: dict[str, str] = {}
        if isinstance(raw_tokens, dict):
            for k, v in raw_tokens.items():
                tk = str(k).strip()
                oid = str(v).strip()
                if tk and oid:
                    tokens[tk] = oid

        return cls(
            schema_version=int(data.get("schema_version") or 1),
            last_update_id=last_update_id,
            notified_offers=notified,
            callback_tokens=tokens,
        )


def load_telegram_state(state_path: Path) -> TelegramState:
    """Load persisted Telegram state safely (returns fresh state if missing or invalid)."""
    if not state_path.is_file():
        return TelegramState()
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return TelegramState()
    if not isinstance(raw, dict):
        return TelegramState()
    return TelegramState.from_dict(raw)


def save_telegram_state(state_path: Path, state: TelegramState) -> None:
    """Persist Telegram state atomically to avoid corruption on interruption."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".telegram_state_",
        suffix=".tmp",
        dir=str(state_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
        os.replace(tmp_path, state_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def encode_callback_data(
    action: str,
    offer_id: str,
    *,
    state: TelegramState | None = None,
) -> str:
    """Encode an inline button callback payload strictly within Telegram's 64-byte UTF-8 limit."""
    code = ACTION_TO_CODE.get(action)
    if not code:
        raise ValueError(f"Acción de callback desconocida: '{action}'.")
    cleaned_id = offer_id.strip()
    if not cleaned_id:
        raise ValueError("offer_id no puede estar vacío en callback_data.")

    direct = f"{code}:{cleaned_id}"
    if len(direct.encode("utf-8")) <= MAX_CALLBACK_DATA_BYTES:
        return direct

    alias = f"~{hashlib.sha256(cleaned_id.encode('utf-8')).hexdigest()[:16]}"
    if state is not None:
        state.callback_tokens[alias] = cleaned_id
    encoded = f"{code}:{alias}"
    if len(encoded.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES:
        raise ValueError("callback_data supera el límite de 64 bytes de Telegram.")
    return encoded


def decode_callback_data(
    raw_data: str,
    *,
    state: TelegramState | None = None,
) -> tuple[str, str] | None:
    """Decode callback_data into (action, offer_id), resolving long-ID aliases if needed."""
    cleaned = (raw_data or "").strip()
    if ":" not in cleaned:
        return None
    code, key = cleaned.split(":", 1)
    action = CODE_TO_ACTION.get(code)
    key = key.strip()
    if not action or not key:
        return None
    if key.startswith("~"):
        if state is None:
            return None
        resolved = state.callback_tokens.get(key)
        if not resolved:
            return None
        return action, resolved
    return action, key


def build_offer_inline_keyboard(
    offer_id: str,
    *,
    state: TelegramState | None = None,
) -> dict[str, Any]:
    """Build the InlineKeyboardMarkup for an offer card respecting the 64-byte callback_data limit."""
    return {
        "inline_keyboard": [
            [
                {
                    "text": "✅ Aplicada",
                    "callback_data": encode_callback_data(
                        ACTION_APPLY, offer_id, state=state
                    ),
                },
                {
                    "text": "⏭️ Saltar",
                    "callback_data": encode_callback_data(
                        ACTION_SKIP, offer_id, state=state
                    ),
                },
                {
                    "text": "❌ Descartar",
                    "callback_data": encode_callback_data(
                        ACTION_DISCARD, offer_id, state=state
                    ),
                },
            ]
        ]
    }


def escape_html(text: str) -> str:
    """Safely escape text for Telegram HTML parse_mode."""
    return html.escape(str(text or ""), quote=True)


def _truncate(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    return text[: max(0, max_length - 3)].rstrip() + "..."


def _format_ai_status_line(result: EvaluationResult) -> str:
    adv = result.ai_advisory
    if adv is None:
        return "No ejecutada"
    if adv.status == AI_STATUS_OK:
        model_tag = f" ({adv.model})" if adv.model else ""
        return f"ai_ok{model_tag}"
    if adv.status == AI_STATUS_DISABLED:
        return "disabled (--no-ai)"
    reason = f" — {adv.reason}" if adv.reason else ""
    return f"{adv.status}{reason}"


def _has_pdf_file(result: EvaluationResult) -> bool:
    return bool(result.cv_pdf_path and Path(result.cv_pdf_path).is_file())


def format_offer_message(
    result: EvaluationResult,
    *,
    promoted: bool = False,
) -> str:
    """Format a materialized EvaluationResult as a clean, HTML-escaped Telegram message."""
    b = result.breakdown
    title = escape_html(result.offer.title or "Sin título")
    company = escape_html(result.offer.company or "Empresa desconocida")
    location = escape_html(result.offer.location or "Sin ubicación")
    modality = escape_html(result.offer.modality or "Sin especificar")
    recommendation = escape_html(result.recommendation)

    header = (
        "🔄 <b>Oferta promocionada desde cola</b>"
        if promoted
        else "🎯 <b>Nueva oferta materializada</b>"
    )

    lines: list[str] = [
        header,
        f"<b>{title}</b> — {company}",
        f"📍 {location} · {modality}",
        f"📊 <b>Score:</b> {result.score}/100 | <b>Recomendación:</b> {recommendation}",
        (
            f"🧩 <b>Desglose:</b> Rol {b.role_score}/35 · Skills {b.skills_score}/35 · "
            f"Ubicación {b.location_score}/15 · Exp {b.experience_score}/15 · "
            f"Bonus +{b.company_bonus}/8"
        ),
    ]

    if result.matched_skills:
        matched_preview = ", ".join(result.matched_skills[:8])
        lines.append(f"✅ <b>Skills OK:</b> {escape_html(matched_preview)}")
    if result.missing_skills:
        missing_preview = ", ".join(result.missing_skills[:6])
        lines.append(f"⚠️ <b>Gaps:</b> {escape_html(missing_preview)}")

    if result.clarification_questions:
        lines.append("❓ <b>Dudas HITL:</b>")
        for question in result.clarification_questions[:4]:
            lines.append(f"  • {escape_html(question)}")

    lines.append(f"🤖 <b>Estado IA:</b> {escape_html(_format_ai_status_line(result))}")

    if not _has_pdf_file(result):
        if result.cv_html_path:
            detail = result.cv_pdf_warning or "solo se generó versión HTML local"
            lines.append(f"📄 <b>CV PDF:</b> No disponible ({escape_html(detail)}).")
        else:
            lines.append("📄 <b>CV PDF:</b> No generado.")

    raw_url = (result.offer.url or "").strip()
    if raw_url:
        escaped_url = escape_html(raw_url)
        if raw_url.lower().startswith(("http://", "https://")):
            lines.append(f'🔗 <a href="{escaped_url}">Ver oferta original</a>')
        else:
            lines.append(f"🔗 <b>URL:</b> {escaped_url}")

    lines.append(f"🆔 <code>{escape_html(result.offer.offer_id)}</code>")

    text = "\n".join(lines)
    if len(text) <= MAX_MESSAGE_LENGTH:
        return text
    # Truncate safely without splitting an HTML tag
    safe_cut = _truncate(text, MAX_MESSAGE_LENGTH)
    if safe_cut.rfind("<") > safe_cut.rfind(">"):
        safe_cut = safe_cut[: safe_cut.rfind("<")].rstrip() + "..."
    return safe_cut


def format_pdf_caption(result: EvaluationResult) -> str:
    """Format a concise HTML-escaped caption for sendDocument (<= 1024 chars)."""
    title = result.offer.title or "Sin título"
    company = result.offer.company or "Empresa desconocida"
    raw = f"CV ATS — {title} @ {company} ({result.score}/100)"
    return escape_html(_truncate(raw, MAX_CAPTION_LENGTH - 32))


def parse_manual_cv_command(raw_text: str) -> tuple[str, str, str] | None:
    """Parse `/cv Empresa | Puesto` on line 1 followed by offer description below.

    Returns (company, title, description) or None on any missing/invalid segment.
    """
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        return None
    lines = cleaned.splitlines()
    if len(lines) < 2:
        return None

    match = _CV_COMMAND_HEADER_RE.match(lines[0].strip())
    if not match or not match.group(1):
        return None

    header = match.group(1).strip()
    if "|" not in header:
        return None

    raw_company, raw_title = header.split("|", 1)
    company = " ".join(raw_company.split()).strip()
    title = " ".join(raw_title.split()).strip()
    if not company or not title:
        return None

    description = "\n".join(lines[1:]).strip()
    if not description:
        return None

    return company, title, description


def format_cv_usage_message() -> str:
    """Format short usage instructions when /cv arguments are invalid or incomplete."""
    return "\n".join(
        [
            "⚠️ <b>Formato incorrecto para /cv.</b>",
            "Usa este formato:",
            "<code>/cv Empresa | Puesto</code>",
            "<code>&lt;descripción y requisitos de la oferta en las líneas siguientes&gt;</code>",
        ]
    )


def format_manual_cv_caption(company: str, title: str) -> str:
    """Format a concise HTML-escaped caption for manual /cv sendDocument (<= 1024 chars)."""
    clean_company = company.strip() or "Empresa"
    clean_title = title.strip() or "Puesto"
    raw = f"CV ATS — {clean_title} @ {clean_company}"
    return escape_html(_truncate(raw, MAX_CAPTION_LENGTH - 32))


def format_daily_zero_summary(
    report: CollectionReport,
    status: TrackerStatus,
    *,
    queued_count: int,
) -> str:
    """Format a concise daily summary when 0 new offers were materialized."""
    q = status.quota
    lines = [
        "📋 <b>Resumen diario career-ops</b>",
        "No hubo ofertas nuevas materializadas hoy por encima del umbral.",
        (
            f"🔎 Recogidas: {report.fetched_count} | Duplicadas: {report.duplicate_count} | "
            f"Nuevas evaluadas: {report.new_offers_count} | Umbral: {report.effective_min_score}"
        ),
        f"📦 En cola de reemplazo: {queued_count}",
        f"📈 Cupo semanal: {q.sent_this_week}/{q.weekly_limit} (restantes: {q.remaining})",
    ]
    if report.errors:
        lines.append(f"⚠️ Errores parciales de ingesta: {len(report.errors)}")
    return "\n".join(lines)


def format_status_message(status: TrackerStatus, *, queued_count: int) -> str:
    """Format tracker and weekly quota status for /status."""
    q = status.quota
    estados = ", ".join(f"{k}: {v}" for k, v in sorted(status.by_estado.items())) or "sin datos"
    lines = [
        "📊 <b>Estado career-ops</b>",
        f"Total candidaturas en tracker: <b>{status.total_offers}</b>",
        (
            f"Cupo semanal ({escape_html(q.week_start)} a {escape_html(q.week_end)}): "
            f"<b>{q.sent_this_week}/{q.weekly_limit}</b> (restantes: {q.remaining})"
        ),
        f"Por estado: {escape_html(estados)}",
        f"Pendientes en cola de reemplazo: <b>{queued_count}</b>",
    ]
    if q.quota_reached:
        lines.append("⚠️ Has alcanzado o superado el tope semanal de candidaturas.")
    return "\n".join(lines)


def format_help_message() -> str:
    """Format help instructions for /help and /start."""
    return "\n".join(
        [
            "🤖 <b>Comandos career-ops</b>",
            "• <code>/status</code> — Resumen del tracker, cupo semanal y cola.",
            "• <code>/skip &lt;offer_id&gt;</code> — Descarta la oferta y promociona la siguiente en cola.",
            "• <code>/cv Empresa | Puesto</code> (seguido de la descripción en nueva línea) — Genera y envía un CV PDF a medida sin tocar la cola diaria.",
            "• <code>/help</code> — Muestra esta ayuda.",
            "",
            "También puedes usar los botones de cada oferta: ✅ Aplicada, ⏭️ Saltar y ❌ Descartar.",
        ]
    )


def is_authorized_chat(chat_id: Any, allowed_chat_id: str | None) -> bool:
    """Strict allowlist check: chat_id must match TELEGRAM_CHAT_ID exactly."""
    if chat_id is None or allowed_chat_id is None:
        return False
    incoming = str(chat_id).strip()
    allowed = str(allowed_chat_id).strip()
    if not incoming or not allowed:
        return False
    return incoming == allowed


def extract_update_chat_id(update: dict[str, Any]) -> str | None:
    """Extract the originating chat_id from a Telegram update dict."""
    cb = update.get("callback_query")
    if isinstance(cb, dict):
        msg = cb.get("message")
        if isinstance(msg, dict):
            chat = msg.get("chat")
            if isinstance(chat, dict) and chat.get("id") is not None:
                return str(chat["id"]).strip()
        return None

    for key in ("message", "edited_message", "channel_post"):
        msg = update.get(key)
        if isinstance(msg, dict):
            chat = msg.get("chat")
            if isinstance(chat, dict) and chat.get("id") is not None:
                return str(chat["id"]).strip()
    return None


class TelegramTransport(Protocol):
    """Injectable low-level transport for calling Telegram Bot API methods."""

    def call(
        self,
        method: str,
        *,
        payload: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        timeout: float = DEFAULT_TELEGRAM_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        ...


class RequestsTelegramTransport:
    """Standard synchronous HTTP transport backed by requests.post."""

    def __init__(
        self,
        bot_token: str,
        *,
        api_base: str = TELEGRAM_API_BASE,
        session: requests.Session | None = None,
    ) -> None:
        self._bot_token = bot_token
        self._api_base = api_base.rstrip("/")
        self._session = session

    def call(
        self,
        method: str,
        *,
        payload: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        timeout: float = DEFAULT_TELEGRAM_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        url = f"{self._api_base}/bot{self._bot_token}/{method}"
        poster = self._session.post if self._session is not None else requests.post
        try:
            if files:
                form_data = {
                    k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v))
                    for k, v in (payload or {}).items()
                    if v is not None
                }
                response = poster(url, data=form_data, files=files, timeout=timeout)
            else:
                json_body = {k: v for k, v in (payload or {}).items() if v is not None}
                response = poster(url, json=json_body, timeout=timeout)
        except requests.RequestException as exc:
            raise TelegramAPIError(
                f"Error de red/timeout llamando a Telegram ({method}): {exc}",
                bot_token=self._bot_token,
            ) from None

        if response.status_code >= 400:
            body_preview = _truncate(response.text or "", 240)
            raise TelegramAPIError(
                f"Telegram API HTTP {response.status_code} en {method}: {body_preview}",
                bot_token=self._bot_token,
            )

        try:
            data = response.json()
        except ValueError:
            raise TelegramAPIError(
                f"Respuesta JSON inválida de Telegram en {method}.",
                bot_token=self._bot_token,
            ) from None

        if not isinstance(data, dict) or not data.get("ok"):
            desc = (
                str(data.get("description") or "error desconocido")
                if isinstance(data, dict)
                else "respuesta inesperada"
            )
            raise TelegramAPIError(
                f"Telegram API error en {method}: {desc}",
                bot_token=self._bot_token,
            )

        return data


class TelegramBotClient:
    """Lightweight Telegram Bot API client with strict allowlist, safe degradation, and token redaction."""

    def __init__(
        self,
        settings: TelegramSettings,
        *,
        transport: TelegramTransport | None = None,
        timeout_seconds: float = DEFAULT_TELEGRAM_TIMEOUT_SECONDS,
    ) -> None:
        self.settings = settings
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._transport = transport

    @property
    def is_ready(self) -> bool:
        return self.settings.is_configured

    def _get_transport(self) -> TelegramTransport:
        if self._transport is not None:
            return self._transport
        if not self.settings.bot_token:
            raise TelegramAPIError("TELEGRAM_BOT_TOKEN no configurado.")
        self._transport = RequestsTelegramTransport(self.settings.bot_token)
        return self._transport

    def _call(
        self,
        method: str,
        *,
        payload: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if not self.is_ready:
            raise TelegramAPIError(
                "Telegram desactivado o faltan TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID."
            )
        try:
            return self._get_transport().call(
                method,
                payload=payload,
                files=files,
                timeout=self.timeout_seconds if timeout is None else timeout,
            )
        except TelegramAPIError:
            raise
        except Exception as exc:
            raise TelegramAPIError(
                f"Error inesperado llamando a Telegram ({method}): {exc}",
                bot_token=self.settings.bot_token,
            ) from None

    def send_message(
        self,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
        disable_web_page_preview: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chat_id": self.settings.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": disable_web_page_preview,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        data = self._call("sendMessage", payload=payload)
        result = data.get("result")
        return result if isinstance(result, dict) else {}

    def send_document(
        self,
        document_path: Path,
        *,
        caption: str | None = None,
        parse_mode: str = "HTML",
    ) -> dict[str, Any]:
        resolved = Path(document_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Archivo adjunto no encontrado: '{resolved}'")
        content = resolved.read_bytes()
        payload: dict[str, Any] = {
            "chat_id": self.settings.chat_id,
            "parse_mode": parse_mode,
        }
        if caption:
            payload["caption"] = caption
        files = {
            "document": (resolved.name, content, "application/pdf"),
        }
        data = self._call("sendDocument", payload=payload, files=files)
        result = data.get("result")
        return result if isinstance(result, dict) else {}

    def get_updates(
        self,
        *,
        offset: int | None = None,
        timeout: int = 0,
        allowed_updates: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": max(0, int(timeout)),
            "allowed_updates": allowed_updates or ["message", "callback_query"],
        }
        if offset is not None:
            payload["offset"] = int(offset)
        http_timeout = max(self.timeout_seconds, float(timeout) + 10.0)
        data = self._call("getUpdates", payload=payload, timeout=http_timeout)
        result = data.get("result")
        if not isinstance(result, list):
            return []
        return [item for item in result if isinstance(item, dict)]

    def answer_callback_query(
        self,
        callback_query_id: str,
        *,
        text: str | None = None,
        show_alert: bool = False,
    ) -> bool:
        payload: dict[str, Any] = {
            "callback_query_id": callback_query_id,
            "show_alert": bool(show_alert),
        }
        if text:
            payload["text"] = _truncate(text, 200)
        try:
            self._call("answerCallbackQuery", payload=payload)
            return True
        except TelegramAPIError as exc:
            logger.warning("No se pudo responder answerCallbackQuery: %s", exc)
            return False

    def edit_message_reply_markup(
        self,
        message_id: int,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> bool:
        """Remove or replace the inline keyboard on a message, degrading silently on failure."""
        payload: dict[str, Any] = {
            "chat_id": self.settings.chat_id,
            "message_id": int(message_id),
            "reply_markup": (
                reply_markup if reply_markup is not None else {"inline_keyboard": []}
            ),
        }
        try:
            self._call("editMessageReplyMarkup", payload=payload)
            return True
        except TelegramAPIError as exc:
            logger.warning("No se pudo limpiar teclado inline (degradado en silencio): %s", exc)
            return False

    def notify_offer(
        self,
        result: EvaluationResult,
        state: TelegramState,
        state_path: Path,
        *,
        origin: str = "daily",
        promoted: bool = False,
        now: datetime | None = None,
    ) -> TelegramNotificationResult:
        """Idempotently send an offer card + inline keyboard + PDF attachment (if available)."""
        offer_id = result.offer.offer_id
        if not self.is_ready:
            return TelegramNotificationResult(
                offer_id=offer_id,
                sent=False,
                error="Telegram desactivado o sin credenciales configuradas.",
            )

        existing = state.notified_offers.get(offer_id)
        if existing is not None:
            return TelegramNotificationResult(
                offer_id=offer_id,
                sent=False,
                skipped_already_notified=True,
                message_id=existing.get("message_id"),
                pdf_sent=bool(existing.get("pdf_sent", False)),
            )

        keyboard = build_offer_inline_keyboard(offer_id, state=state)
        message_text = format_offer_message(result, promoted=promoted)

        try:
            sent_msg = self.send_message(message_text, reply_markup=keyboard)
        except TelegramAPIError as exc:
            logger.warning("Error enviando oferta '%s' a Telegram: %s", offer_id, exc)
            return TelegramNotificationResult(
                offer_id=offer_id,
                sent=False,
                error=str(exc),
            )

        raw_msg_id = sent_msg.get("message_id")
        message_id = int(raw_msg_id) if raw_msg_id is not None else None
        ts = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")

        state.notified_offers[offer_id] = {
            "notified_at": ts,
            "message_id": message_id,
            "pdf_sent": False,
            "origin": origin,
        }
        save_telegram_state(state_path, state)

        pdf_sent = False
        pdf_warning: str | None = None
        if _has_pdf_file(result) and result.cv_pdf_path is not None:
            try:
                self.send_document(
                    Path(result.cv_pdf_path),
                    caption=format_pdf_caption(result),
                )
                pdf_sent = True
                state.notified_offers[offer_id]["pdf_sent"] = True
                save_telegram_state(state_path, state)
            except (TelegramAPIError, OSError) as exc:
                safe_err = redact_telegram_token(str(exc), bot_token=self.settings.bot_token)
                pdf_warning = f"No se pudo adjuntar el PDF: {safe_err}"
                logger.warning("Error enviando PDF de '%s' a Telegram: %s", offer_id, safe_err)
        else:
            if result.cv_html_path:
                pdf_warning = (
                    result.cv_pdf_warning
                    or "CV PDF no disponible; solo HTML generado localmente."
                )
            else:
                pdf_warning = "CV PDF no generado."

        return TelegramNotificationResult(
            offer_id=offer_id,
            sent=True,
            skipped_already_notified=False,
            message_id=message_id,
            pdf_sent=pdf_sent,
            pdf_warning=pdf_warning,
        )
