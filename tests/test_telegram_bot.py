"""100% offline unit & integration tests for Telegram bot, sync, and daily orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest
import requests

from career_ops.ai_advisor import OfferAIAdvisor
from career_ops.cli import main as cli_main
from career_ops.collectors.base import BaseCollector
from career_ops.config import (
    TelegramSettings,
    WorkspacePaths,
    load_master_cv,
    load_telegram_settings,
    resolve_master_cv_path,
)
from career_ops.cv_builder import PdfExporter, build_clean_cv_stem
from career_ops.models import (
    AI_STATUS_DISABLED,
    AI_STATUS_OK,
    QUEUE_STATUS_PRESENTED,
    QUEUE_STATUS_SKIPPED,
    STATUS_DISCARDED,
    STATUS_SENT,
    AIAdvisoryReport,
    CollectedOffer,
    CollectorBatchResult,
    CollectorsConfig,
    EvaluationResult,
)
from career_ops.service import (
    collect_offers,
    evaluate_offer_text,
    generate_manual_cv,
    load_candidates_queue,
    load_seen_offers,
    notify_offers_telegram,
    run_daily,
    sync_telegram,
)
from career_ops.telegram_bot import (
    ACTION_APPLY,
    ACTION_DISCARD,
    ACTION_SKIP,
    MAX_CALLBACK_DATA_BYTES,
    RequestsTelegramTransport,
    TelegramAPIError,
    TelegramBotClient,
    TelegramState,
    build_offer_inline_keyboard,
    decode_callback_data,
    encode_callback_data,
    format_help_message,
    format_manual_cv_caption,
    format_offer_message,
    load_telegram_state,
    parse_manual_cv_command,
    redact_telegram_token,
    save_telegram_state,
)
from career_ops.tracker import load_tracker_rows


class _FakeTelegramTransport:
    """In-memory mock Telegram Bot API transport recording every method call."""

    def __init__(
        self,
        *,
        updates: list[dict[str, Any]] | None = None,
        fail_methods: dict[str, Exception] | None = None,
    ) -> None:
        self.updates: list[dict[str, Any]] = list(updates or [])
        self.fail_methods: dict[str, Exception] = dict(fail_methods or {})
        self.calls: list[dict[str, Any]] = []
        self._next_message_id = 100

    def call(
        self,
        method: str,
        *,
        payload: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "method": method,
                "payload": dict(payload or {}),
                "files": (
                    {k: (v[0], len(v[1]), v[2]) for k, v in files.items()}
                    if files
                    else None
                ),
                "timeout": timeout,
            }
        )
        if method in self.fail_methods:
            raise self.fail_methods[method]

        if method == "getUpdates":
            offset = (payload or {}).get("offset")
            if offset is not None:
                filtered = [
                    u for u in self.updates if int(u.get("update_id", -1)) >= int(offset)
                ]
            else:
                filtered = list(self.updates)
            return {"ok": True, "result": filtered}

        if method in ("sendMessage", "sendDocument"):
            self._next_message_id += 1
            return {"ok": True, "result": {"message_id": self._next_message_id}}

        return {"ok": True, "result": True}


class _FakePdfExporter(PdfExporter):
    """Offline PDF exporter writing a minimal valid PDF header and counting calls."""

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
        self.calls.append(pdf_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(b"%PDF-1.4\n% Fake offline test PDF\n%%EOF\n")
        return pdf_path


class _StubCollector(BaseCollector):
    def __init__(self, name: str, offers: list[CollectedOffer]) -> None:
        self.name = name
        self._offers = list(offers)

    def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
        return CollectorBatchResult(offers=list(self._offers), errors=[])


class _SpyAIAdvisor(OfferAIAdvisor):
    """Spy AI advisor to verify --no-ai propagation in both sync_telegram and collect_offers."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def advise(self, result, master_cv, selected_achievements, *, profile=None):
        self.calls.append(result.offer.offer_id)
        return AIAdvisoryReport(
            status=AI_STATUS_OK,
            model="fake-gemini-model",
            reason="",
        )


def _sample_offer(
    *,
    title: str,
    company: str,
    url: str,
    extra_desc: str = "",
) -> CollectedOffer:
    return CollectedOffer(
        title=title,
        company=company,
        location="Madrid",
        modality="Híbrido",
        url=url,
        source="jobspy:linkedin",
        description=(
            "Buscamos perfil junior (0-2 años) en Madrid modalidad híbrida. "
            "Requisitos: SQL, Python, Power BI, Excel, ETL, reporting y KPIs, automatización, riesgos. "
            f"Español e inglés B2/C1. {extra_desc}"
        ),
    )


def _sample_settings(
    *,
    token: str | None = "123456789:TEST_SECRET_TOKEN_ABCXYZ987654",
    chat_id: str | None = "987654321",
    enabled: bool = True,
) -> TelegramSettings:
    return TelegramSettings(bot_token=token, chat_id=chat_id, enabled=enabled)


def test_telegram_settings_isolation_and_repr_hides_token(isolated_workspace: Path) -> None:
    assert os.getenv("TELEGRAM_BOT_TOKEN") is None
    assert os.getenv("TELEGRAM_CHAT_ID") is None

    loaded = load_telegram_settings(isolated_workspace)
    assert loaded.bot_token is None
    assert loaded.chat_id is None
    assert loaded.enabled is False
    assert loaded.is_configured is False

    secret = "999888777:SUPER_SECRET_BOT_TOKEN_DO_NOT_LEAK"
    settings = TelegramSettings(bot_token=secret, chat_id="11223344", enabled=True)
    assert settings.is_configured is True
    assert secret not in repr(settings)
    assert "11223344" in repr(settings)


def test_format_offer_message_escaping_and_callback_data_64_byte_limit(
    isolated_workspace: Path,
) -> None:
    raw_offer = """---
title: Data & BI <Junior> "Analyst"
company: Iberdrola & Co <España>
location: Madrid
modality: Híbrido
url: https://example.com/jobs/1?a=1&b=<tag>
source: linkedin
---
# Data & BI <Junior> "Analyst" — Iberdrola & Co <España>

Buscamos perfil junior (0-2 años) con SQL, Python, Power BI, Excel y reporting.
No queda claro si es remoto o híbrido en Madrid.
"""
    res = evaluate_offer_text(
        raw_offer,
        base_dir=isolated_workspace,
        use_ai=False,
        export_pdf=False,
    )
    res.clarification_questions.append('¿Modalidad <híbrida> & "horario" flexible?')

    msg = format_offer_message(res)
    assert "&lt;Junior&gt;" in msg
    assert "&amp;" in msg
    assert "&quot;horario&quot;" in msg
    assert "&lt;híbrida&gt;" in msg
    assert f"{res.score}/100" in msg
    assert res.recommendation in msg
    assert "Desglose:" in msg
    assert "Dudas HITL:" in msg
    assert "Estado IA:" in msg
    assert "disabled" in msg
    assert "Ver oferta original" in msg
    assert "CV PDF:" in msg  # Graceful degradation notice when only HTML exists

    # Standard offer_id stays strictly <= 64 UTF-8 bytes
    kb = build_offer_inline_keyboard(res.offer.offer_id)
    buttons = kb["inline_keyboard"][0]
    assert len(buttons) == 3
    for btn in buttons:
        cb_data = btn["callback_data"]
        assert len(cb_data.encode("utf-8")) <= MAX_CALLBACK_DATA_BYTES
        decoded = decode_callback_data(cb_data)
        assert decoded is not None
        assert decoded[1] == res.offer.offer_id

    # Long / multi-byte Unicode offer_id (> 62 UTF-8 bytes) uses alias token <= 64 bytes
    long_id = "oferta-española-muy-larga-" + ("x" * 70)
    assert len(long_id.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES
    state = TelegramState()
    for action in (ACTION_APPLY, ACTION_SKIP, ACTION_DISCARD):
        encoded = encode_callback_data(action, long_id, state=state)
        assert len(encoded.encode("utf-8")) <= MAX_CALLBACK_DATA_BYTES
        assert decode_callback_data(encoded, state=state) == (action, long_id)


def test_notify_offer_sends_pdf_document_and_is_idempotent(
    isolated_workspace: Path,
) -> None:
    offer = _sample_offer(
        title="Data & Reporting Analyst",
        company="Santander",
        url="https://example.com/santander-data",
    )
    res = evaluate_offer_text(
        offer.to_markdown(),
        base_dir=isolated_workspace,
        use_ai=False,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
    )
    assert res.cv_pdf_path is not None and res.cv_pdf_path.is_file()

    transport = _FakeTelegramTransport()
    client = TelegramBotClient(_sample_settings(), transport=transport)

    first = notify_offers_telegram(
        [res],
        base_dir=isolated_workspace,
        telegram_client=client,
    )
    assert len(first) == 1
    assert first[0].sent is True
    assert first[0].pdf_sent is True
    assert first[0].skipped_already_notified is False

    methods = [c["method"] for c in transport.calls]
    assert methods == ["sendMessage", "sendDocument"]
    doc_call = transport.calls[1]
    assert doc_call["files"] is not None
    assert doc_call["files"]["document"][0].endswith(".pdf")
    assert doc_call["files"]["document"][2] == "application/pdf"

    # State persisted in data/tracker/telegram_state.json
    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    state = load_telegram_state(paths.telegram_state_path)
    assert res.offer.offer_id in state.notified_offers
    assert state.notified_offers[res.offer.offer_id]["pdf_sent"] is True

    # Second run is strictly idempotent: no duplicate card or PDF sent
    second = notify_offers_telegram(
        [res],
        base_dir=isolated_workspace,
        telegram_client=client,
    )
    assert len(second) == 1
    assert second[0].sent is False
    assert second[0].skipped_already_notified is True
    assert len(transport.calls) == 2


def test_notify_offer_degrades_gracefully_when_only_html_exists(
    isolated_workspace: Path,
) -> None:
    offer = _sample_offer(
        title="BI Analyst",
        company="Iberdrola",
        url="https://example.com/iberdrola-bi",
    )
    res = evaluate_offer_text(
        offer.to_markdown(),
        base_dir=isolated_workspace,
        use_ai=False,
        export_pdf=False,
    )
    assert res.cv_html_path is not None
    assert res.cv_pdf_path is None

    transport = _FakeTelegramTransport()
    client = TelegramBotClient(_sample_settings(), transport=transport)

    outcomes = notify_offers_telegram(
        [res],
        base_dir=isolated_workspace,
        telegram_client=client,
    )
    assert outcomes[0].sent is True
    assert outcomes[0].pdf_sent is False
    assert outcomes[0].pdf_warning is not None
    assert [c["method"] for c in transport.calls] == ["sendMessage"]
    assert "HTML" in transport.calls[0]["payload"]["text"]


def test_strict_allowlist_rejects_unauthorized_chat_id(
    isolated_workspace: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    offer = _sample_offer(
        title="Risk & Data Analyst",
        company="Mapfre",
        url="https://example.com/mapfre-risk",
    )
    res = evaluate_offer_text(
        offer.to_markdown(),
        base_dir=isolated_workspace,
        use_ai=False,
        export_pdf=False,
    )

    secret_token = "111222333:SECRET_TOKEN_ALLOWLIST_CHECK"
    unauthorized_updates = [
        {
            "update_id": 501,
            "message": {
                "message_id": 10,
                "chat": {"id": 999999999},
                "text": "/status secret-user-text-do-not-log",
            },
        },
        {
            "update_id": 502,
            "callback_query": {
                "id": "cb-unauth-1",
                "data": encode_callback_data(ACTION_APPLY, res.offer.offer_id),
                "message": {"message_id": 11, "chat": {"id": 888888888}},
            },
        },
    ]
    transport = _FakeTelegramTransport(updates=unauthorized_updates)
    client = TelegramBotClient(
        _sample_settings(token=secret_token, chat_id="123456789"),
        transport=transport,
    )

    with caplog.at_level(logging.WARNING):
        sync_rep = sync_telegram(
            base_dir=isolated_workspace,
            use_ai=False,
            telegram_client=client,
        )

    assert sync_rep.status == "ok"
    assert sync_rep.updates_fetched == 2
    assert sync_rep.ignored_unauthorized == 2
    assert sync_rep.processed_callbacks == 0
    assert sync_rep.processed_commands == 0
    assert sync_rep.last_update_id == 502

    # Never replied or answered unauthorized chats
    assert [c["method"] for c in transport.calls] == ["getUpdates"]

    # Tracker untouched
    rows = load_tracker_rows(WorkspacePaths.from_base_dir(isolated_workspace).tracker_path)
    assert rows[0]["estado"] == "pendiente"

    # Warning logged without leaking unauthorized content, chat_id, or token
    combined_logs = " ".join(rec.getMessage() for rec in caplog.records)
    assert "no autorizado" in combined_logs.lower()
    assert "secret-user-text-do-not-log" not in combined_logs
    assert "999999999" not in combined_logs
    assert secret_token not in combined_logs


def test_inline_buttons_full_flow_apply_skip_promote_pdf_and_discard(
    isolated_workspace: Path,
) -> None:
    # Seed 3 high-score offers with top_k=2 so offer #3 stays queued for promotion
    offers = [
        _sample_offer(
            title="Data Analyst 1",
            company="Santander",
            url="https://example.com/offer-1",
            extra_desc="Bonus Power BI y SQL avanzado.",
        ),
        _sample_offer(
            title="Risk & Control Analyst 2",
            company="Iberdrola",
            url="https://example.com/offer-2",
            extra_desc="Automatización y reporting.",
        ),
        _sample_offer(
            title="BI & Automation Analyst 3",
            company="Telefónica",
            url="https://example.com/offer-3",
            extra_desc="Python, ETL y dashboards.",
        ),
    ]
    col_report = collect_offers(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        evaluate=True,
        top_k=2,
        min_score=70,
        use_ai=False,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
    )
    assert len(col_report.top_k_results) == 2
    assert col_report.queued_count == 1

    id_first = col_report.top_k_results[0].offer.offer_id
    id_second = col_report.top_k_results[1].offer.offer_id

    # Mark first as Aplicada, second as Saltar (promotes #3 and sends its card + PDF),
    # then third (we know its ID after collect from queue) as Descartar in next pass.
    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    queue_lines = [
        json.loads(line)
        for line in paths.candidates_queue_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queued_entry = next(item for item in queue_lines if item["status"] == "queued")
    id_third = queued_entry["offer_id"]

    updates_pass_1 = [
        {
            "update_id": 10,
            "callback_query": {
                "id": "cb-apply-1",
                "data": encode_callback_data(ACTION_APPLY, id_first),
                "message": {"message_id": 201, "chat": {"id": 987654321}},
            },
        },
        {
            "update_id": 11,
            "callback_query": {
                "id": "cb-skip-2",
                "data": encode_callback_data(ACTION_SKIP, id_second),
                "message": {"message_id": 202, "chat": {"id": 987654321}},
            },
        },
    ]

    transport = _FakeTelegramTransport(updates=updates_pass_1)
    client = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport)
    fixed_now = datetime(2026, 12, 19, 9, 30, 0, tzinfo=timezone.utc)

    rep1 = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=False,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
        telegram_client=client,
        now=fixed_now,
    )

    assert rep1.status == "ok"
    assert rep1.processed_callbacks == 2
    assert rep1.applied_offer_ids == [id_first]
    assert rep1.skipped_offer_ids == [id_second]
    assert rep1.promoted_offer_ids == [id_third]
    assert rep1.last_update_id == 11

    # Verify answerCallbackQuery, editMessageReplyMarkup (keyboard cleanup), 1-line confirmation,
    # and promoted offer card + PDF sendDocument!
    answer_ids = [
        c["payload"]["callback_query_id"]
        for c in transport.calls
        if c["method"] == "answerCallbackQuery"
    ]
    assert answer_ids == ["cb-apply-1", "cb-skip-2"]

    edited_msg_ids = [
        c["payload"]["message_id"]
        for c in transport.calls
        if c["method"] == "editMessageReplyMarkup"
    ]
    assert edited_msg_ids == [201, 202]
    for c in transport.calls:
        if c["method"] == "editMessageReplyMarkup":
            assert c["payload"]["reply_markup"] == {"inline_keyboard": []}

    doc_calls = [c for c in transport.calls if c["method"] == "sendDocument"]
    assert len(doc_calls) == 1
    assert doc_calls[0]["files"]["document"][0].endswith(".pdf")
    assert doc_calls[0]["files"]["document"][2] == "application/pdf"

    # Verify tracker rows updated accurately
    rows_by_id = {
        r["offer_id"]: r for r in load_tracker_rows(paths.tracker_path)
    }
    assert rows_by_id[id_first]["estado"] == STATUS_SENT
    assert rows_by_id[id_first]["fecha_envio"] == "2026-12-19"
    assert rows_by_id[id_second]["estado"] == STATUS_DISCARDED
    assert id_third in rows_by_id

    # Pass 2: Descartar on promoted offer #3 AND test silent degradation if editMessageReplyMarkup fails
    transport2 = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 12,
                "callback_query": {
                    "id": "cb-discard-3",
                    "data": encode_callback_data(ACTION_DISCARD, id_third),
                    "message": {"message_id": 203, "chat": {"id": 987654321}},
                },
            }
        ],
        fail_methods={"editMessageReplyMarkup": TelegramAPIError("message is not modified")},
    )
    client2 = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport2)

    rep2 = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=False,
        telegram_client=client2,
    )
    assert rep2.status == "ok"
    assert rep2.discarded_offer_ids == [id_third]
    assert rep2.last_update_id == 12
    assert rep2.errors == []  # editMessageReplyMarkup failure degraded silently

    # Verify offset = 12 was passed on Pass 2
    assert transport2.calls[0]["method"] == "getUpdates"
    assert transport2.calls[0]["payload"]["offset"] == 12

    rows_after = {
        r["offer_id"]: r for r in load_tracker_rows(paths.tracker_path)
    }
    assert rows_after[id_third]["estado"] == STATUS_DISCARDED


def test_simple_commands_status_help_and_skip(isolated_workspace: Path) -> None:
    offers = [
        _sample_offer(
            title="Data Analyst Alpha",
            company="Santander",
            url="https://example.com/cmd-1",
        ),
        _sample_offer(
            title="Data Analyst Beta",
            company="Iberdrola",
            url="https://example.com/cmd-2",
        ),
    ]
    col = collect_offers(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers)],
        evaluate=True,
        top_k=1,
        min_score=70,
        use_ai=False,
        export_pdf=False,
    )
    id_first = col.top_k_results[0].offer.offer_id

    transport = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 30,
                "message": {
                    "message_id": 1,
                    "chat": {"id": 987654321},
                    "text": "/help",
                },
            },
            {
                "update_id": 31,
                "message": {
                    "message_id": 2,
                    "chat": {"id": 987654321},
                    "text": "/status",
                },
            },
            {
                "update_id": 32,
                "message": {
                    "message_id": 3,
                    "chat": {"id": 987654321},
                    "text": f"/skip {id_first}",
                },
            },
        ]
    )
    client = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport)

    rep = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=False,
        export_pdf=False,
        telegram_client=client,
    )
    assert rep.status == "ok"
    assert rep.processed_commands == 3
    assert rep.skipped_offer_ids == [id_first]
    assert len(rep.promoted_offer_ids) == 1

    sent_texts = [
        c["payload"]["text"] for c in transport.calls if c["method"] == "sendMessage"
    ]
    assert any("/status" in t and "/skip" in t for t in sent_texts)
    assert any("Cupo semanal" in t for t in sent_texts)
    assert any("Oferta promocionada" in t for t in sent_texts)


def test_safe_degradation_missing_token_and_network_error_never_leaks_token(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Missing token/chat_id: sync & notify degrade cleanly without crashing
    sync_disabled = sync_telegram(base_dir=isolated_workspace, use_ai=False)
    assert sync_disabled.enabled is False
    assert sync_disabled.status == "disabled"

    # 2. Network error with bot token embedded in requests exception URL: never leaks token
    secret_token = "555666777:LEAK_TEST_SECRET_TOKEN_XYZ123456"

    def _boom_post(url: str, **kwargs):
        raise requests.exceptions.ConnectTimeout(
            f"HTTPSConnectionPool: Max retries exceeded with url: {url}"
        )

    monkeypatch.setattr(requests, "post", _boom_post)
    transport = RequestsTelegramTransport(secret_token)
    client = TelegramBotClient(
        TelegramSettings(bot_token=secret_token, chat_id="987654321", enabled=True),
        transport=transport,
    )

    offer = _sample_offer(
        title="Data & Risk Analyst",
        company="Santander",
        url="https://example.com/net-err-1",
    )

    with caplog.at_level(logging.WARNING):
        daily = run_daily(
            source="jobspy",
            base_dir=isolated_workspace,
            collectors=[_StubCollector("jobspy", [offer])],
            use_ai=False,
            export_pdf=False,
            use_telegram=True,
            telegram_client=client,
        )

    # Pipeline succeeded completely despite Telegram network timeout!
    assert daily.collection_report is not None
    assert len(daily.collection_report.top_k_results) == 1
    assert daily.sync_report is not None
    assert daily.sync_report.status == "error"
    assert len(daily.telegram_errors) >= 1

    # Verify secret token NEVER appears in errors, serialized JSON, or logs
    serialized = json.dumps(daily.to_dict(), ensure_ascii=False)
    combined_logs = " ".join(rec.getMessage() for rec in caplog.records)
    assert secret_token not in serialized
    assert secret_token not in combined_logs
    assert "[REDACTED_TOKEN]" in serialized or "[REDACTED_TOKEN]" in combined_logs
    assert secret_token not in redact_telegram_token(
        f"https://api.telegram.org/bot{secret_token}/sendMessage",
        bot_token=secret_token,
    )


def test_run_daily_propagates_no_ai_and_handles_zero_new_summary(
    isolated_workspace: Path,
) -> None:
    # Seed 2 offers (1 top_k presented, 1 queued)
    initial_offers = [
        _sample_offer(
            title="Analytics Engineer Junior 1",
            company="Santander",
            url="https://example.com/daily-1",
        ),
        _sample_offer(
            title="Analytics Engineer Junior 2",
            company="Iberdrola",
            url="https://example.com/daily-2",
        ),
    ]
    seed = collect_offers(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", initial_offers)],
        evaluate=True,
        top_k=1,
        min_score=70,
        use_ai=False,
        export_pdf=False,
    )
    presented_id = seed.top_k_results[0].offer.offer_id

    # Prepare a pending Saltar button (Step 1) + a brand new offer (Step 2)
    new_offer = _sample_offer(
        title="Data & Reporting Analyst 3",
        company="Mapfre",
        url="https://example.com/daily-3",
    )
    transport = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 77,
                "callback_query": {
                    "id": "cb-daily-skip",
                    "data": encode_callback_data(ACTION_SKIP, presented_id),
                    "message": {"message_id": 301, "chat": {"id": 987654321}},
                },
            }
        ]
    )
    client = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport)
    spy_ai = _SpyAIAdvisor()

    # Run with use_ai=False -> spy_ai must NEVER be called in Step 1 (skip promotion) OR Step 2 (collect)
    rep = run_daily(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", [new_offer])],
        use_ai=False,
        ai_advisor=spy_ai,
        pdf_exporter=_FakePdfExporter(),
        export_pdf=True,
        use_telegram=True,
        telegram_client=client,
    )
    assert spy_ai.calls == []
    assert rep.sync_report is not None
    assert rep.sync_report.skipped_offer_ids == [presented_id]
    assert len(rep.sync_report.promoted_offer_ids) == 1
    assert rep.collection_report is not None
    assert len(rep.collection_report.top_k_results) == 1
    assert rep.collection_report.top_k_results[0].ai_advisory is not None
    assert rep.collection_report.top_k_results[0].ai_advisory.status == AI_STATUS_DISABLED
    assert len(rep.notifications) == 1
    assert rep.notifications[0].sent is True
    assert rep.notifications[0].pdf_sent is True
    assert rep.zero_new_summary_sent is False

    # Run a second time with the exact same offers (0 new materialized) -> sends brief 0-new summary
    transport2 = _FakeTelegramTransport(updates=[])
    client2 = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport2)
    rep2 = run_daily(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", [new_offer])],
        use_ai=False,
        export_pdf=False,
        use_telegram=True,
        telegram_client=client2,
    )
    assert rep2.collection_report is not None
    assert rep2.collection_report.top_k_results == []
    assert rep2.notifications == []
    assert rep2.zero_new_summary_sent is True
    summary_msgs = [
        c["payload"]["text"] for c in transport2.calls if c["method"] == "sendMessage"
    ]
    assert len(summary_msgs) == 1
    assert "Resumen diario" in summary_msgs[0]


def test_run_daily_flags_no_telegram_and_dry_run_and_cli(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    offer = _sample_offer(
        title="Data Operations Analyst",
        company="Repsol",
        url="https://example.com/repsol-data",
    )

    # 1. --no-telegram never touches Telegram transport
    transport_no_tg = _FakeTelegramTransport()
    client_no_tg = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_no_tg
    )
    rep_no_tg = run_daily(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", [offer])],
        use_ai=False,
        export_pdf=False,
        use_telegram=False,
        telegram_client=client_no_tg,
    )
    assert rep_no_tg.telegram_enabled is False
    assert rep_no_tg.sync_report is None
    assert rep_no_tg.notifications == []
    assert transport_no_tg.calls == []
    assert rep_no_tg.collection_report is not None
    assert len(rep_no_tg.collection_report.top_k_results) == 1

    # 2. --dry-run writes nothing and sends nothing to Telegram
    offer_dry = _sample_offer(
        title="BI & Automation Specialist",
        company="Aena",
        url="https://example.com/aena-bi",
    )
    transport_dry = _FakeTelegramTransport()
    client_dry = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_dry
    )
    rep_dry = run_daily(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", [offer_dry])],
        dry_run=True,
        use_ai=False,
        export_pdf=False,
        use_telegram=True,
        telegram_client=client_dry,
    )
    assert rep_dry.dry_run is True
    assert rep_dry.sync_report is None
    assert rep_dry.notifications == []
    assert rep_dry.zero_new_summary_sent is False
    assert transport_dry.calls == []
    assert rep_dry.collection_report is not None
    assert rep_dry.collection_report.saved_paths == []

    # 3. CLI smoke tests for telegram-sync and run-daily (--dry-run --no-ai --no-telegram --json)
    import career_ops.service as service_mod

    monkeypatch.setattr(
        service_mod,
        "_resolve_collectors",
        lambda source, injected: [_StubCollector("jobspy", [offer_dry])],
    )

    rc_sync = cli_main(
        ["telegram-sync", "--base-dir", str(isolated_workspace), "--no-ai", "--json"]
    )
    assert rc_sync == 0
    sync_payload = json.loads(capsys.readouterr().out)
    assert sync_payload["status"] == "disabled"

    rc_daily = cli_main(
        [
            "run-daily",
            "--base-dir",
            str(isolated_workspace),
            "--dry-run",
            "--no-ai",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc_daily == 0
    daily_payload = json.loads(capsys.readouterr().out)
    assert daily_payload["dry_run"] is True
    assert daily_payload["use_ai"] is False
    assert daily_payload["telegram_enabled"] is False
    assert daily_payload["collection_report"]["source_filter"] == "jobspy"
    assert daily_payload["collection_report"]["effective_reserve_k"] == 3


def _build_ranked_offers(count: int) -> list[CollectedOffer]:
    companies = [
        "Santander",
        "Iberdrola",
        "Telefónica",
        "Mapfre",
        "Repsol",
        "Amadeus",
        "Aena",
        "Ferrovial",
    ]
    roles = [
        "Risk Data Analyst",
        "Enterprise AI Analyst",
        "BI & Reporting Analyst",
        "Data & Automation Analyst",
        "Risk & Control Analyst",
        "Analytics Engineer Junior",
        "Data Operations Analyst",
        "Junior Data Analyst",
    ]
    out: list[CollectedOffer] = []
    for idx in range(count):
        out.append(
            _sample_offer(
                title=f"{roles[idx % len(roles)]} #{idx + 1}",
                company=companies[idx % len(companies)],
                url=f"https://example.com/reserve-offer-{idx + 1}",
                extra_desc=f"Oferta valida #{idx + 1} con proyectos de datos y automatizacion.",
            )
        )
    return out


def test_run_daily_prematerializes_reserve_6_pdfs_notifies_top3_and_discard_reuses_without_ai_or_chrome(
    isolated_workspace: Path,
) -> None:
    offers_6 = _build_ranked_offers(6)
    transport_daily = _FakeTelegramTransport(updates=[])
    client_daily = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_daily
    )
    spy_ai = _SpyAIAdvisor()
    pdf_exporter = _FakePdfExporter()

    # run_daily defaults to top_k=3, reserve_k=3 -> 6 CVs/PDFs ready, only top 3 notified
    rep = run_daily(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers_6)],
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        use_telegram=True,
        telegram_client=client_daily,
    )

    assert rep.collection_report is not None
    assert rep.collection_report.effective_top_k == 3
    assert rep.collection_report.effective_reserve_k == 3
    assert len(rep.collection_report.top_k_results) == 3
    assert len(rep.collection_report.reserve_results) == 3

    # 6 PDFs, 6 HTMLs, 6 drafts generated; Gemini and Chrome/PdfExporter each called 6 times
    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    assert len(list(paths.cv_dir.glob("*.pdf"))) == 6
    assert len(list(paths.cv_dir.glob("*.html"))) == 0
    assert len(list(paths.cv_html_dir.glob("*.html"))) == 6
    assert len(list(paths.drafts_dir.glob("*.md"))) == 6
    assert len(spy_ai.calls) == 6
    assert len(pdf_exporter.calls) == 6

    # Only top 3 are notified via Telegram and inserted in applications.csv
    assert len(rep.notifications) == 3
    assert all(n.sent and n.pdf_sent for n in rep.notifications)
    assert len([c for c in transport_daily.calls if c["method"] == "sendMessage"]) == 3
    assert len([c for c in transport_daily.calls if c["method"] == "sendDocument"]) == 3
    assert len(load_tracker_rows(paths.tracker_path)) == 3

    # Queue has 3 presented + 3 queued with pre-materialized paths already saved
    queue_records = load_candidates_queue(paths.candidates_queue_path)
    assert len(queue_records) == 6
    queued = [r for r in queue_records if r.status == "queued"]
    assert len(queued) == 3
    for q in queued:
        assert Path(q.draft_path).is_file()
        assert Path(q.cv_html_path).is_file()
        assert Path(q.cv_pdf_path).is_file()

    id_1 = rep.collection_report.top_k_results[0].offer.offer_id
    id_4 = queued[0].offer_id
    expected_pdf_4 = Path(queued[0].cv_pdf_path)

    # Press Descartar (d:<id_1>) in Telegram -> discards #1, removes buttons, promotes #4 reusing PDF
    # with ZERO new Gemini or PdfExporter calls!
    transport_discard = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 201,
                "callback_query": {
                    "id": "cb-discard-1",
                    "data": encode_callback_data(ACTION_DISCARD, id_1),
                    "message": {"message_id": 401, "chat": {"id": 987654321}},
                },
            }
        ]
    )
    client_discard = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_discard
    )

    sync_rep = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client_discard,
    )

    assert sync_rep.status == "ok"
    assert sync_rep.discarded_offer_ids == [id_1]
    assert sync_rep.promoted_offer_ids == [id_4]

    # CRITICAL: zero new calls to Gemini or Chrome/PdfExporter when reusing reserve #4!
    assert len(spy_ai.calls) == 6
    assert len(pdf_exporter.calls) == 6

    # Inline buttons removed, callback answered, and #4 card + PDF sent
    assert any(
        c["method"] == "answerCallbackQuery"
        and c["payload"]["callback_query_id"] == "cb-discard-1"
        for c in transport_discard.calls
    )
    assert any(
        c["method"] == "editMessageReplyMarkup"
        and c["payload"]["message_id"] == 401
        and c["payload"]["reply_markup"] == {"inline_keyboard": []}
        for c in transport_discard.calls
    )
    doc_calls = [c for c in transport_discard.calls if c["method"] == "sendDocument"]
    assert len(doc_calls) == 1
    assert doc_calls[0]["files"]["document"][0] == expected_pdf_4.name

    # Tracker updated: #1 descartada, #4 inserted with reused PDF path
    rows_by_id = {r["offer_id"]: r for r in load_tracker_rows(paths.tracker_path)}
    assert rows_by_id[id_1]["estado"] == STATUS_DISCARDED
    assert id_4 in rows_by_id
    assert Path(rows_by_id[id_4]["cv_pdf_path"]) == expected_pdf_4


def test_reserve_exhaustion_with_7_offers_materializes_7th_on_demand_and_handles_empty_queue(
    isolated_workspace: Path,
) -> None:
    offers_7 = _build_ranked_offers(7)
    transport_daily = _FakeTelegramTransport(updates=[])
    client_daily = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_daily
    )
    spy_ai = _SpyAIAdvisor()
    pdf_exporter = _FakePdfExporter()

    rep = run_daily(
        source="jobspy",
        base_dir=isolated_workspace,
        collectors=[_StubCollector("jobspy", offers_7)],
        top_k=3,
        reserve_k=3,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        use_telegram=True,
        telegram_client=client_daily,
    )

    assert rep.collection_report is not None
    assert len(rep.collection_report.top_k_results) == 3
    assert len(rep.collection_report.reserve_results) == 3
    assert rep.collection_report.queued_count == 4
    assert len(spy_ai.calls) == 6
    assert len(pdf_exporter.calls) == 6

    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    queue_records = load_candidates_queue(paths.candidates_queue_path)
    assert len(queue_records) == 7
    id_1, id_2, id_3, id_4, id_5, id_6, id_7 = [r.offer_id for r in queue_records]

    # #7 is NOT pre-materialized yet
    rec_7 = next(r for r in queue_records if r.offer_id == id_7)
    assert rec_7.draft_path == ""
    assert rec_7.cv_pdf_path == ""

    # Discard #1, #2, #3 -> promotes pre-materialized #4, #5, #6 with ZERO extra AI/PDF calls
    transport_reuses = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 301,
                "callback_query": {
                    "id": "cb-d-1",
                    "data": encode_callback_data(ACTION_DISCARD, id_1),
                    "message": {"message_id": 501, "chat": {"id": 987654321}},
                },
            },
            {
                "update_id": 302,
                "callback_query": {
                    "id": "cb-d-2",
                    "data": encode_callback_data(ACTION_DISCARD, id_2),
                    "message": {"message_id": 502, "chat": {"id": 987654321}},
                },
            },
            {
                "update_id": 303,
                "callback_query": {
                    "id": "cb-d-3",
                    "data": encode_callback_data(ACTION_DISCARD, id_3),
                    "message": {"message_id": 503, "chat": {"id": 987654321}},
                },
            },
        ]
    )
    client_reuses = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_reuses
    )
    sync_reuses = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client_reuses,
    )
    assert sync_reuses.promoted_offer_ids == [id_4, id_5, id_6]
    assert len(spy_ai.calls) == 6
    assert len(pdf_exporter.calls) == 6

    # Discard #4 -> exhausts reserve and materializes #7 ON DEMAND (1 extra AI + 1 extra PDF call!)
    # Discard #5 -> queue is now empty, confirms discard noting empty daily queue
    transport_7th = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 304,
                "callback_query": {
                    "id": "cb-d-4",
                    "data": encode_callback_data(ACTION_DISCARD, id_4),
                    "message": {"message_id": 504, "chat": {"id": 987654321}},
                },
            },
            {
                "update_id": 305,
                "callback_query": {
                    "id": "cb-d-5",
                    "data": encode_callback_data(ACTION_DISCARD, id_5),
                    "message": {"message_id": 505, "chat": {"id": 987654321}},
                },
            },
        ]
    )
    client_7th = TelegramBotClient(
        _sample_settings(chat_id="987654321"), transport=transport_7th
    )
    sync_7th = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client_7th,
    )

    assert sync_7th.discarded_offer_ids == [id_4, id_5]
    assert sync_7th.promoted_offer_ids == [id_7]
    assert len(spy_ai.calls) == 7
    assert spy_ai.calls[-1] == id_7
    assert len(pdf_exporter.calls) == 7
    assert len(list(paths.cv_dir.glob("*.pdf"))) == 7

    doc_calls_7 = [c for c in transport_7th.calls if c["method"] == "sendDocument"]
    assert len(doc_calls_7) == 1

    sent_texts = [
        c["payload"]["text"] for c in transport_7th.calls if c["method"] == "sendMessage"
    ]
    assert any("cola diaria está vacía" in t.lower() for t in sent_texts)


def test_parse_manual_cv_command_and_help_documents_cv() -> None:
    assert parse_manual_cv_command(
        "/cv Iberdrola | Risk Data Analyst\n\nRequisitos: SQL, Python, Power BI."
    ) == ("Iberdrola", "Risk Data Analyst", "Requisitos: SQL, Python, Power BI.")
    assert parse_manual_cv_command(
        "/cv@career_ops_bot IKEA | Junior Data Analyst\nSQL y Python en Madrid."
    ) == ("IKEA", "Junior Data Analyst", "SQL y Python en Madrid.")

    for bad_input in (
        "/cv",
        "/cv IKEA",
        "/cv IKEA | Data Analyst",
        "/cv IKEA | Data Analyst\n   \n  ",
        "/cv  | Data Analyst\nDescripción válida",
        "/cv IKEA |  \nDescripción válida",
        "/cv\nIKEA | Data Analyst\nDescripción válida",
    ):
        assert parse_manual_cv_command(bad_input) is None

    help_text = format_help_message()
    assert "/cv" in help_text
    assert "Empresa | Puesto" in help_text


def test_telegram_cv_command_fail_fast_never_calls_ai_or_generates_files(
    isolated_workspace: Path,
) -> None:
    transport = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 401,
                "message": {"chat": {"id": 987654321}, "text": "/cv IKEA sin separador\nDescripción"},
            },
            {
                "update_id": 402,
                "message": {"chat": {"id": 987654321}, "text": "/cv IKEA | Data Analyst"},
            },
            {
                "update_id": 403,
                "message": {"chat": {"id": 987654321}, "text": "/cv  | Data Analyst\nRequisitos SQL"},
            },
        ]
    )
    client = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport)
    spy_ai = _SpyAIAdvisor()
    pdf_exporter = _FakePdfExporter()

    report = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client,
    )

    assert report.processed_commands == 3
    assert report.errors == []
    assert spy_ai.calls == []
    assert pdf_exporter.calls == []

    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    assert list(paths.cv_dir.rglob("*")) == []
    assert [c["method"] for c in transport.calls] == [
        "getUpdates",
        "sendMessage",
        "sendMessage",
        "sendMessage",
    ]
    for call in transport.calls[1:]:
        assert "Empresa | Puesto" in call["payload"]["text"]
        assert "reply_markup" not in call["payload"]


def test_telegram_cv_command_generates_pdf_sends_document_and_isolates_daily_state(
    isolated_workspace: Path,
) -> None:
    paths = WorkspacePaths.from_base_dir(isolated_workspace)
    master_cv = load_master_cv(resolve_master_cv_path(isolated_workspace))
    expected_stem, _ = build_clean_cv_stem(
        master_cv, company="IKEA", title="Junior Data & BI Analyst"
    )

    transport = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 501,
                "message": {
                    "chat": {"id": 987654321},
                    "text": (
                        "/cv IKEA | Junior Data & BI Analyst\n\n"
                        "Buscamos perfil junior en Madrid con SQL, Python, Power BI y Excel."
                    ),
                },
            },
            {
                "update_id": 502,
                "message": {
                    "chat": {"id": 987654321},
                    "text": (
                        "/cv Repsol | Risk Analyst\n"
                        "Requisitos: análisis de riesgos, SQL y Power BI."
                    ),
                },
            },
        ]
    )
    client = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport)
    spy_ai = _SpyAIAdvisor()
    pdf_exporter = _FakePdfExporter()

    report = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client,
    )

    assert report.processed_commands == 2
    assert report.errors == []
    assert len(spy_ai.calls) == 2
    assert len(pdf_exporter.calls) == 2

    # Sends ONLY sendDocument (no offer card, no inline buttons)
    methods = [c["method"] for c in transport.calls]
    assert methods == ["getUpdates", "sendDocument", "sendDocument"]
    first_doc = transport.calls[1]
    assert first_doc["files"]["document"][0] == f"{expected_stem}.pdf"
    assert first_doc["files"]["document"][2] == "application/pdf"
    assert "Junior Data &amp; BI Analyst @ IKEA" in first_doc["payload"]["caption"]
    assert "reply_markup" not in first_doc["payload"]

    # Total isolation from daily queue, tracker, seen_offers, archive, inbox, drafts, notified_offers
    assert load_tracker_rows(paths.tracker_path) == []
    assert not paths.tracker_path.exists()
    assert load_candidates_queue(paths.candidates_queue_path) == []
    assert not paths.candidates_queue_path.exists()
    assert load_seen_offers(paths.seen_offers_path) == []
    assert not paths.seen_offers_path.exists()
    assert list(paths.archive_dir.glob("*.md")) == []
    assert [p for p in paths.inbox_dir.glob("*.md") if not p.name.endswith(".example.md")] == []
    assert list(paths.drafts_dir.glob("*.md")) == []
    tg_state = load_telegram_state(paths.telegram_state_path)
    assert tg_state.notified_offers == {}


def test_telegram_cv_command_guarantees_generation_even_when_offer_fails_scorer(
    isolated_workspace: Path,
) -> None:
    # Offer hits multiple red flags: blocked consultancy, senior title (Team Leader), Barcelona, short desc
    transport = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 601,
                "message": {
                    "chat": {"id": 987654321},
                    "text": (
                        "/cv Example Staffing Corp | Data & Machine Learning Team Leader\n"
                        "Posición presencial en Barcelona con 8+ años de experiencia."
                    ),
                },
            }
        ]
    )
    client = TelegramBotClient(_sample_settings(chat_id="987654321"), transport=transport)
    spy_ai = _SpyAIAdvisor()
    pdf_exporter = _FakePdfExporter()

    report = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client,
    )

    assert report.processed_commands == 1
    assert report.errors == []
    assert len(spy_ai.calls) == 1
    assert len(pdf_exporter.calls) == 1
    assert [c["method"] for c in transport.calls] == ["getUpdates", "sendDocument"]
    assert pdf_exporter.calls[0].is_file()

    # Also verify direct service call returns DESCARTAR result WITH materialized HTML + PDF
    direct_res = generate_manual_cv(
        "Example Staffing Corp",
        "Data & Machine Learning Team Leader",
        "Posición presencial en Barcelona con 8+ años.",
        base_dir=isolated_workspace,
        use_ai=False,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
    )
    assert direct_res.recommendation == "DESCARTAR"
    assert direct_res.cv_html_path is not None and direct_res.cv_html_path.is_file()
    assert direct_res.cv_pdf_path is not None and direct_res.cv_pdf_path.is_file()


def test_telegram_cv_command_security_html_escaping_and_error_resilience(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_token = "555666777:SECRET_TOKEN_SHOULD_NEVER_LEAK_12345"

    # 1. Unauthorized chat_id is strictly rejected before touching AI/PDF
    transport_unauth = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 701,
                "message": {
                    "chat": {"id": 111111111},
                    "text": "/cv Santander | Data Analyst\nRequisitos: SQL y Python.",
                },
            }
        ]
    )
    client_unauth = TelegramBotClient(
        _sample_settings(token=secret_token, chat_id="987654321"),
        transport=transport_unauth,
    )
    spy_ai = _SpyAIAdvisor()
    pdf_exporter = _FakePdfExporter()

    rep_unauth = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=True,
        ai_advisor=spy_ai,
        pdf_exporter=pdf_exporter,
        export_pdf=True,
        telegram_client=client_unauth,
    )
    assert rep_unauth.ignored_unauthorized == 1
    assert rep_unauth.processed_commands == 0
    assert spy_ai.calls == []
    assert pdf_exporter.calls == []
    assert [c["method"] for c in transport_unauth.calls] == ["getUpdates"]

    # 2. HTML escaping in manual caption
    caption = format_manual_cv_caption("Acme <ES> & Co", 'Data "Junior" <AI>')
    assert "&lt;ES&gt;" in caption
    assert "&amp;" in caption
    assert "&quot;Junior&quot;" in caption
    assert "&lt;AI&gt;" in caption

    # 3. Unexpected exception inside generate_manual_cv does NOT crash sync/watch and redacts token
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"Fallo inesperado <crítico> con bot{secret_token}")

    monkeypatch.setattr("career_ops.service.generate_manual_cv", _boom)

    transport_err = _FakeTelegramTransport(
        updates=[
            {
                "update_id": 702,
                "message": {
                    "chat": {"id": 987654321},
                    "text": "/cv Acme <ES> | Data <AI>\nRequisitos SQL y Python.",
                },
            },
            {
                "update_id": 703,
                "message": {
                    "chat": {"id": 987654321},
                    "text": "/help",
                },
            },
        ]
    )
    client_err = TelegramBotClient(
        _sample_settings(token=secret_token, chat_id="987654321"),
        transport=transport_err,
    )
    rep_err = sync_telegram(
        base_dir=isolated_workspace,
        use_ai=False,
        telegram_client=client_err,
    )

    # Both updates processed cleanly without raising (watch loop stays alive)
    assert rep_err.processed_commands == 2
    assert len(rep_err.errors) == 1
    assert secret_token not in rep_err.errors[0]
    assert "[REDACTED_TOKEN]" in rep_err.errors[0]

    msg_calls = [c for c in transport_err.calls if c["method"] == "sendMessage"]
    assert len(msg_calls) == 2
    err_msg = msg_calls[0]["payload"]["text"]
    assert secret_token not in err_msg
    assert "&lt;ES&gt;" in err_msg
    assert "&lt;AI&gt;" in err_msg
    assert "&lt;crítico&gt;" in err_msg
    assert "/cv" in msg_calls[1]["payload"]["text"]


