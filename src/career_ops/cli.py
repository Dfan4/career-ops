"""Unified command-line interface: python -m career_ops.cli."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

from career_ops.models import (
    QUEUE_STATUS_PRESENTED,
    QUEUE_STATUS_QUEUED,
    QUEUE_STATUS_SKIPPED,
    CandidateQueueRecord,
    CollectionReport,
    DailyRunReport,
    EvaluationResult,
    RefreshCVsReport,
    SkipResult,
    TelegramSyncReport,
)
from career_ops.service import (
    collect_offers,
    evaluate_inbox,
    evaluate_offer_file,
    get_candidate_queue,
    get_market_report,
    get_status,
    refresh_cvs,
    run_daily,
    skip_offer,
    sync_telegram,
    update_application,
)


def _format_evaluation(result: EvaluationResult, *, dry_run: bool) -> str:
    b = result.breakdown
    mode_tag = " [DRY-RUN]" if dry_run else ""
    lines = [
        f"=== {result.offer.title or 'Sin titulo'} @ {result.offer.company or 'Empresa desconocida'}{mode_tag} ===",
        f"Offer ID       : {result.offer.offer_id}",
        f"Recomendacion  : {result.recommendation} ({result.score}/100)",
        (
            f"Desglose       : Rol {b.role_score}/35 | Skills {b.skills_score}/35 | "
            f"Ubicacion {b.location_score}/15 | Exp {b.experience_score}/15 | "
            f"Bonus +{b.company_bonus}/8"
        ),
        f"Empresa        : {result.company_type} — {result.company_reason}",
        f"Roles          : {', '.join(result.matched_roles) or 'Ninguno'}",
        f"Skills OK      : {', '.join(result.matched_skills) or 'Ninguna'}",
        f"Gaps           : {', '.join(result.missing_skills) or 'Ninguno'}",
    ]
    if result.red_flags:
        lines.append("Alertas rojas  :")
        for rf in result.red_flags:
            lines.append(f"  - {rf}")
    if result.warnings:
        lines.append("Avisos         :")
        for w in result.warnings:
            lines.append(f"  - {w}")
    if result.clarification_questions:
        lines.append("Dudas (HITL)   :")
        for q in result.clarification_questions:
            lines.append(f"  - {q}")
    if not dry_run:
        lines.append(f"Archivo        : {result.archive_path}")
        lines.append(f"Ficha          : {result.draft_path}")
        lines.append(f"CV ATS HTML    : {result.cv_html_path or 'No generado (oferta descartada o sin master_cv)'}")
        if result.cv_pdf_path:
            lines.append(f"CV ATS PDF     : {result.cv_pdf_path}")
        elif result.cv_pdf_warning:
            lines.append(f"CV ATS PDF     : No generado ({result.cv_pdf_warning})")
        if result.ai_advisory is not None:
            adv = result.ai_advisory
            tok_parts = []
            if adv.input_tokens is not None:
                tok_parts.append(f"in={adv.input_tokens}")
            if adv.output_tokens is not None:
                tok_parts.append(f"out={adv.output_tokens}")
            tok_str = f" | tokens: {', '.join(tok_parts)}" if tok_parts else ""
            model_str = f" ({adv.model})" if adv.model else ""
            reason_str = f" — {adv.reason}" if adv.status != "ai_ok" and adv.reason else ""
            lines.append(f"Capa IA        : {adv.status}{model_str}{tok_str}{reason_str}")
    return "\n".join(lines)


def _format_collection_report(report: CollectionReport) -> str:
    mode_tag = " [DRY-RUN]" if report.dry_run else ""
    lines = [
        f"=== Ingesta automatica (source={report.source_filter}){mode_tag} ===",
        f"Recogidas      : {report.fetched_count}",
        f"Ignoradas emp. : {report.ignored_company_count}",
        f"Duplicadas     : {report.duplicate_count}",
        f"Nuevas         : {report.new_offers_count}",
    ]
    if report.evaluated and not report.dry_run:
        lines.append(f"Vistas (jsonl) : {report.seen_recorded_count}")
        lines.append(f"En cola (jsonl): {report.queued_count}")
        if report.reserve_results:
            lines.append(f"Reserva lista  : {len(report.reserve_results)} (ficha + CV pre-materializados)")
    if not report.dry_run:
        lines.append(f"Guardadas inbox: {len(report.saved_paths)}")

    if report.errors:
        lines.append(f"Errores parciales ({len(report.errors)}):")
        for err in report.errors:
            code_tag = f" [HTTP {err.status_code}]" if err.status_code else ""
            lines.append(f"  - {err.source} ({err.target}){code_tag}: {err.message}")

    if report.evaluated:
        lines.append("")
        lines.append(
            f"=== Top {report.effective_top_k} diario "
            f"(score >= {report.effective_min_score}, sin DESCARTAR) ==="
        )
        if not report.top_k_results:
            lines.append(
                f"  (ninguna oferta nueva supero el umbral de {report.effective_min_score} puntos)"
            )
        else:
            for idx, res in enumerate(report.top_k_results, start=1):
                lines.append(
                    f"  #{idx} [{res.score}/100 | {res.recommendation}] "
                    f"{res.offer.title or 'Sin titulo'} @ {res.offer.company or 'Empresa desconocida'} "
                    f"({res.offer.location or 'Sin ubicacion'})"
                )
                lines.append(f"     Offer ID : {res.offer.offer_id}")
                if res.offer.url:
                    lines.append(f"     URL      : {res.offer.url}")
                if not report.dry_run:
                    lines.append(f"     Ficha    : {res.draft_path}")
                    lines.append(f"     CV HTML  : {res.cv_html_path or 'No generado'}")
                    if res.cv_pdf_path:
                        lines.append(f"     CV PDF   : {res.cv_pdf_path}")
                    elif res.cv_pdf_warning:
                        lines.append(f"     CV PDF   : No generado ({res.cv_pdf_warning})")
                    if res.ai_advisory is not None:
                        lines.append(
                            f"     Capa IA  : {res.ai_advisory.status}"
                            + (f" ({res.ai_advisory.model})" if res.ai_advisory.model else "")
                        )
    elif report.collected_offers:
        lines.append("")
        lines.append("Ofertas nuevas detectadas:")
        for offer in report.collected_offers:
            lines.append(
                f"  - {offer.title or 'Sin titulo'} @ {offer.company or 'Empresa desconocida'} "
                f"[{offer.source}] ({offer.location or 'Sin ubicacion'})"
            )

    return "\n".join(lines)


def _format_skip_result(result: SkipResult) -> str:
    lines = [
        f"Oferta descartada: {result.skipped_offer_id}",
        (
            f"Actualizado      : cola={'si' if result.skipped_in_queue else 'no'} | "
            f"tracker={'si' if result.skipped_in_tracker else 'no'}"
        ),
    ]
    if result.promoted is None:
        lines.append("Promocion        : No quedan mas ofertas candidatas en cola por encima del umbral.")
    else:
        p = result.promoted
        lines.append("")
        lines.append(
            f"Promocionada     : [{p.score}/100 | {p.recommendation}] "
            f"{p.offer.title or 'Sin titulo'} @ {p.offer.company or 'Empresa desconocida'} "
            f"({p.offer.location or 'Sin ubicacion'})"
        )
        lines.append(f"  Offer ID       : {p.offer.offer_id}")
        if p.offer.url:
            lines.append(f"  URL            : {p.offer.url}")
        lines.append(f"  Archivo        : {p.archive_path}")
        lines.append(f"  Ficha          : {p.draft_path}")
        lines.append(f"  CV HTML        : {p.cv_html_path or 'No generado'}")
        if p.cv_pdf_path:
            lines.append(f"  CV PDF         : {p.cv_pdf_path}")
        elif p.cv_pdf_warning:
            lines.append(f"  CV PDF         : No generado ({p.cv_pdf_warning})")
        if p.ai_advisory is not None:
            lines.append(
                f"  Capa IA        : {p.ai_advisory.status}"
                + (f" ({p.ai_advisory.model})" if p.ai_advisory.model else "")
            )
        lines.append(f"  Restantes cola : {result.remaining_queued}")
    return "\n".join(lines)


def _format_queue(
    all_records: list[CandidateQueueRecord],
    *,
    show_all: bool = False,
) -> str:
    queued = [r for r in all_records if r.status == QUEUE_STATUS_QUEUED]
    presented = [r for r in all_records if r.status == QUEUE_STATUS_PRESENTED]
    skipped = [r for r in all_records if r.status == QUEUE_STATUS_SKIPPED]

    lines = [
        "=== Cola de reemplazo de candidatas ===",
        (
            f"Resumen        : {len(queued)} pendientes (queued) | "
            f"{len(presented)} presentadas | {len(skipped)} descartadas (skipped)"
        ),
    ]
    display = all_records if show_all else queued
    if not display:
        lines.append("  (No quedan ofertas pendientes en cola por encima del umbral.)")
        return "\n".join(lines)

    lines.append("")
    for idx, rec in enumerate(display, start=1):
        status_tag = f" | {rec.status}" if show_all else ""
        lines.append(
            f"  #{idx} [{rec.score}/100 | {rec.recommendation}{status_tag}] "
            f"{rec.title or 'Sin titulo'} @ {rec.company or 'Empresa desconocida'} "
            f"({rec.location or 'Sin ubicacion'})"
        )
        lines.append(f"     Offer ID : {rec.offer_id}")
        if rec.url:
            lines.append(f"     URL      : {rec.url}")
    return "\n".join(lines)


def _format_telegram_sync_report(report: TelegramSyncReport) -> str:
    lines = [
        "=== Sincronizacion Telegram ===",
        f"Estado         : {report.status} (habilitado={'si' if report.enabled else 'no'})",
        f"Updates leidos : {report.updates_fetched}",
        f"Botones        : {report.processed_callbacks}",
        f"Comandos       : {report.processed_commands}",
        f"Ignorados auth : {report.ignored_unauthorized}",
    ]
    if report.applied_offer_ids:
        lines.append(f"Aplicadas      : {', '.join(report.applied_offer_ids)}")
    if report.discarded_offer_ids:
        lines.append(f"Descartadas    : {', '.join(report.discarded_offer_ids)}")
    if report.skipped_offer_ids:
        lines.append(f"Saltadas       : {', '.join(report.skipped_offer_ids)}")
    if report.promoted_offer_ids:
        lines.append(f"Promocionadas  : {', '.join(report.promoted_offer_ids)}")
    if report.last_update_id is not None:
        lines.append(f"Ultimo update  : {report.last_update_id}")
    if report.errors:
        lines.append(f"Avisos/Errores ({len(report.errors)}):")
        for err in report.errors:
            lines.append(f"  - {err}")
    return "\n".join(lines)


def _format_daily_run_report(report: DailyRunReport) -> str:
    mode_tag = " [DRY-RUN]" if report.dry_run else ""
    lines = [
        f"=== Ejecucion diaria career-ops{mode_tag} ===",
        f"IA activa      : {'si' if report.use_ai else 'no'}",
        f"Telegram       : {'si' if report.telegram_enabled else 'no'}",
    ]
    if report.sync_report is not None:
        lines.append("")
        lines.append(_format_telegram_sync_report(report.sync_report))
    if report.collection_report is not None:
        lines.append("")
        lines.append(_format_collection_report(report.collection_report))
    if report.telegram_enabled and not report.dry_run:
        sent_count = sum(1 for n in report.notifications if n.sent)
        skipped_dup = sum(1 for n in report.notifications if n.skipped_already_notified)
        pdf_count = sum(1 for n in report.notifications if n.pdf_sent)
        lines.append("")
        lines.append("=== Notificaciones Telegram ===")
        lines.append(f"Enviadas       : {sent_count} (PDFs adjuntados: {pdf_count})")
        if skipped_dup:
            lines.append(f"Ya notificadas : {skipped_dup}")
        if report.zero_new_summary_sent:
            lines.append("Resumen 0 new  : enviado")
    if report.telegram_errors:
        lines.append("")
        lines.append(f"Errores Telegram ({len(report.telegram_errors)}):")
        for err in report.telegram_errors:
            lines.append(f"  - {err}")
    return "\n".join(lines)


def _format_refresh_cvs_report(report: RefreshCVsReport) -> str:
    mode_label = "pending (tracker + reserva)" if report.mode == "pending" else "offer-id"
    lines = [
        f"=== Regeneracion de CVs ({mode_label}) ===",
        f"IA activa          : {'si' if report.use_ai else 'no (--no-ai)'}",
        f"Objetivos          : {report.requested_count}",
        f"CVs regenerados    : {report.regenerated_count} (PDFs generados: {report.pdf_generated_count})",
        f"Omitidos sin fuente: {report.skipped_missing_archive_count}",
    ]
    if report.skipped_other_count:
        lines.append(f"Omitidos otros     : {report.skipped_other_count}")

    if not report.items:
        lines.append("  (No hay ofertas objetivo para regenerar.)")
        return "\n".join(lines)

    for item in report.items:
        if item.status == "regenerated":
            pdf_info = (
                f" | PDF: {item.cv_pdf_path}"
                if item.cv_pdf_path
                else (f" | PDF omitido: {item.cv_pdf_warning}" if item.cv_pdf_warning else "")
            )
            lines.append(
                f"  - [OK] {item.offer_id} ({item.origin}) -> HTML: {item.cv_html_path}{pdf_info}"
            )
        elif item.status == "skipped_missing_archive":
            lines.append(
                f"  - [OMITIDO] {item.offer_id} ({item.origin}): "
                f"{item.reason or 'archivo fuente no encontrado en data/archive/'}"
            )
        else:
            lines.append(
                f"  - [OMITIDO] {item.offer_id} ({item.origin}): {item.reason or item.status}"
            )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m career_ops.cli",
        description="career-ops: asistente local determinista Human-in-the-Loop para candidaturas.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # evaluate
    p_eval = sub.add_parser(
        "evaluate",
        help="Evalua una oferta (.md) o un directorio inbox (ignora *.example.md en directorios).",
    )
    p_eval.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Ruta a un archivo .md o directorio (por defecto data/inbox/).",
    )
    p_eval.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_eval.add_argument("--profile", type=Path, default=None, help="Ruta a profile.json.")
    p_eval.add_argument("--master-cv", type=Path, default=None, help="Ruta a master_cv.json.")
    p_eval.add_argument(
        "--dry-run",
        action="store_true",
        help="Evalua sin escribir en archive/, tracker/, outputs/drafts/ ni outputs/cv/.",
    )
    p_eval.add_argument(
        "--include-examples",
        action="store_true",
        help="Al escanear un directorio, incluir tambien archivos *.example.md.",
    )
    p_eval.add_argument(
        "--no-ai",
        dest="no_ai",
        action="store_true",
        help="Desactiva la capa de Gemini API y ejecuta en modo 100%% determinista.",
    )
    p_eval.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime el resultado estructurado en formato JSON.",
    )

    # status
    p_status = sub.add_parser(
        "status",
        help="Muestra el estado del tracker y el cupo semanal de candidaturas.",
    )
    p_status.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_status.add_argument("--tracker", type=Path, default=None, help="Ruta a applications.csv.")
    p_status.add_argument("--weekly-limit", type=int, default=None, help="Tope semanal (defecto perfil o 10).")

    # update
    p_update = sub.add_parser(
        "update",
        help="Actualiza campos manuales de una candidatura (estado, fecha_envio, cv_version, notas).",
    )
    p_update.add_argument("offer_id", help="Identificador determinista de la oferta.")
    p_update.add_argument("--estado", default=None, help="Nuevo estado (ej. enviada, entrevista, descartada).")
    p_update.add_argument("--fecha-envio", dest="fecha_envio", default=None, help="Fecha de envio YYYY-MM-DD.")
    p_update.add_argument(
        "--today",
        action="store_true",
        help="Asigna la fecha de hoy (YYYY-MM-DD) a fecha_envio.",
    )
    p_update.add_argument("--cv-version", dest="cv_version", default=None, help="Etiqueta o ruta de CV enviado.")
    p_update.add_argument("--notas", default=None, help="Notas manuales de seguimiento.")
    p_update.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_update.add_argument("--tracker", type=Path, default=None, help="Ruta a applications.csv.")

    # market
    p_market = sub.add_parser(
        "market",
        help="Radiografia de mercado: ranking de skills mas pedidas y gaps mas frecuentes.",
    )
    p_market.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_market.add_argument("--tracker", type=Path, default=None, help="Ruta a applications.csv.")
    p_market.add_argument("--top", type=int, default=15, help="Numero maximo de skills a mostrar.")

    # collect
    p_collect = sub.add_parser(
        "collect",
        help="Ingesta automatica desde JobSpy (Indeed/LinkedIn) y APIs publicas ATS (Greenhouse/Lever).",
    )
    p_collect.add_argument(
        "--source",
        choices=("all", "jobspy", "ats"),
        default="all",
        help="Fuente de ingesta: all, jobspy o ats (defecto: all).",
    )
    p_collect.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula la ingesta (y evaluacion si se pasa --evaluate) sin escribir ningun archivo.",
    )
    p_collect.add_argument(
        "--evaluate",
        action="store_true",
        help="Evalua ofertas nuevas en memoria, registra seen_offers.jsonl y persiste solo el Top-K diario.",
    )
    p_collect.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=None,
        help="Maximo de ofertas diarias a seleccionar/persistir (defecto: daily_top_k de configuracion, 3).",
    )
    p_collect.add_argument(
        "--reserve-k",
        dest="reserve_k",
        type=int,
        default=0,
        help="Ofertas adicionales en cola a pre-materializar (ficha + CV HTML/PDF) sin presentar todavia (defecto: 0).",
    )
    p_collect.add_argument(
        "--min-score",
        dest="min_score",
        type=int,
        default=None,
        help="Score minimo para entrar en el Top-K diario (defecto: min_score de configuracion, 70).",
    )
    p_collect.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ruta a collectors_config.json (fallback automatico a collectors_config.example.json).",
    )
    p_collect.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_collect.add_argument("--profile", type=Path, default=None, help="Ruta a profile.json.")
    p_collect.add_argument("--master-cv", type=Path, default=None, help="Ruta a master_cv.json.")
    p_collect.add_argument(
        "--no-ai",
        dest="no_ai",
        action="store_true",
        help="Desactiva la capa de Gemini API al materializar el Top-K.",
    )
    p_collect.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime el reporte de ingesta en formato JSON.",
    )

    # skip
    p_skip = sub.add_parser(
        "skip",
        help="Marca una oferta como rechazada (skipped/descartada) y promociona la siguiente candidata en cola.",
    )
    p_skip.add_argument("offer_id", help="Identificador determinista de la oferta a descartar.")
    p_skip.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_skip.add_argument("--profile", type=Path, default=None, help="Ruta a profile.json.")
    p_skip.add_argument("--master-cv", type=Path, default=None, help="Ruta a master_cv.json.")
    p_skip.add_argument(
        "--no-ai",
        dest="no_ai",
        action="store_true",
        help="Desactiva la capa de Gemini API al materializar la oferta promocionada.",
    )
    p_skip.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime el resultado estructurado en formato JSON.",
    )

    # queue
    p_queue = sub.add_parser(
        "queue",
        help="Muestra las ofertas candidatas pendientes en data/tracker/candidates_queue.jsonl.",
    )
    p_queue.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_queue.add_argument(
        "--all",
        dest="show_all",
        action="store_true",
        help="Muestra todas las entradas de la cola (incluyendo presented y skipped).",
    )
    p_queue.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime la cola en formato JSON.",
    )

    # telegram-sync
    p_tg = sub.add_parser(
        "telegram-sync",
        help="Procesa botones pendientes (Aplicada/Saltar/Descartar) y comandos simples de Telegram.",
    )
    p_tg.add_argument(
        "--watch",
        action="store_true",
        help="Mantiene el proceso escuchando updates de Telegram mientras el PC este encendido.",
    )
    p_tg.add_argument(
        "--poll-interval",
        dest="poll_interval",
        type=float,
        default=2.0,
        help="Segundos de pausa entre iteraciones en modo --watch (defecto: 2.0).",
    )
    p_tg.add_argument(
        "--long-poll-timeout",
        dest="long_poll_timeout",
        type=int,
        default=20,
        help="Timeout de long polling de getUpdates en modo --watch (defecto: 20s).",
    )
    p_tg.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_tg.add_argument("--profile", type=Path, default=None, help="Ruta a profile.json.")
    p_tg.add_argument("--master-cv", type=Path, default=None, help="Ruta a master_cv.json.")
    p_tg.add_argument(
        "--no-ai",
        dest="no_ai",
        action="store_true",
        help="Desactiva la capa de Gemini API si un Saltar promociona una oferta.",
    )
    p_tg.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime el resultado estructurado en formato JSON.",
    )

    # run-daily
    p_daily = sub.add_parser(
        "run-daily",
        help="Flujo completo diario: sync Telegram -> collect --source jobspy --evaluate -> notificacion Telegram.",
    )
    p_daily.add_argument(
        "--source",
        choices=("all", "jobspy", "ats"),
        default="jobspy",
        help="Fuente de ingesta diaria (defecto: jobspy).",
    )
    p_daily.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula la ejecucion sin escribir archivos ni enviar mensajes a Telegram.",
    )
    p_daily.add_argument(
        "--no-ai",
        dest="no_ai",
        action="store_true",
        help="Desactiva la capa de Gemini API tanto en telegram-sync como en collect.",
    )
    p_daily.add_argument(
        "--no-telegram",
        dest="no_telegram",
        action="store_true",
        help="Desactiva por completo el paso de sync y las notificaciones de Telegram.",
    )
    p_daily.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=None,
        help="Maximo de ofertas diarias a materializar (defecto: configuracion).",
    )
    p_daily.add_argument(
        "--reserve-k",
        dest="reserve_k",
        type=int,
        default=3,
        help="Ofertas adicionales en cola a pre-materializar (ficha + CV HTML/PDF) sin notificar todavia (defecto: 3).",
    )
    p_daily.add_argument(
        "--min-score",
        dest="min_score",
        type=int,
        default=None,
        help="Score minimo para entrar en el Top-K diario (defecto: configuracion).",
    )
    p_daily.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ruta a collectors_config.json.",
    )
    p_daily.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_daily.add_argument("--profile", type=Path, default=None, help="Ruta a profile.json.")
    p_daily.add_argument("--master-cv", type=Path, default=None, help="Ruta a master_cv.json.")
    p_daily.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime el reporte diario completo en formato JSON.",
    )

    # refresh-cvs
    p_refresh = sub.add_parser(
        "refresh-cvs",
        help="Regenera unicamente el HTML y PDF de ofertas ya evaluadas leyendo master_cv.json y data/archive/.",
    )
    refresh_target_group = p_refresh.add_mutually_exclusive_group()
    refresh_target_group.add_argument(
        "--pending",
        action="store_true",
        help="Regenera CVs de candidaturas pendientes del tracker y ofertas pre-materializadas en cola (defecto).",
    )
    refresh_target_group.add_argument(
        "--offer-id",
        dest="offer_id",
        default=None,
        help="Regenera unicamente el CV de esa oferta concreta.",
    )
    p_refresh.add_argument(
        "--no-ai",
        dest="no_ai",
        action="store_true",
        help="Regenera en modo 100%% determinista sin llamar a Gemini API.",
    )
    p_refresh.add_argument("--base-dir", type=Path, default=None, help="Directorio raiz del workspace.")
    p_refresh.add_argument("--profile", type=Path, default=None, help="Ruta a profile.json.")
    p_refresh.add_argument("--master-cv", type=Path, default=None, help="Ruta a master_cv.json.")
    p_refresh.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Imprime el resumen de regeneracion en formato JSON.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "evaluate":
            base_dir = args.base_dir or Path.cwd()
            if args.target is None:
                results = evaluate_inbox(
                    base_dir=base_dir,
                    profile_path=args.profile,
                    master_cv_path=args.master_cv,
                    dry_run=args.dry_run,
                    include_examples=args.include_examples,
                    use_ai=not args.no_ai,
                )
            else:
                target_path = Path(args.target)
                if not target_path.is_absolute():
                    candidate = base_dir / target_path
                    if candidate.exists():
                        target_path = candidate
                if target_path.is_dir():
                    results = evaluate_inbox(
                        inbox_dir=target_path,
                        base_dir=base_dir,
                        profile_path=args.profile,
                        master_cv_path=args.master_cv,
                        dry_run=args.dry_run,
                        include_examples=args.include_examples,
                        use_ai=not args.no_ai,
                    )
                else:
                    results = [
                        evaluate_offer_file(
                            target_path,
                            base_dir=base_dir,
                            profile_path=args.profile,
                            master_cv_path=args.master_cv,
                            dry_run=args.dry_run,
                            use_ai=not args.no_ai,
                        )
                    ]

            if args.output_json:
                print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
            elif not results:
                print("No se encontraron ofertas .md para evaluar.")
            else:
                for idx, res in enumerate(results):
                    if idx > 0:
                        print()
                    print(_format_evaluation(res, dry_run=args.dry_run))
            return 0

        if args.command == "status":
            st = get_status(
                base_dir=args.base_dir,
                tracker_path=args.tracker,
                weekly_limit=args.weekly_limit,
            )
            q = st.quota
            print(f"Tracker        : {st.tracker_path}")
            print(f"Total ofertas  : {st.total_offers}")
            print(
                f"Cupo semanal   : {q.sent_this_week}/{q.weekly_limit} "
                f"(semana {q.week_start} a {q.week_end}, restantes: {q.remaining})"
            )
            if q.quota_reached:
                print("AVISO          : Has alcanzado o superado el tope semanal de candidaturas.")
            print(f"Por recomend.  : {st.by_recommendation or {}}")
            print(f"Por estado     : {st.by_estado or {}}")
            return 0

        if args.command == "update":
            fecha_val = date.today().isoformat() if args.today else args.fecha_envio
            if all(v is None for v in (args.estado, fecha_val, args.cv_version, args.notas)):
                parser.error("Debes especificar al menos un campo a actualizar (--estado, --fecha-envio, --today, --cv-version o --notas).")
            rec = update_application(
                args.offer_id,
                estado=args.estado,
                fecha_envio=fecha_val,
                cv_version=args.cv_version,
                notas=args.notas,
                base_dir=args.base_dir,
                tracker_path=args.tracker,
            )
            print(
                f"Actualizada {rec.offer_id}: estado={rec.estado}, "
                f"fecha_envio={rec.fecha_envio or '-'}, cv_version={rec.cv_version or '-'}, "
                f"notas={rec.notas or '-'}"
            )
            return 0

        if args.command == "market":
            report = get_market_report(
                base_dir=args.base_dir,
                tracker_path=args.tracker,
                top_n=args.top,
            )
            print(f"Ofertas analizadas: {report.total_offers}")
            print("\nTop skills mas demandadas:")
            if not report.top_demanded_skills:
                print("  (sin datos todavia)")
            for item in report.top_demanded_skills:
                print(f"  - {item.skill}: {item.count} ({item.percentage}%)")

            print("\nTop gaps mas frecuentes:")
            if not report.top_missing_skills:
                print("  (sin gaps registrados)")
            for item in report.top_missing_skills:
                print(f"  - {item.skill}: {item.count} ({item.percentage}%)")
            return 0

        if args.command == "collect":
            report = collect_offers(
                source=args.source,
                base_dir=args.base_dir,
                collectors_config_path=args.config,
                profile_path=args.profile,
                master_cv_path=args.master_cv,
                dry_run=args.dry_run,
                evaluate=args.evaluate,
                top_k=args.top_k,
                reserve_k=args.reserve_k,
                min_score=args.min_score,
                use_ai=not args.no_ai,
            )
            if args.output_json:
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(_format_collection_report(report))
            return 0

        if args.command == "skip":
            skip_res = skip_offer(
                args.offer_id,
                base_dir=args.base_dir,
                profile_path=args.profile,
                master_cv_path=args.master_cv,
                use_ai=not args.no_ai,
            )
            if args.output_json:
                print(json.dumps(skip_res.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(_format_skip_result(skip_res))
            return 0

        if args.command == "queue":
            all_records = get_candidate_queue(
                base_dir=args.base_dir,
                include_all=True,
            )
            if args.output_json:
                payload = [
                    {k: v for k, v in r.to_dict().items() if k != "raw_markdown"}
                    for r in (
                        all_records
                        if args.show_all
                        else [r for r in all_records if r.status == QUEUE_STATUS_QUEUED]
                    )
                ]
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(_format_queue(all_records, show_all=args.show_all))
            return 0

        if args.command == "telegram-sync":
            sync_report = sync_telegram(
                base_dir=args.base_dir,
                profile_path=args.profile,
                master_cv_path=args.master_cv,
                use_ai=not args.no_ai,
                watch=args.watch,
                poll_interval=args.poll_interval,
                long_poll_timeout=args.long_poll_timeout,
            )
            if args.output_json:
                print(json.dumps(sync_report.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(_format_telegram_sync_report(sync_report))
            return 0

        if args.command == "run-daily":
            daily_report = run_daily(
                source=args.source,
                base_dir=args.base_dir,
                collectors_config_path=args.config,
                profile_path=args.profile,
                master_cv_path=args.master_cv,
                dry_run=args.dry_run,
                top_k=args.top_k,
                reserve_k=args.reserve_k,
                min_score=args.min_score,
                use_ai=not args.no_ai,
                use_telegram=not args.no_telegram,
            )
            if args.output_json:
                print(json.dumps(daily_report.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(_format_daily_run_report(daily_report))
            return 0

        if args.command == "refresh-cvs":
            refresh_report = refresh_cvs(
                offer_id=args.offer_id,
                pending=True if args.offer_id is None else False,
                base_dir=args.base_dir,
                profile_path=args.profile,
                master_cv_path=args.master_cv,
                use_ai=not args.no_ai,
            )
            if args.output_json:
                print(json.dumps(refresh_report.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(_format_refresh_cvs_report(refresh_report))
            return 0

    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
