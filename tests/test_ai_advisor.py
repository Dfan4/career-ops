"""Offline tests for hybrid Gemini AI advisor: PII scrub, Pydantic, guardrails, fallbacks, funnel, --no-ai."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from career_ops.ai_advisor import (
    _SYSTEM_INSTRUCTION,
    ApplicationFormAnswer,
    GapDefense,
    GeminiOfferAdvisor,
    HitlHint,
    InterviewPrep,
    OfferAIInsights,
    SemanticSummary,
    TailoredBullet,
    normalize_numeric_token,
    sanitize_master_cv_for_llm,
    validate_ai_cv_adaptations,
    validate_ai_headline,
)
from career_ops.cli import main as cli_main
from career_ops.collectors.base import BaseCollector
from career_ops.config import AISettings, DEFAULT_GEMINI_MODEL, load_ai_settings
from career_ops.cv_builder import select_verified_achievements_for_offer
from career_ops.models import (
    AI_STATUS_DISABLED,
    AI_STATUS_FALLBACK,
    AI_STATUS_OK,
    AIAdvisoryReport,
    CandidateProfile,
    CollectedOffer,
    CollectorBatchResult,
    CollectorsConfig,
    OfferInput,
)
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer
from career_ops.service import collect_offers, evaluate_offer_text, skip_offer


def _sample_offer_md(company: str = "Santander", title: str = "Junior Data & Risk Analyst") -> str:
    return f"""---
title: {title}
company: {company}
location: Madrid
modality: Híbrido
url: https://example.invalid/jobs/{company.lower()}
---
Buscamos {title} junior (0-2 años) en Madrid modalidad híbrida.
Requisitos obligatorios: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos, KRIs y reporting.
Valorable: dbt y Snowflake. Idiomas: español e inglés B2/C1.
"""


def _valid_insights_payload(selected_ids: list[str], bullet_texts: dict[str, str]) -> OfferAIInsights:
    first_id = selected_ids[0]
    return OfferAIInsights(
        semantic_summary=SemanticSummary(
            executive_summary="Rol junior híbrido en Madrid orientado a analítica de datos, SQL/Python y reporting de riesgos.",
            mandatory_requirements=["SQL", "Python", "Power BI", "Gestión de riesgos y KRIs"],
            nice_to_have_requirements=["dbt", "Snowflake"],
        ),
        hitl_hints=[
            HitlHint(
                topic="Stack valorable",
                evidence_quote="Valorable: dbt y Snowflake",
                guidance="dbt y Snowflake aparecen como valorables, no bloqueantes.",
            )
        ],
        tailored_headline="Data & Risk Analytics Analyst · SQL, Python & Power BI",
        tailored_cv_summary=(
            "Junior data and risk analyst with hands-on experience in SQL, Python, Power BI, and ETL "
            "building executive KPI dashboards and internal control workflows."
        ),
        tailored_bullets=[
            TailoredBullet(
                achievement_id=first_id,
                text=bullet_texts[first_id],
            )
        ],
        interview_prep=InterviewPrep(
            gap_defenses=[
                GapDefense(
                    gap="dbt / Snowflake",
                    defense_strategy="Destacar experiencia verificada en SQL (PostgreSQL) y pipelines ETL reproducibles en Python.",
                )
            ],
            form_answers=[
                ApplicationFormAnswer(
                    question="¿Por qué te interesa este puesto?",
                    suggested_answer="Combina analítica de datos en SQL y Python con seguimiento de KPIs y riesgos, áreas en las que tengo experiencia práctica.",
                ),
                ApplicationFormAnswer(
                    question="¿Cuál es tu experiencia con Power BI y SQL?",
                    suggested_answer="He desarrollado cuadros de mando ejecutivos en Power BI y consultas SQL en PostgreSQL con controles de calidad del dato.",
                ),
            ],
        ),
    )


def _fake_response(
    parsed: Any = None,
    *,
    text: str | None = None,
    in_tokens: int = 850,
    out_tokens: int = 420,
    finish_reason: str = "STOP",
    block_reason: str | None = None,
) -> Any:
    return SimpleNamespace(
        parsed=parsed,
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=in_tokens,
            candidates_token_count=out_tokens,
            total_token_count=in_tokens + out_tokens,
        ),
        prompt_feedback=(
            SimpleNamespace(block_reason=block_reason) if block_reason is not None else None
        ),
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
    )


def test_sanitize_master_cv_scrubs_pii_everywhere_before_llm(sample_master_cv: dict) -> None:
    dirty_cv = deepcopy(sample_master_cv)
    dirty_cv["candidate"]["address"] = "Calle Mayor 123, 28013 Madrid"
    dirty_cv["summaries"]["default"] += " Contactar en alex.navarro.example@email.invalid o +34 612 345 678."
    dirty_cv["experiences"][0]["achievements"][0]["text"] += (
        " Demo en https://personal-site.invalid/alex y github.com/alex-navarro-example."
    )
    dirty_cv["projects"][0]["context"] += " · linkedin.com/in/alex-navarro-example · 699 888 777"
    dirty_cv["education"][0]["details"] += " Alumno Alex Navarro Gómez."

    sanitized = sanitize_master_cv_for_llm(dirty_cv)
    serialized = json.dumps(sanitized, ensure_ascii=False)

    assert "candidate" not in sanitized
    for secret in (
        "Alex Navarro",
        "alex.navarro.example@email.invalid",
        "+34 600 000 000",
        "+34 612 345 678",
        "699 888 777",
        "Calle Mayor 123",
        "linkedin.com/in/alex-navarro-example",
        "github.com/alex-navarro-example",
        "https://personal-site.invalid/alex",
    ):
        assert secret not in serialized

    # Verified technical metrics and skills remain intact
    assert "65%" in serialized
    assert "150,000" in serialized
    assert "PostgreSQL" in serialized


def test_guardrail_validates_per_achievement_metrics_tech_and_companies(
    sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    # Verify thousand-separator normalization
    assert normalize_numeric_token("7.000") == normalize_numeric_token("7,000") == normalize_numeric_token("7000")
    assert normalize_numeric_token("150.000") == normalize_numeric_token("150,000") == normalize_numeric_token("150000")

    result = score_offer(parse_offer(OfferInput(raw_text=_sample_offer_md(company="Santander"))), sample_profile)
    selected = select_verified_achievements_for_offer(result, sample_master_cv)
    by_id = {b["id"]: b["text"] for b in selected}
    assert "exp_risk_1" in by_id  # contains 150,000
    assert "exp_bi_1" in by_id    # contains 6 and 65%
    assert "exp_bi_2" in by_id    # contains 12 and 40%
    assert "exp_bi_3" in by_id    # contains 8

    insights = OfferAIInsights(
        semantic_summary=SemanticSummary(executive_summary="Resumen válido."),
        hitl_hints=[],
        # Summary tries to sneak unverified tech 'Snowflake' -> must be rejected
        tailored_cv_summary="Junior data analyst with experience in SQL, Python, and Snowflake for BI.",
        tailored_bullets=[
            # Valid English rewrite preserving 150.000 (equivalent to 150,000) and full detail
            TailoredBullet(
                achievement_id="exp_risk_1",
                text=(
                    "Automated Risk Testing: Implemented automated SQL and Python analytical controls "
                    "across 150.000 operational records to detect anomalies and strengthen Risk & Data Quality."
                ),
            ),
            # Hallucinated metric: invents 95% instead of 65% -> MUST BE REJECTED
            TailoredBullet(
                achievement_id="exp_bi_1",
                text="Executive BI Dashboards: Designed 6 executive Power BI dashboards (DAX and Power Query), cutting reporting time by 95%.",
            ),
            # Hallucinated unverified technology: injects dbt -> MUST BE REJECTED
            TailoredBullet(
                achievement_id="exp_bi_2",
                text="SQL & Python Consolidation: Built SQL, Python, and dbt models across 12 daily sources, cutting reconciliation incidents by 40%.",
            ),
            # Hallucinated external company (offer.company = Santander) -> MUST BE REJECTED
            TailoredBullet(
                achievement_id="exp_bi_3",
                text="Reporting Automation: Automated monthly operational reports at Santander using Excel and Power Automate, saving 8 hours per week.",
            ),
            # Unknown achievement_id -> MUST BE REJECTED
            TailoredBullet(
                achievement_id="invented_id_99",
                text="Led global cloud migration on AWS.",
            ),
        ],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )

    val_summary, val_bullets, warnings = validate_ai_cv_adaptations(
        insights,
        master_cv=sample_master_cv,
        result=result,
        selected_achievements=selected,
        profile=sample_profile,
    )

    assert val_summary is None
    assert list(val_bullets.keys()) == ["exp_risk_1"]
    assert "150.000" in val_bullets["exp_risk_1"]
    assert "exp_bi_1" not in val_bullets
    assert "exp_bi_2" not in val_bullets
    assert "exp_bi_3" not in val_bullets
    assert "invented_id_99" not in val_bullets
    assert len(warnings) >= 5


def test_guardrail_enforces_english_only_no_invented_years_granular_cloud_and_no_shortening(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    # System prompt explicitly enforces English-only CV output and zero invented years
    assert "ENGLISH-ONLY" in _SYSTEM_INSTRUCTION.upper()
    assert "tailored_headline" in _SYSTEM_INSTRUCTION
    assert "años de experiencia" in _SYSTEM_INSTRUCTION.lower()

    cv_with_aws = deepcopy(sample_master_cv)
    cv_with_aws["skills_by_category"]["BI & Cloud"] = [
        "Power BI (DAX)",
        "Corporate cloud environment (AWS)",
    ]
    result = score_offer(
        parse_offer(OfferInput(raw_text=_sample_offer_md(company="Santander"))),
        sample_profile,
    )
    selected = select_verified_achievements_for_offer(result, cv_with_aws)
    by_id = {b["id"]: b["text"] for b in selected}
    assert "exp_bi_1" in by_id
    assert "exp_bi_2" in by_id

    # 1. Valid English tailored_headline passes
    ok_headline, ok_warns = validate_ai_headline(
        "Risk & Control Analytics · SQL, Python & Power BI",
        master_cv=cv_with_aws,
        result=result,
        profile=sample_profile,
    )
    assert ok_headline == "Risk & Control Analytics · SQL, Python & Power BI"
    assert ok_warns == []

    # 2. Granular cloud check: having AWS verified still rejects Azure/GCP/Databricks
    bad_cloud_hl, cloud_warns = validate_ai_headline(
        "Data & BI Analyst · Python, SQL, Azure & Power BI",
        master_cv=cv_with_aws,
        result=result,
        profile=sample_profile,
    )
    assert bad_cloud_hl is None
    assert any("Azure" in w for w in cloud_warns)

    # 3. Spanish headline rejected by English-only guardrail
    bad_es_hl, es_warns = validate_ai_headline(
        "Analista de Riesgos y Datos · SQL y Python",
        master_cv=cv_with_aws,
        result=result,
        profile=sample_profile,
    )
    assert bad_es_hl is None
    assert any("English-only" in w for w in es_warns)

    # 4. Invented years of experience rejected in headline, summary, and bullets
    bad_years_hl, yr_hl_warns = validate_ai_headline(
        "Data Analyst with 2+ years of experience · SQL & Python",
        master_cv=cv_with_aws,
        result=result,
        profile=sample_profile,
    )
    assert bad_years_hl is None
    assert any("años de experiencia" in w for w in yr_hl_warns)

    insights_bad = OfferAIInsights(
        semantic_summary=SemanticSummary(executive_summary="Resumen en español permitido."),
        hitl_hints=[],
        tailored_headline="Data Analyst · SQL & Python",
        # Spelled-out invented years of experience in summary -> rejected
        tailored_cv_summary="Analytical graduate with two years of experience in SQL, Python, and Power BI.",
        tailored_bullets=[
            # Spanish leak in bullet -> rejected
            TailoredBullet(
                achievement_id="exp_bi_1",
                text="Diseñé 6 cuadros de mando ejecutivos en Power BI (DAX y Power Query) reduciendo el tiempo de preparación en un 65%.",
            ),
            # Destructive over-shortening (<65% length) -> rejected
            TailoredBullet(
                achievement_id="exp_bi_2",
                text="Built SQL and Python scripts for 12 sources cutting issues by 40%.",
            ),
        ],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )

    val_summary, val_bullets, warns = validate_ai_cv_adaptations(
        insights_bad,
        master_cv=cv_with_aws,
        result=result,
        selected_achievements=selected,
        profile=sample_profile,
    )
    assert val_summary is None
    assert val_bullets == {}
    assert any("años de experiencia" in w for w in warns)
    assert any("English-only" in w for w in warns)
    assert any("recorte excesivo" in w for w in warns)

    # 5. Spanish summary rejected by English-only guardrail
    insights_es_sum = OfferAIInsights(
        semantic_summary=SemanticSummary(executive_summary="Resumen válido."),
        hitl_hints=[],
        tailored_cv_summary="Analista junior con experiencia en SQL, Python y Power BI para cuadros de mando.",
        tailored_bullets=[],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )
    val_es_sum, _, es_sum_warns = validate_ai_cv_adaptations(
        insights_es_sum,
        master_cv=cv_with_aws,
        result=result,
        selected_achievements=selected,
        profile=sample_profile,
    )
    assert val_es_sum is None
    assert any("English-only" in w for w in es_sum_warns)


def test_advisor_success_observability_and_tolerant_form_answers(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    captured_prompts: list[str] = []

    def _fake_generate(model: str, system_inst: str, user_prompt: str) -> Any:
        captured_prompts.append(user_prompt)
        raw_res = score_offer(parse_offer(OfferInput(raw_text=_sample_offer_md())), sample_profile)
        selected = select_verified_achievements_for_offer(raw_res, sample_master_cv)
        by_id = {b["id"]: b["text"] for b in selected}
        insights = _valid_insights_payload(list(by_id.keys()), by_id)
        # Return 4 form_answers to verify tolerant trimming to max 3 without failing
        insights.interview_prep.form_answers.extend(
            [
                ApplicationFormAnswer(question="P3", suggested_answer="R3 verificada."),
                ApplicationFormAnswer(question="P4", suggested_answer="R4 extra recortada."),
            ]
        )
        return _fake_response(parsed=insights, in_tokens=1100, out_tokens=480)

    advisor = GeminiOfferAdvisor(
        settings=AISettings(api_key="test-fake-key", model="gemini-3.5-flash-lite", enabled=True),
        generate_fn=_fake_generate,
    )

    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert len(captured_prompts) == 1
    # Ensure PII was NOT sent to Gemini, yet IS rendered locally in HTML CV
    assert "alex.navarro.example@email.invalid" not in captured_prompts[0]
    assert "+34 600 000 000" not in captured_prompts[0]
    assert res.cv_html_path is not None
    html = res.cv_html_path.read_text(encoding="utf-8")
    assert "alex.navarro.example@email.invalid" in html
    assert "Alex Navarro Gómez" in html

    # Observability in EvaluationResult and outputs/drafts/<offer_id>.md
    assert res.ai_advisory is not None
    assert res.ai_advisory.status == AI_STATUS_OK
    assert res.ai_advisory.model == "gemini-3.5-flash-lite"
    assert res.ai_advisory.input_tokens == 1100
    assert res.ai_advisory.output_tokens == 480
    assert res.ai_advisory.total_tokens == 1580
    assert len(res.ai_advisory.interview_prep["form_answers"]) == 3

    assert res.draft_path is not None
    draft_md = res.draft_path.read_text(encoding="utf-8")
    assert "estado=`ai_ok`" in draft_md
    assert "modelo=`gemini-3.5-flash-lite`" in draft_md
    assert "in=1100, out=480, total=1580" in draft_md
    assert "Lectura semántica del rol (IA)" in draft_md
    assert "Pistas contextuales HITL" in draft_md
    assert "Auditoría rápida de adaptación CV (IA)" in draft_md
    assert "Defensa de gaps reales (IA)" in draft_md
    assert "Respuestas cortas sugeridas para formulario de aplicación (IA)" in draft_md


@pytest.mark.parametrize(
    "scenario,api_key,gen_fn,expected_reason_fragment",
    [
        ("missing_key", None, None, "GEMINI_API_KEY"),
        ("rate_limit_429", "secret-key-xyz", lambda m, s, u: (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED")), "429"),
        ("timeout", "secret-key-xyz", lambda m, s, u: (_ for _ in ()).throw(TimeoutError("deadline exceeded")), "Timeout"),
        ("network_error", "secret-key-xyz", lambda m, s, u: (_ for _ in ()).throw(ConnectionError("DNS failure secret-key-xyz")), "ConnectionError"),
        ("invalid_json", "secret-key-xyz", lambda m, s, u: _fake_response(parsed=None, text="{broken json"), "JSON"),
        ("pydantic_validation_error", "secret-key-xyz", lambda m, s, u: _fake_response(parsed=None, text='{"semantic_summary": "wrong-type"}'), "Pydantic"),
        ("empty_response", "secret-key-xyz", lambda m, s, u: _fake_response(parsed=None, text="   "), "vacía"),
        ("safety_block", "secret-key-xyz", lambda m, s, u: _fake_response(parsed=None, text="", finish_reason="SAFETY"), "seguridad"),
        ("prompt_block", "secret-key-xyz", lambda m, s, u: _fake_response(parsed=None, text="", block_reason="PROHIBITED_CONTENT"), "seguridad"),
    ],
)
def test_advisor_complete_fallback_without_breaking_pipeline_or_leaking_key(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    scenario: str,
    api_key: str | None,
    gen_fn: Any,
    expected_reason_fragment: str,
) -> None:
    advisor = GeminiOfferAdvisor(
        settings=AISettings(api_key=api_key, model="gemini-3.5-flash-lite", enabled=True),
        generate_fn=gen_fn,
    )
    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert res.ai_advisory is not None
    assert res.ai_advisory.status == AI_STATUS_FALLBACK
    assert expected_reason_fragment.lower() in res.ai_advisory.reason.lower()
    if api_key:
        assert api_key not in res.ai_advisory.reason
    # Deterministic artifacts remain completely intact
    assert res.cv_html_path is not None and res.cv_html_path.is_file()
    assert res.draft_path is not None and res.draft_path.is_file()
    draft_text = res.draft_path.read_text(encoding="utf-8")
    assert "estado=`fallback_deterministic`" in draft_text
    if api_key:
        assert api_key not in draft_text


def test_cost_funnel_calls_ai_only_for_top_k_and_skip_promotion(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
) -> None:
    class _CountingAdvisor:
        def __init__(self) -> None:
            self.called_offer_ids: list[str] = []

        def advise(self, result, master_cv, selected_achievements, *, profile=None) -> AIAdvisoryReport:
            self.called_offer_ids.append(result.offer.offer_id)
            return AIAdvisoryReport(
                status=AI_STATUS_OK,
                model="gemini-3.5-flash-lite",
                reason="ok",
                input_tokens=500,
                output_tokens=200,
                total_tokens=700,
            )

    class _BatchCollector(BaseCollector):
        name = "jobspy"

        def __init__(self, offers: list[CollectedOffer]) -> None:
            self._offers = offers

        def collect(self, config: CollectorsConfig) -> CollectorBatchResult:
            return CollectorBatchResult(offers=list(self._offers))

    desc = (
        "Buscamos perfil junior (0-2 años) en Madrid modalidad híbrida. "
        "Stack: SQL, Python, Power BI, Excel, ETL, gestión de riesgos, KPIs y reporting. Español e inglés B2."
    )
    offers = [
        CollectedOffer("Junior Data & BI Analyst", "Roche", "Madrid", "Híbrido", "https://example.invalid/1", "jobspy:indeed", desc),
        CollectedOffer("Junior Data & Risk Analyst", "Amadeus", "Madrid", "Híbrido", "https://example.invalid/2", "jobspy:indeed", desc),
        CollectedOffer("Junior Operations Analyst", "Mapfre", "Madrid", "Híbrido", "https://example.invalid/3", "jobspy:indeed", desc),
        CollectedOffer("Junior BI Analyst", "Iberdrola", "Madrid", "Híbrido", "https://example.invalid/4", "jobspy:indeed", desc),
        # Discarded offer (blocked consultancy) -> must NEVER trigger AI
        CollectedOffer("Junior Data Analyst", "Example Staffing Corp", "Madrid", "Híbrido", "https://example.invalid/5", "jobspy:indeed", desc),
    ]

    advisor = _CountingAdvisor()
    report = collect_offers(
        source="all",
        base_dir=isolated_workspace,
        profile=sample_profile,
        collectors=[_BatchCollector(offers)],
        dry_run=False,
        evaluate=True,
        top_k=2,
        min_score=70,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert len(report.top_k_results) == 2
    assert len(advisor.called_offer_ids) == 2
    assert set(advisor.called_offer_ids) == {r.offer.offer_id for r in report.top_k_results}

    # Promoting 1 offer via skip_offer invokes AI exactly once for the promoted offer
    first_id = report.top_k_results[0].offer.offer_id
    skip_res = skip_offer(
        first_id,
        base_dir=isolated_workspace,
        profile=sample_profile,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )
    assert skip_res.promoted is not None
    assert len(advisor.called_offer_ids) == 3
    assert advisor.called_offer_ids[-1] == skip_res.promoted.offer.offer_id


def test_cli_no_ai_flag_disables_gemini_and_records_status(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Even if GEMINI_API_KEY is present in env, --no-ai must prevent any AI call
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-never-called")

    offer_file = isolated_workspace / "data" / "inbox" / "roche_no_ai.md"
    offer_file.write_text(_sample_offer_md(company="Roche"), encoding="utf-8")

    rc = cli_main(
        [
            "evaluate",
            str(offer_file),
            "--base-dir",
            str(isolated_workspace),
            "--no-ai",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["ai_advisory"]["status"] == AI_STATUS_DISABLED

    draft_text = Path(payload[0]["draft_path"]).read_text(encoding="utf-8")
    assert "estado=`disabled`" in draft_text

    # Also verify AISettings repr never exposes api_key
    settings = load_ai_settings(isolated_workspace, use_ai=True)
    assert settings.api_key == "dummy-key-never-called"
    assert "dummy-key-never-called" not in repr(settings)


def test_google_genai_sdk_schema_and_http_options_compatibility_offline() -> None:
    from google.genai import _transformers, types

    http_opts = types.HttpOptions(timeout=30_000)
    assert http_opts.timeout == 30_000

    config = types.GenerateContentConfig(
        system_instruction="Test instruction",
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=OfferAIInsights,
    )
    assert config.response_mime_type == "application/json"

    schema = _transformers.t_schema(None, OfferAIInsights)
    assert schema is not None
    assert "semantic_summary" in (schema.properties or {})
    assert "tailored_headline" in (schema.properties or {})
    assert "tailored_bullets" in (schema.properties or {})
    assert "interview_prep" in (schema.properties or {})


def test_default_model_and_optional_fallback_model_env_loading(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"

    settings_default = load_ai_settings(isolated_workspace, use_ai=True)
    assert settings_default.model == "gemini-3.5-flash-lite"
    assert settings_default.fallback_model is None

    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
    settings_with_fallback = load_ai_settings(isolated_workspace, use_ai=True)
    assert settings_with_fallback.model == "gemini-3.5-flash-lite"
    assert settings_with_fallback.fallback_model == "gemini-3.6-flash"


def test_advisor_retries_503_unavailable_with_injectable_sleep_and_succeeds(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    called_models: list[str] = []
    sleep_delays: list[float] = []

    raw_res = score_offer(parse_offer(OfferInput(raw_text=_sample_offer_md())), sample_profile)
    selected = select_verified_achievements_for_offer(raw_res, sample_master_cv)
    by_id = {b["id"]: b["text"] for b in selected}
    valid_insights = _valid_insights_payload(list(by_id.keys()), by_id)

    def _flaky_503_generate(model: str, system_inst: str, user_prompt: str) -> Any:
        called_models.append(model)
        if len(called_models) <= 2:
            raise RuntimeError("503 UNAVAILABLE: model overloaded")
        return _fake_response(parsed=valid_insights, in_tokens=900, out_tokens=300)

    advisor = GeminiOfferAdvisor(
        settings=AISettings(
            api_key="test-fake-key",
            model="gemini-3.5-flash-lite",
            fallback_model="gemini-3.6-flash",
            enabled=True,
        ),
        generate_fn=_flaky_503_generate,
        sleep_fn=sleep_delays.append,
    )

    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert called_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert sleep_delays == [1.0, 2.0]
    assert res.ai_advisory is not None
    assert res.ai_advisory.status == AI_STATUS_OK
    assert res.ai_advisory.model == "gemini-3.5-flash-lite"


@pytest.mark.parametrize(
    "primary_error,expected_calls,expected_sleeps",
    [
        (
            RuntimeError("503 UNAVAILABLE: service temporarily unavailable"),
            [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.6-flash",
            ],
            [1.0, 2.0],
        ),
        (
            RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded"),
            [
                "gemini-3.5-flash-lite",
                "gemini-3.6-flash",
            ],
            [],
        ),
    ],
)
def test_advisor_switches_to_fallback_model_on_503_exhaustion_or_429(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
    primary_error: Exception,
    expected_calls: list[str],
    expected_sleeps: list[float],
) -> None:
    called_models: list[str] = []
    sleep_delays: list[float] = []

    raw_res = score_offer(parse_offer(OfferInput(raw_text=_sample_offer_md())), sample_profile)
    selected = select_verified_achievements_for_offer(raw_res, sample_master_cv)
    by_id = {b["id"]: b["text"] for b in selected}
    valid_insights = _valid_insights_payload(list(by_id.keys()), by_id)

    def _fallback_generate(model: str, system_inst: str, user_prompt: str) -> Any:
        called_models.append(model)
        if model == "gemini-3.5-flash-lite":
            raise primary_error
        return _fake_response(parsed=valid_insights, in_tokens=1000, out_tokens=350)

    advisor = GeminiOfferAdvisor(
        settings=AISettings(
            api_key="test-fake-key",
            model="gemini-3.5-flash-lite",
            fallback_model="gemini-3.6-flash",
            enabled=True,
        ),
        generate_fn=_fallback_generate,
        sleep_fn=sleep_delays.append,
    )

    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert called_models == expected_calls
    assert sleep_delays == expected_sleeps
    assert res.ai_advisory is not None
    assert res.ai_advisory.status == AI_STATUS_OK
    assert res.ai_advisory.model == "gemini-3.6-flash"
    assert res.draft_path is not None
    draft_md = res.draft_path.read_text(encoding="utf-8")
    assert "estado=`ai_ok`" in draft_md
    assert "modelo=`gemini-3.6-flash`" in draft_md


def test_advisor_falls_back_deterministic_and_records_both_models_when_both_fail(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
) -> None:
    called_models: list[str] = []
    sleep_delays: list[float] = []
    secret_key = "secret-key-do-not-leak"

    def _both_fail_generate(model: str, system_inst: str, user_prompt: str) -> Any:
        called_models.append(model)
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError(f"503 UNAVAILABLE for {secret_key}")
        raise RuntimeError(f"429 RESOURCE_EXHAUSTED for {secret_key}")

    advisor = GeminiOfferAdvisor(
        settings=AISettings(
            api_key=secret_key,
            model="gemini-3.5-flash-lite",
            fallback_model="gemini-3.6-flash",
            enabled=True,
        ),
        generate_fn=_both_fail_generate,
        sleep_fn=sleep_delays.append,
    )

    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert called_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
    ]
    assert sleep_delays == [1.0, 2.0]
    assert res.ai_advisory is not None
    assert res.ai_advisory.status == AI_STATUS_FALLBACK
    assert "gemini-3.5-flash-lite" in res.ai_advisory.model
    assert "gemini-3.6-flash" in res.ai_advisory.model
    assert "503" in res.ai_advisory.reason
    assert "429" in res.ai_advisory.reason
    assert secret_key not in res.ai_advisory.reason

    assert res.cv_html_path is not None and res.cv_html_path.is_file()
    assert res.draft_path is not None and res.draft_path.is_file()
    draft_md = res.draft_path.read_text(encoding="utf-8")
    assert "estado=`fallback_deterministic`" in draft_md
    assert "gemini-3.5-flash-lite" in draft_md
    assert "gemini-3.6-flash" in draft_md
    assert "Auditoría rápida de adaptación CV (IA)" not in draft_md
    assert secret_key not in draft_md


def test_draft_section4_quick_cv_audit_shows_applied_changes_and_guardrail_warnings(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    raw_res = score_offer(parse_offer(OfferInput(raw_text=_sample_offer_md())), sample_profile)
    selected = select_verified_achievements_for_offer(raw_res, sample_master_cv)
    by_id = {b["id"]: b["text"] for b in selected}
    assert "exp_risk_1" in by_id
    assert "exp_bi_1" in by_id

    tailored_headline = "Risk & Data Analytics Analyst · SQL, Python & Power BI"
    tailored_summary = (
        "Junior data and risk analyst with verified experience in SQL, Python, Power BI, and ETL."
    )
    accepted_bullet = (
        "Automated Risk Testing: Implemented automated SQL and Python data quality controls across "
        "150,000 operational records to strengthen Risk & Reporting."
    )
    rejected_bullet = (
        "Executive BI Dashboards: Designed 6 Power BI and Snowflake dashboards cutting prep time by 99%."
    )

    insights = OfferAIInsights(
        semantic_summary=SemanticSummary(
            executive_summary="Rol junior de datos y riesgos en Madrid.",
            mandatory_requirements=["SQL", "Python", "Power BI"],
            nice_to_have_requirements=["Snowflake"],
        ),
        hitl_hints=[],
        tailored_headline=tailored_headline,
        tailored_cv_summary=tailored_summary,
        tailored_bullets=[
            TailoredBullet(achievement_id="exp_risk_1", text=accepted_bullet),
            TailoredBullet(achievement_id="exp_bi_1", text=rejected_bullet),
        ],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )

    advisor = GeminiOfferAdvisor(
        settings=AISettings(api_key="test-fake-key", model="gemini-3.5-flash-lite", enabled=True),
        generate_fn=lambda m, s, u: _fake_response(parsed=insights),
    )

    res = evaluate_offer_text(
        _sample_offer_md(),
        base_dir=isolated_workspace,
        profile=sample_profile,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )

    assert res.ai_advisory is not None
    assert res.ai_advisory.status == AI_STATUS_OK
    assert res.ai_advisory.tailored_headline == tailored_headline
    assert res.draft_path is not None
    draft_md = res.draft_path.read_text(encoding="utf-8")

    # Isolate Section 4 to verify the quick CV audit lives inside Section 4
    sec4_start = draft_md.index("## 4. Bloque de adaptación de CV")
    sec5_start = draft_md.index("## 5. Plantilla de preparación de entrevista")
    sec4 = draft_md[sec4_start:sec5_start]

    assert "Auditoría rápida de adaptación CV (IA)" in sec4
    assert tailored_headline in sec4
    assert tailored_summary in sec4
    assert "`exp_risk_1`" in sec4
    assert accepted_bullet in sec4
    assert "`exp_bi_1`" not in sec4
    assert "Guardrails anti-alucinación" in sec4
    assert "exp_bi_1" in sec4


def test_system_instruction_and_schema_do_not_induce_meta_labels() -> None:
    assert "topic lead" not in _SYSTEM_INSTRUCTION.lower()
    assert "label:" not in _SYSTEM_INSTRUCTION.lower()
    assert "<prefijo>:" in _SYSTEM_INSTRUCTION.lower()
    assert "dobles dos puntos" in _SYSTEM_INSTRUCTION.lower()

    bullet_desc = str(TailoredBullet.model_fields["text"].description or "")
    assert "topic lead" not in bullet_desc.lower()
    assert "label:" not in bullet_desc.lower()
    assert "<prefijo>:" in bullet_desc.lower()


def test_guardrail_rejects_topic_lead_double_prefix_changed_prefix_and_normalizes_case(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    cv_with_global_metrics = deepcopy(sample_master_cv)
    cv_with_global_metrics["experiences"][0]["achievements"][0]["id"] = "bbva_2_global_metrics"
    cv_with_global_metrics["experiences"][0]["achievements"][0]["text"] = (
        "Data Analysis & Global Metrics: Built the global training database from scratch and "
        "managed interactive Power BI dashboards for analytical workforce monitoring (7,000 employees), "
        "unifying metrics for Holding leadership."
    )
    cv_with_global_metrics["experiences"][0]["achievements"][0]["tags"] = [
        "power bi",
        "dashboards",
        "kpi",
        "kpis",
        "reporting",
        "bi",
        "sql",
        "python",
    ]
    cv_path = isolated_workspace / "data" / "master_cv.json"
    cv_path.write_text(json.dumps(cv_with_global_metrics, ensure_ascii=False), encoding="utf-8")

    result = score_offer(
        parse_offer(OfferInput(raw_text=_sample_offer_md(company="Santander"))),
        sample_profile,
    )
    selected = select_verified_achievements_for_offer(result, cv_with_global_metrics)
    by_id = {b["id"]: b["text"] for b in selected}
    assert "bbva_2_global_metrics" in by_id
    assert "exp_bi_2" in by_id
    assert "exp_bi_3" in by_id
    assert "exp_risk_1" in by_id

    insights = OfferAIInsights(
        semantic_summary=SemanticSummary(executive_summary="Resumen válido."),
        hitl_hints=[],
        tailored_cv_summary=(
            "Junior data analyst with experience in SQL, Python, and Power BI building executive "
            "dashboards and unifying metrics for Holding leadership."
        ),
        tailored_bullets=[
            # 1. Exact bug reproduction: "Topic Lead: Data Analysis & Global Metrics: ..." -> REJECTED
            TailoredBullet(
                achievement_id="bbva_2_global_metrics",
                text=(
                    "Topic Lead: Data Analysis & Global Metrics: Built the global training database "
                    "from scratch and managed Power BI dashboards covering 7,000 employees."
                ),
            ),
            # 2. Changed prefix -> REJECTED
            TailoredBullet(
                achievement_id="exp_bi_2",
                text=(
                    "Data Engineering & ETL: Built SQL (PostgreSQL) queries and Python (pandas) "
                    "scripts to consolidate 12 daily sources, cutting reconciliation incidents by 40%."
                ),
            ),
            # 3. Duplicated prefix ("A: B: ...") -> REJECTED
            TailoredBullet(
                achievement_id="exp_bi_3",
                text=(
                    "Reporting Automation: Operational Workflows: Automated monthly operational "
                    "performance reporting using Excel and Power Automate, saving 8 hours per week."
                ),
            ),
            # 4. Same prefix in different casing -> ACCEPTED and normalized to original verified prefix
            TailoredBullet(
                achievement_id="exp_risk_1",
                text=(
                    "automated risk testing: Implemented automated SQL and Python analytical controls "
                    "across 150,000 operational records to detect anomalies and internal control gaps."
                ),
            ),
        ],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )

    val_summary, val_bullets, warns = validate_ai_cv_adaptations(
        insights,
        master_cv=cv_with_global_metrics,
        result=result,
        selected_achievements=selected,
        profile=sample_profile,
    )

    # "leadership" in summary is legitimate and must NOT trigger false positive on "Lead"
    assert val_summary is not None
    assert "bbva_2_global_metrics" not in val_bullets
    assert "exp_bi_2" not in val_bullets
    assert "exp_bi_3" not in val_bullets
    assert val_bullets == {
        "exp_risk_1": (
            "Automated Risk Testing: Implemented automated SQL and Python analytical controls "
            "across 150,000 operational records to detect anomalies and internal control gaps."
        )
    }
    assert any("bbva_2_global_metrics" in w and "Topic Lead" in w for w in warns)
    assert any("exp_bi_2" in w and "prefijo alterado" in w for w in warns)
    assert any("exp_bi_3" in w and "doble prefijo" in w for w in warns)

    # End-to-end check: Topic Lead bullet falls back to original verified bullet in generated HTML CV
    advisor = GeminiOfferAdvisor(
        settings=AISettings(api_key="test-fake-key", model="gemini-3.5-flash-lite", enabled=True),
        generate_fn=lambda m, s, u: _fake_response(parsed=insights),
    )
    res = evaluate_offer_text(
        _sample_offer_md(company="Santander"),
        base_dir=isolated_workspace,
        profile=sample_profile,
        master_cv_path=cv_path,
        dry_run=False,
        use_ai=True,
        ai_advisor=advisor,
        export_pdf=False,
    )
    assert res.cv_html_path is not None
    html = res.cv_html_path.read_text(encoding="utf-8")
    assert "Topic Lead:" not in html
    assert "<strong>Data Analysis &amp; Global Metrics:</strong>" in html
    assert "<strong>Automated Risk Testing:</strong>" in html


@pytest.mark.parametrize(
    "bad_title",
    [
        "Topic Lead",
        "Team Lead",
        "Tech Lead",
        "Lead",
        "Senior",
        "Manager",
        "Head of",
        "Director",
    ],
)
def test_guardrail_blocks_unverified_seniority_titles_in_headline_summary_and_bullets(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
    bad_title: str,
) -> None:
    result = score_offer(
        parse_offer(OfferInput(raw_text=_sample_offer_md(company="Santander"))),
        sample_profile,
    )
    selected = select_verified_achievements_for_offer(result, sample_master_cv)
    assert any(b["id"] == "exp_risk_1" for b in selected)

    # 1. Headline
    hl_text = f"{bad_title} Data & Risk Analyst · SQL & Python"
    val_hl, hl_warns = validate_ai_headline(
        hl_text,
        master_cv=sample_master_cv,
        result=result,
        profile=sample_profile,
    )
    assert val_hl is None
    assert any("seniority/liderazgo" in w for w in hl_warns)

    # 2. Summary & Bullet
    insights = OfferAIInsights(
        semantic_summary=SemanticSummary(executive_summary="Resumen válido."),
        hitl_hints=[],
        tailored_cv_summary=(
            f"{bad_title} analytics profile with hands-on experience in SQL, Python, and Power BI."
        ),
        tailored_bullets=[
            TailoredBullet(
                achievement_id="exp_risk_1",
                text=(
                    f"Automated Risk Testing: Acted as {bad_title} implementing SQL and Python "
                    "controls across 150,000 operational records to detect internal control gaps."
                ),
            )
        ],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )
    val_summary, val_bullets, warns = validate_ai_cv_adaptations(
        insights,
        master_cv=sample_master_cv,
        result=result,
        selected_achievements=selected,
        profile=sample_profile,
    )
    assert val_summary is None
    assert val_bullets == {}
    assert sum("seniority/liderazgo" in w for w in warns) >= 2


@pytest.mark.parametrize(
    "meta_label",
    [
        "Topic Lead:",
        "Topic:",
        "Label:",
        "Prefix:",
        "Category:",
        "Theme:",
        "Focus Area:",
        "Focus:",
    ],
)
def test_guardrail_blocks_meta_labels_in_headline_summary_and_bullets(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
    meta_label: str,
) -> None:
    result = score_offer(
        parse_offer(OfferInput(raw_text=_sample_offer_md(company="Santander"))),
        sample_profile,
    )
    selected = select_verified_achievements_for_offer(result, sample_master_cv)
    assert any(b["id"] == "exp_risk_1" for b in selected)

    val_hl, hl_warns = validate_ai_headline(
        f"{meta_label} Data & Risk Analyst · SQL & Python",
        master_cv=sample_master_cv,
        result=result,
        profile=sample_profile,
    )
    assert val_hl is None
    assert any("etiquetas meta prohibidas" in w for w in hl_warns)

    insights = OfferAIInsights(
        semantic_summary=SemanticSummary(executive_summary="Resumen válido."),
        hitl_hints=[],
        tailored_cv_summary=(
            f"{meta_label} Junior data analyst with experience in SQL, Python, and Power BI."
        ),
        tailored_bullets=[
            TailoredBullet(
                achievement_id="exp_risk_1",
                text=(
                    f"{meta_label} Automated Risk Testing: Implemented automated SQL and Python "
                    "controls across 150,000 operational records to detect internal control gaps."
                ),
            )
        ],
        interview_prep=InterviewPrep(gap_defenses=[], form_answers=[]),
    )
    val_summary, val_bullets, warns = validate_ai_cv_adaptations(
        insights,
        master_cv=sample_master_cv,
        result=result,
        selected_achievements=selected,
        profile=sample_profile,
    )
    assert val_summary is None
    assert val_bullets == {}
    assert sum("etiquetas meta prohibidas" in w for w in warns) >= 2
