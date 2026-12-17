"""Unit tests for deterministic scoring, company policy, red flags, languages, and thresholds."""

from __future__ import annotations

import pytest

from career_ops.models import (
    COMPANY_BLOCKED_CONSULTING,
    COMPANY_END_CLIENT,
    COMPANY_PREFERRED_END_CLIENT,
    COMPANY_WHITELISTED_CONSULTING,
    REC_ADAPT_CV,
    REC_APPLY_NOW,
    REC_DISCARD,
    REC_REVIEW_DOUBT,
    CandidateProfile,
    OfferInput,
)
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer


def _eval(raw: str, profile: CandidateProfile):
    return score_offer(parse_offer(OfferInput(raw_text=raw)), profile)


def test_end_client_other_sector_pharma_has_zero_penalty(sample_profile: CandidateProfile) -> None:
    raw = """---
title: Junior Data & BI Analyst
company: Laboratorios Almirall
location: Madrid
modality: Híbrido
---
Buscamos Junior Data Analyst en Madrid (modelo híbrido) con 0-2 años de experiencia.
Requisitos: SQL, Python, Power BI, Excel avanzado, ETL y reporting de KPIs.
Idiomas: español e inglés B2.
"""
    res = _eval(raw, sample_profile)
    assert res.company_type == COMPANY_END_CLIENT
    assert res.breakdown.company_bonus == 0
    assert res.red_flags == []
    assert res.clarification_questions == []
    assert res.score >= 90
    assert res.recommendation == REC_APPLY_NOW


def test_preferred_company_and_big_company_bonus_capped_at_100(sample_profile: CandidateProfile) -> None:
    raw_preferred = """---
title: Junior Data Analyst
company: Revolut
location: Madrid
modality: Híbrido
---
Graduate / Junior Data Analyst en Madrid híbrido, 0-2 años de experiencia.
Requisitos: SQL, Python, Power BI, Excel, ETL, KPIs y automatización.
"""
    res_pref = _eval(raw_preferred, sample_profile)
    assert res_pref.company_type == COMPANY_PREFERRED_END_CLIENT
    assert res_pref.breakdown.company_bonus == 8
    assert res_pref.breakdown.raw_total > 100
    assert res_pref.score == 100
    assert res_pref.recommendation == REC_APPLY_NOW

    raw_signal = """---
title: Junior Data Analyst
company: Energía Ibérica Nueva
location: Madrid
modality: Híbrido
---
Compañía multinacional del IBEX 35 con presencia internacional busca Junior Data Analyst.
Experiencia 0-2 años. Stack: SQL, Python, Power BI, Excel.
"""
    res_sig = _eval(raw_signal, sample_profile)
    assert res_sig.company_type == COMPANY_END_CLIENT
    assert 5 <= res_sig.breakdown.company_bonus <= 8
    assert res_sig.recommendation == REC_APPLY_NOW


@pytest.mark.parametrize(
    "consultancy",
    ["EY", "Deloitte", "Accenture", "NTT Data", "Management Solutions", "Oliver Wyman", "Nfoque"],
)
def test_whitelisted_consultancies_allowed_in_valid_area(
    consultancy: str, sample_profile: CandidateProfile
) -> None:
    raw = f"""---
title: Junior AI & Data Consultant
company: {consultancy}
location: Madrid
modality: Híbrido
---
Buscamos Junior Data Consultant para el área de Datos, IA y Riesgos en Madrid (híbrido).
Experiencia: 0-2 años. Skills: SQL, Python, Power BI, ETL, automatización.
"""
    res = _eval(raw, sample_profile)
    assert res.company_type == COMPANY_WHITELISTED_CONSULTING
    assert res.red_flags == []
    assert res.recommendation in (REC_APPLY_NOW, REC_ADAPT_CV)


def test_whitelisted_consultancy_ambiguous_area_triggers_review_doubt(
    sample_profile: CandidateProfile,
) -> None:
    raw = """---
title: Junior Business Analyst
company: Nfoque
location: Madrid
modality: Híbrido
---
Buscamos analista junior en Madrid (híbrido) con 0-1 años de experiencia para proyectos corporativos.
Requisitos: SQL, Excel, seguimiento de KPIs y preparación de presentaciones para clientes.
"""
    res = _eval(raw, sample_profile)
    assert res.company_type == COMPANY_WHITELISTED_CONSULTING
    assert res.red_flags == []
    assert any("área" in q.lower() for q in res.clarification_questions)
    assert res.recommendation == REC_REVIEW_DOUBT


@pytest.mark.parametrize(
    "blocked_company,extra_body",
    [
        ("PwC", "Área de datos y analítica."),
        ("KPMG", "Área de Risk Analytics y Power BI."),
        ("Acme IT Consulting S.L.", "Consultora tecnológica con proyecto en cliente final."),
        ("Talento Rápido ETT", "Empresa de trabajo temporal para posición en cliente."),
    ],
)
def test_blocked_consultancies_and_outsourcing_discarded(
    blocked_company: str, extra_body: str, sample_profile: CandidateProfile
) -> None:
    raw = f"""---
title: Junior Data Analyst
company: {blocked_company}
location: Madrid
modality: Híbrido
---
{extra_body}
Ubicación: Madrid híbrido. 0-2 años. SQL, Python, Power BI, Excel.
"""
    res = _eval(raw, sample_profile)
    assert res.company_type == COMPANY_BLOCKED_CONSULTING
    assert len(res.red_flags) >= 1
    assert res.recommendation == REC_DISCARD


def test_experience_rules_optimal_viable_and_red_flag(sample_profile: CandidateProfile) -> None:
    raw_viable = """---
title: Junior BI Analyst
company: Repsol
location: Madrid
modality: Híbrido
---
Experiencia requerida: 2-3 años en Business Intelligence, SQL, Power BI, Python y Excel.
"""
    res_viable = _eval(raw_viable, sample_profile)
    assert res_viable.red_flags == []
    assert any("2-3" in w for w in res_viable.warnings)
    assert res_viable.recommendation in (REC_APPLY_NOW, REC_ADAPT_CV)

    raw_too_senior = """---
title: Data Analyst
company: Repsol
location: Madrid
modality: Híbrido
---
Imprescindible mínimo 4 años de experiencia en SQL, Python y Power BI.
"""
    res_senior = _eval(raw_too_senior, sample_profile)
    assert any("3 años" in rf for rf in res_senior.red_flags)
    assert res_senior.recommendation == REC_DISCARD


def test_location_outside_madrid_without_remote_discarded(sample_profile: CandidateProfile) -> None:
    raw = """---
title: Junior Data Analyst
company: Mango
location: Barcelona
modality: Híbrido
---
Posición híbrida en Barcelona (3 días oficina). 0-2 años. SQL, Python, Power BI, Excel.
"""
    res = _eval(raw, sample_profile)
    assert any("fuera de Madrid" in rf for rf in res.red_flags)
    assert res.recommendation == REC_DISCARD


def test_sales_exclusion_triggers_red_flag(sample_profile: CandidateProfile) -> None:
    raw = """---
title: Comercial de Seguros y Banca
company: Aseguradora Ejemplo
location: Madrid
modality: Híbrido
---
Captación a puerta fría y telemarketing con objetivos de ventas puras. 0-2 años. Excel.
"""
    res = _eval(raw, sample_profile)
    assert any("ventas/comercial/telemarketing" in rf for rf in res.red_flags)
    assert res.recommendation == REC_DISCARD


def test_classical_financial_audit_discarded_vs_business_risk_audit_allowed(
    sample_profile: CandidateProfile,
) -> None:
    raw_classical = """---
title: Auditor Financiero Junior
company: Deloitte
location: Madrid
modality: Híbrido
---
Buscamos Auditor de Cuentas para auditoría financiera, cierre contable y revisión de cuentas anuales
según Plan General Contable. 0-2 años. Excel y SQL.
"""
    res_classical = _eval(raw_classical, sample_profile)
    assert any("auditoría financiera/contable" in rf for rf in res_classical.red_flags)
    assert res_classical.recommendation == REC_DISCARD

    raw_risk_audit = """---
title: Business Risk / Risk Audit Analyst
company: Deloitte
location: Madrid
modality: Híbrido
---
Incorporación al equipo de Business Risk & Risk Audit Analytics en Madrid (híbrido).
0-2 años de experiencia en análisis de datos, controles internos, SQL, Python, Power BI y gestión de riesgos.
"""
    res_risk = _eval(raw_risk_audit, sample_profile)
    assert res_risk.red_flags == []
    assert "Business Risk / Risk Audit Analyst" in res_risk.matched_roles
    assert res_risk.recommendation == REC_APPLY_NOW


def test_mandatory_vs_ambiguous_vs_optional_non_es_en_languages(
    sample_profile: CandidateProfile,
) -> None:
    raw_mandatory = """---
title: Junior Data Analyst
company: Sanitas
location: Madrid
modality: Híbrido
---
0-2 años en SQL, Python, Power BI y Excel.
Requisitos: Alemán imprescindible nivel C1 e inglés fluido.
"""
    res_mand = _eval(raw_mandatory, sample_profile)
    assert any("Alemán" in rf for rf in res_mand.red_flags)
    assert res_mand.recommendation == REC_DISCARD

    raw_ambiguous = """---
title: Junior Data Analyst
company: Sanitas
location: Madrid
modality: Híbrido
---
0-2 años en SQL, Python, Power BI y Excel.
Se trabajará con equipos de España y Francia (francés).
"""
    res_amb = _eval(raw_ambiguous, sample_profile)
    assert res_amb.red_flags == []
    assert any("Francés" in q for q in res_amb.clarification_questions)
    assert res_amb.recommendation == REC_REVIEW_DOUBT

    raw_optional = """---
title: Junior Data Analyst
company: Sanitas
location: Madrid
modality: Híbrido
---
0-2 años en SQL, Python, Power BI y Excel.
Valorable conocimientos de alemán o francés como plus.
"""
    res_opt = _eval(raw_optional, sample_profile)
    assert res_opt.red_flags == []
    assert res_opt.clarification_questions == []
    assert res_opt.recommendation == REC_APPLY_NOW


def test_missing_location_and_experience_triggers_review_doubt(
    sample_profile: CandidateProfile,
) -> None:
    raw = """---
title: Data & BI Analyst
company: Iberdrola
---
Buscamos perfil de Business Intelligence y Reporting con SQL, Python, Power BI, Excel y ETL.
"""
    res = _eval(raw, sample_profile)
    assert res.red_flags == []
    assert len(res.clarification_questions) >= 2
    assert res.recommendation == REC_REVIEW_DOUBT


def test_gapless_thresholds_below_50_discard_and_relevant_gaps_adapt_cv(
    sample_profile: CandidateProfile,
) -> None:
    # Low fit (< 50) with no red flags must be DESCARTAR (no 45-49 dead zone)
    raw_low = """---
title: Coordinador Administrativo de Oficina
company: Taller Local S.L.
location: Madrid
modality: Presencial
---
Experiencia 0-2 años en gestión documental, recepción y tareas administrativas.
Herramientas: SAP, Jira, Salesforce, MicroStrategy.
"""
    res_low = _eval(raw_low, sample_profile)
    assert res_low.red_flags == []
    assert res_low.score < 50
    assert res_low.recommendation == REC_DISCARD

    # High score (>= 75) but with required gaps -> ADAPTAR_CV instead of APLICAR_YA
    raw_gaps = """---
title: Junior Data & BI Analyst
company: Roche
location: Madrid
modality: Híbrido
---
Experiencia: 0-2 años en Madrid híbrido.
## Requisitos
- Imprescindible SQL, Python, Power BI, Excel, ETL, dbt, Snowflake y Airflow.
"""
    res_gaps = _eval(raw_gaps, sample_profile)
    assert res_gaps.red_flags == []
    assert res_gaps.score >= 75
    assert "dbt" in res_gaps.missing_core_skills
    assert res_gaps.recommendation == REC_ADAPT_CV
