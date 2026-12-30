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
    # Tier 3 generic Data/BI Analyst (18/35) + Skills 35 + Loc 15 + Exp 15 + Bonus 0 = 83 (zero sector penalty)
    assert res.score >= 80
    assert res.recommendation == REC_APPLY_NOW


def test_preferred_company_and_big_company_bonus_capped_at_100(sample_profile: CandidateProfile) -> None:
    raw_preferred = """---
title: Junior Data Analyst
company: Horizon FinTech
location: Madrid
modality: Híbrido
---
Buscamos Graduate / Junior Data Analyst en Madrid en modalidad híbrida con 0-2 años de experiencia.
Requisitos técnicos: SQL, Python, Power BI, Excel, ETL, reporting de KPIs y automatización de procesos.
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
Compañía multinacional del IBEX 35 con presencia internacional busca Junior Data Analyst para su equipo en Madrid.
Experiencia 0-2 años. Stack técnico: SQL, Python, Power BI, Excel y reporting de negocio.
"""
    res_sig = _eval(raw_signal, sample_profile)
    assert res_sig.company_type == COMPANY_END_CLIENT
    assert 5 <= res_sig.breakdown.company_bonus <= 8
    assert res_sig.recommendation == REC_APPLY_NOW


@pytest.mark.parametrize(
    "consultancy",
    ["Northstar Advisory", "Meridian Consulting", "Vertex Strategy Group"],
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
company: Northstar Advisory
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
        ("Example Staffing Corp", "Área de datos y analítica."),
        ("Generic Outsourcing Partners", "Área de Risk Analytics y Power BI."),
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
Buscamos perfil para el equipo de analítica corporativa en Madrid en modalidad híbrida.
Experiencia requerida: 2-3 años en Business Intelligence, SQL, Power BI, Python, Excel y cuadros de mando.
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
company: Meridian Consulting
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
company: Meridian Consulting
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
Buscamos Junior Data Analyst para incorporación en nuestras oficinas de Madrid en formato híbrido.
Experiencia de 0-2 años en SQL, Python, Power BI y Excel avanzado.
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
company: Nova Health Systems
location: Madrid
modality: Híbrido
---
Buscamos Junior Data & BI Analyst para el equipo de analítica comercial en Madrid en formato híbrido.
Experiencia: 0-2 años en Madrid híbrido.
## Requisitos
- Imprescindible SQL, Python, Power BI, Excel, ETL, dbt, Snowflake y Airflow.
"""
    res_gaps = _eval(raw_gaps, sample_profile)
    assert res_gaps.red_flags == []
    assert res_gaps.score >= 75
    assert "dbt" in res_gaps.missing_core_skills
    assert res_gaps.recommendation == REC_ADAPT_CV


@pytest.mark.parametrize(
    "company,location,modality,extra_body",
    [
        ("N26", "Berlin, Germany", "Remoto", "Flexible remote and hybrid work in Berlin."),
        ("Adyen", "São Paulo", "Híbrido", "Hybrid / remote culture. Global offices in Madrid, Amsterdam and São Paulo."),
        ("Adyen", "Amsterdam", "Remoto", "Remote friendly team based in Amsterdam with modern data stack."),
        ("Stripe", "London, UK", "Híbrido", "Hybrid / remote options in London office."),
        ("Stripe", "Remote - US", "Remoto", "100% remote opportunity across the US."),
    ],
)
def test_foreign_locations_with_remote_or_hybrid_are_always_discarded(
    company: str,
    location: str,
    modality: str,
    extra_body: str,
    sample_profile: CandidateProfile,
) -> None:
    raw = f"""---
title: Junior Data & BI Analyst
company: {company}
location: {location}
modality: {modality}
---
{extra_body}
Buscamos perfil junior con 0-2 años de experiencia en SQL, Python, Power BI, Excel, ETL y reporting de KPIs.
Idiomas: inglés fluido. Gran compañía internacional con cultura innovadora.
"""
    res = _eval(raw, sample_profile)
    assert res.breakdown.location_score == 0
    assert len(res.red_flags) >= 1
    assert res.recommendation == REC_DISCARD


@pytest.mark.parametrize(
    "location,modality",
    [
        ("Pozuelo de Alarcón", "Híbrido"),
        ("Boadilla del Monte", "Híbrido"),
        ("Alcobendas, Comunidad de Madrid", "Híbrido"),
        ("Las Rozas", "Híbrido"),
        ("Remote - España", "Remoto"),
        ("EMEA-Spain (Remote)", "Remoto"),
    ],
)
def test_madrid_municipalities_and_explicit_remote_spain_are_accepted(
    location: str,
    modality: str,
    sample_profile: CandidateProfile,
) -> None:
    raw = f"""---
title: Junior Data & BI Analyst
company: Santander
location: {location}
modality: {modality}
---
Buscamos perfil junior con 0-2 años de experiencia en SQL, Python, Power BI, Excel, ETL y reporting de KPIs.
Equipo internacional de datos con impacto directo en negocio y formación continua en analítica.
"""
    res = _eval(raw, sample_profile)
    assert res.red_flags == []
    assert res.breakdown.location_score >= 12
    assert res.recommendation == REC_APPLY_NOW


@pytest.mark.parametrize(
    "incompatible_title",
    [
        "Senior Fraud Risk Management Analyst",
        "Product Manager - BI",
        "Sr. Data Analyst",
        "Lead BI Analyst",
        "Data & Machine Learning Team Leader",
        "Líder de Datos y Analítica",
        "Team Líder Data & BI",
        "Staff Risk Analytics Analyst",
        "Principal Data Analyst",
        "Head of Data & BI",
        "Director of Risk Analytics",
        "VP Data & Analytics",
    ],
)
def test_incompatible_seniority_titles_discarded_even_with_low_years_in_body(
    incompatible_title: str,
    sample_profile: CandidateProfile,
) -> None:
    raw = f"""---
title: {incompatible_title}
company: Santander
location: Madrid
modality: Híbrido
---
Buscamos profesional en Madrid en modalidad híbrida con 1-2 años en herramientas de datos y reporting.
Requisitos técnicos: SQL, Python, Power BI, Excel, ETL, automatización y gestión de riesgos.
"""
    res = _eval(raw, sample_profile)
    assert res.breakdown.experience_score == 0
    assert any("seniority incompatible" in rf.lower() for rf in res.red_flags)
    assert res.recommendation == REC_DISCARD


def test_risk_management_analyst_is_not_blocked_by_manager_rule(
    sample_profile: CandidateProfile,
) -> None:
    raw = """---
title: Risk Management Analyst
company: Santander
location: Madrid
modality: Híbrido
---
Buscamos Risk Management Analyst en Madrid (modelo híbrido) para perfiles junior con 0-2 años de experiencia.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado, análisis de riesgos, controles internos y KPIs.
Idiomas: español e inglés B2/C1.
"""
    res = _eval(raw, sample_profile)
    assert res.red_flags == []
    assert res.breakdown.experience_score == 15
    assert res.score >= 85
    assert res.recommendation == REC_APPLY_NOW


def test_seniority_title_word_boundaries_allow_leadership_and_body_mentions(
    sample_profile: CandidateProfile,
) -> None:
    raw_leadership = """---
title: Data & AI Leadership Graduate
company: Santander
location: Madrid
modality: Híbrido
---
Programa graduate en Madrid (modelo híbrido) para perfiles junior con 0-2 años de experiencia.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado, ETL y automatización.
Idiomas: español e inglés B2/C1.
"""
    res_leadership = _eval(raw_leadership, sample_profile)
    assert res_leadership.red_flags == []
    assert res_leadership.breakdown.experience_score == 15
    assert res_leadership.recommendation == REC_APPLY_NOW

    raw_body_mentions = """---
title: Junior Data Analyst
company: IKEA
location: Madrid
modality: Híbrido
---
Buscamos Junior Data Analyst en Madrid (híbrido) con 0-2 años de experiencia.
Reportarás directamente al Data & Machine Learning Team Leader, al Líder de Analítica y al BI Manager.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado, ETL y reporting de KPIs.
Idiomas: español e inglés B2/C1.
"""
    res_body = _eval(raw_body_mentions, sample_profile)
    assert res_body.red_flags == []
    assert res_body.breakdown.experience_score == 15
    assert res_body.recommendation == REC_APPLY_NOW


@pytest.mark.parametrize(
    "description_body",
    [
        "",
        "(Descripción no disponible en la fuente de origen.)",
        "Rol junior en Madrid con SQL, Python y Power BI.",
    ],
)
def test_incomplete_or_429_blocked_description_never_receives_apply_now(
    description_body: str,
    sample_profile: CandidateProfile,
) -> None:
    raw = f"""---
title: Junior Data Analyst Power BI SQL
company: Santander
location: Madrid
modality: Híbrido
source: jobspy:linkedin
---

# Junior Data Analyst Power BI SQL — Santander

{description_body}
"""
    res = _eval(raw, sample_profile)
    assert res.recommendation != REC_APPLY_NOW
    assert res.recommendation == REC_REVIEW_DOUBT
    assert res.score <= 55
    assert any(
        "descripción incompleta / bloqueada en descarga" in q.lower()
        for q in res.clarification_questions
    )


def test_role_tier_hierarchy_risk_and_enterprise_ai_outrank_tier2_and_generic_data_analyst(
    sample_profile: CandidateProfile,
) -> None:
    def _build_offer(title: str, extra_body: str = "") -> str:
        return f"""---
title: {title}
company: Compañía Industrial Ibérica
location: Madrid
modality: Híbrido
---
Buscamos {title} en Madrid (modalidad híbrida) con 0-2 años de experiencia.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado, ETL y reporting de KPIs.
Idiomas: español e inglés B2/C1. {extra_body}
"""

    risk_data = _eval(_build_offer("Risk Data Analyst"), sample_profile)
    enterprise_ai = _eval(_build_offer("Enterprise AI Analyst"), sample_profile)
    grc_audit = _eval(_build_offer("Business Risk & GRC Analyst"), sample_profile)
    process_auto = _eval(_build_offer("Process Automation Analyst"), sample_profile)

    tier2_ai = _eval(
        _build_offer(
            "Data Analyst",
            extra_body="Trabajarás con modelos de IA generativa, LLMs y automatización avanzada.",
        ),
        sample_profile,
    )
    tier2_bank_risk = _eval(
        _build_offer(
            "Operations Analyst",
            extra_body="Proyecto en el área de banca y gestión de riesgos operativos.",
        ),
        sample_profile,
    )

    generic_data = _eval(_build_offer("Data Analyst"), sample_profile)
    generic_reporting = _eval(_build_offer("Reporting Analyst"), sample_profile)

    # Tier 1 = 35/35
    for tier1 in (risk_data, enterprise_ai, grc_audit, process_auto):
        assert tier1.breakdown.role_score == 35

    assert risk_data.primary_track == "risk_audit"
    assert enterprise_ai.primary_track == "ai_consulting"

    # Tier 2 = 28/35
    for tier2 in (tier2_ai, tier2_bank_risk):
        assert tier2.breakdown.role_score == 28

    # Tier 3 = 16-18/35
    for tier3 in (generic_data, generic_reporting):
        assert 16 <= tier3.breakdown.role_score <= 18

    # Strict end-to-end score ordering: Tier 1 > Tier 2 > Tier 3
    assert risk_data.score > tier2_ai.score > generic_data.score
    assert enterprise_ai.score > tier2_ai.score > generic_data.score
    assert risk_data.score - generic_data.score >= 15
    assert enterprise_ai.score - generic_data.score >= 15
    assert tier2_bank_risk.score > generic_reporting.score


@pytest.mark.parametrize(
    "location,modality",
    [
        ("Spain", ""),
        ("España", ""),
        ("Spain", "Híbrido"),
        ("España", "Presencial"),
    ],
)
def test_ambiguous_spain_location_without_madrid_or_remote_triggers_review_doubt(
    location: str,
    modality: str,
    sample_profile: CandidateProfile,
) -> None:
    raw = f"""---
title: Risk Data Analyst
company: Santander
location: {location}
modality: {modality}
---
Buscamos Risk Data Analyst junior con 0-2 años de experiencia para el equipo corporativo.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos y KPIs.
Idiomas: español e inglés C1. Entorno multinacional con desarrollo profesional continuo.
"""
    res = _eval(raw, sample_profile)
    assert res.red_flags == []
    assert res.recommendation != REC_APPLY_NOW
    assert res.recommendation == REC_REVIEW_DOUBT
    assert any(
        "madrid" in q.lower() and ("remoto" in q.lower() or "remota" in q.lower())
        for q in res.clarification_questions
    )


def test_spain_location_with_explicit_madrid_or_remote_or_other_city_behaves_correctly(
    sample_profile: CandidateProfile,
) -> None:
    base_body = (
        "Buscamos Risk Data Analyst junior con 0-2 años de experiencia. "
        "Stack: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos y KPIs. "
        "Idiomas: español e inglés fluido."
    )

    spain_remote = _eval(
        f"---\ntitle: Risk Data Analyst\ncompany: Santander\nlocation: Spain\n---\nModalidad 100% remoto en España. {base_body}\n",
        sample_profile,
    )
    assert spain_remote.recommendation == REC_APPLY_NOW

    spain_madrid = _eval(
        f"---\ntitle: Risk Data Analyst\ncompany: Santander\nlocation: Spain\n---\nOficinas en Madrid en formato híbrido. {base_body}\n",
        sample_profile,
    )
    assert spain_madrid.recommendation == REC_APPLY_NOW

    spain_barcelona = _eval(
        f"---\ntitle: Risk Data Analyst\ncompany: Santander\nlocation: Spain\n---\nOficinas en Barcelona en formato híbrido. {base_body}\n",
        sample_profile,
    )
    assert spain_barcelona.recommendation == REC_DISCARD
    assert any("barcelona" in rf.lower() for rf in spain_barcelona.red_flags)
