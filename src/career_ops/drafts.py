"""Application summary, CV tailoring checklist, and interview prep sheet generator."""

from __future__ import annotations

from pathlib import Path

from career_ops.models import EvaluationResult


def render_draft_markdown(result: EvaluationResult) -> str:
    """Render a structured Markdown application & interview preparation sheet."""
    offer = result.offer
    b = result.breakdown

    archive_ref = str(result.archive_path) if result.archive_path else "*(no archivada / dry-run)*"
    cv_ref = str(result.cv_html_path) if result.cv_html_path else "*(no generado)*"

    lines: list[str] = [
        f"# Ficha de Candidatura y Entrevista — {offer.title or 'Sin título'}",
        "",
        f"- **Offer ID:** `{offer.offer_id}`",
        f"- **Empresa:** {offer.company or 'No especificada'} (`{result.company_type}`)",
        f"- **Motivo empresa:** {result.company_reason}",
        f"- **Ubicación / Modalidad:** {offer.location or 'No especificada'} / {offer.modality or 'No especificada'}",
        f"- **URL original:** {offer.url or 'No disponible'}",
        f"- **Copia congelada (entrevista):** `{archive_ref}`",
        f"- **CV ATS 1 página (HTML):** `{cv_ref}`",
        f"- **Recomendación:** **{result.recommendation}** (**{result.score}/100**)",
        "",
        "## 1. Desglose de puntuación (0–100)",
        "",
        "| Dimensión | Puntos | Máximo |",
        "|---|---:|---:|",
        f"| Rol objetivo | {b.role_score} | 35 |",
        f"| Cobertura de skills | {b.skills_score} | 35 |",
        f"| Ubicación y modalidad | {b.location_score} | 15 |",
        f"| Experiencia | {b.experience_score} | 15 |",
        f"| Bonus gran empresa (moderado) | +{b.company_bonus} | +8 |",
        f"| **Total final (tope 100)** | **{b.final_score}** | **100** |",
        "",
        "## 2. Puntos fuertes a destacar",
        "",
        f"- **Roles encajados:** {', '.join(result.matched_roles) if result.matched_roles else 'Ninguno directo'}",
        f"- **Track sugerido para CV:** `{result.primary_track}`",
    ]

    if result.matched_skills:
        lines.append("- **Skills cubiertas:** " + ", ".join(result.matched_skills))
    else:
        lines.append("- **Skills cubiertas:** Ninguna detectada explícitamente.")

    lines.extend(["", "## 3. Gaps y puntos de atención", ""])
    if result.missing_skills:
        lines.append("- **Gaps detectados:** " + ", ".join(result.missing_skills))
        if result.missing_core_skills:
            lines.append(
                "- **Gaps en requisitos clave:** " + ", ".join(result.missing_core_skills)
            )
    else:
        lines.append("- Sin gaps técnicos relevantes detectados respecto al catálogo del mercado.")

    if result.red_flags:
        lines.append("")
        lines.append("### Alertas rojas")
        for flag in result.red_flags:
            lines.append(f"- [ALERTA ROJA] {flag}")

    if result.warnings:
        lines.append("")
        lines.append("### Avisos")
        for warn in result.warnings:
            lines.append(f"- [AVISO] {warn}")

    if result.clarification_questions:
        lines.append("")
        lines.append("### Dudas a aclarar antes de aplicar")
        for question in result.clarification_questions:
            lines.append(f"- [?] {question}")

    lines.extend(
        [
            "",
            "## 4. Bloque de adaptación de CV (Human-in-the-Loop)",
            "",
            f"- **Titular sugerido:** Alinear al track `{result.primary_track}` destacando {', '.join(result.matched_skills[:4]) or 'analítica de datos'}.",
            "- **Logros verificados a priorizar:** Elegir 3–4 viñetas con impacto medible vinculadas a las skills cubiertas arriba (sin inventar experiencia).",
        ]
    )
    if result.missing_skills:
        lines.append(
            f"- **Cómo mitigar gaps ({', '.join(result.missing_skills[:4])}):** Destacar aprendizaje rápido, proyectos transferibles y fundamentos sólidos en {', '.join(result.matched_skills[:3]) or 'SQL/Python'}."
        )
    else:
        lines.append("- **Ajuste de gaps:** Cobertura limpia; enfocar el espacio en métricas de impacto y negocio.")

    lines.extend(
        [
            "",
            "## 5. Plantilla de preparación de entrevista",
            "",
            f"> **Referencia inmutable del anuncio:** `{archive_ref}`",
            "",
            "### Pitch de 90 segundos (por qué este rol y esta empresa)",
            "- Conectar formación/experiencia previa con el rol de **"
            + (offer.title or "analista")
            + "** en **"
            + (offer.company or "la empresa")
            + "**.",
            "",
            "### 3 historias STAR a preparar",
            "1. **Proyecto/logro técnico principal:** Situación → Tarea → Acción (herramienta) → Resultado cuantificado.",
            "2. **Resolución de problema de calidad de datos / riesgo / automatización:** Cómo detectaste el problema y evitaste trabajo manual o errores.",
            "3. **Colaboración con negocio / stakeholders:** Cómo tradujiste datos complejos en una decisión clara.",
            "",
            "### Preguntas inteligentes para el entrevistador",
            "- ¿Cuáles son los retos prioritarios de datos o reporting del equipo en los primeros 90 días?",
            "- ¿Cómo está organizado el flujo de trabajo entre negocio y analítica/tecnología?",
        ]
    )
    for question in result.clarification_questions:
        lines.append(f"- {question}")

    lines.append("")
    return "\n".join(lines)


def write_draft(result: EvaluationResult, drafts_dir: Path) -> Path:
    """Write the application and interview preparation draft to outputs/drafts/<offer_id>.md."""
    drafts_dir.mkdir(parents=True, exist_ok=True)
    target = drafts_dir / f"{result.offer.offer_id}.md"
    target.write_text(render_draft_markdown(result), encoding="utf-8")
    return target
