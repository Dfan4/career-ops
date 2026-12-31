"""Unit tests for verified Master CV selection, 1-page budget, ATS HTML, and PDF interface."""

from __future__ import annotations

from copy import deepcopy
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import pytest

from career_ops.cv_builder import (
    CVPageBudget,
    build_tailored_cv,
    export_cv_to_pdf,
    render_ats_html,
)
from career_ops.models import CandidateProfile, OfferInput
from career_ops.parser import parse_offer
from career_ops.scorer import score_offer


def _all_verified_texts(master_cv: dict) -> set[str]:
    texts: set[str] = set()
    for exp in master_cv.get("experiences", []):
        for ach in exp.get("achievements", []):
            texts.add(ach["text"].strip())
    for proj in master_cv.get("projects", []):
        for ach in proj.get("achievements", []):
            texts.add(ach["text"].strip())
    return texts


def test_cv_builder_selects_only_verified_achievements_within_budget(
    tmp_path: Path, sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Business Risk / Risk Audit Analyst
company: Example Global Bank
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Buscamos Business Risk & Risk Audit Analyst con SQL, Python,
controles internos, KRIs, gestión de riesgos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    budget = CVPageBudget(
        max_total_bullets=5,
        max_bullets_per_experience=2,
        max_bullets_per_project=1,
        max_total_chars=1250,
    )
    built = build_tailored_cv(
        result,
        sample_master_cv,
        budget=budget,
        output_dir=tmp_path / "cv",
    )

    assert built is not None
    assert built.html_path is not None
    assert built.html_path.is_file()
    assert built.html_path.parent == tmp_path / "cv" / "html"
    assert list((tmp_path / "cv").glob("*.html")) == []
    assert built.total_bullets <= budget.max_total_bullets
    assert built.total_chars <= budget.max_total_chars
    assert "Risk" in built.headline

    verified = _all_verified_texts(sample_master_cv)
    selected_texts = [
        b["text"]
        for sec in (*built.selected_experience_bullets, *built.selected_project_bullets)
        for b in sec["bullets"]
    ]
    assert len(selected_texts) == built.total_bullets
    assert all(text in verified for text in selected_texts)

    # Risk bullets must be prioritized for a Risk Audit offer
    assert any("internal control" in t.lower() or "kri" in t.lower() for t in selected_texts)

    # Verify ATS single-column A4 HTML print structure (strictly English headings)
    html = built.html_path.read_text(encoding="utf-8")
    assert "@page" in html
    assert "size: A4;" in html
    assert result.offer.offer_id in html
    assert '<html lang="en">' in html
    assert "<h2>Professional Summary</h2>" in html
    assert "<h2>Professional Experience</h2>" in html
    assert "<h2>Featured Projects</h2>" in html
    assert "<h2>Technical &amp; Business Skills</h2>" in html
    assert "<h2>Education</h2>" in html
    assert "<h2>Certifications &amp; Languages</h2>" in html
    assert "<strong>Certifications:</strong>" in html
    assert "<strong>Languages:</strong>" in html


def test_cv_builder_empty_certifications_shows_languages_only(
    sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Business Risk / Risk Audit Analyst
company: Example Global Bank
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Buscamos Business Risk & Risk Audit Analyst con SQL, Python,
controles internos, KRIs, gestión de riesgos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    cv_no_certs = deepcopy(sample_master_cv)
    cv_no_certs["certifications"] = []

    built_en = build_tailored_cv(result, cv_no_certs)
    assert built_en is not None
    assert '<html lang="en">' in built_en.html_content
    assert "<h2>Languages</h2>" in built_en.html_content
    assert "Certifications &amp; Languages" not in built_en.html_content
    assert "Certifications:" not in built_en.html_content

    # Even if language="es" is passed, English-only policy keeps all headings in English
    built_forced_en = build_tailored_cv(result, cv_no_certs, language="es")
    assert built_forced_en is not None
    assert '<html lang="en">' in built_forced_en.html_content
    assert "<h2>Languages</h2>" in built_forced_en.html_content
    assert "<h2>Idiomas</h2>" not in built_forced_en.html_content


def test_cv_builder_enforces_english_only_even_for_spanish_offer_and_es_language_flag(
    sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Analista de Riesgos y Control Interno
company: Santander
location: Madrid
modality: Híbrido
---
0-2 años en Madrid modalidad híbrida. Buscamos Analista de Riesgos con SQL, Python,
controles internos, auditoría, cuadros de mando, protección de datos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)

    cv_es_meta = deepcopy(sample_master_cv)
    cv_es_meta["language"] = "es"
    cv_es_meta["candidate"]["location"] = "Madrid, España"
    cv_es_meta["experiences"][0]["period"] = "Marzo 2026 – Actualidad"
    cv_es_meta["experiences"][0]["location"] = "Madrid, España (Híbrido)"

    built = build_tailored_cv(result, cv_es_meta, language="es")
    assert built is not None
    html = built.html_content
    assert '<html lang="en">' in html
    assert "<h2>Professional Summary</h2>" in html
    assert "<h2>Professional Experience</h2>" in html
    assert "<h2>Featured Projects</h2>" in html
    assert "<h2>Education</h2>" in html
    assert "<h2>Technical &amp; Business Skills</h2>" in html
    assert "<h2>Certifications &amp; Languages</h2>" in html
    assert "March 2026 – Present" in html
    assert "Madrid, Spain" in html
    assert "Hybrid" in html
    for forbidden_es in (
        "<h2>Perfil Profesional</h2>",
        "<h2>Experiencia</h2>",
        "<h2>Proyectos Relevantes</h2>",
        "<h2>Skills Técnicas</h2>",
        "<h2>Educación</h2>",
        "<h2>Idiomas</h2>",
        "Actualidad",
        "Híbrido",
        "Madrid, España",
    ):
        assert forbidden_es not in html

    # Default candidate fallback text is also strictly English
    minimal_en = render_ats_html(
        {},
        offer_id="test-offer",
        headline="Analyst",
        summary="Summary",
        selected_experiences=[],
        selected_projects=[],
        language="es",
    )
    assert "<title>CV — Candidate (test-offer)</title>" in minimal_en
    assert "<h1>Candidate</h1>" in minimal_en


def test_cv_builder_returns_none_for_discarded_offer(
    tmp_path: Path, sample_profile: CandidateProfile, sample_master_cv: dict
) -> None:
    raw = """---
title: Junior Data Analyst
company: Example Staffing Corp
location: Madrid
modality: Híbrido
---
0-2 años en SQL y Power BI.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    built = build_tailored_cv(result, sample_master_cv, output_dir=tmp_path / "cv")
    assert built is None
    assert not (tmp_path / "cv").exists()


def test_pdf_exporter_interface_for_phase_2(tmp_path: Path) -> None:
    html_file = tmp_path / "sample.html"
    html_file.write_text("<html><body>CV</body></html>", encoding="utf-8")

    with pytest.raises(NotImplementedError):
        export_cv_to_pdf(html_file)

    class DummyPdfExporter:
        def export_pdf(self, html_path: Path, pdf_path: Path) -> Path:
            pdf_path.write_bytes(b"%PDF-1.4 dummy")
            return pdf_path

    pdf_out = export_cv_to_pdf(html_file, exporter=DummyPdfExporter())
    assert pdf_out == html_file.with_suffix(".pdf")
    assert pdf_out.read_bytes().startswith(b"%PDF-")


def test_clean_cv_filename_ascii_normalization_title_tag_and_tracker_persistence(
    isolated_workspace: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    from career_ops.service import evaluate_offer_text
    from career_ops.tracker import load_tracker_rows

    custom_cv = deepcopy(sample_master_cv)
    custom_cv["candidate"]["full_name"] = "Íñigo Peña Álvarez"
    custom_cv_path = isolated_workspace / "data" / "custom_cv.json"
    custom_cv_path.write_text(json.dumps(custom_cv, ensure_ascii=False), encoding="utf-8")

    raw = """---
title: Risk Data & Analytics Specialist
company: Banco Español de Crédito, S.A.
location: Madrid
modality: Híbrido
---
Buscamos Risk Data Analyst junior en Madrid modalidad híbrida con 0-2 años de experiencia.
Requisitos técnicos: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos y KPIs.
Idiomas: español e inglés fluido.
"""
    res = evaluate_offer_text(
        raw,
        base_dir=isolated_workspace,
        profile=sample_profile,
        master_cv_path=custom_cv_path,
        dry_run=False,
    )

    assert res.cv_html_path is not None
    assert res.cv_html_path.is_file()
    assert res.cv_html_path.parent == isolated_workspace / "outputs" / "cv" / "html"
    assert list((isolated_workspace / "outputs" / "cv").glob("*.html")) == []
    expected_stem = "Inigo_Pena_CV_Banco_Espanol_De_Credito_Risk_Data"
    assert res.cv_html_path.name == f"{expected_stem}.html"
    assert re.fullmatch(r"[A-Za-z0-9_]+\.html", res.cv_html_path.name)

    html = res.cv_html_path.read_text(encoding="utf-8")
    assert f"<title>{expected_stem}</title>" in html
    assert f'name="career-ops-offer-id" content="{res.offer.offer_id}"' in html

    # offer_id remains intact in archive/, drafts/, and applications.csv
    assert res.archive_path is not None and res.archive_path.name == f"{res.offer.offer_id}.md"
    assert res.draft_path is not None and res.draft_path.name == f"{res.offer.offer_id}.md"
    rows = load_tracker_rows(isolated_workspace / "data" / "tracker" / "applications.csv")
    assert len(rows) == 1
    assert rows[0]["offer_id"] == res.offer.offer_id
    assert rows[0]["cv_html_path"] == str(res.cv_html_path)

    # Also verify S.L. and Inc. suffix stripping
    for company_raw, expected_company_part in (
        ("Tecnología Ibérica S.L.", "Tecnologia_Iberica"),
        ("Stripe, Inc.", "Stripe"),
    ):
        offer_raw = f"""---
title: Enterprise AI Analyst
company: {company_raw}
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. SQL, Python, Power BI, Excel, IA generativa y automatización.
"""
        scored = score_offer(parse_offer(OfferInput(raw_text=offer_raw)), sample_profile)
        built = build_tailored_cv(scored, sample_master_cv, output_dir=isolated_workspace / "outputs" / "cv")
        assert built is not None and built.html_path is not None
        assert built.html_path.name == f"Alex_Navarro_CV_{expected_company_part}_Enterprise_AI.html"
        assert f"<title>{built.html_path.stem}</title>" in built.html_content


def test_cv_filename_idempotency_and_collision_resolution_for_same_company(
    tmp_path: Path,
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    cv_dir = tmp_path / "cv"
    body = (
        "Posición junior en Madrid en modalidad híbrida (0-2 años de experiencia). "
        "Stack técnico: SQL, Python, Power BI, Excel avanzado, ETL, gestión de riesgos y KPIs."
    )

    offer_1 = parse_offer(
        OfferInput(
            raw_text=(
                f"---\ntitle: Risk Data Analyst\ncompany: Santander S.A.\nlocation: Madrid\nmodality: Híbrido\n---\n{body}\n"
            )
        )
    )
    offer_2 = parse_offer(
        OfferInput(
            raw_text=(
                f"---\ntitle: Risk Data Engineer\ncompany: Santander S.A.\nlocation: Madrid\nmodality: Híbrido\n---\n{body}\n"
            )
        )
    )
    offer_3 = parse_offer(
        OfferInput(
            raw_text=(
                f"---\ntitle: Risk Data\ncompany: Santander S.A.\nlocation: Madrid\nmodality: Híbrido\n---\n{body}\n"
            )
        )
    )

    assert len({offer_1.offer_id, offer_2.offer_id, offer_3.offer_id}) == 3

    res_1 = score_offer(offer_1, sample_profile)
    res_2 = score_offer(offer_2, sample_profile)
    res_3 = score_offer(offer_3, sample_profile)

    built_1a = build_tailored_cv(res_1, sample_master_cv, output_dir=cv_dir)
    assert built_1a is not None and built_1a.html_path is not None
    assert built_1a.html_path.name == "Alex_Navarro_CV_Santander_Risk_Data.html"

    # Re-building the same offer_id is strictly idempotent (overwrites same file, no _2)
    built_1b = build_tailored_cv(res_1, sample_master_cv, output_dir=cv_dir)
    assert built_1b is not None and built_1b.html_path == built_1a.html_path
    assert list(cv_dir.glob("*.html")) == []
    assert len(list((cv_dir / "html").glob("*.html"))) == 1

    # Different offer_id with same company + first 2 words -> appends 3rd word of title
    built_2a = build_tailored_cv(res_2, sample_master_cv, output_dir=cv_dir)
    assert built_2a is not None and built_2a.html_path is not None
    assert built_2a.html_path.name == "Alex_Navarro_CV_Santander_Risk_Data_Engineer.html"
    assert f"<title>{built_2a.html_path.stem}</title>" in built_2a.html_content

    # Re-building offer_2 is also idempotent
    built_2b = build_tailored_cv(res_2, sample_master_cv, output_dir=cv_dir)
    assert built_2b is not None and built_2b.html_path == built_2a.html_path

    # Different offer_id with only 2 words (no 3rd word) -> falls back to _2 suffix
    built_3 = build_tailored_cv(res_3, sample_master_cv, output_dir=cv_dir)
    assert built_3 is not None and built_3.html_path is not None
    assert built_3.html_path.name == "Alex_Navarro_CV_Santander_Risk_Data_2.html"
    assert f"<title>{built_3.html_path.stem}</title>" in built_3.html_content

    assert list(cv_dir.glob("*.html")) == []
    assert len(list((cv_dir / "html").glob("*.html"))) == 3


def test_no_hardcoded_pii_in_src() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    py_files = sorted(src_dir.rglob("*.py"))
    assert py_files

    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone_re = re.compile(r"\+34\s*[6789]\d{2}[\s-]?\d{3}[\s-]?\d{3}")
    profile_url_re = re.compile(r"(?:linkedin\.com/in/|github\.com/)[\w-]+", re.IGNORECASE)

    forbidden_literals = ["alex navarro", "navarro gomez", "alex_navarro"]
    real_cv_path = repo_root / "data" / "master_cv.json"
    if real_cv_path.is_file():
        real_cv = json.loads(real_cv_path.read_text(encoding="utf-8"))
        cand = real_cv.get("candidate", {})
        for key in ("full_name", "email", "phone", "linkedin", "github"):
            val = str(cand.get(key) or "").strip().lower()
            if val and len(val) >= 5:
                forbidden_literals.append(val)

    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        lowered = text.lower()
        assert not email_re.search(text), f"Email literal found in {py_file}"
        assert not phone_re.search(text), f"Phone literal found in {py_file}"
        assert not profile_url_re.search(text), f"Profile URL literal found in {py_file}"
        for forbidden in forbidden_literals:
            assert forbidden not in lowered, f"Hardcoded PII '{forbidden}' found in {py_file}"


class _BlockTextExtractor(HTMLParser):
    """Extract rendered DOM text per block element, ignoring <style>/<script>/<title>."""

    _BLOCK_TAGS = frozenset({"h1", "h2", "div", "p", "li"})
    _SKIP_TAGS = frozenset({"style", "script", "title"})

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[str, str, str]] = []
        self._skip_depth = 0
        self._stack: list[tuple[str, str, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in self._BLOCK_TAGS:
            attr_map = dict(attrs)
            self._stack.append((tag, str(attr_map.get("class") or ""), []))

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag in self._BLOCK_TAGS and self._stack and self._stack[-1][0] == tag:
            b_tag, b_class, chunks = self._stack.pop()
            text = " ".join("".join(chunks).split())
            if text:
                self.blocks.append((b_tag, b_class, text))

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not self._stack:
            return
        self._stack[-1][2].append(data)


def _extract_block_texts(html: str) -> list[tuple[str, str, str]]:
    parser = _BlockTextExtractor()
    parser.feed(html)
    parser.close()
    return parser.blocks


def test_render_ats_html_block_flow_separators_no_flex_concatenation_or_company_location_mix(
    sample_master_cv: dict,
) -> None:
    cv_data = deepcopy(sample_master_cv)
    cv_data["education"] = [
        {
            "degree": "B.Sc. in Economics",
            "institution": "Universidad Autónoma de Madrid (UAM)",
            "period": "2022 – 2026",
            "location": "Madrid, Spain",
            "details": "Quantitative economics and econometrics.",
        },
        {
            "degree": "M.Sc. in Data Science",
            "institution": "Tech Institute",
            "period": "2026 – 2027",
            "details": "",
        },
    ]

    selected_experiences = [
        {
            "id": "exp_1",
            "role": "Global Risk Management Intern",
            "company": "Acme Bank",
            "location": "Madrid, Spain (Hybrid)",
            "period": "Mar 2026 – Present",
            "bullets": [{"id": "b1", "text": "Built executive KPI dashboards."}],
        },
        {
            "id": "exp_2",
            "role": "Junior Data Analyst",
            "company": "North Finance S.A.",
            "location": "Madrid",
            "modality": "Remote",
            "period": "Jun 2024 – Ene 2025",
            "bullets": [{"id": "b2", "text": "Automated SQL reporting checks."}],
        },
    ]
    selected_projects = [
        {
            "id": "proj_1",
            "name": "Bank Marketing Analytics — Relational Pipeline & SQL (GitHub)",
            "context": "Personal Project · Python, PostgreSQL, SQL",
            "period": "2026",
            "bullets": [{"id": "p1", "text": "Authored analytical SQL queries."}],
        },
        {
            "id": "proj_2",
            "name": "Deterministic Evaluation Engine (Python)",
            "context": "Personal Project · Python, pytest",
            "period": "2026",
            "bullets": [{"id": "p2", "text": "Implemented rule-based scoring."}],
        },
        {
            "id": "proj_3",
            "name": "ETL Quality Suite",
            "link": "GitHub",
            "context": "Personal Project · Python, SQL",
            "period": "2025",
            "bullets": [{"id": "p3", "text": "Validated daily schemas."}],
        },
    ]

    html = render_ats_html(
        cv_data,
        offer_id="ats-layout-regression",
        headline="Data & Risk Analyst | SQL · Python",
        summary="Analytical graduate focused on SQL, Python and reporting.",
        selected_experiences=selected_experiences,
        selected_projects=selected_projects,
        language="en",
    )

    # 1. CSS & DOM invariants: no flex, no float, no pseudo-element separators, exact A4 page size
    lowered_html = html.lower()
    assert "size: a4;" in lowered_html
    assert "display: flex" not in lowered_html
    assert "justify-content" not in lowered_html
    assert "float:" not in lowered_html
    assert "::before" not in lowered_html
    assert "::after" not in lowered_html

    blocks = _extract_block_texts(html)
    entry_titles = [text for _, cls, text in blocks if cls == "entry-title"]
    entry_metas = [text for _, cls, text in blocks if cls == "entry-meta"]
    contact_lines = [text for _, cls, text in blocks if cls == "contact"]
    all_block_texts = [text for _, _, text in blocks]

    # 2. Header contact uses literal '|' separator
    assert len(contact_lines) == 1
    assert " | " in contact_lines[0]

    # 3. Experience: Line 1 = <Rol> | <Empresa>; Line 2 = <Fechas> | <Ubicación> | <Modalidad>
    assert "Global Risk Management Intern | Acme Bank" in entry_titles
    assert "Mar 2026 – Present | Madrid, Spain | Hybrid" in entry_metas
    assert "Junior Data Analyst | North Finance S.A." in entry_titles
    assert "Jun 2024 – Jan 2025 | Madrid | Remote" in entry_metas

    # Company must NEVER share the location line with an em-dash or appear in entry-meta
    for company in ("Acme Bank", "North Finance S.A."):
        assert f"{company} —" not in html
        assert all(company not in meta for meta in entry_metas)
    assert "(Hybrid)" not in " ".join(entry_metas)

    # 4. Projects: Line 1 = <Nombre> | <Año> (or <Nombre> | <Enlace> | <Año>), never glued to (GitHub)/(Python)
    assert "Bank Marketing Analytics — Relational Pipeline & SQL (GitHub) | 2026" in entry_titles
    assert "Deterministic Evaluation Engine (Python) | 2026" in entry_titles
    assert "ETL Quality Suite | GitHub | 2025" in entry_titles
    assert "(GitHub)2026" not in " ".join(all_block_texts)
    assert "(Python)2026" not in " ".join(all_block_texts)

    # 5. Education: Line 1 = <Institución> | <Título>; Line 2 = <Fechas> [| <Ubicación>]
    assert "Universidad Autónoma de Madrid (UAM) | B.Sc. in Economics" in entry_titles
    assert "2022 – 2026 | Madrid, Spain" in entry_metas
    assert "Tech Institute | M.Sc. in Data Science" in entry_titles
    assert "2026 – 2027" in entry_metas

    # 6. Generic regression check: NO title/role/degree/project has a date/year glued without explicit separator
    glued_date_re = re.compile(
        r"(?:[^\s|–\-](?:19|20)\d{2}\b|"
        r"[^\s|](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Ene|Abr|Ago|Dic)\s+(?:19|20)\d{2}\b)"
    )
    for line in (*entry_titles, *entry_metas):
        assert not glued_date_re.search(line), f"Adjacent date without real separator in: '{line}'"


def test_build_tailored_cv_preserves_ats_block_flow_without_company_location_mix(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    raw = """---
title: Business Risk / Risk Audit Analyst
company: Example Global Bank
location: Madrid
modality: Híbrido
---
0-2 años en Madrid híbrido. Buscamos Business Risk & Risk Audit Analyst con SQL, Python,
controles internos, KRIs, gestión de riesgos y reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    built = build_tailored_cv(result, sample_master_cv)
    assert built is not None

    html = built.html_content
    blocks = _extract_block_texts(html)
    entry_titles = [text for _, cls, text in blocks if cls == "entry-title"]
    entry_metas = [text for _, cls, text in blocks if cls == "entry-meta"]

    # Experience from sample_master_cv has "Madrid, Spain (Hybrid)" split into "Madrid, Spain | Hybrid"
    assert any("Iberia Retail Group (Fictional)" in t and " | " in t for t in entry_titles)
    assert any("February 2025 – October 2025 | Madrid, Spain | Hybrid" == m for m in entry_metas)
    assert "Iberia Retail Group (Fictional) —" not in html
    assert "North Finance S.A. (Fictional) —" not in html

    # Education uses <Institution> | <Degree>
    assert (
        "Public University of Madrid (Fictional) | "
        "B.Sc. in Business Administration & Data Analytics"
    ) in entry_titles
    assert "September 2020 – June 2024" in entry_metas

    # Projects separate name and year with real '|'
    assert any(" | 2025" in t or " | 2026" in t for t in entry_titles)
    for line in (*entry_titles, *entry_metas):
        assert not re.search(r"[^\s|–\-](?:19|20)\d{2}\b", line), f"Glued year in: '{line}'"


def test_dynamic_reordering_of_bullets_projects_and_skills_across_distinct_offers(
    sample_profile: CandidateProfile,
) -> None:
    rich_cv = {
        "schema_version": "1.0",
        "language": "en",
        "candidate": {
            "full_name": "Jordan Vega",
            "location": "Madrid, Spain",
            "phone": "+34 600 111 222",
            "email": "jordan.vega@example.invalid",
            "linkedin": "https://www.linkedin.com/in/jordan-vega-example",
            "github": "https://github.com/jordan-vega-example",
        },
        "headlines": {
            "data_bi": "Data Analytics & BI (Python, SQL, Power BI) · Risk & Control Management",
            "risk_audit": "Risk & Control Management · Data Analytics (Python, SQL) · Applied AI",
            "ai_consulting": "Applied AI & LLM Workflows · Data Analytics (Python, SQL) · Risk Governance",
            "default": "Risk & Control Management · Data Analytics (Python, SQL) · Applied AI",
        },
        "summaries": {
            "default": "Economics graduate with banking risk, Python/SQL analytics, BI dashboards, and applied AI project experience.",
        },
        "experiences": [
            {
                "id": "exp_bank",
                "role": "Strategy & Portfolio Management Intern",
                "company": "Global Bank",
                "location": "Madrid, Spain",
                "period": "March 2026 – Present",
                "achievements": [
                    {
                        "id": "ach_ml",
                        "text": "People Analytics & Machine Learning: Built Python K-Means clustering on SQL extracts from corporate cloud environment (AWS) across 7,000 employees.",
                        "tags": ["python", "sql", "machine learning", "k-means", "people analytics", "aws"],
                        "priority": 10,
                    },
                    {
                        "id": "ach_bi",
                        "text": "Data Analysis & Global Metrics: Managed Looker Studio dashboards monitoring 7,000 employees across >10 geographies and FTE metrics.",
                        "tags": ["looker studio", "dashboards", "bi", "reporting", "kpi", "people analytics"],
                        "priority": 10,
                    },
                    {
                        "id": "ach_risk",
                        "text": "Risk Audit & Control: Executed Basel Committee (BCBS) control reviews supporting RCA risk and mitigation inventories.",
                        "tags": ["risk", "risk audit", "rca", "bcbs", "internal controls", "compliance"],
                        "priority": 10,
                    },
                    {
                        "id": "ach_gov",
                        "text": "Regulatory Compliance & Data Governance: Evaluated operational process alignment with Personal Data Protection regulations.",
                        "tags": ["compliance", "data governance", "data privacy", "gdpr", "regulatory"],
                        "priority": 9,
                    },
                ],
            }
        ],
        "projects": [
            {
                "id": "proj_bi",
                "name": "Bank Marketing Analytics — Commercial Optimization & Banking BI",
                "context": "Python, PostgreSQL, Power BI (DAX), pytest",
                "url": "https://github.com/jordan-vega-example/bank-marketing-analytics",
                "period": "2026",
                "achievements": [
                    {
                        "id": "p_bi_1",
                        "text": "Commercial Optimization: Analyzed 41,188 banking campaigns with Ex-Ante vs. Ex-Post diagnostics (75.87% non-converting hours).",
                        "tags": ["banking", "analytics", "kpi", "reporting", "data analyst"],
                        "priority": 10,
                    },
                    {
                        "id": "p_bi_2",
                        "text": "BI & SQL Stack: Built PostgreSQL star schema (4 SQL views) and executive Power BI dashboard with 10 DAX measures.",
                        "tags": ["power bi", "dax", "bi", "dashboards", "sql", "postgresql", "python"],
                        "priority": 10,
                    },
                ],
            },
            {
                "id": "proj_ai_gov",
                "name": "Financial Knowledge Assistant — EU AI Act Pre-Triage",
                "context": "Python, Pydantic v2, Gemini API, GitHub Actions",
                "url": "https://github.com/jordan-vega-example/financial-knowledge-assistant",
                "period": "2026",
                "achievements": [
                    {
                        "id": "p_ai_1",
                        "text": "EU AI Act Pre-Triage: Built Python assistant for Regulation (EU) 2024/1689 pre-triage using Pydantic v2 and Structured Outputs.",
                        "tags": ["eu ai act", "ai governance", "genai", "llm", "compliance", "risk", "python"],
                        "priority": 10,
                    },
                    {
                        "id": "p_ai_2",
                        "text": "Reliability & Testing: Implemented bounded retries, log sanitization, and 79 offline mock tests with CI.",
                        "tags": ["pytest", "ci/cd", "audit", "governance", "data privacy", "python"],
                        "priority": 9,
                    },
                ],
            },
            {
                "id": "proj_auto",
                "name": "career-ops — Automated Workflow Pipeline",
                "context": "Python, Telegram Bot API, Headless Chrome, pytest",
                "period": "2026",
                "achievements": [
                    {
                        "id": "p_auto_1",
                        "text": "Workflow Automation: Built modular Python pipeline with Telegram Bot interface and headless Chrome PDF generation.",
                        "tags": ["automation", "workflows", "telegram", "python", "operations"],
                        "priority": 9,
                    }
                ],
            },
        ],
        "education": [
            {
                "degree": "B.Sc. in Economics",
                "institution": "Universidad Autónoma de Madrid (UAM)",
                "period": "September 2022 – June 2026",
                "details": "Undergraduate Thesis — Alphabet (Google) Analysis: Quantitative DCF valuation and AI risk assessment.",
            }
        ],
        "skills_by_category": {
            "Data & Programming": ["Python (Pandas, scikit-learn, SciPy, pytest)", "SQL (PostgreSQL)", "Advanced Excel", "CI/CD (GitHub Actions)"],
            "BI & Cloud": ["Power BI (DAX)", "Looker Studio", "Corporate cloud environment (AWS)"],
            "Applied AI & Automation": ["API and LLM integration (Gemini API, Pydantic v2)", "AI governance (EU AI Act)", "Human-in-the-Loop workflows"],
            "Risk & Regulation": ["Control reviews (RCA)", "BCBS standards", "Personal Data Protection & Privacy", "Data Governance"],
        },
        "certifications": [],
        "languages": ["Spanish: Native", "English: C1 (Cambridge English: Advanced, 2025)"],
    }

    bi_offer = score_offer(
        parse_offer(
            OfferInput(
                raw_text="""---
title: Business Intelligence & People Analytics Analyst
company: Santander
location: Madrid
modality: Hybrid
---
0-2 years in Madrid hybrid. Looking for a BI & People Analytics Analyst skilled in Power BI (DAX),
Looker Studio dashboards, SQL, PostgreSQL, Python, and K-Means segmentation.
"""
            )
        ),
        sample_profile,
    )
    risk_ai_offer = score_offer(
        parse_offer(
            OfferInput(
                raw_text="""---
title: Risk Audit & AI Governance Analyst
company: Santander
location: Madrid
modality: Hybrid
---
0-2 years in Madrid hybrid. Looking for Risk Audit & AI Governance Analyst with Basel BCBS compliance,
RCA internal controls, Personal Data Protection, EU AI Act, LLM governance, and Python.
"""
            )
        ),
        sample_profile,
    )

    built_bi = build_tailored_cv(bi_offer, rich_cv)
    built_risk = build_tailored_cv(risk_ai_offer, rich_cv)
    assert built_bi is not None and built_risk is not None

    # All 4 experience bullets fit inside the updated 1-page budget
    assert len(built_bi.selected_experience_bullets[0]["bullets"]) == 4
    assert len(built_risk.selected_experience_bullets[0]["bullets"]) == 4

    # Top experience bullet adapts to offer domain
    assert built_bi.selected_experience_bullets[0]["bullets"][0]["id"] in {"ach_bi", "ach_ml"}
    assert built_risk.selected_experience_bullets[0]["bullets"][0]["id"] == "ach_risk"

    # Top project dynamically switches based on offer keywords (best 1-2 selected from 3)
    assert built_bi.selected_project_bullets[0]["id"] == "proj_bi"
    assert built_risk.selected_project_bullets[0]["id"] == "proj_ai_gov"
    assert 1 <= len(built_bi.selected_project_bullets) <= 2
    assert 1 <= len(built_risk.selected_project_bullets) <= 2

    # Skills categories dynamically reorder without inventing or dropping any skill
    bi_skills_pos = built_bi.html_content.index("<strong>BI &amp; Cloud:</strong>")
    bi_risk_pos = built_bi.html_content.index("<strong>Risk &amp; Regulation:</strong>")
    assert bi_skills_pos < bi_risk_pos

    risk_reg_pos = built_risk.html_content.index("<strong>Risk &amp; Regulation:</strong>")
    risk_bi_pos = built_risk.html_content.index("<strong>BI &amp; Cloud:</strong>")
    assert risk_reg_pos < risk_bi_pos


def test_clickable_links_neutral_dark_gray_css_bold_lead_ins_and_headline_override(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    raw = """---
title: Junior Data & BI Analyst
company: Santander
location: Madrid
modality: Hybrid
---
0-2 years in Madrid hybrid. SQL, Python, Power BI, Excel, ETL, and reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    built = build_tailored_cv(
        result,
        sample_master_cv,
        headline_override="Data & BI Analytics (SQL, Python, Power BI) · Risk Reporting",
    )
    assert built is not None
    html = built.html_content

    # Clickable real links with clean labels in header and projects
    assert '<a href="mailto:alex.navarro.example@email.invalid">alex.navarro.example@email.invalid</a>' in html
    assert (
        '<a href="https://www.linkedin.com/in/alex-navarro-example">'
        "linkedin.com/in/alex-navarro-example</a>"
    ) in html
    assert '<a href="https://github.com/alex-navarro-example">github.com/alex-navarro-example</a>' in html
    assert (
        '<a class="entry-link" href="https://github.com/alex-navarro-example/kpi-etl-pipeline">'
        "github.com/alex-navarro-example/kpi-etl-pipeline</a>"
    ) in html

    # Headline override applied
    assert "Data &amp; BI Analytics (SQL, Python, Power BI) · Risk Reporting" in html

    # Bold topic lead-ins rendered inside bullets
    assert "<li><strong>Executive BI Dashboards:</strong>" in html

    # Strict neutral dark-gray palette (no blue links or blue accents)
    lowered = html.lower()
    assert "color: inherit;" in lowered
    assert "text-decoration: none;" in lowered
    for forbidden_blue in ("#0000ee", "#1d4ed8", "#2563eb", "#3b82f6", "#0066cc", "color: blue"):
        assert forbidden_blue not in lowered


def test_a4_density_calibration_respects_page_line_cap_when_master_cv_is_heavy(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    heavy_cv = deepcopy(sample_master_cv)
    # Add extra projects to verify strict 1-page A4 line cap prevents multi-page overflow
    for idx in range(3, 6):
        heavy_cv["projects"].append(
            {
                "id": f"proj_extra_{idx}",
                "name": f"Extra Banking Project {idx}",
                "context": "Python, SQL, Power BI",
                "url": f"https://github.com/alex-navarro-example/extra-{idx}",
                "period": "2026",
                "achievements": [
                    {
                        "id": f"extra_{idx}_1",
                        "text": f"Analytics Pipeline {idx}: Built a comprehensive SQL and Python analytics workflow processing 100,000 banking records with automated validation and Power BI executive dashboards.",
                        "tags": ["python", "sql", "power bi", "dashboards", "etl"],
                        "priority": 6,
                    }
                ],
            }
        )

    raw = """---
title: Junior Data & BI Analyst
company: Santander
location: Madrid
modality: Hybrid
---
0-2 years in Madrid hybrid. SQL, Python, Power BI, Excel, ETL, and reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    budget = CVPageBudget(max_estimated_lines=54, max_projects=2)
    built = build_tailored_cv(result, heavy_cv, budget=budget)
    assert built is not None
    assert len(built.selected_project_bullets) <= 2
    assert 'name="career-ops-density"' in built.html_content
    assert built.total_chars <= budget.max_total_chars


def test_cv_builder_blocks_meta_labels_and_duplicate_prefixes_in_overrides_and_html_render(
    sample_profile: CandidateProfile,
    sample_master_cv: dict,
) -> None:
    raw = """---
title: Junior Data & BI Analyst
company: Santander
location: Madrid
modality: Hybrid
---
0-2 years in Madrid hybrid. SQL, Python, Power BI, Excel, ETL, and reporting.
"""
    result = score_offer(parse_offer(OfferInput(raw_text=raw)), sample_profile)
    built = build_tailored_cv(
        result,
        sample_master_cv,
        headline_override="Topic Lead: Data & BI Analyst · SQL & Python",
        summary_override="Focus Area: Junior analyst skilled in SQL, Python, and Power BI.",
        bullet_overrides={
            "exp_bi_1": (
                "Topic Lead: Executive BI Dashboards: Designed 6 Power BI dashboards (DAX) "
                "reducing preparation time by 65%."
            ),
            "exp_bi_2": (
                "SQL & Python Consolidation: Data Pipelines: Built SQL and Python scripts to "
                "consolidate 12 daily sources, cutting incidents by 40%."
            ),
            "exp_bi_3": (
                "Changed Prefix: Automated monthly operational reporting with Excel and Power "
                "Automate, saving 8 hours per week."
            ),
        },
    )
    assert built is not None
    html = built.html_content

    # All unsafe overrides were rejected in favor of verified deterministic text
    assert "Topic Lead:" not in html
    assert "Focus Area:" not in html
    assert "Data Pipelines:" not in html
    assert "Changed Prefix:" not in html
    assert "<strong>Executive BI Dashboards:</strong>" in html
    assert "<strong>SQL &amp; Python Consolidation:</strong>" in html

    # Direct render_ats_html defense-in-depth also strips literal meta-labels and double prefixes
    direct_html = render_ats_html(
        sample_master_cv,
        offer_id="defense-in-depth",
        headline="Data & BI Analyst",
        summary="Analytical graduate.",
        selected_experiences=[
            {
                "id": "exp_1",
                "role": "Data Analyst Intern",
                "company": "Acme Corp",
                "period": "2026 – Present",
                "bullets": [
                    {
                        "id": "b1",
                        "text": "Topic Lead: Data Analysis & Global Metrics: Built global training database.",
                    },
                    {
                        "id": "b2",
                        "text": "Risk Audit: Risk Audit: Executed control reviews.",
                    },
                ],
            }
        ],
        selected_projects=[],
    )
    assert "Topic Lead:" not in direct_html
    assert "<li><strong>Data Analysis &amp; Global Metrics:</strong> Built global training database.</li>" in direct_html
    assert "<li><strong>Risk Audit:</strong> Executed control reviews.</li>" in direct_html
