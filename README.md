# career-ops (Fase 1 — Núcleo determinista)

Asistente local **Human-in-the-Loop** en Python para filtrar y puntuar ofertas de empleo de forma determinista, congelar copias inmutables para entrevistas, llevar un registro sin duplicados con control de cupo semanal, generar fichas de candidatura y CV ATS de 1 página desde un CV madre verificado, y analizar la demanda real de skills del mercado.

## Privacidad y seguridad
- **100 % local y offline**: sin scraping, sin conexiones a LinkedIn ni a red.
- `.gitignore` bloquea `.venv/`, `.env`, `data/profile.json`, `data/master_cv.json`, `data/inbox/*`, `data/archive/*`, `data/tracker/*`, `outputs/drafts/*` y `outputs/cv/*`, permitiendo solo plantillas ficticias (`*.example.json`, `*.example.md`) y `.gitkeep`.

## Configuración inicial
1. Copia las plantillas ficticias a tus archivos locales privados (ignorados por Git):
   - `data/profile.example.json` → `data/profile.json`
   - `data/master_cv.example.json` → `data/master_cv.json`
2. Guarda las ofertas a evaluar como archivos `.md` dentro de `data/inbox/`.

## Uso del CLI (`python -m career_ops.cli`)

```powershell
# Evaluar en modo dry-run (sin escribir archivos)
python -m career_ops.cli evaluate data/inbox/sample_offer.example.md --dry-run

# Evaluar todo data/inbox/ (ignora automáticamente *.example.md)
python -m career_ops.cli evaluate

# Ver estado del tracker y cupo semanal (tope 10/semana)
python -m career_ops.cli status

# Actualizar estado de una candidatura (sin editar el CSV a mano)
python -m career_ops.cli update <offer_id> --estado enviada --today --cv-version v1 --notas "Enviada en web"

# Ver ranking de skills más demandadas y gaps más frecuentes
python -m career_ops.cli market --top 15
```

## Pruebas offline
```powershell
python -m pytest -v
```
