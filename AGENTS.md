# AGENTS.md — Guide for AI Coding Agents Working with `india-erolls-unroll`

This repository is engineered so both human researchers and autonomous coding agents can reliably **parse**, **evaluate**, **extend to new Indian languages/states**, and **iteratively evolve** `unroll` models without breaking existing regressions.

## Quick Orientation
- License: GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`, Copyright (C) 2026 Amit Kumar).
- Package source: `src/unroll/` (100% standalone; zero dependency on external repositories).
- Profiles (published fixed-literal prototypes): `src/unroll/profiles/` (`covers/{en,hi,gu}`, `eci_ge_2024_{eng,hin,guj}`, `registry.json`).
- Schemas: `schemas/` (`cover.schema.json`, `layout.schema.json`, `cover_profile.schema.json`).
- Model Hub manifest: `models/manifest.json` -> synced with `https://huggingface.co/amitportal/india-erolls-unroll`.
- Evaluation ledgers: `evaluations/*.json`.
- Tests: `tests/` (`pytest -v` must stay 100% green).

## Standard Agent Pipelines & Tasks

### 1. Parse User-Provided Rolls or Page-1 Images
```bash
unroll download-models --group covers
unroll cover /path/to/pdfs_or_images --infer-filename-meta --format jsonl --out parsed.jsonl
```
Always inspect `status`, `counts_status`, `checks.elector_total`, and `identity_check.status` before aggregating outputs downstream.

### 2. Add a New Language / State Cover Profile
1. Verify `cover_grid(image)` succeeds on 2–3 sample covers of the target state/language.
2. Create `<dir>/<lang>/profile.json` adhering strictly to `schemas/cover_profile.schema.json`.
3. Extract verified literal PNG crops with `python -m unroll.train_cover_literals --profile ... --out ... SEED.pdf`.
4. Test via `unroll cover HELD_OUT.pdf --language <lang> --profile-dir <dir> --layout-only`.
5. Register the script and compact AGPL-3.0 ONNX CRNN model (`unroll_*_v1`) in `src/unroll/cover.py` and `src/unroll/profiles/registry.json`, add a unit test in `tests/test_profiles.py`, and run `pytest -v`.

### 3. Evolve & Retrain Models Safely (Evidence-Gated)
- Never train and evaluate on the same Assembly Constituency — always hold out disjoint ACs.
- For visual CTC projection adaptation: run `train_english_visual.py` -> `select_english_visual.py` (which only promotes roles that strictly improve on the dev AC).
- For booth language packs: run `train_booth_language.py` with official dated CEO station rosters and confirm standalone digits remain unchanged.
- For cover boundary failures: inspect failing crops, run `bench_cover_boundary.py` / `train_cover_assignment.py`, and prefer distilling clean geometric fixes into `cover.py` whenever they match neural recovery at zero CPU overhead.

## Guardrails & Privacy Rules
- **NEVER commit `.env`, API tokens, raw voter PDFs, voter PII, or `paper-author-staging/`** (protected by `.gitignore`).
- **NEVER add automated CAPTCHA-solving or anti-bot bypass code** to `download.py` or `scripts/download_eci_rolls.py`. Keep historical ECI CAPTCHA flows strictly human-in-the-loop.
