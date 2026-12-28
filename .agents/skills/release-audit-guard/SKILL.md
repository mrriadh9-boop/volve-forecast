---
name: release-audit-guard
description: Checklist for release verification across volve-forecast (CSV-to-Markdown drift tests, strict warning-as-error pytest runs, version sync, and clean public naming).
---

# Release Audit Guard Checklist

Use this skill before cutting a release, merging a benchmark sprint, or updating published metrics.

## Tests & Warnings
- [ ] Run pytest with `python` (never `python3`) and warnings promoted to errors:
  - CI-safe (Windows PowerShell): `$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v`
  - Full local (Windows PowerShell): `Remove-Item Env:VOLVE_SKIP_REAL_DATA -ErrorAction SilentlyContinue; python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v`
- [ ] Verify CSV-to-Markdown drift checks pass (`tests/test_readme_metrics.py`).

## Version & Artifact Hygiene
- [ ] Confirm version strings match across `pyproject.toml`, `src/volve/__init__.py`, `CITATION.cff`, and `AGENTS.md`.
- [ ] Confirm `git status` shows no unintended mutations in `data/raw/`, `outputs/`, or `models/` (set `VOLVE_FREEZE_ARTIFACTS=1` during code-only sprints to enforce the hook guard).
- [ ] Use clean public naming in docs, exports, and modules (no internal phase/step prefixes).
