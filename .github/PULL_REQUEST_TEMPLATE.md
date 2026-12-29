## Summary

<!-- Briefly describe the problem, motivation, and key changes. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Refactor / hygiene
- [ ] Documentation / notebooks
- [ ] CI / packaging

## Verification Checklist

- [ ] `python -m ruff check src tests` passes
- [ ] `python -m ruff format --check src tests` passes
- [ ] `VOLVE_SKIP_REAL_DATA=1 python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v` passes
- [ ] Pre-cutoff zero-leakage invariants are preserved (no fitting, tuning, or selection on blind-test rows)
- [ ] `data/raw/` and frozen artifacts in `outputs/` / `models/` were not modified unintentionally
- [ ] Documentation and notebooks updated if public behavior changed
