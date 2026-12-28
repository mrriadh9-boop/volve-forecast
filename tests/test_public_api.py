"""Public API, version-sync, optional-dependency isolation, and CLI smoke tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

import volve

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_sync_across_repo_metadata() -> None:
    expected = "1.0.0"
    assert volve.__version__ == expected

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_txt, flags=re.MULTILINE)
    assert m_py is not None and m_py.group(1) == expected

    citation_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m_cit = re.search(r'^version:\s*"([^"]+)"', citation_txt, flags=re.MULTILINE)
    assert m_cit is not None and m_cit.group(1) == expected

    agents_txt = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert f"version `{expected}`" in agents_txt


def test_curated_public_api_all_symbols_importable() -> None:
    expected_symbols = {
        "__version__",
        "FieldSchema",
        "FieldDataset",
        "FieldForecastConfig",
        "FieldForecastResult",
        "load_field_csv",
        "run_field_forecast",
        "OptimizationConfig",
        "SurrogateMember",
        "OptimizationResult",
        "WaterfloodSurrogateEnsemble",
        "optimize_waterflood_allocation",
        "optimize_field_dataset",
        "PipelineConfig",
        "CRMPModel",
        "KovalFractionalFlowModel",
        "apply_causal_cqr_aci",
    }
    assert set(volve.__all__) == expected_symbols
    for name in volve.__all__:
        assert hasattr(volve, name), f"Missing public symbol in volve: {name}"
        assert getattr(volve, name) is not None


def test_import_volve_has_zero_optional_dependencies_loaded() -> None:
    modules = (
        "volve",
        "volve.adapter",
        "volve.adapter_io",
        "volve.adapter_forecast",
        "volve.optimize",
        "volve.cli",
        "volve.volve_pipeline",
        "volve.io_utils",
        "volve.opm_egg",
        "volve.egg_decks",
        "volve.egg_eval",
        "volve.opm_norne",
        "volve.norne_deck",
        "volve.norne_scoring",
        "volve.eclipse_parser",
        "volve.opm_io",
        "volve.egg_benchmark",
        "volve.egg_mode1",
        "volve.egg_mode2",
        "volve.norne_benchmark",
        "volve.foundation",
        "volve.calibration",
        "volve.cqr",
        "volve.portfolio_mc",
        "volve.calendar_mc",
        "volve.cv",
        "volve.cv_folds",
        "volve.cv_ablations",
        "volve.importance",
    )
    code = (
        f"import sys, importlib; "
        f"[importlib.import_module(m) for m in {modules!r}]; "
        "forbidden = ('opm', 'resdata', 'res2df', 'chronos'); "
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not loaded, f'Optional modules imported at top level: {loaded}'; "
        f"import volve; print(volve.__version__)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert proc.stdout.strip() == volve.__version__


@pytest.mark.parametrize(
    ("mod_name", "expected_private_helpers"),
    [
        ("volve.opm_norne", ("_build_wconprod_block", "_cumulative_from_vector_or_trapezoid")),
        ("volve.opm_egg", ("_as_dt64_ns", "_summary_to_producer_panel")),
        (
            "volve.egg_benchmark",
            (
                "_simulate_toy_egg_summary",
                "_panel_to_monthly_crmp_inputs",
                "_train_predict_torch_quantile",
                "_portfolio_mc_bands",
            ),
        ),
        ("volve.cv", ("_build_cv_folds", "_eval_oof_bundle", "_run_cv_model_family", "_H90_STALE_SELECTED_KEYS")),
        (
            "volve.calibration",
            (
                "_dynamic_oil_log_floor",
                "_extract_log_scales",
                "_cap_mc_log_scales",
                "_clipped_split_lognormal_log_shift",
            ),
        ),
        (
            "volve.cli",
            (
                "_apply_selected_config",
                "_train_or_resume_torch",
                "_export_pre_cutoff_physics",
                "_load_cached_artifacts",
            ),
        ),
        ("volve.adapter", ("_build_multiday_features", "_build_multiday_sequences")),
        (
            "volve.norne_benchmark",
            ("_build_norne_ml_split_masks", "_load_opm_runtime_sec", "_plot_mode1_figure", "_scale_seq_stat_pre_split"),
        ),
    ],
)
def test_split_facades_export_all_and_tested_private_helpers(
    mod_name: str, expected_private_helpers: tuple[str, ...]
) -> None:
    import importlib

    mod = importlib.import_module(mod_name)
    exported = getattr(mod, "__all__", None)
    assert isinstance(exported, (list, tuple)) and len(exported) > 0, f"{mod_name} missing non-empty __all__"
    for sym in exported:
        assert hasattr(mod, sym) and getattr(mod, sym) is not None, f"{mod_name}.{sym} missing"
    for sym in expected_private_helpers:
        assert hasattr(mod, sym) and getattr(mod, sym) is not None, f"{mod_name}.{sym} private helper missing"


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--help"],
        ["forecast", "--help"],
        ["optimize", "--help"],
    ],
)
def test_cli_help_subcommands_exit_zero(cli_args: list[str]) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "volve.cli", *cli_args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI {cli_args} failed: stderr={proc.stderr!r}"
    assert proc.stdout.strip() != ""


@pytest.mark.parametrize("subcmd", ["benchmark-volve", "benchmark-egg", "benchmark-norne"])
def test_cli_benchmark_help_prog_names(subcmd: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "volve.cli", subcmd, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI {subcmd} --help failed: stderr={proc.stderr!r}"
    assert f"usage: volve {subcmd}" in proc.stdout
    if subcmd == "benchmark-egg":
        for flag in ("--egg-dir", "--t-cut-days", "--step-days", "--seeds", "--max-epochs"):
            assert flag in proc.stdout, f"Missing {flag} in benchmark-egg --help"


def test_cli_unknown_subcommand_exits_two() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "volve.cli", "nope"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    for subcmd in ("forecast", "optimize", "benchmark-volve", "benchmark-egg", "benchmark-norne"):
        assert subcmd in proc.stderr


def test_cli_clean_errors_without_traceback(tmp_path: Path) -> None:
    missing = subprocess.run(
        [sys.executable, "-m", "volve.cli", "forecast", "--csv", "does_not_exist_12345.csv"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode == 1
    assert "Error:" in missing.stderr
    assert "Traceback" not in missing.stderr

    valid_csv = tmp_path / "valid.csv"
    valid_csv.write_text(
        "date,well,oil_rate,water_rate,water_inj\n2020-01-01,PROD1,100.0,20.0,0.0\n",
        encoding="utf-8",
    )
    bad_horizon = subprocess.run(
        [sys.executable, "-m", "volve.cli", "forecast", "--csv", str(valid_csv), "--horizon", "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_horizon.returncode == 1
    assert "Error:" in bad_horizon.stderr
    assert "Traceback" not in bad_horizon.stderr
