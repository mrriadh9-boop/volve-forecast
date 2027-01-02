"""Public API, version-sync, optional-dependency isolation, and CLI smoke tests."""

from __future__ import annotations

import argparse
import importlib
import re
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import volve

REPO_ROOT = Path(__file__).resolve().parents[1]

PUBLIC_MODULES_WITH_ALL: tuple[str, ...] = (
    "volve",
    "volve.adapter",
    "volve.calibration",
    "volve.cli",
    "volve.cv",
    "volve.egg_benchmark",
    "volve.evaluation",
    "volve.foundation",
    "volve.norne_benchmark",
    "volve.opm_egg",
    "volve.opm_norne",
    "volve.optimize",
)

OPTIONAL_HEAVY_DEPS: tuple[str, ...] = ("chronos", "opm", "resdata", "res2df")


def _discover_volve_modules() -> tuple[str, ...]:
    pkg_dir = REPO_ROOT / "src" / "volve"
    names: list[str] = []
    for path in sorted(pkg_dir.glob("*.py")):
        if path.name == "__init__.py":
            names.append("volve")
        else:
            names.append(f"volve.{path.stem}")
    return tuple(names)


def _optional_dep_isolation_script(modules: tuple[str, ...], forbidden: tuple[str, ...]) -> str:
    return (
        "import importlib, sys\n"
        f"forbidden = {forbidden!r}\n"
        "class _BlockOptionalDeps:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if any(fullname == f or fullname.startswith(f + '.') for f in forbidden):\n"
        "            raise AssertionError(f'Attempted to import optional dependency: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockOptionalDeps())\n"
        f"for mod_name in {modules!r}:\n"
        "    importlib.import_module(mod_name)\n"
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]\n"
        "assert not loaded, f'Optional modules imported at top level: {loaded}'\n"
        "print(sys.modules['volve'].__version__)\n"
    )


def test_version_sync_across_repo_metadata() -> None:
    expected = "1.0.1"
    assert volve.__version__ == expected

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_txt, flags=re.MULTILINE)
    assert m_py is not None and m_py.group(1) == expected

    citation_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m_cit = re.search(r'^version:\s*"([^"]+)"', citation_txt, flags=re.MULTILINE)
    assert m_cit is not None and m_cit.group(1) == expected


def test_curated_public_api_all_symbols_importable() -> None:
    expected_symbols = {
        "__version__",
        "FieldSchema",
        "FieldDataset",
        "FieldForecastConfig",
        "FieldForecastResult",
        "load_field_csv",
        "run_field_forecast",
        "fit_convex_blend_weights",
        "stack_quantile_predictions",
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


def test_adapter_stacking_config_modes() -> None:
    assert volve.FieldForecastConfig().stacking_mode == "cv_convex"
    cfg = volve.FieldForecastConfig(model_family="tcn", stacking_mode="fixed")
    assert cfg.model_family == "tcn"
    assert cfg.stacking_mode == "fixed"
    with pytest.raises(ValueError, match="stacking_mode"):
        volve.FieldForecastConfig(stacking_mode="other")


def test_import_volve_has_zero_optional_dependencies_loaded() -> None:
    modules = _discover_volve_modules()
    assert len(modules) >= 30
    code = _optional_dep_isolation_script(modules, OPTIONAL_HEAVY_DEPS)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert proc.stdout.strip() == volve.__version__


def test_core_entrypoints_isolate_optional_dependencies() -> None:
    targets = ("volve", "volve.cli", "volve.foundation")

    def _check_single(target: str) -> tuple[str, subprocess.CompletedProcess[str]]:
        code = _optional_dep_isolation_script((target,), OPTIONAL_HEAVY_DEPS)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        return target, proc

    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        results = list(pool.map(_check_single, targets))

    for target, proc in results:
        assert proc.returncode == 0, (
            f"Importing {target!r} loaded or attempted optional dependency: "
            f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
        )
        assert proc.stdout.strip() == volve.__version__


@pytest.mark.parametrize("mod_name", PUBLIC_MODULES_WITH_ALL)
def test_public_modules_dunder_all_symbols_resolve_cleanly(mod_name: str) -> None:
    mod = importlib.import_module(mod_name)
    exported = getattr(mod, "__all__", None)
    assert isinstance(exported, (list, tuple)) and len(exported) > 0, f"{mod_name} missing non-empty __all__"
    assert all(isinstance(sym, str) and sym for sym in exported), f"{mod_name}.__all__ has invalid entries"
    assert len(exported) == len(set(exported)), f"{mod_name}.__all__ contains duplicate symbol names"
    for sym in exported:
        obj = getattr(mod, sym)
        assert obj is not None, f"{mod_name}.{sym} resolved to None"


def test_all_discovered_modules_with_dunder_all_have_valid_exports() -> None:
    discovered_with_all: set[str] = set()
    for mod_name in _discover_volve_modules():
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, "__all__"):
            continue
        discovered_with_all.add(mod_name)
        exported = mod.__all__
        assert isinstance(exported, (list, tuple)) and len(exported) > 0, f"{mod_name}.__all__ must be non-empty"
        assert len(exported) == len(set(exported)), f"{mod_name}.__all__ has duplicate names"
        for sym in exported:
            assert isinstance(sym, str) and sym
            assert getattr(mod, sym) is not None, f"{mod_name}.{sym} resolved to None"
    assert set(PUBLIC_MODULES_WITH_ALL).issubset(discovered_with_all)


def test_io_utils_public_helpers_resolve_and_callable() -> None:
    io_mod = importlib.import_module("volve.io_utils")
    for helper_name in (
        "atomic_write_text",
        "atomic_write_json",
        "atomic_write_csv",
        "atomic_save_joblib",
        "atomic_savefig",
    ):
        fn = getattr(io_mod, helper_name)
        assert callable(fn), f"volve.io_utils.{helper_name} must be callable"
    if hasattr(io_mod, "__all__"):
        for sym in io_mod.__all__:
            assert getattr(io_mod, sym) is not None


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


@pytest.mark.parametrize(
    ("mod_name", "attr_name"),
    [
        ("volve.cli", "main"),
        ("volve.cli", "parse_args"),
        ("volve.egg_benchmark", "main"),
        ("volve.norne_benchmark", "main"),
        ("volve.norne_benchmark", "parse_args"),
        ("volve.volve_pipeline", "parse_args"),
        ("volve.__main__", "main"),
    ],
)
def test_cli_entrypoints_exist_and_are_callable(mod_name: str, attr_name: str) -> None:
    mod = importlib.import_module(mod_name)
    entry = getattr(mod, attr_name)
    assert callable(entry), f"{mod_name}.{attr_name} must exist and be callable"


def test_cli_entrypoints_wiring_and_in_process_invocation(capsys: pytest.CaptureFixture[str]) -> None:
    cli_mod = importlib.import_module("volve.cli")
    pipeline_mod = importlib.import_module("volve.volve_pipeline")
    egg_mod = importlib.import_module("volve.egg_benchmark")
    norne_mod = importlib.import_module("volve.norne_benchmark")
    dunder_main_mod = importlib.import_module("volve.__main__")

    assert cli_mod.parse_args is pipeline_mod.parse_args
    assert dunder_main_mod.main is cli_mod.main

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'volve = "volve.cli:main"' in pyproject_txt

    pipeline_args = pipeline_mod.parse_args([])
    assert isinstance(pipeline_args, argparse.Namespace)
    assert pipeline_args.steps == ["all"]
    assert pipeline_args.smoke is False

    pipeline_smoke_args = pipeline_mod.parse_args(["--steps", "audit", "--smoke"])
    assert pipeline_smoke_args.steps == ["audit"]
    assert pipeline_smoke_args.smoke is True

    norne_args = norne_mod.parse_args([])
    assert isinstance(norne_args, argparse.Namespace)
    assert norne_args.max_epochs == 60

    with pytest.raises(SystemExit) as cli_help_exc:
        cli_mod.main(["--help"])
    assert cli_help_exc.value.code == 0
    cli_help_out = capsys.readouterr().out
    for subcmd in ("forecast", "optimize", "benchmark-volve", "benchmark-egg", "benchmark-norne"):
        assert subcmd in cli_help_out

    with pytest.raises(SystemExit) as cli_ver_exc:
        cli_mod.main(["--version"])
    assert cli_ver_exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"volve-forecast {volve.__version__}"

    with pytest.raises(SystemExit) as egg_help_exc:
        egg_mod.main(["--help"], prog="volve benchmark-egg")
    assert egg_help_exc.value.code == 0
    egg_help_out = capsys.readouterr().out
    assert "usage: volve benchmark-egg" in egg_help_out
    assert "--smoke" in egg_help_out

    with pytest.raises(SystemExit) as norne_help_exc:
        norne_mod.main(["--help"], prog="volve benchmark-norne")
    assert norne_help_exc.value.code == 0
    norne_help_out = capsys.readouterr().out
    assert "usage: volve benchmark-norne" in norne_help_out
    assert "--norne-dir" in norne_help_out


def test_dunder_main_file_exists_and_runs_module_entrypoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    main_file = REPO_ROOT / "src" / "volve" / "__main__.py"
    assert main_file.is_file(), f"Expected module entry point file at {main_file}"

    monkeypatch.delitem(sys.modules, "volve.__main__", raising=False)
    monkeypatch.setattr(sys, "argv", ["volve", "--version"])
    with pytest.raises(SystemExit) as ver_exc:
        runpy.run_module("volve", run_name="__main__")
    assert ver_exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"volve-forecast {volve.__version__}"

    monkeypatch.delitem(sys.modules, "volve.__main__", raising=False)
    monkeypatch.setattr(sys, "argv", ["volve", "--help"])
    with pytest.raises(SystemExit) as help_exc:
        runpy.run_module("volve", run_name="__main__")
    assert help_exc.value.code == 0
    assert "usage: volve <command> [options]" in capsys.readouterr().out
