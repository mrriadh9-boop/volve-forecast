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
    code = (
        "import sys, volve; "
        "forbidden = ('opm', 'resdata', 'res2df', 'chronos'); "
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not loaded, f'Optional modules imported at top level: {loaded}'; "
        "print(volve.__version__)"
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
        "date,well,oil_rate,water_rate,water_inj\n"
        "2020-01-01,PROD1,100.0,20.0,0.0\n",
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
