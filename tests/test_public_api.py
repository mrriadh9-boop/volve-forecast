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
