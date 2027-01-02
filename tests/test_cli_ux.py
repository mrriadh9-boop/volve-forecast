"""Fast, CI-safe unit tests for top-level CLI UX, aliases, and error handling."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

import volve
from volve import cli, egg_benchmark, norne_benchmark

EXPECTED_SUBCOMMANDS = (
    "forecast",
    "optimize",
    "benchmark-volve",
    "benchmark-egg",
    "benchmark-norne",
)


@pytest.mark.parametrize("argv", [[], ["--help"], ["-h"]])
def test_cli_bare_and_help_print_subcommands_without_training(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _forbid_execution(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Top-level help / bare invocation must not trigger training or subcommands.")

    monkeypatch.setattr(cli, "_run_volve_benchmark", _forbid_execution)
    monkeypatch.setattr(cli, "_run_forecast_cli", _forbid_execution)
    monkeypatch.setattr(cli, "_run_optimize_cli", _forbid_execution)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert cli.SUBCOMMANDS == EXPECTED_SUBCOMMANDS
    for subcmd in EXPECTED_SUBCOMMANDS:
        assert subcmd in captured.out


@pytest.mark.parametrize("argv", [["--version"], ["-V"]])
def test_cli_version_exits_zero_and_prints_package_version(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.strip() == f"volve-forecast {volve.__version__}"


def test_python_m_volve_help_subprocess_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "volve", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"python -m volve --help failed: stderr={proc.stderr!r}"
    for subcmd in EXPECTED_SUBCOMMANDS:
        assert subcmd in proc.stdout


def test_egg_benchmark_alias_flags_parse_identically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "egg_out"
    captured_ns: list[argparse.Namespace] = []
    orig_parse_args = argparse.ArgumentParser.parse_args

    class _StopAfterParse(Exception):
        pass

    def _capture_parse_args(
        self: argparse.ArgumentParser,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        ns = orig_parse_args(self, args, namespace)
        captured_ns.append(ns)
        raise _StopAfterParse()

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture_parse_args)

    canonical_argv = [
        "--egg-dir",
        str(out_dir),
        "--max-epochs",
        "12",
        "--t-cut-days",
        "600",
        "--step-days",
        "10",
        "--seeds",
        "42",
        "43",
    ]
    alias_argv = [
        "--output-dir",
        str(out_dir),
        "--epochs",
        "12",
        "--t-cut-days",
        "600",
        "--step-days",
        "10",
        "--seeds",
        "42",
        "43",
    ]

    with pytest.raises(_StopAfterParse):
        egg_benchmark.main(canonical_argv)
    with pytest.raises(_StopAfterParse):
        egg_benchmark.main(alias_argv)

    assert len(captured_ns) == 2
    ns_canonical, ns_alias = captured_ns
    assert vars(ns_canonical) == vars(ns_alias)
    assert ns_alias.egg_dir == out_dir
    assert ns_alias.max_epochs == 12
    assert not out_dir.exists()


def test_norne_benchmark_alias_flags_parse_identically(tmp_path: Path) -> None:
    out_dir = tmp_path / "norne_out"
    ns_canonical = norne_benchmark.parse_args(
        [
            "--norne-dir",
            str(out_dir),
            "--t-cut",
            "2004-06-01",
            "--max-epochs",
            "15",
            "--seeds",
            "42",
            "43",
        ]
    )
    ns_alias = norne_benchmark.parse_args(
        [
            "--output-dir",
            str(out_dir),
            "--cutoff",
            "2004-06-01",
            "--epochs",
            "15",
            "--seeds",
            "42",
            "43",
        ]
    )
    assert vars(ns_canonical) == vars(ns_alias)
    assert ns_alias.norne_dir == str(out_dir)
    assert ns_alias.t_cut == "2004-06-01"
    assert ns_alias.max_epochs == 15


@pytest.mark.parametrize(
    ("exc_cls", "message"),
    [
        (RuntimeError, "simulated runtime failure"),
        (ImportError, "optional dependency 'opm' is not installed"),
    ],
)
def test_cli_main_catches_runtime_and_import_errors_cleanly(
    exc_cls: type[Exception],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_error(_argv: list[str]) -> None:
        raise exc_cls(message)

    monkeypatch.setattr(cli, "_run_forecast_cli", _raise_error)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["forecast"])

    assert exc_info.value.code == 1
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == f"Error: {message}"
    assert "Traceback" not in captured.err


def test_forecast_cli_forwards_cutoff_date_to_load_field_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def _fake_load_field_csv(csv, *, injectors_csv=None, schema=None, cutoff_date=None):
        captured["csv"] = csv
        captured["injectors_csv"] = injectors_csv
        captured["schema"] = schema
        captured["cutoff_date"] = cutoff_date
        return SimpleNamespace()

    def _fake_run_field_forecast(dataset, *, config, output_dir=None):
        captured["run_cutoff_date"] = config.cutoff_date
        captured["output_dir"] = output_dir
        return SimpleNamespace(
            cadence="daily",
            step_days=1.0,
            feature_set="test",
            val_start="2024-01-01",
            cutoff_date=config.cutoff_date,
            scoreboard_df=SimpleNamespace(empty=True),
            output_dir=None,
        )

    monkeypatch.setattr("volve.adapter.load_field_csv", _fake_load_field_csv)
    monkeypatch.setattr("volve.adapter.run_field_forecast", _fake_run_field_forecast)

    csv_path = tmp_path / "producers.csv"
    cli._run_forecast_cli(["--csv", str(csv_path), "--cutoff", "2024-02-01"])

    assert captured["csv"] == str(csv_path)
    assert captured["schema"] is not None
    assert captured["cutoff_date"] == "2024-02-01"
    assert captured["run_cutoff_date"] == "2024-02-01"
    assert "cutoff=2024-02-01" in capsys.readouterr().out


def test_optimize_cli_forwards_cutoff_date_to_load_field_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def _fake_load_field_csv(csv, *, injectors_csv=None, schema=None, cutoff_date=None):
        captured["csv"] = csv
        captured["injectors_csv"] = injectors_csv
        captured["schema"] = schema
        captured["cutoff_date"] = cutoff_date
        return SimpleNamespace(step_days=1.0)

    def _fake_optimize_field_dataset(dataset, *, cutoff_date=None, config=None, output_dir=None):
        captured["opt_cutoff_date"] = cutoff_date
        captured["opt_output_dir"] = output_dir
        return SimpleNamespace(
            policy_name="test_policy",
            cutoff_date=cutoff_date,
            surrogate_summary={
                "baseline_oil_mean_ksm3": 1.0,
                "baseline_oil_p90_ksm3": 2.0,
                "optimized_oil_mean_ksm3": 3.0,
                "optimized_oil_p90_ksm3": 4.0,
                "delta_oil_mean_ksm3": 2.0,
                "delta_oil_pct": 200.0,
            },
        )

    monkeypatch.setattr("volve.adapter.load_field_csv", _fake_load_field_csv)
    monkeypatch.setattr("volve.optimize.optimize_field_dataset", _fake_optimize_field_dataset)

    csv_path = tmp_path / "producers.csv"
    cli._run_optimize_cli(["--csv", str(csv_path), "--cutoff", "2024-03-01"])

    assert captured["csv"] == str(csv_path)
    assert captured["schema"] is not None
    assert captured["cutoff_date"] == "2024-03-01"
    assert captured["opt_cutoff_date"] == "2024-03-01"
    assert "cutoff=2024-03-01" in capsys.readouterr().out
