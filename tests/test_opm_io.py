"""Deterministic CI-safe tests for lazy optional-dependency ``volve.opm_io`` readers."""

from __future__ import annotations

import ast
import datetime as dt
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.opm_io import (
    _get_well_series,
    _normalize_summary_index,
    list_unrst_report_steps,
    read_opm_summary_dataframe,
)


def _make_intehead(day: int, month: int, year: int) -> np.ndarray:
    hdr = np.zeros(70, dtype=np.int32)
    hdr[64] = day
    hdr[65] = month
    hdr[66] = year
    return hdr


def _make_fake_module(name: str, **attrs: object) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _install_mock_packages(
    monkeypatch: pytest.MonkeyPatch,
    *,
    res2df_mod: types.ModuleType | None = None,
    resdata_summary_mod: types.ModuleType | None = None,
    resdata_resfile_mod: types.ModuleType | None = None,
    opm_ecl_mod: types.ModuleType | None = None,
    resfo_mod: types.ModuleType | None = None,
) -> None:
    """Install fake optional packages into ``sys.modules`` (``None`` simulates missing package)."""
    if res2df_mod is None:
        monkeypatch.setitem(sys.modules, "res2df", None)
    else:
        monkeypatch.setitem(sys.modules, "res2df", res2df_mod)

    if resdata_summary_mod is None and resdata_resfile_mod is None:
        monkeypatch.setitem(sys.modules, "resdata", None)
        monkeypatch.setitem(sys.modules, "resdata.summary", None)
        monkeypatch.setitem(sys.modules, "resdata.resfile", None)
    else:
        resdata_pkg = _make_fake_module("resdata")
        monkeypatch.setitem(sys.modules, "resdata", resdata_pkg)
        if resdata_summary_mod is None:
            monkeypatch.setitem(sys.modules, "resdata.summary", None)
        else:
            resdata_pkg.summary = resdata_summary_mod
            monkeypatch.setitem(sys.modules, "resdata.summary", resdata_summary_mod)
        if resdata_resfile_mod is None:
            monkeypatch.setitem(sys.modules, "resdata.resfile", None)
        else:
            resdata_pkg.resfile = resdata_resfile_mod
            monkeypatch.setitem(sys.modules, "resdata.resfile", resdata_resfile_mod)

    if opm_ecl_mod is None:
        monkeypatch.setitem(sys.modules, "opm", None)
        monkeypatch.setitem(sys.modules, "opm.io", None)
        monkeypatch.setitem(sys.modules, "opm.io.ecl", None)
    else:
        opm_pkg = _make_fake_module("opm")
        opm_io_pkg = _make_fake_module("opm.io")
        opm_pkg.io = opm_io_pkg
        opm_io_pkg.ecl = opm_ecl_mod
        monkeypatch.setitem(sys.modules, "opm", opm_pkg)
        monkeypatch.setitem(sys.modules, "opm.io", opm_io_pkg)
        monkeypatch.setitem(sys.modules, "opm.io.ecl", opm_ecl_mod)

    if resfo_mod is None:
        monkeypatch.setitem(sys.modules, "resfo", None)
    else:
        monkeypatch.setitem(sys.modules, "resfo", resfo_mod)


# ---------------------------------------------------------------------------
# Isolation & Helpers
# ---------------------------------------------------------------------------


def test_opm_io_has_no_top_level_optional_or_internal_imports() -> None:
    opm_io_path = Path(__file__).resolve().parents[1] / "src" / "volve" / "opm_io.py"
    tree = ast.parse(opm_io_path.read_text(encoding="utf-8"))
    banned_top = ("opm", "resdata", "res2df", "resfo", "volve")
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(banned_top), f"Forbidden top-level import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(banned_top), f"Forbidden top-level import from: {node.module}"

    script = (
        "import sys, volve.opm_io; "
        "banned = ('opm', 'resdata', 'res2df', 'resfo'); "
        "found = [m for m in sys.modules if m in banned or any(m.startswith(b + '.') for b in banned)]; "
        "assert not found, f'Unexpected optional imports: {found}'"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_normalize_summary_index_and_get_well_series() -> None:
    raw = pd.DataFrame(
        {
            "DATE": ["2020-02-01", "2020-01-01", "2020-01-15"],
            "WOPR:P1": ["120.5", "bad", 100.0],
        },
        index=[10, 20, 30],
    )
    raw_copy = raw.copy()
    norm = _normalize_summary_index(raw)
    pd.testing.assert_frame_equal(raw, raw_copy)  # Caller frame not mutated
    assert isinstance(norm.index, pd.DatetimeIndex)
    assert list(norm.index) == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-15"),
        pd.Timestamp("2020-02-01"),
    ]

    # Already a DatetimeIndex, unsorted -> sorted without dropping columns
    dt_unsorted = pd.DataFrame(
        {"WOPR:P1": [2.0, 1.0]},
        index=pd.DatetimeIndex(["2020-01-10", "2020-01-01"]),
    )
    dt_norm = _normalize_summary_index(dt_unsorted)
    assert list(dt_norm["WOPR:P1"]) == [1.0, 2.0]

    # _get_well_series coerces existing column and returns NaN float64 series for missing column
    s_ok = _get_well_series(norm, "WOPR", "P1")
    assert np.isnan(s_ok.iloc[0])
    assert s_ok.iloc[1] == pytest.approx(100.0)
    assert s_ok.iloc[2] == pytest.approx(120.5)

    s_miss = _get_well_series(norm, "WWPR", "P_MISSING")
    assert s_miss.dtype == np.float64
    assert s_miss.isna().all()
    assert s_miss.index.equals(norm.index)


# ---------------------------------------------------------------------------
# read_opm_summary_dataframe: All 3 Tiers & Fallback Sequencing
# ---------------------------------------------------------------------------


def test_summary_tier1_res2df_success_skips_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_file = tmp_path / "CASE.DATA"
    smspec_file = tmp_path / "CASE.SMSPEC"
    data_file.write_text("", encoding="utf-8")
    smspec_file.write_text("", encoding="utf-8")
    calls: list[tuple[str, str]] = []

    class _FakeResdataFiles:
        def __init__(self, p: str) -> None:
            calls.append(("res2df.ResdataFiles", p))
            self.path = p

    def _fake_df(rd_files: _FakeResdataFiles, time_index: str = "raw") -> pd.DataFrame:
        calls.append(("res2df.summary.df", time_index))
        return pd.DataFrame(
            {
                "DATE": ["2020-01-20", "2020-01-10"],
                "WOPR:PROD1": [90.0, 100.0],
            }
        )

    class _UnexpectedSummary:
        def __init__(self, _p: str) -> None:
            calls.append(("resdata", _p))
            raise AssertionError("resdata should not be called when res2df succeeds")

    class _UnexpectedESmry:
        def __init__(self, _p: str) -> None:
            calls.append(("opm", _p))
            raise AssertionError("opm should not be called when res2df succeeds")

    res2df_mod = _make_fake_module(
        "res2df",
        ResdataFiles=_FakeResdataFiles,
        summary=_make_fake_module("res2df.summary", df=_fake_df),
    )
    _install_mock_packages(
        monkeypatch,
        res2df_mod=res2df_mod,
        resdata_summary_mod=_make_fake_module("resdata.summary", Summary=_UnexpectedSummary),
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ESmry=_UnexpectedESmry),
    )

    # Even when .SMSPEC path is passed, sibling .DATA triggers Tier 1 first
    df, backend = read_opm_summary_dataframe(smspec_file)
    assert backend == "res2df"
    assert calls == [
        ("res2df.ResdataFiles", str(data_file.resolve())),
        ("res2df.summary.df", "raw"),
    ]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df["WOPR:PROD1"]) == [100.0, 90.0]


@pytest.mark.parametrize("use_pandas_frame", [True, False])
def test_summary_tier2_resdata_pandas_frame_and_numpy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_pandas_frame: bool
) -> None:
    data_file = tmp_path / "CASE.DATA"
    smspec_file = tmp_path / "CASE.SMSPEC"
    data_file.write_text("", encoding="utf-8")
    smspec_file.write_text("", encoding="utf-8")
    calls: list[str] = []

    class _FailingResdataFiles:
        def __init__(self, _p: str) -> None:
            calls.append("res2df")
            raise RuntimeError("res2df boom")

    class _FakeSummary:
        def __init__(self, p: str) -> None:
            calls.append("resdata")
            assert p == str(smspec_file.resolve())
            self.dates = [dt.datetime(2020, 1, 20), dt.datetime(2020, 1, 10)]

        def pandas_frame(self) -> pd.DataFrame:
            if use_pandas_frame:
                calls.append("resdata.pandas_frame")
                return pd.DataFrame(
                    {"WOPR:P1": [80.0, 100.0]},
                    index=pd.to_datetime(self.dates),
                )
            calls.append("resdata.pandas_frame_fail")
            raise AttributeError("no pandas_frame")

        def keys(self) -> list[str]:
            return ["WOPR:P1"]

        def numpy_vector(self, key: str) -> np.ndarray:
            calls.append(f"resdata.numpy_vector:{key}")
            return np.array([75.0, 95.0], dtype=np.float64)

    class _UnexpectedESmry:
        def __init__(self, _p: str) -> None:
            calls.append("opm")
            raise AssertionError("opm should not be called when resdata succeeds")

    res2df_mod = _make_fake_module(
        "res2df",
        ResdataFiles=_FailingResdataFiles,
        summary=_make_fake_module("res2df.summary", df=lambda *_a, **_kw: None),
    )
    _install_mock_packages(
        monkeypatch,
        res2df_mod=res2df_mod,
        resdata_summary_mod=_make_fake_module("resdata.summary", Summary=_FakeSummary),
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ESmry=_UnexpectedESmry),
    )

    df, backend = read_opm_summary_dataframe(data_file)
    assert backend == "resdata"
    assert calls[0:2] == ["res2df", "resdata"]
    assert "opm" not in calls
    expected = [100.0, 80.0] if use_pandas_frame else [95.0, 75.0]
    assert list(df["WOPR:P1"]) == pytest.approx(expected)
    assert list(df.index) == [pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-20")]


@pytest.mark.parametrize("callable_dates", [True, False])
def test_summary_tier3_opm_esmry_after_tier1_and_tier2_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, callable_dates: bool
) -> None:
    data_file = tmp_path / "CASE.DATA"
    smspec_file = tmp_path / "CASE.SMSPEC"
    data_file.write_text("", encoding="utf-8")
    smspec_file.write_text("", encoding="utf-8")
    calls: list[str] = []

    class _FailRes2df:
        def __init__(self, _p: str) -> None:
            calls.append("res2df")
            raise RuntimeError("tier1 failed")

    class _FailResdata:
        def __init__(self, _p: str) -> None:
            calls.append("resdata")
            raise ValueError("tier2 failed")

    class _FakeESmry:
        def __init__(self, p: str) -> None:
            calls.append("opm")
            assert p == str(smspec_file.resolve())
            self._dates = [dt.datetime(2020, 2, 1), dt.datetime(2020, 1, 1)]
            if callable_dates:
                self.dates = lambda: self._dates
            else:
                self.dates = self._dates

        def keys(self) -> list[str]:
            return ["WOPR:P1", "WWPR:P1"]

        def __getitem__(self, key: str) -> np.ndarray:
            return {"WOPR:P1": np.array([50.0, 70.0]), "WWPR:P1": np.array([30.0, 10.0])}[key]

    _install_mock_packages(
        monkeypatch,
        res2df_mod=_make_fake_module(
            "res2df",
            ResdataFiles=_FailRes2df,
            summary=_make_fake_module("res2df.summary", df=lambda *_a, **_kw: None),
        ),
        resdata_summary_mod=_make_fake_module("resdata.summary", Summary=_FailResdata),
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ESmry=_FakeESmry),
    )

    df, backend = read_opm_summary_dataframe(data_file)
    assert backend == "opm.io.ecl.ESmry"
    assert calls == ["res2df", "resdata", "opm"]
    assert list(df["WOPR:P1"]) == pytest.approx([70.0, 50.0])
    assert list(df["WWPR:P1"]) == pytest.approx([10.0, 30.0])


def test_summary_smspec_only_skips_res2df_and_all_fail_reports_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smspec_file = tmp_path / "ONLY.SMSPEC"
    smspec_file.write_text("", encoding="utf-8")
    calls: list[str] = []

    class _UnexpectedRes2df:
        def __init__(self, _p: str) -> None:
            calls.append("res2df")
            raise AssertionError("res2df must not run when .DATA does not exist")

    class _FailResdata:
        def __init__(self, _p: str) -> None:
            calls.append("resdata")
            raise RuntimeError("rd fail")

    class _FailESmry:
        def __init__(self, _p: str) -> None:
            calls.append("opm")
            raise OSError("opm fail")

    _install_mock_packages(
        monkeypatch,
        res2df_mod=_make_fake_module(
            "res2df",
            ResdataFiles=_UnexpectedRes2df,
            summary=_make_fake_module("res2df.summary", df=lambda *_a, **_kw: None),
        ),
        resdata_summary_mod=_make_fake_module("resdata.summary", Summary=_FailResdata),
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ESmry=_FailESmry),
    )

    with pytest.raises(RuntimeError, match="Failed to read OPM summary") as exc_info:
        read_opm_summary_dataframe(smspec_file)
    assert calls == ["resdata", "opm"]
    msg = str(exc_info.value)
    assert "resdata: RuntimeError: rd fail" in msg
    assert "opm: OSError: opm fail" in msg
    assert "res2df:" not in msg


def test_summary_all_three_tiers_fail_and_missing_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Neither .DATA nor .SMSPEC exists -> empty Errors list
    missing = tmp_path / "MISSING.DATA"
    with pytest.raises(RuntimeError, match=r"Errors: \[\]"):
        read_opm_summary_dataframe(missing)

    # Only .DATA exists -> res2df error only
    data_only = tmp_path / "DATA_ONLY.DATA"
    data_only.write_text("", encoding="utf-8")
    _install_mock_packages(monkeypatch)
    with pytest.raises(RuntimeError) as exc_data_only:
        read_opm_summary_dataframe(data_only)
    msg_do = str(exc_data_only.value)
    assert "res2df:" in msg_do
    assert "resdata:" not in msg_do
    assert "opm:" not in msg_do

    # Both files exist, all 3 fail -> all 3 errors recorded
    smspec_both = tmp_path / "DATA_ONLY.SMSPEC"
    smspec_both.write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError) as exc_all:
        read_opm_summary_dataframe(data_only)
    msg_all = str(exc_all.value)
    assert "res2df:" in msg_all
    assert "resdata:" in msg_all
    assert "opm:" in msg_all


# ---------------------------------------------------------------------------
# list_unrst_report_steps: All 3 Tiers & Fallback Sequencing
# ---------------------------------------------------------------------------


def test_unrst_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="UNRST file not found"):
        list_unrst_report_steps(tmp_path / "DOES_NOT_EXIST.UNRST")


def test_unrst_tier1_opm_erst_success_skips_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unrst = tmp_path / "CASE.UNRST"
    unrst.write_bytes(b"mock")
    calls: list[str] = []

    class _FakeERst:
        def __init__(self, p: str) -> None:
            calls.append("opm")
            assert p == str(unrst.resolve())
            self.report_steps = [12, 3]

        def __getitem__(self, key: tuple[str, int]) -> np.ndarray:
            kw, step = key
            assert kw == "INTEHEAD"
            return {3: _make_intehead(15, 3, 2020), 12: _make_intehead(20, 6, 2020)}[step]

    class _UnexpectedResdata:
        def __init__(self, _p: str) -> None:
            calls.append("resdata")
            raise AssertionError("resdata should not be called when ERst succeeds")

    def _unexpected_resfo(_p: str) -> list[object]:
        calls.append("resfo")
        raise AssertionError("resfo should not be called when ERst succeeds")

    _install_mock_packages(
        monkeypatch,
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ERst=_FakeERst),
        resdata_resfile_mod=_make_fake_module("resdata.resfile", ResdataFile=_UnexpectedResdata),
        resfo_mod=_make_fake_module("resfo", lazy_read=_unexpected_resfo),
    )

    steps = list_unrst_report_steps(unrst)
    assert calls == ["opm"]
    assert steps == [(3, dt.date(2020, 3, 15)), (12, dt.date(2020, 6, 20))]


@pytest.mark.parametrize("step_source", ["seqnum", "report_steps", "iget_report_step", "index"])
def test_unrst_tier2_resdata_step_number_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step_source: str
) -> None:
    unrst = tmp_path / "CASE.UNRST"
    unrst.write_bytes(b"mock")
    calls: list[str] = []

    headers = [_make_intehead(5, 5, 2021), _make_intehead(1, 2, 2021)]
    seqnums = [np.array([20]), np.array([10])]

    class _EmptyERst:
        def __init__(self, _p: str) -> None:
            calls.append("opm")
            self.report_steps: list[int] = []  # empty forces fallthrough to Tier 2

    class _FakeResdataFile:
        def __init__(self, p: str) -> None:
            calls.append("resdata")
            assert p == str(unrst.resolve())
            if step_source == "report_steps":
                self.report_steps = [40, 15]

        def count(self, kw: str) -> int:
            if kw == "INTEHEAD":
                return len(headers)
            if kw == "SEQNUM":
                return len(seqnums) if step_source == "seqnum" else 0
            return 0

        def iget_named_kw(self, kw: str, idx: int) -> np.ndarray:
            if kw == "INTEHEAD":
                return headers[idx]
            if kw == "SEQNUM":
                return seqnums[idx]
            raise KeyError(kw)

    if step_source == "iget_report_step":
        _FakeResdataFile.iget_report_step = lambda _self, idx: [9, 4][idx]  # type: ignore[attr-defined]

    def _unexpected_resfo(_p: str) -> list[object]:
        calls.append("resfo")
        raise AssertionError("resfo should not be called when resdata succeeds")

    _install_mock_packages(
        monkeypatch,
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ERst=_EmptyERst),
        resdata_resfile_mod=_make_fake_module("resdata.resfile", ResdataFile=_FakeResdataFile),
        resfo_mod=_make_fake_module("resfo", lazy_read=_unexpected_resfo),
    )

    steps = list_unrst_report_steps(unrst)
    assert calls == ["opm", "resdata"]
    expected = {
        "seqnum": [(10, dt.date(2021, 2, 1)), (20, dt.date(2021, 5, 5))],
        "report_steps": [(15, dt.date(2021, 2, 1)), (40, dt.date(2021, 5, 5))],
        "iget_report_step": [(4, dt.date(2021, 2, 1)), (9, dt.date(2021, 5, 5))],
        "index": [(0, dt.date(2021, 5, 5)), (1, dt.date(2021, 2, 1))],
    }[step_source]
    assert steps == expected


def test_unrst_tier3_resfo_after_tier1_and_tier2_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unrst = tmp_path / "CASE.UNRST"
    unrst.write_bytes(b"mock")
    calls: list[str] = []

    class _FailERst:
        def __init__(self, _p: str) -> None:
            calls.append("opm")
            raise RuntimeError("erst boom")

    class _EmptyResdataFile:
        def __init__(self, _p: str) -> None:
            calls.append("resdata")

        def count(self, _kw: str) -> int:
            return 0  # triggers fallthrough to Tier 3

    class _Entry:
        def __init__(self, kw: str, arr: np.ndarray) -> None:
            self._kw = kw
            self._arr = arr

        def read_keyword(self) -> str:
            return self._kw

        def read_array(self) -> np.ndarray:
            return self._arr

    def _fake_lazy_read(p: str) -> list[_Entry]:
        calls.append("resfo")
        assert p == str(unrst.resolve())
        return [
            _Entry("INTEHEAD", _make_intehead(1, 1, 1999)),  # stray without preceding SEQNUM -> ignored
            _Entry("SEQNUM  ", np.array([7])),
            _Entry("DOUBHEAD", np.array([1.0, 2.0])),  # unrelated keyword -> ignored
            _Entry("INTEHEAD", _make_intehead(14, 8, 2022)),
            _Entry("SEQNUM", np.array([2])),
            _Entry("INTEHEAD", _make_intehead(3, 1, 2022)),
        ]

    _install_mock_packages(
        monkeypatch,
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ERst=_FailERst),
        resdata_resfile_mod=_make_fake_module("resdata.resfile", ResdataFile=_EmptyResdataFile),
        resfo_mod=_make_fake_module("resfo", lazy_read=_fake_lazy_read),
    )

    steps = list_unrst_report_steps(unrst)
    assert calls == ["opm", "resdata", "resfo"]
    assert steps == [(2, dt.date(2022, 1, 3)), (7, dt.date(2022, 8, 14))]


def test_unrst_all_tiers_fail_or_empty_raises_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unrst = tmp_path / "CASE.UNRST"
    unrst.write_bytes(b"mock")

    # All 3 missing
    _install_mock_packages(monkeypatch)
    with pytest.raises(RuntimeError, match="Could not inspect UNRST report steps") as exc_missing:
        list_unrst_report_steps(unrst)
    msg = str(exc_missing.value)
    assert "opm:" in msg
    assert "resdata:" in msg
    assert "resfo:" in msg

    # All 3 present but return empty/no INTEHEAD -> still raises RuntimeError
    class _EmptyERst:
        def __init__(self, _p: str) -> None:
            self.report_steps: list[int] = []

    class _EmptyResdataFile:
        def __init__(self, _p: str) -> None:
            pass

        def count(self, _kw: str) -> int:
            return 0

    _install_mock_packages(
        monkeypatch,
        opm_ecl_mod=_make_fake_module("opm.io.ecl", ERst=_EmptyERst),
        resdata_resfile_mod=_make_fake_module("resdata.resfile", ResdataFile=_EmptyResdataFile),
        resfo_mod=_make_fake_module("resfo", lazy_read=lambda _p: []),
    )
    with pytest.raises(RuntimeError, match=r"Errors: \[\]"):
        list_unrst_report_steps(unrst)
