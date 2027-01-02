"""Tests for atomic joblib and PyTorch checkpoint persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pytest
import torch

import volve.io_utils as io_utils
import volve.metrics as metrics
from volve.metrics import atomic_save_joblib, atomic_save_torch_checkpoint
from volve.models import QuantileMultiWellGRU, load_torch_checkpoint


def _assert_no_tmp_files(root: Path, expected: list[Path] | None = None) -> None:
    assert list(root.rglob("*.tmp*")) == []
    if expected is not None:
        assert sorted(p for p in root.rglob("*") if p.is_file()) == sorted(expected)


def test_atomic_save_joblib_round_trip_nested_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deeper" / "artifact.joblib"
    payload = {"weights": [1, 2, 3], "name": "test"}

    atomic_save_joblib(payload, target)

    assert target.exists()
    assert joblib.load(target) == payload
    _assert_no_tmp_files(tmp_path, [target])


def test_io_utils_atomic_save_joblib_round_trip_nested_directory(tmp_path: Path) -> None:
    from volve.io_utils import atomic_save_joblib as io_atomic_save_joblib

    target = tmp_path / "nested" / "deeper" / "artifact.joblib"
    payload = {"weights": [4, 5, 6], "name": "io-utils"}

    io_atomic_save_joblib(payload, target)

    assert target.exists()
    assert joblib.load(target) == payload
    _assert_no_tmp_files(tmp_path, [target])


def test_metrics_atomic_save_joblib_delegates_to_io_utils(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, Path]] = []

    def _record(obj: Any, path: Path | str) -> None:
        calls.append((obj, Path(path)))

    monkeypatch.setattr(io_utils, "atomic_save_joblib", _record)
    target = tmp_path / "delegated.joblib"

    atomic_save_joblib({"a": 1}, target)

    assert calls == [({"a": 1}, target)]


def test_atomic_save_torch_checkpoint_round_trip_nested_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deeper" / "model.pt"
    model = QuantileMultiWellGRU(n_seq_feats=3, n_static_feats=2, hidden=8)
    metadata = {"epoch": 1, "tag": "atomic"}

    atomic_save_torch_checkpoint(model, target, metadata=metadata)

    assert target.exists()
    loaded, loaded_metadata = load_torch_checkpoint(target, torch.device("cpu"))
    assert loaded_metadata == metadata
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
    _assert_no_tmp_files(tmp_path, [target])


@pytest.mark.parametrize(
    ("target_name", "use_existing_target"),
    [
        ("artifact.joblib", False),
        ("artifact.joblib", True),
    ],
)
def test_atomic_save_joblib_failure_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_name: str,
    use_existing_target: bool,
) -> None:
    target = tmp_path / "nested" / target_name
    if use_existing_target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"original")

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("joblib failure")

    monkeypatch.setattr(joblib, "dump", _raise)

    with pytest.raises(RuntimeError, match="joblib failure"):
        atomic_save_joblib({"a": 1}, target)

    if use_existing_target:
        assert target.read_bytes() == b"original"
        _assert_no_tmp_files(tmp_path, [target])
    else:
        assert not target.exists()
        _assert_no_tmp_files(tmp_path, [])


def test_metrics_atomic_save_torch_checkpoint_delegates_to_save_torch_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = QuantileMultiWellGRU(n_seq_feats=3, n_static_feats=2, hidden=8)
    calls: list[tuple[Any, Path, dict[str, Any] | None]] = []

    def _record(m: Any, path: Path | str, metadata: dict[str, Any] | None = None) -> None:
        calls.append((m, Path(path), metadata))

    monkeypatch.setattr(metrics, "save_torch_checkpoint", _record)
    target = tmp_path / "delegated.pt"

    atomic_save_torch_checkpoint(model, target, metadata={"epoch": 2})

    assert calls == [(model, target, {"epoch": 2})]


@pytest.mark.parametrize(
    ("target_name", "use_existing_target"),
    [
        ("model.pt", False),
        ("model.pt", True),
    ],
)
def test_atomic_save_torch_checkpoint_failure_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_name: str,
    use_existing_target: bool,
) -> None:
    target = tmp_path / "nested" / target_name
    if use_existing_target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"original")
    model = QuantileMultiWellGRU(n_seq_feats=3, n_static_feats=2, hidden=8)
    temp_paths: list[Path] = []

    def _raise(payload: Any, path: Any, *args: Any, **kwargs: Any) -> None:
        tmp = Path(path)
        assert tmp.exists()
        temp_paths.append(tmp)
        raise RuntimeError("checkpoint failure")

    monkeypatch.setattr(torch, "save", _raise)

    with pytest.raises(RuntimeError, match="checkpoint failure"):
        atomic_save_torch_checkpoint(model, target, metadata={"epoch": 1})

    assert len(temp_paths) == 1
    if use_existing_target:
        assert target.read_bytes() == b"original"
        _assert_no_tmp_files(tmp_path, [target])
    else:
        assert not target.exists()
        _assert_no_tmp_files(tmp_path, [])


@pytest.mark.parametrize(
    ("target_name", "use_existing_target"),
    [
        ("plot.png", False),
        ("plot.png", True),
    ],
)
def test_atomic_savefig_failure_cleans_up(
    tmp_path: Path,
    target_name: str,
    use_existing_target: bool,
) -> None:
    target = tmp_path / "nested" / target_name
    if use_existing_target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"original")
    temp_paths: list[Path] = []

    class _FailingFigure:
        def savefig(self, path: Path | str, **kwargs: Any) -> None:
            tmp = Path(path)
            assert tmp.exists()
            temp_paths.append(tmp)
            raise RuntimeError("savefig failure")

    with pytest.raises(RuntimeError, match="savefig failure"):
        io_utils.atomic_savefig(_FailingFigure(), target, dpi=80)

    assert len(temp_paths) == 1
    if use_existing_target:
        assert target.read_bytes() == b"original"
        _assert_no_tmp_files(tmp_path, [target])
    else:
        assert not target.exists()
        _assert_no_tmp_files(tmp_path, [])
