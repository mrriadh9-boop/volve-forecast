"""Atomic file persistence helpers (same-directory temp file + os.replace)."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def atomic_write_text(text: str, path: Path | str, encoding: str = "utf-8") -> None:
    """Atomically write text to `path` via a same-directory temporary file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(obj: Any, path: Path | str, *, indent: int = 2) -> None:
    """Atomically serialize `obj` as JSON to `path`."""
    payload = json.dumps(obj, indent=indent)
    atomic_write_text(payload, path, encoding="utf-8")


def atomic_write_csv(df: pd.DataFrame, path: Path | str, *, index: bool = False) -> None:
    """Atomically write DataFrame `df` as CSV to `path` via a same-directory temp file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            df.to_csv(fh, index=index)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_joblib(obj: Any, path: Path | str) -> None:
    """Atomically serialize `obj` with joblib to `path` via a same-directory temporary file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def atomic_savefig(fig: Any, path: Path | str, **kwargs: Any) -> None:
    """Atomically save a Matplotlib figure to `path` via a same-directory temporary file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix if p.suffix else ".png"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=f".tmp{suffix}",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        fig.savefig(tmp_path, **kwargs)
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise
