"""Metrics computation and Parquet/JSON/Model artifact I/O helpers."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict

import polars as pl

from src.config import DATA_PROCESSED_DIR, MODELS_DIR


def ensure_artifact_dirs() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def save_parquet(df: pl.DataFrame, filename: str) -> Path:
    ensure_artifact_dirs()
    path = DATA_PROCESSED_DIR / filename
    df.write_parquet(path)
    return path


def load_parquet(filename: str) -> pl.DataFrame:
    return pl.read_parquet(DATA_PROCESSED_DIR / filename)


def save_json(payload: Dict[str, Any], filename: str) -> Path:
    ensure_artifact_dirs()
    path = DATA_PROCESSED_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def load_json(filename: str) -> Dict[str, Any]:
    with open(DATA_PROCESSED_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(obj: Any, filename: str) -> Path:
    ensure_artifact_dirs()
    path = MODELS_DIR / filename
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path


def load_pickle(filename: str) -> Any:
    with open(MODELS_DIR / filename, "rb") as f:
        return pickle.load(f)
