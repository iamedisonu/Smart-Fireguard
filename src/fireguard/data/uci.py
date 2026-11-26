"""Optional UCI Forest Fires CSV helpers (meteo stats only — not perimeter validation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_RAW_CSV = Path("data/raw/uci/forestfires.csv")
DEFAULT_SAMPLE_CSV = Path("data/samples/uci/forestfires.csv")

# Columns we care about for demo wind / weather knobs
METEO_COLS = ("temp", "RH", "wind", "rain")


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_under_project(path: Path | str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return project_root() / p


def load_forest_fires(path: Path | str | None = None) -> pd.DataFrame:
    """Load the UCI forestfires CSV. Prefers samples/, then raw/."""
    if path is not None:
        csv_path = resolve_under_project(path)
    else:
        sample = resolve_under_project(DEFAULT_SAMPLE_CSV)
        raw = resolve_under_project(DEFAULT_RAW_CSV)
        csv_path = sample if sample.is_file() else raw
    if not csv_path.is_file():
        raise FileNotFoundError(f"UCI forestfires.csv not found at {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [c for c in METEO_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"UCI CSV missing meteo columns: {missing}")
    # Drop rows where meteo values are non-numeric / NaN
    cleaned = df.copy()
    for col in METEO_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    before = len(cleaned)
    cleaned = cleaned.dropna(subset=list(METEO_COLS))
    cleaned.attrs["rows_dropped_invalid_meteo"] = before - len(cleaned)
    cleaned.attrs["source_path"] = str(csv_path)
    return cleaned


def meteo_summary(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Return simple medians / ranges for mapping into CA wind-ish params.

    Important: UCI is Portuguese forest-fire *meteo + burned area*, not Western US
    NIROPS perimeters. Use only as loose demo knobs — never as validation.
    """
    if df is None:
        df = load_forest_fires()
    out: dict[str, Any] = {
        "n_rows": int(len(df)),
        "source_path": df.attrs.get("source_path"),
        "rows_dropped_invalid_meteo": int(df.attrs.get("rows_dropped_invalid_meteo", 0)),
        "disclaimer": (
            "UCI Forest Fires is optional meteo context only. "
            "Do not claim NIROPS or CA perimeter validation from this CSV."
        ),
    }
    for col in METEO_COLS:
        series = df[col]
        out[col] = {
            "min": float(series.min()),
            "p50": float(series.median()),
            "p90": float(series.quantile(0.9)),
            "max": float(series.max()),
            "mean": float(series.mean()),
        }
    return out
