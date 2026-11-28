"""Load scenario JSON into a validated dict for later CA/GA stages.

Synthetic California-inspired scenarios are the primary runtime data.
NIROPS PNGs are cited as qualitative inspiration only (growth-curve plots).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_KEYS = (
    "id",
    "grid_w",
    "grid_h",
    "fuel_fraction",
    "ignition_cells",
    "wind_speed",
    "wind_direction_deg",
    "p_h",
    "max_steps",
    "seed",
)

OPTIONAL_DEFAULTS = {
    "title": "",
    "notes": "",
    "c1": 0.045,
    "c2": 0.131,
    "p_veg": 0.0,
    "p_den": 0.0,
    "p_s": 1.0,
    "moisture": 0.0,
    "burn_residence": 1,
    "inspired_by_nirops": [],
    "uci_meteo_hint": {},
    "priority_cells": [],
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def builtin_dir() -> Path:
    return Path(__file__).resolve().parent / "builtin"


def samples_scenarios_dir() -> Path:
    return project_root() / "data" / "samples" / "scenarios"


def _as_int_pair(cell: Any, *, grid_w: int, grid_h: int) -> tuple[int, int]:
    if not isinstance(cell, (list, tuple)) or len(cell) != 2:
        raise ValueError(f"ignition cell must be [x, y], got {cell!r}")
    x, y = int(cell[0]), int(cell[1])
    if not (0 <= x < grid_w and 0 <= y < grid_h):
        raise ValueError(f"ignition cell {(x, y)} outside grid {grid_w}x{grid_h}")
    return x, y


def validate_scenario(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a scenario dict. Raises ValueError on bad input."""
    if not isinstance(data, dict):
        raise ValueError("scenario must be a JSON object")

    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"scenario missing keys: {missing}")

    out = dict(OPTIONAL_DEFAULTS)
    out.update(data)

    out["id"] = str(out["id"]).strip()
    if not out["id"]:
        raise ValueError("id must be non-empty")

    out["grid_w"] = int(out["grid_w"])
    out["grid_h"] = int(out["grid_h"])
    if out["grid_w"] < 5 or out["grid_h"] < 5:
        raise ValueError("grid_w and grid_h must be >= 5")

    out["fuel_fraction"] = float(out["fuel_fraction"])
    if not (0.0 < out["fuel_fraction"] <= 1.0):
        raise ValueError("fuel_fraction must be in (0, 1]")

    ign = out["ignition_cells"]
    if not isinstance(ign, list) or not ign:
        raise ValueError("ignition_cells must be a non-empty list")
    out["ignition_cells"] = [
        list(_as_int_pair(c, grid_w=out["grid_w"], grid_h=out["grid_h"])) for c in ign
    ]

    out["wind_speed"] = float(out["wind_speed"])
    if out["wind_speed"] < 0:
        raise ValueError("wind_speed must be >= 0")

    out["wind_direction_deg"] = float(out["wind_direction_deg"]) % 360.0
    out["p_h"] = float(out["p_h"])
    if not (0.0 < out["p_h"] <= 1.0):
        raise ValueError("p_h must be in (0, 1]")

    out["c1"] = float(out["c1"])
    out["c2"] = float(out["c2"])
    out["p_veg"] = float(out["p_veg"])
    out["p_den"] = float(out["p_den"])
    out["p_s"] = float(out["p_s"])
    out["moisture"] = float(out["moisture"])
    if not (0.0 <= out["moisture"] <= 1.0):
        raise ValueError("moisture must be in [0, 1]")
    out["burn_residence"] = int(out["burn_residence"])
    if out["burn_residence"] < 1:
        raise ValueError("burn_residence must be >= 1")
    out["max_steps"] = int(out["max_steps"])
    if out["max_steps"] < 1:
        raise ValueError("max_steps must be >= 1")
    out["seed"] = int(out["seed"])

    insp = out.get("inspired_by_nirops") or []
    if not isinstance(insp, list):
        raise ValueError("inspired_by_nirops must be a list of filenames")
    out["inspired_by_nirops"] = [str(x) for x in insp]

    if out.get("uci_meteo_hint") is None:
        out["uci_meteo_hint"] = {}
    if not isinstance(out["uci_meteo_hint"], dict):
        raise ValueError("uci_meteo_hint must be an object")

    pri = out.get("priority_cells") or []
    if not isinstance(pri, list):
        raise ValueError("priority_cells must be a list of [x, y]")
    out["priority_cells"] = [
        list(_as_int_pair(c, grid_w=out["grid_w"], grid_h=out["grid_h"])) for c in pri
    ]

    return out


def load_scenario(path: Path | str) -> dict[str, Any]:
    """Load one scenario JSON file and validate it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"scenario not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {p}: {exc}") from exc
    scenario = validate_scenario(raw)
    scenario["source_path"] = str(p)
    return scenario


def list_builtin_scenario_paths() -> list[Path]:
    d = builtin_dir()
    if not d.is_dir():
        return []
    # Skip AppleDouble / junk (e.g. ._* from macOS tar) and non-utf8 files.
    out: list[Path] = []
    for p in sorted(d.glob("*.json")):
        if p.name.startswith("._"):
            continue
        try:
            p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        out.append(p)
    return out


def load_builtin_scenarios() -> list[dict[str, Any]]:
    """Load every JSON under scenarios/builtin/."""
    return [load_scenario(p) for p in list_builtin_scenario_paths()]


def load_scenario_by_id(scenario_id: str) -> dict[str, Any]:
    """Find a builtin scenario by its id field (or filename stem)."""
    sid = scenario_id.strip()
    for p in list_builtin_scenario_paths():
        if p.stem == sid:
            return load_scenario(p)
    for sc in load_builtin_scenarios():
        if sc["id"] == sid:
            return sc
    raise KeyError(f"no builtin scenario with id={sid!r}")
