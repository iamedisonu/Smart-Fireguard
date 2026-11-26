"""Inspect and inventory NIROPS Area_Progression PNG time-series files.

These PNGs are growth-curve plots (burned area vs UTC time), not CA grids.
Synthetic scenarios stay the primary runtime data; NIROPS is observational only.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Typical: CA-BTU-009205_Dixie_progression.png
# Also seen in this zip:
#   CA_SLU_009866_Pond_progression.png          (underscores)
#   ID-NCF-000321b_WestFork_progression.png     (letter suffix on id)
#   OR-731-S0314_TyeeComplex_progression.png    (alphanumeric unit code)
_NAME_RE = re.compile(
    r"^(?P<code>[A-Za-z0-9]+[-_][A-Za-z0-9]+[-_][A-Za-z0-9]+)_(?P<label>.+)_progression\.png$",
)

# Default paths relative to the FireGuard AI project root
DEFAULT_RAW_ROOT = Path("data/raw/nirops/Area_Progression_TimeSeries/Area_Progression_TimeSeries")
DEFAULT_SAMPLES_ROOT = Path("data/samples/nirops")
DEFAULT_INVENTORY_CSV = Path("data/processed/nirops_inventory.csv")


def project_root() -> Path:
    """Return repo root (folder that contains src/ and data/)."""
    # src/fireguard/data/nirops.py -> parents[3] == project root
    return Path(__file__).resolve().parents[3]


def resolve_under_project(path: Path | str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return project_root() / p


def parse_progression_filename(filename: str) -> dict[str, Any]:
    """Parse a NIROPS progression PNG basename into code + label fields."""
    name = Path(filename).name
    m = _NAME_RE.match(name)
    if not m:
        return {
            "filename": name,
            "incident_code": None,
            "label": None,
            "parse_ok": False,
        }
    return {
        "filename": name,
        "incident_code": m.group("code"),
        "label": m.group("label"),
        "parse_ok": True,
    }


def validate_png_file(path: Path | str) -> dict[str, Any]:
    """Check that a file exists, is non-empty, and starts with PNG magic bytes."""
    p = Path(path)
    result: dict[str, Any] = {
        "path": str(p),
        "exists": p.is_file(),
        "size_bytes": None,
        "valid_png": False,
        "error": None,
    }
    if not result["exists"]:
        result["error"] = "missing"
        return result
    size = p.stat().st_size
    result["size_bytes"] = size
    if size <= 0:
        result["error"] = "empty"
        return result
    try:
        with p.open("rb") as f:
            head = f.read(8)
    except OSError as exc:
        result["error"] = f"read_error:{exc}"
        return result
    if head != PNG_MAGIC:
        result["error"] = "bad_magic"
        return result
    result["valid_png"] = True
    return result


def list_pngs(root: Path | str | None = None) -> list[Path]:
    """List all *.png files under a NIROPS root (region folders)."""
    base = resolve_under_project(root) if root is not None else resolve_under_project(DEFAULT_RAW_ROOT)
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*.png") if p.is_file())


def build_inventory(root: Path | str | None = None) -> list[dict[str, Any]]:
    """Build one row per PNG: region, parse fields, size, validity."""
    base = resolve_under_project(root) if root is not None else resolve_under_project(DEFAULT_RAW_ROOT)
    rows: list[dict[str, Any]] = []
    for png in list_pngs(base):
        try:
            region = png.parent.name
        except Exception:
            region = ""
        parsed = parse_progression_filename(png.name)
        check = validate_png_file(png)
        rows.append(
            {
                "region": region,
                "filename": png.name,
                "relative_path": str(png.relative_to(base)).replace("\\", "/"),
                "incident_code": parsed["incident_code"],
                "label": parsed["label"],
                "parse_ok": parsed["parse_ok"],
                "size_bytes": check["size_bytes"],
                "valid_png": check["valid_png"],
                "error": check["error"],
            }
        )
    rows.sort(key=lambda r: (r["region"] or "", r["filename"] or ""))
    return rows


def inventory_to_csv(
    rows: list[dict[str, Any]] | None = None,
    out_path: Path | str | None = None,
    root: Path | str | None = None,
) -> Path:
    """Write inventory CSV under data/processed/ (small file, safe for git later)."""
    if rows is None:
        rows = build_inventory(root)
    out = resolve_under_project(out_path) if out_path is not None else resolve_under_project(DEFAULT_INVENTORY_CSV)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "region",
        "filename",
        "relative_path",
        "incident_code",
        "label",
        "parse_ok",
        "size_bytes",
        "valid_png",
        "error",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    return out


def inventory_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Quick counts for docs / tests."""
    by_region: dict[str, int] = {}
    bad = 0
    parse_fail = 0
    for r in rows:
        by_region[r["region"]] = by_region.get(r["region"], 0) + 1
        if not r["valid_png"]:
            bad += 1
        if not r["parse_ok"]:
            parse_fail += 1
    return {
        "total": len(rows),
        "by_region": dict(sorted(by_region.items())),
        "invalid_png": bad,
        "parse_fail": parse_fail,
    }
