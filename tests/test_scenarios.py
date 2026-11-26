"""Stage 3: synthetic CA scenario JSON load + validation."""

import json
from pathlib import Path

import pytest

from fireguard.scenarios.loader import (
    builtin_dir,
    load_builtin_scenarios,
    load_scenario,
    load_scenario_by_id,
    validate_scenario,
)


def test_builtin_scenarios_load():
    scenarios = load_builtin_scenarios()
    ids = sorted(s["id"] for s in scenarios)
    assert ids == ["ca_calm_small", "ca_dense_fuel", "ca_windy_ridge"]
    for sc in scenarios:
        assert sc["grid_w"] >= 5
        assert sc["ignition_cells"]
        assert isinstance(sc["inspired_by_nirops"], list)
        assert sc["inspired_by_nirops"], f"{sc['id']} should cite a NIROPS PNG"


def test_load_scenario_by_id():
    sc = load_scenario_by_id("ca_windy_ridge")
    assert sc["wind_speed"] == 6.0
    assert "Caldor" in sc["inspired_by_nirops"][0]


def test_sample_scenario_copy_matches_builtin():
    samples = Path(__file__).resolve().parents[1] / "data" / "samples" / "scenarios"
    if not samples.is_dir():
        pytest.skip("sample scenarios not copied yet")
    for p in sorted(builtin_dir().glob("*.json")):
        sample = samples / p.name
        assert sample.is_file(), f"missing sample copy {sample.name}"
        assert json.loads(sample.read_text(encoding="utf-8")) == json.loads(
            p.read_text(encoding="utf-8")
        )


def test_validate_rejects_bad_ignition():
    good = load_scenario_by_id("ca_calm_small")
    bad = dict(good)
    bad["ignition_cells"] = [[999, 999]]
    with pytest.raises(ValueError, match="outside grid"):
        validate_scenario(bad)


def test_validate_rejects_missing_keys():
    with pytest.raises(ValueError, match="missing keys"):
        validate_scenario({"id": "x"})


def test_load_invalid_json(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_scenario(p)
