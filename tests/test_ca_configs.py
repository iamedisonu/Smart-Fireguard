"""Stage 4: CA params + builtin scenario wiring."""

import pytest

from fireguard.ca.grid import CellState
from fireguard.ca.spread import CAParams, create_simulation, simulation_from_scenario
from fireguard.scenarios import load_builtin_scenarios, load_scenario_by_id


def test_caparams_defaults_are_sane():
    p = CAParams()
    assert 0.0 < p.p_h <= 1.0
    assert p.wind_speed >= 0
    assert p.moisture == 0.0
    assert p.burn_residence >= 1


def test_caparams_wraps_wind_direction():
    p = CAParams(wind_direction_deg=370.0)
    assert p.wind_direction_deg == pytest.approx(10.0)


def test_create_simulation_shapes_and_ignition():
    sim = create_simulation(
        12,
        10,
        fuel_fraction=0.9,
        ignition_cells=[(3, 4)],
        params=CAParams(seed=1, max_steps=5),
    )
    assert sim.width == 12
    assert sim.height == 10
    assert sim.grid.shape == (10, 12)
    assert sim.grid[4, 3] == CellState.BURNING
    assert sim.veg.shape == (10, 12)
    assert sim.moisture_map.shape == (10, 12)


def test_all_builtin_scenarios_run_headless():
    scenarios = load_builtin_scenarios()
    assert len(scenarios) == 3
    for sc in scenarios:
        # Keep tests fast: fewer steps than full scenario max
        sim = simulation_from_scenario(sc)
        # Override to a short run without mutating scenario dict permanently
        sim.params.max_steps = min(8, sc["max_steps"])
        result = sim.run(sim.params.max_steps)
        assert result["steps_run"] == sim.params.max_steps
        assert 0.0 <= result["burned_fraction"] <= 1.0
        assert 0.0 <= result["containment_fraction"] <= 1.0
        assert result["burned_fraction"] + result["containment_fraction"] == pytest.approx(
            1.0
        )
        assert result["counts"]["burning"] + result["counts"]["burned"] >= 1


def test_scenario_accepts_barrier_cells():
    sc = load_scenario_by_id("ca_calm_small")
    # Vertical wall through mid grid
    mid_x = sc["grid_w"] // 2
    wall = [(mid_x, y) for y in range(sc["grid_h"])]
    sim = simulation_from_scenario(sc, barrier_cells=wall)
    assert sim.counts()["barrier"] == sc["grid_h"]
    result = sim.run(min(10, sc["max_steps"]))
    assert "containment_fraction" in result


def test_simulation_from_scenario_honors_seed_and_wind():
    sc = load_scenario_by_id("ca_windy_ridge")
    sim = simulation_from_scenario(sc)
    assert sim.params.seed == sc["seed"]
    assert sim.params.wind_speed == sc["wind_speed"]
    assert sim.params.p_h == sc["p_h"]
    assert sim.width == sc["grid_w"]
    assert sim.height == sc["grid_h"]


def test_moisture_override_on_scenario():
    sc = load_scenario_by_id("ca_calm_small")
    sim = simulation_from_scenario(sc, moisture=0.4)
    assert sim.params.moisture == pytest.approx(0.4)
    assert float(sim.moisture_map[0, 0]) == pytest.approx(0.4)


def test_scenario_loader_accepts_optional_moisture():
    sc = load_scenario_by_id("ca_calm_small")
    assert "moisture" in sc
    assert sc["moisture"] == 0.0
    assert sc["p_veg"] == 0.0
    assert sc["burn_residence"] == 1
