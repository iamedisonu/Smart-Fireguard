"""Stage 4: barriers, empty fuel, bounds, residence, neighbors."""

import numpy as np
import pytest

from fireguard.ca.grid import (
    CellState,
    empty_grid,
    moore_neighbors,
    place_barriers,
    place_ignitions,
)
from fireguard.ca.spread import CAParams, WildfireCA, create_simulation


def test_moore_neighbors_corner_and_center():
    assert set(moore_neighbors(0, 0, 5, 5)) == {(1, 0), (0, 1), (1, 1)}
    assert len(moore_neighbors(2, 2, 5, 5)) == 8


def test_barrier_never_ignites():
    grid = empty_grid(9, 9, fill=CellState.FUEL)
    place_barriers(grid, [(4, 4)])
    place_ignitions(grid, [(3, 4)])
    assert grid[4, 4] == CellState.BARRIER
    rng = np.random.default_rng(0)
    sim = WildfireCA(
        grid=grid,
        params=CAParams(p_h=0.99, wind_speed=0.0, max_steps=15, seed=0),
        rng=rng,
        veg=np.zeros((9, 9)),
        density=np.zeros((9, 9)),
        moisture_map=np.zeros((9, 9)),
    )
    sim.run()
    assert sim.grid[4, 4] == CellState.BARRIER


def test_barrier_wall_blocks_spread_corridor():
    """Vertical protected wall stops fire from left half to right half."""
    w, h = 21, 11
    grid = empty_grid(w, h, fill=CellState.FUEL)
    wall = [(10, y) for y in range(h)]
    place_barriers(grid, wall)
    place_ignitions(grid, [(2, 5)])
    sim = WildfireCA(
        grid=grid,
        params=CAParams(p_h=0.95, wind_speed=0.0, max_steps=40, seed=3),
        rng=np.random.default_rng(3),
        veg=np.zeros((h, w)),
        density=np.zeros((h, w)),
        moisture_map=np.zeros((h, w)),
    )
    sim.run()
    right = sim.grid[:, 11:]
    assert not np.any((right == CellState.BURNING) | (right == CellState.BURNED))


def test_live_place_barriers_api_blocks_crossing():
    """WildfireCA.place_barriers() is the mid-run / GA firebreak API."""
    sim = create_simulation(
        21,
        11,
        fuel_fraction=1.0,
        ignition_cells=[(2, 5)],
        params=CAParams(p_h=0.95, wind_speed=0.0, max_steps=40, seed=3),
    )
    wall = [(10, y) for y in range(sim.height)]
    n = sim.place_barriers(wall)
    assert n == sim.height
    assert all(sim.grid[y, 10] == CellState.BARRIER for y in range(sim.height))
    result = sim.run()
    right = sim.grid[:, 11:]
    assert not np.any((right == CellState.BURNING) | (right == CellState.BURNED))
    # Wall itself never flips to burned/burning
    assert all(sim.grid[y, 10] == CellState.BARRIER for y in range(sim.height))
    assert result["containment_fraction"] == pytest.approx(
        1.0 - result["burned_fraction"]
    )


def test_create_simulation_barrier_cells_kwarg():
    sim = create_simulation(
        15,
        9,
        fuel_fraction=1.0,
        ignition_cells=[(2, 4)],
        barrier_cells=[(7, y) for y in range(9)],
        params=CAParams(p_h=0.99, wind_speed=0.0, max_steps=30, seed=5),
    )
    assert sim.counts()["barrier"] == 9
    sim.run()
    assert not np.any(
        (sim.grid[:, 8:] == CellState.BURNING) | (sim.grid[:, 8:] == CellState.BURNED)
    )


def test_fire_cannot_jump_single_cell_gapless_wall():
    """Moore radius is 1: a continuous 1-cell wall is enough; no hopping over."""
    sim = create_simulation(
        13,
        7,
        fuel_fraction=1.0,
        ignition_cells=[(1, 3)],
        barrier_cells=[(6, y) for y in range(7)],
        params=CAParams(p_h=0.99, wind_speed=5.0, wind_direction_deg=0.0, max_steps=25, seed=9),
    )
    # Force neighbors just west of wall to burn so pressure is high
    sim.run()
    assert not np.any(
        (sim.grid[:, 7:] == CellState.BURNING) | (sim.grid[:, 7:] == CellState.BURNED)
    )
    assert np.all(sim.grid[:, 6] == CellState.BARRIER)


def test_out_of_bounds_ignition_raises():
    with pytest.raises(ValueError, match="outside grid"):
        create_simulation(
            10,
            10,
            fuel_fraction=1.0,
            ignition_cells=[(99, 0)],
            params=CAParams(seed=1),
        )


def test_out_of_bounds_barrier_raises():
    grid = empty_grid(5, 5, fill=CellState.FUEL)
    with pytest.raises(ValueError, match="outside grid"):
        place_barriers(grid, [(-1, 0)])


def test_empty_fuel_fraction_only_burns_ignition():
    sim = create_simulation(
        10,
        10,
        fuel_fraction=0.0,
        ignition_cells=[(5, 5)],
        params=CAParams(p_h=0.9, max_steps=5, seed=2),
    )
    # Ignition forced onto the cell even if fuel_fraction was 0
    assert sim.grid[5, 5] == CellState.BURNING
    sim.run()
    assert int(np.sum(sim.grid == CellState.BURNED)) == 1
    assert int(np.sum(sim.grid == CellState.FUEL)) == 0


def test_burning_becomes_burned_after_residence():
    sim = create_simulation(
        8,
        8,
        fuel_fraction=0.0,
        ignition_cells=[(4, 4)],
        params=CAParams(burn_residence=1, max_steps=1, seed=1, moisture=1.0),
    )
    sim.step()
    assert sim.grid[4, 4] == CellState.BURNED


def test_invalid_grid_size():
    from fireguard.ca.grid import build_fuel_grid

    with pytest.raises(ValueError):
        build_fuel_grid(0, 5, 0.5, np.random.default_rng(0))


def test_run_until_extinguished_stops_early():
    sim = create_simulation(
        6,
        6,
        fuel_fraction=0.0,
        ignition_cells=[(3, 3)],
        params=CAParams(max_steps=50, seed=1, moisture=1.0),
    )
    result = sim.run_until_extinguished()
    assert result["steps_run"] < 50
    assert result["counts"]["burning"] == 0
    assert "containment_fraction" in result
    assert result["burned_fraction"] + result["containment_fraction"] == pytest.approx(
        1.0
    )


def test_stats_burned_and_containment_sum_to_one():
    sim = create_simulation(
        12,
        12,
        fuel_fraction=1.0,
        ignition_cells=[(6, 6)],
        params=CAParams(p_h=0.7, max_steps=8, seed=4, moisture=0.0),
    )
    before = sim.stats()
    assert before["step"] == 0
    assert before["burned_fraction"] + before["containment_fraction"] == pytest.approx(
        1.0
    )
    assert before["initial_fuel"] == 12 * 12
    sim.run(5)
    after = sim.stats()
    assert after["step"] == 5
    assert after["burned_fraction"] + after["containment_fraction"] == pytest.approx(1.0)
    assert after["counts"]["burning"] + after["counts"]["burned"] >= 1


def test_risk_map_only_marks_fuel_touching_fire():
    sim = create_simulation(
        5,
        5,
        fuel_fraction=1.0,
        ignition_cells=[(2, 2)],
        params=CAParams(p_h=0.5, wind_speed=0.0, moisture=0.0, seed=1),
    )
    risk = sim.risk_map()
    assert risk.shape == (5, 5)
    # Ignition cell itself is BURNING → risk 0 there
    assert risk[2, 2] == pytest.approx(0.0)
    # Orthogonal neighbors are FUEL touching fire → p_burn = p_h (wind=0 → p_w=1)
    assert risk[2, 3] == pytest.approx(0.5)  # east of ignition (x+1)
    assert risk[2, 1] == pytest.approx(0.5)  # west
    assert risk[1, 2] == pytest.approx(0.5)  # north
    assert risk[3, 2] == pytest.approx(0.5)  # south
    # Far corner has no burning neighbor
    assert risk[0, 0] == pytest.approx(0.0)
    # Barrier on the east neighbor → that cell's risk drops to 0
    sim.place_barriers([(3, 2)])  # (x=3, y=2) → grid[2, 3]
    assert sim.grid[2, 3] == CellState.BARRIER
    risk2 = sim.risk_map()
    assert risk2[2, 3] == pytest.approx(0.0)
    assert sim.cell_ignition_probability(3, 2) == pytest.approx(0.0)
    # Unaffected west neighbor still at risk
    assert risk2[2, 1] == pytest.approx(0.5)


def test_risk_map_respects_moisture_and_wind():
    dry = create_simulation(
        5,
        5,
        fuel_fraction=1.0,
        ignition_cells=[(2, 2)],
        params=CAParams(
            p_h=0.4, moisture=0.0, wind_speed=4.0, wind_direction_deg=0.0, seed=1
        ),
    )
    wet = create_simulation(
        5,
        5,
        fuel_fraction=1.0,
        ignition_cells=[(2, 2)],
        params=CAParams(
            p_h=0.4, moisture=0.5, wind_speed=4.0, wind_direction_deg=0.0, seed=1
        ),
    )
    # East neighbor is downwind → higher risk than west; wet scales both
    assert dry.risk_map()[2, 3] > dry.risk_map()[2, 1]
    assert wet.risk_map()[2, 3] == pytest.approx(0.5 * dry.risk_map()[2, 3])


def test_copy_preserves_burn_age():
    sim = create_simulation(
        6,
        6,
        fuel_fraction=0.0,
        ignition_cells=[(3, 3)],
        params=CAParams(burn_residence=3, max_steps=2, seed=1, moisture=1.0),
    )
    sim.step()  # still burning, age advanced
    assert sim.grid[3, 3] == CellState.BURNING
    cloned = sim.copy()
    assert cloned.grid[3, 3] == CellState.BURNING
    assert int(cloned._burn_age[3, 3]) == int(sim._burn_age[3, 3])
    cloned.step()
    sim.step()
    assert np.array_equal(cloned.grid, sim.grid)
