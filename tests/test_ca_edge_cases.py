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
