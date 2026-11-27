"""Stage 4: wind factor bias and neighbor direction checks."""

import math

import numpy as np
import pytest

from fireguard.ca.grid import MOORE_OFFSETS
from fireguard.ca.wind import (
    angle_diff_deg,
    moore_wind_factors,
    spread_direction_deg,
    wind_factor,
)


def test_zero_wind_is_neutral():
    for dx, dy in MOORE_OFFSETS:
        assert wind_factor(0.0, 90.0, dx, dy) == pytest.approx(1.0)


def test_downwind_stronger_than_upwind():
    # Wind blows toward +x (0°). Spreading east (dx=1,dy=0) is downwind.
    v, direction = 5.0, 0.0
    down = wind_factor(v, direction, 1, 0)
    up = wind_factor(v, direction, -1, 0)
    side = wind_factor(v, direction, 0, 1)
    assert down > side > up
    assert down > 1.0
    assert up < 1.0


def test_wind_formula_matches_alexandridis():
    v, c1, c2 = 4.0, 0.045, 0.131
    # Perfect alignment: cosθ = 1 → exp(V * c1)
    assert wind_factor(v, 90.0, 0, 1, c1=c1, c2=c2) == pytest.approx(
        math.exp(v * c1)
    )
    # Opposite: cosθ = -1 → exp(V * (c1 + c2*(-2)))
    assert wind_factor(v, 90.0, 0, -1, c1=c1, c2=c2) == pytest.approx(
        math.exp(v * (c1 + c2 * (-2.0)))
    )


def test_moore_wind_factors_cover_eight():
    factors = moore_wind_factors(3.0, 225.0)
    assert set(factors) == set(MOORE_OFFSETS)
    assert all(f > 0 for f in factors.values())


def test_spread_direction_cardinals():
    assert spread_direction_deg(1, 0) == pytest.approx(0.0)
    assert spread_direction_deg(0, 1) == pytest.approx(90.0)
    assert spread_direction_deg(-1, 0) == pytest.approx(180.0)
    assert spread_direction_deg(0, -1) == pytest.approx(270.0)


def test_angle_diff_wraps():
    assert angle_diff_deg(10, 350) == pytest.approx(20.0)
    assert abs(angle_diff_deg(0, 180)) == pytest.approx(180.0)


def test_negative_wind_rejected():
    with pytest.raises(ValueError, match="wind_speed"):
        wind_factor(-1.0, 0.0, 1, 0)


def _burn_centroid(sim) -> tuple[float, float]:
    from fireguard.ca.grid import CellState

    burned = (sim.grid == CellState.BURNED) | (sim.grid == CellState.BURNING)
    ys, xs = np.where(burned)
    assert len(xs) > 0
    return float(xs.mean()), float(ys.mean())


def _run_wind_footprint(direction_deg: float, seed: int):
    from fireguard.ca.spread import CAParams, create_simulation

    params = CAParams(
        p_h=0.9,
        wind_speed=8.0,
        wind_direction_deg=direction_deg,
        max_steps=12,
        seed=seed,
        moisture=0.0,
    )
    sim = create_simulation(
        25,
        25,
        fuel_fraction=1.0,
        ignition_cells=[(12, 12)],
        params=params,
    )
    sim.run()
    return _burn_centroid(sim)


def test_wind_bias_shifts_burn_footprint():
    """Strong east wind should leave more burned cells on the +x side of ignition."""
    mean_x, _ = _run_wind_footprint(0.0, seed=123)
    assert mean_x > 12.0


def test_wind_asymmetry_cardinal_directions_multi_seed():
    """Downwind side of the burn footprint wins for E/W/N/S across several seeds."""
    # (direction_deg, axis, expect_greater_than_ignition)
    cases = [
        (0.0, "x", True),  # east → mean x > 12
        (180.0, "x", False),  # west → mean x < 12
        (90.0, "y", True),  # south (+y) → mean y > 12
        (270.0, "y", False),  # north (-y) → mean y < 12
    ]
    seeds = (11, 22, 33, 44, 55)
    for direction, axis, expect_high in cases:
        coords = []
        for seed in seeds:
            mx, my = _run_wind_footprint(direction, seed)
            coords.append(mx if axis == "x" else my)
        mean_coord = float(np.mean(coords))
        if expect_high:
            assert mean_coord > 12.0, (direction, axis, mean_coord, coords)
        else:
            assert mean_coord < 12.0, (direction, axis, mean_coord, coords)


def test_east_vs_west_wind_centroids_oppose():
    """Same seed: east-wind centroid x should exceed west-wind centroid x."""
    east_x, _ = _run_wind_footprint(0.0, seed=7)
    west_x, _ = _run_wind_footprint(180.0, seed=7)
    assert east_x > west_x
    assert east_x > 12.0
    assert west_x < 12.0


def test_downwind_link_dominates_all_moore_offsets():
    """For wind toward +x, the east offset has the unique max p_w."""
    factors = moore_wind_factors(6.0, 0.0)
    east = factors[(1, 0)]
    assert east == max(factors.values())
    assert east > factors[(-1, 0)]
    # Side / diagonal must sit strictly below pure downwind
    for key, val in factors.items():
        if key != (1, 0):
            assert val < east
