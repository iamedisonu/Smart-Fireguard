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


def test_wind_bias_shifts_burn_footprint():
    """Strong east wind should leave more burned cells on the +x side of ignition."""
    from fireguard.ca.spread import CAParams, create_simulation

    params = CAParams(
        p_h=0.9,
        wind_speed=8.0,
        wind_direction_deg=0.0,  # blow toward +x
        max_steps=12,
        seed=123,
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
    burned = (sim.grid == 3) | (sim.grid == 2)  # BURNED or BURNING
    xs = np.argwhere(burned)[:, 1]  # columns
    # Mean burned x should sit east of ignition
    assert xs.mean() > 12.0
