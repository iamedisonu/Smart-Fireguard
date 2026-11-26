"""Stage 4: moisture damps ignition probability and burned area."""

import numpy as np
import pytest

from fireguard.ca.spread import (
    CAParams,
    create_simulation,
    ignition_probability,
    moisture_factor,
)


def test_moisture_factor_bounds():
    assert moisture_factor(0.0) == pytest.approx(1.0)
    assert moisture_factor(1.0) == pytest.approx(0.0)
    assert moisture_factor(0.5) == pytest.approx(0.5)
    arr = moisture_factor(np.array([-0.2, 0.3, 1.5]))
    assert arr.tolist() == pytest.approx([1.0, 0.7, 0.0])


def test_ignition_probability_drops_with_moisture():
    dry = ignition_probability(p_h=0.5, p_veg=0.0, p_den=0.0, p_w=1.0, moisture=0.0)
    wet = ignition_probability(p_h=0.5, p_veg=0.0, p_den=0.0, p_w=1.0, moisture=0.8)
    assert dry == pytest.approx(0.5)
    assert wet == pytest.approx(0.5 * 0.2)
    assert wet < dry


def test_saturated_moisture_blocks_new_ignitions():
    """moisture=1 → p_m=0 → no new FUEL cells catch after the initial spark."""
    params = CAParams(
        p_h=0.99,
        moisture=1.0,
        wind_speed=0.0,
        max_steps=10,
        seed=7,
    )
    sim = create_simulation(
        15,
        15,
        fuel_fraction=1.0,
        ignition_cells=[(7, 7)],
        params=params,
    )
    sim.run()
    # Initial ignition burns out; neighbors stay FUEL
    from fireguard.ca.grid import CellState

    assert int(np.sum(sim.grid == CellState.BURNING)) == 0
    assert int(np.sum(sim.grid == CellState.BURNED)) == 1
    assert int(np.sum(sim.grid == CellState.FUEL)) == 15 * 15 - 1


def test_wetter_run_burns_less_than_dry():
    dry = create_simulation(
        20,
        20,
        fuel_fraction=1.0,
        ignition_cells=[(10, 10)],
        params=CAParams(
            p_h=0.55, moisture=0.0, wind_speed=2.0, max_steps=20, seed=42
        ),
    )
    wet = create_simulation(
        20,
        20,
        fuel_fraction=1.0,
        ignition_cells=[(10, 10)],
        params=CAParams(
            p_h=0.55, moisture=0.6, wind_speed=2.0, max_steps=20, seed=42
        ),
    )
    dry.run()
    wet.run()
    assert wet.burned_fraction() < dry.burned_fraction()


def test_invalid_moisture_rejected():
    with pytest.raises(ValueError, match="moisture"):
        CAParams(moisture=1.5)
