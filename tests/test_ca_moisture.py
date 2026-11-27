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


def test_moisture_monotonic_burned_fraction_multi_seed():
    """Higher moisture → lower (or equal) burned fraction for the same seed/layout."""
    moistures = (0.0, 0.3, 0.6, 0.9)
    seeds = (3, 17, 29, 41)
    for seed in seeds:
        fractions = []
        for m in moistures:
            sim = create_simulation(
                18,
                18,
                fuel_fraction=1.0,
                ignition_cells=[(9, 9)],
                params=CAParams(
                    p_h=0.6,
                    moisture=m,
                    wind_speed=1.5,
                    max_steps=18,
                    seed=seed,
                ),
            )
            sim.run()
            fractions.append(sim.burned_fraction())
        # Non-increasing as moisture rises
        for a, b in zip(fractions, fractions[1:]):
            assert b <= a + 1e-12, (seed, moistures, fractions)
        # Dry must burn strictly more than nearly saturated
        assert fractions[0] > fractions[-1]


def test_moisture_scales_p_burn_linearly_in_formula():
    """Evidence that p_m = 1 - moisture is the only damper when other knobs fixed."""
    base = dict(p_h=0.8, p_veg=0.0, p_den=0.0, p_w=1.0, p_s=1.0)
    for m in (0.0, 0.25, 0.5, 0.75, 1.0):
        got = ignition_probability(**base, moisture=m)
        assert got == pytest.approx(0.8 * (1.0 - m))


def test_invalid_moisture_rejected():
    with pytest.raises(ValueError, match="moisture"):
        CAParams(moisture=1.5)
