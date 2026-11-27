"""Stage 4: same seed → identical CA trajectories."""

import numpy as np

from fireguard.ca.spread import CAParams, create_simulation, simulation_from_scenario
from fireguard.scenarios import load_scenario_by_id


def _run_pair(seed: int, **kwargs):
    common = dict(
        width=18,
        height=16,
        fuel_fraction=0.85,
        ignition_cells=[(4, 5)],
        params=CAParams(
            p_h=0.5,
            wind_speed=3.5,
            wind_direction_deg=200.0,
            moisture=0.1,
            max_steps=15,
            seed=seed,
        ),
    )
    common.update(kwargs)
    a = create_simulation(
        common["width"],
        common["height"],
        fuel_fraction=common["fuel_fraction"],
        ignition_cells=common["ignition_cells"],
        params=CAParams(**{**common["params"].__dict__}),
    )
    b = create_simulation(
        common["width"],
        common["height"],
        fuel_fraction=common["fuel_fraction"],
        ignition_cells=common["ignition_cells"],
        params=CAParams(**{**common["params"].__dict__}),
    )
    ra = a.run()
    rb = b.run()
    return a, b, ra, rb


def test_same_seed_identical_grids():
    a, b, ra, rb = _run_pair(99)
    assert np.array_equal(a.grid, b.grid)
    assert ra["burned_fraction"] == rb["burned_fraction"]
    assert ra["counts"] == rb["counts"]
    assert ra["history"] == rb["history"]


def test_different_seeds_can_diverge():
    """Known seed pair that diverges on this layout (avoids flaky rare-equal case)."""
    a, _, ra, _ = _run_pair(1)
    b, _, rb, _ = _run_pair(2)
    assert not np.array_equal(a.grid, b.grid)
    assert ra["burned_fraction"] != rb["burned_fraction"] or ra["history"] != rb["history"]


def test_stats_reproducible_with_seed():
    a = create_simulation(
        16, 16, fuel_fraction=0.9, ignition_cells=[(8, 8)], params=CAParams(seed=77, max_steps=10)
    )
    b = create_simulation(
        16, 16, fuel_fraction=0.9, ignition_cells=[(8, 8)], params=CAParams(seed=77, max_steps=10)
    )
    sa = a.run()
    sb = b.run()
    assert sa["burned_fraction"] == sb["burned_fraction"]
    assert sa["containment_fraction"] == sb["containment_fraction"]
    assert a.stats() == b.stats()


def test_step_by_step_matches_batch_run():
    params = CAParams(p_h=0.6, wind_speed=2.0, max_steps=10, seed=55)
    batch = create_simulation(
        14, 14, fuel_fraction=0.9, ignition_cells=[(7, 7)], params=params
    )
    stepped = create_simulation(
        14,
        14,
        fuel_fraction=0.9,
        ignition_cells=[(7, 7)],
        params=CAParams(**params.__dict__),
    )
    batch.run(10)
    for _ in range(10):
        stepped.step()
    assert np.array_equal(batch.grid, stepped.grid)
    assert batch.step_index == stepped.step_index == 10


def test_builtin_scenario_reproducible():
    sc = load_scenario_by_id("ca_calm_small")
    s1 = simulation_from_scenario(sc)
    s2 = simulation_from_scenario(sc)
    # Shorten for speed
    n = 12
    s1.run(n)
    s2.run(n)
    assert np.array_equal(s1.grid, s2.grid)


def test_override_seed_changes_outcome_vs_scenario_default():
    sc = load_scenario_by_id("ca_dense_fuel")
    a = simulation_from_scenario(sc, override_seed=1)
    b = simulation_from_scenario(sc, override_seed=2)
    a.run(10)
    b.run(10)
    assert not np.array_equal(a.grid, b.grid)
