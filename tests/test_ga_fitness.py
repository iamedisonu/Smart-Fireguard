"""Stage 5: fitness uses CA; priority + over-budget penalties."""

import numpy as np
import pytest

from fireguard.ca.grid import CellState
from fireguard.ga.fitness import FitnessWeights, evaluate_chromosome
from fireguard.scenarios import load_scenario_by_id


def _tiny_corridor_scenario():
    """Left ignition, fuel corridor — a mid wall can cut burned area."""
    return {
        "id": "ga_test_corridor",
        "grid_w": 15,
        "grid_h": 9,
        "fuel_fraction": 1.0,
        "ignition_cells": [[1, 4]],
        "wind_speed": 0.0,
        "wind_direction_deg": 0.0,
        "p_h": 0.95,
        "max_steps": 25,
        "seed": 3,
    }


def test_over_budget_penalty_increases_fitness():
    sc = _tiny_corridor_scenario()
    # 6 unique cells with k=3 → over_budget = 3
    genes = [(2, y) for y in range(6)]
    weights = FitnessWeights(burned=1.0, priority=0.0, over_budget=1.0)
    scored = evaluate_chromosome(sc, genes, k=3, weights=weights, ca_seed=3)
    assert scored.over_budget == 3
    assert len(scored.barriers) <= 3
    # fitness includes the penalty term
    assert scored.fitness == pytest.approx(
        scored.burned_fraction + 3.0, rel=1e-9
    )


def test_within_budget_has_zero_over_budget():
    sc = _tiny_corridor_scenario()
    genes = [(5, y) for y in range(3)]
    scored = evaluate_chromosome(sc, genes, k=5, ca_seed=3)
    assert scored.over_budget == 0
    assert len(scored.barriers) <= 5


def test_priority_cells_penalty_when_burned():
    sc = _tiny_corridor_scenario()
    # No barriers: right-side priority cells should catch with high p_h
    priority = [(13, 3), (13, 4), (13, 5)]
    none = evaluate_chromosome(
        sc,
        [],
        k=0,
        priority_cells=priority,
        weights=FitnessWeights(burned=1.0, priority=2.0, over_budget=0.0),
        ca_seed=3,
    )
    assert none.priority_hit_fraction > 0.0
    assert none.fitness == pytest.approx(
        none.burned_fraction + 2.0 * none.priority_hit_fraction, rel=1e-9
    )

    # Full vertical wall mid-grid should protect the right side
    wall = [(7, y) for y in range(sc["grid_h"])]
    blocked = evaluate_chromosome(
        sc,
        wall,
        k=sc["grid_h"],
        priority_cells=priority,
        weights=FitnessWeights(burned=1.0, priority=2.0, over_budget=0.0),
        ca_seed=3,
    )
    assert blocked.priority_hit_fraction == 0.0
    assert blocked.fitness < none.fitness


def test_fitness_places_barriers_on_ca_grid():
    sc = load_scenario_by_id("ca_calm_small")
    genes = [(10, 10), (11, 10), (12, 10)]
    scored = evaluate_chromosome(sc, genes, k=8, ca_seed=42, steps=5)
    # Barriers used in the sim should be reported back
    assert len(scored.barriers) == 3
    assert scored.counts["barrier"] >= 3


def test_wall_reduces_burned_vs_none():
    sc = _tiny_corridor_scenario()
    none = evaluate_chromosome(sc, [], k=0, ca_seed=3)
    wall = [(7, y) for y in range(sc["grid_h"])]
    blocked = evaluate_chromosome(sc, wall, k=sc["grid_h"], ca_seed=3)
    assert blocked.burned_fraction < none.burned_fraction
    # Right half should stay unburned behind a continuous wall
    # (re-run via returned barriers length check — fitness already used CA)
    assert blocked.containment_fraction > none.containment_fraction
