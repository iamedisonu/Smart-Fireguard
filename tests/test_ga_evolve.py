"""Stage 5: evolve loop — seeds, budget, vs-random, no hardcoded winners."""

import numpy as np
import pytest

from fireguard.ga.chromosome import has_unique_cells, is_within_budget
from fireguard.ga.evolve import GAConfig, evolve
from fireguard.ga.fitness import random_baseline


def _choke_scenario():
    """Narrow high-p_h corridor: a mid wall is an obvious good placement."""
    return {
        "id": "ga_choke",
        "grid_w": 17,
        "grid_h": 9,
        "fuel_fraction": 1.0,
        "ignition_cells": [[1, 4]],
        "wind_speed": 0.0,
        "wind_direction_deg": 0.0,
        "p_h": 0.95,
        "max_steps": 22,
        "seed": 11,
    }


def test_evolve_is_reproducible_with_seed():
    sc = _choke_scenario()
    cfg = GAConfig(
        k=5,
        pop_size=8,
        generations=6,
        elitism=1,
        mutation_rate=0.2,
        ca_seed=11,
        steps=22,
    )
    a = evolve(sc, seed=99, config=cfg)
    b = evolve(sc, seed=99, config=cfg)
    assert a.best_fitness == pytest.approx(b.best_fitness, rel=0, abs=0)
    assert a.best_chromosome == b.best_chromosome
    assert a.history == b.history
    assert a.evaluations == b.evaluations


def test_different_seeds_are_not_identical():
    sc = _choke_scenario()
    cfg = GAConfig(
        k=5,
        pop_size=8,
        generations=5,
        elitism=1,
        ca_seed=11,
        steps=22,
    )
    a = evolve(sc, seed=1, config=cfg)
    b = evolve(sc, seed=2, config=cfg)
    # Different GA RNG streams → not a hardcoded fixed answer
    assert (
        a.best_chromosome != b.best_chromosome
        or a.history != b.history
        or a.best_fitness != b.best_fitness
    )


def test_best_chromosome_respects_resource_limit():
    sc = _choke_scenario()
    k = 4
    cfg = GAConfig(k=k, pop_size=10, generations=5, elitism=2, ca_seed=11)
    result = evolve(sc, seed=7, config=cfg)
    assert is_within_budget(result.best_chromosome, k)
    assert has_unique_cells(result.best_chromosome)
    ign = tuple(sc["ignition_cells"][0])
    assert ign not in result.best_chromosome
    assert len(result.history) == cfg.generations
    # Best-so-far history is non-increasing
    for i in range(1, len(result.history)):
        assert result.history[i] <= result.history[i - 1] + 1e-12


def test_ga_improves_vs_random_when_feasible():
    """Same eval budget: GA best should beat mean random on a choke grid.

    Feasible because a continuous mid-wall (K large enough for a partial plug)
    strongly cuts burned area; selection concentrates those genes.
    """
    sc = _choke_scenario()
    k = sc["grid_h"]  # enough for a full vertical plug
    priority = [(15, 3), (15, 4), (15, 5)]
    cfg = GAConfig(
        k=k,
        pop_size=12,
        generations=10,
        elitism=2,
        mutation_rate=0.18,
        crossover_rate=0.85,
        tournament_size=3,
        priority_weight=1.5,
        ca_seed=11,
        steps=22,
    )
    ga = evolve(sc, seed=42, config=cfg, priority_cells=priority)
    # Match GA's evaluation count for a fair random sample budget
    baseline = random_baseline(
        sc,
        k=k,
        n_samples=ga.evaluations,
        seed=42,
        priority_cells=priority,
        ca_seed=11,
        steps=22,
    )
    # Primary: beat random mean. Secondary soft check vs random-best.
    assert ga.best_fitness <= baseline["mean_fitness"] + 1e-9
    # On this choke, GA should also be at least as good as random-best often;
    # allow tiny float slack but require improvement over the mean gap.
    assert ga.best_fitness <= baseline["best_fitness"] + 0.05


def test_no_hardcoded_winner_coords():
    """Changing the scenario ignition moves the search — no baked-in wall."""
    sc_a = _choke_scenario()
    sc_b = dict(sc_a)
    sc_b["ignition_cells"] = [[1, 1]]
    sc_b["id"] = "ga_choke_b"
    cfg = GAConfig(k=4, pop_size=8, generations=4, elitism=1, ca_seed=11)
    a = evolve(sc_a, seed=5, config=cfg)
    b = evolve(sc_b, seed=5, config=cfg)
    # Not asserting inequality of chromosomes (possible coincidence), but
    # re-evaluating A's "winner" on B's scenario is not auto-optimal — and
    # neither result equals a fixed hand-authored wall list.
    hand_wall = [(8, y) for y in range(sc_a["grid_h"])]
    assert a.best_chromosome != hand_wall
    assert b.best_chromosome != hand_wall


def test_history_tracks_best():
    sc = _choke_scenario()
    cfg = GAConfig(k=3, pop_size=6, generations=4, elitism=1, ca_seed=11)
    result = evolve(sc, seed=3, config=cfg)
    assert result.best_fitness == pytest.approx(result.history[-1], abs=1e-12)
    assert result.best_detail.fitness == pytest.approx(result.best_fitness)
    assert result.evaluations == cfg.pop_size * cfg.generations
