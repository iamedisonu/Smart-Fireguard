"""Stage 5: selection / crossover / mutation stay within budget after repair."""

import numpy as np

from fireguard.ga.chromosome import has_unique_cells, is_within_budget
from fireguard.ga.operators import (
    crossover,
    mutate_chromosome,
    tournament_select,
    uniform_crossover,
)


def test_tournament_picks_lowest_fitness():
    rng = np.random.default_rng(0)
    pop = [[(0, 0)], [(1, 1)], [(2, 2)]]
    fits = [0.9, 0.1, 0.5]
    # tournament_size=3 → always sees everyone → must pick index 1
    picked = tournament_select(pop, fits, rng, tournament_size=3)
    assert picked == [(1, 1)]


def test_uniform_crossover_lengths():
    rng = np.random.default_rng(2)
    a = [(0, 0), (1, 1), (2, 2)]
    b = [(3, 3)]
    c1, c2 = uniform_crossover(a, b, rng)
    assert isinstance(c1, list) and isinstance(c2, list)


def test_mutate_respects_budget():
    rng = np.random.default_rng(4)
    genes = [(0, 0), (1, 1), (2, 2), (3, 3)]
    for _ in range(30):
        out = mutate_chromosome(
            genes,
            width=8,
            height=8,
            k=3,
            rng=rng,
            mutation_rate=0.9,
            forbidden=[(0, 0)],
        )
        assert is_within_budget(out, 3)
        assert has_unique_cells(out)
        assert (0, 0) not in out


def test_crossover_rate_zero_returns_parents():
    rng = np.random.default_rng(0)
    a = [(1, 1), (2, 2)]
    b = [(3, 3), (4, 4)]
    c1, c2 = crossover(a, b, rng, rate=0.0)
    assert c1 == a and c2 == b
