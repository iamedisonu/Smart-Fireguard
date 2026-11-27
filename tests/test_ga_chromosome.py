"""Stage 5: chromosome budget, uniqueness, repair."""

import numpy as np
import pytest

from fireguard.ga.chromosome import (
    has_unique_cells,
    is_within_budget,
    random_chromosome,
    repair_chromosome,
)


def test_repair_enforces_budget_and_uniqueness():
    genes = [(0, 0), (0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (99, 99)]
    fixed = repair_chromosome(genes, width=5, height=5, k=3)
    assert len(fixed) <= 3
    assert is_within_budget(fixed, 3)
    assert has_unique_cells(fixed)
    assert all(0 <= x < 5 and 0 <= y < 5 for x, y in fixed)


def test_repair_drops_forbidden_and_oob():
    genes = [(-1, 0), (0, 0), (2, 2), (9, 9)]
    fixed = repair_chromosome(
        genes, width=4, height=4, k=4, forbidden=[(0, 0)]
    )
    assert (0, 0) not in fixed
    assert all(0 <= x < 4 and 0 <= y < 4 for x, y in fixed)
    assert has_unique_cells(fixed)


def test_random_chromosome_respects_k():
    rng = np.random.default_rng(1)
    for _ in range(20):
        chrom = random_chromosome(8, 6, k=4, rng=rng, forbidden=[(0, 0)])
        assert len(chrom) <= 4
        assert (0, 0) not in chrom
        assert has_unique_cells(chrom)


def test_k_zero_yields_empty():
    rng = np.random.default_rng(0)
    assert random_chromosome(5, 5, k=0, rng=rng) == []
    assert repair_chromosome([(1, 1)], 5, 5, k=0) == []


def test_repair_rejects_negative_k():
    with pytest.raises(ValueError):
        repair_chromosome([(0, 0)], 3, 3, k=-1)
