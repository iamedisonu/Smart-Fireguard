"""Selection, crossover, mutation, and repair operators."""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

from fireguard.ga.chromosome import (
    Cell,
    Chromosome,
    as_cell,
    candidate_cells,
    clamp_cell,
    repair_chromosome,
)

FitnessFn = Callable[[Chromosome], float]


def tournament_select(
    population: Sequence[Chromosome],
    fitnesses: Sequence[float],
    rng: np.random.Generator,
    *,
    tournament_size: int = 3,
) -> Chromosome:
    """Return a copy of the lowest-fitness individual among a random subset."""
    n = len(population)
    if n == 0:
        raise ValueError("population is empty")
    if len(fitnesses) != n:
        raise ValueError("fitnesses length must match population")
    k = max(1, min(int(tournament_size), n))
    idxs = rng.choice(n, size=k, replace=False)
    best_i = int(idxs[0])
    best_f = float(fitnesses[best_i])
    for i in idxs[1:]:
        fi = float(fitnesses[int(i)])
        if fi < best_f:
            best_f = fi
            best_i = int(i)
    return list(population[best_i])


def uniform_crossover(
    parent_a: Sequence[Cell],
    parent_b: Sequence[Cell],
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    """Uniform gene mix, then pad from the longer parent if lengths differ."""
    a = [as_cell(c) for c in parent_a]
    b = [as_cell(c) for c in parent_b]
    n = max(len(a), len(b))
    if n == 0:
        return [], []
    child1: Chromosome = []
    child2: Chromosome = []
    for i in range(n):
        ga = a[i] if i < len(a) else None
        gb = b[i] if i < len(b) else None
        if ga is None:
            # only B has this slot
            if rng.random() < 0.5:
                child1.append(gb)  # type: ignore[arg-type]
            else:
                child2.append(gb)  # type: ignore[arg-type]
            continue
        if gb is None:
            if rng.random() < 0.5:
                child1.append(ga)
            else:
                child2.append(ga)
            continue
        if rng.random() < 0.5:
            child1.append(ga)
            child2.append(gb)
        else:
            child1.append(gb)
            child2.append(ga)
    return child1, child2


def single_point_crossover(
    parent_a: Sequence[Cell],
    parent_b: Sequence[Cell],
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    """Swap tails after a random cut; works with unequal lengths."""
    a = [as_cell(c) for c in parent_a]
    b = [as_cell(c) for c in parent_b]
    if not a and not b:
        return [], []
    n = max(len(a), len(b))
    cut = int(rng.integers(0, n + 1))
    c1 = a[:cut] + b[cut:]
    c2 = b[:cut] + a[cut:]
    return c1, c2


def mutate_chromosome(
    genes: Sequence[Cell],
    width: int,
    height: int,
    k: int,
    rng: np.random.Generator,
    *,
    mutation_rate: float = 0.15,
    nudge_radius: int = 2,
    forbidden: Iterable[Sequence[int] | Cell] | None = None,
) -> Chromosome:
    """Per-gene: nudge ±1..nudge_radius, relocate, drop, or (rarely) add.

    Always ends with ``repair_chromosome`` so the result respects ``≤ k``.
    """
    if not (0.0 <= mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be in [0, 1]")
    out: Chromosome = [as_cell(c) for c in genes]
    # Per-gene nudge / relocate / drop
    i = 0
    while i < len(out):
        if rng.random() >= mutation_rate:
            i += 1
            continue
        op = int(rng.integers(0, 3))
        if op == 0:
            # nudge
            dx = int(rng.integers(-nudge_radius, nudge_radius + 1))
            dy = int(rng.integers(-nudge_radius, nudge_radius + 1))
            x, y = out[i]
            out[i] = clamp_cell(x + dx, y + dy, width, height)
            i += 1
        elif op == 1:
            # relocate to a random legal cell
            pool = candidate_cells(width, height, forbidden=forbidden)
            if pool:
                out[i] = pool[int(rng.integers(0, len(pool)))]
            i += 1
        else:
            # drop gene (allows length < k)
            del out[i]
    # Chance to add a gene if under budget
    if len(out) < k and rng.random() < mutation_rate:
        pool = candidate_cells(width, height, forbidden=forbidden)
        used = set(out)
        free = [c for c in pool if c not in used]
        if free:
            out.append(free[int(rng.integers(0, len(free)))])
    return repair_chromosome(
        out, width, height, k, forbidden=forbidden, rng=rng
    )


def crossover(
    parent_a: Sequence[Cell],
    parent_b: Sequence[Cell],
    rng: np.random.Generator,
    *,
    rate: float = 0.8,
    method: str = "uniform",
) -> tuple[Chromosome, Chromosome]:
    """Apply crossover with probability ``rate``; else return parent copies."""
    if rng.random() >= float(rate):
        return list(parent_a), list(parent_b)
    if method == "single_point":
        return single_point_crossover(parent_a, parent_b, rng)
    return uniform_crossover(parent_a, parent_b, rng)
