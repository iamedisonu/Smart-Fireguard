"""Chromosome: up to K barrier (x, y) genes with repair to valid unique cells."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Cell = tuple[int, int]
Chromosome = list[Cell]


def as_cell(cell: Sequence[int] | Cell) -> Cell:
    """Normalize a gene to ``(x, y)`` ints."""
    return int(cell[0]), int(cell[1])


def as_chromosome(genes: Iterable[Sequence[int] | Cell]) -> Chromosome:
    return [as_cell(g) for g in genes]


def forbidden_set(
    forbidden: Iterable[Sequence[int] | Cell] | None,
) -> set[Cell]:
    if not forbidden:
        return set()
    return {as_cell(c) for c in forbidden}


def clamp_cell(x: int, y: int, width: int, height: int) -> Cell:
    """Project a cell into ``[0, width) x [0, height)``."""
    if width < 1 or height < 1:
        raise ValueError("width and height must be >= 1")
    return max(0, min(width - 1, int(x))), max(0, min(height - 1, int(y)))


def candidate_cells(
    width: int,
    height: int,
    *,
    forbidden: Iterable[Sequence[int] | Cell] | None = None,
) -> list[Cell]:
    """All in-bounds cells that are not forbidden (e.g. ignition points)."""
    ban = forbidden_set(forbidden)
    return [(x, y) for y in range(height) for x in range(width) if (x, y) not in ban]


def random_chromosome(
    width: int,
    height: int,
    k: int,
    rng: np.random.Generator,
    *,
    forbidden: Iterable[Sequence[int] | Cell] | None = None,
    size: int | None = None,
) -> Chromosome:
    """Sample a random chromosome with ``1..k`` unique barrier cells (or empty if k=0).

    ``size`` forces an exact length in ``[0, k]``. Default draws uniform in that range
    when ``k > 0`` (including the empty set only if ``k == 0``).
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    pool = candidate_cells(width, height, forbidden=forbidden)
    if k == 0 or not pool:
        return []
    if size is None:
        n = int(rng.integers(1, k + 1))
    else:
        n = int(size)
        if n < 0 or n > k:
            raise ValueError(f"size must be in [0, {k}], got {n}")
    n = min(n, len(pool))
    if n == 0:
        return []
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[int(i)] for i in idx]


def repair_chromosome(
    genes: Iterable[Sequence[int] | Cell],
    width: int,
    height: int,
    k: int,
    *,
    forbidden: Iterable[Sequence[int] | Cell] | None = None,
    rng: np.random.Generator | None = None,
) -> Chromosome:
    """Clamp, drop forbidden / duplicates, and enforce budget ``≤ k``.

    Order is preserved for the first occurrence of each cell. Extra genes past
    ``k`` are dropped (budget repair). If the result is empty and ``k > 0`` and
    a pool exists, one random legal cell is inserted when ``rng`` is given
    (keeps the population from collapsing to all-empty under harsh mutation).
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0:
        return []
    ban = forbidden_set(forbidden)
    seen: set[Cell] = set()
    out: Chromosome = []
    for raw in genes:
        cell = clamp_cell(int(raw[0]), int(raw[1]), width, height)
        if cell in ban or cell in seen:
            continue
        seen.add(cell)
        out.append(cell)
        if len(out) >= k:
            break
    if not out and rng is not None:
        pool = candidate_cells(width, height, forbidden=forbidden)
        if pool:
            out = [pool[int(rng.integers(0, len(pool)))]]
    return out


def chromosome_length(genes: Sequence[Sequence[int] | Cell]) -> int:
    return len(genes)


def is_within_budget(genes: Sequence[Sequence[int] | Cell], k: int) -> bool:
    return len(genes) <= k


def has_unique_cells(genes: Sequence[Sequence[int] | Cell]) -> bool:
    cells = [as_cell(g) for g in genes]
    return len(cells) == len(set(cells))
