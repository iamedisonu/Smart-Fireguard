"""Fitness: place barriers, run Stage 4 CA, score burned + priority + budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from fireguard import config as cfg
from fireguard.ca.grid import CellState
from fireguard.ca.spread import simulation_from_scenario
from fireguard.ga.chromosome import (
    Cell,
    Chromosome,
    as_cell,
    as_chromosome,
    repair_chromosome,
)


@dataclass(frozen=True)
class FitnessWeights:
    """All terms are added; lower total is better."""

    burned: float = 1.0
    priority: float = 1.0
    over_budget: float = 1.0


@dataclass(frozen=True)
class FitnessResult:
    """Scored chromosome after one CA evaluation."""

    fitness: float
    burned_fraction: float
    containment_fraction: float
    priority_hit_fraction: float
    over_budget: int
    barriers: Chromosome
    raw_length: int
    counts: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "fitness": self.fitness,
            "burned_fraction": self.burned_fraction,
            "containment_fraction": self.containment_fraction,
            "priority_hit_fraction": self.priority_hit_fraction,
            "over_budget": self.over_budget,
            "barriers": list(self.barriers),
            "raw_length": self.raw_length,
            "counts": dict(self.counts),
        }


def _priority_hit_fraction(
    grid,
    priority_cells: Sequence[Cell],
) -> float:
    """Fraction of priority cells that are BURNING or BURNED (0 if none)."""
    if not priority_cells:
        return 0.0
    hits = 0
    h, w = grid.shape
    for x, y in priority_cells:
        if not (0 <= x < w and 0 <= y < h):
            continue
        state = int(grid[y, x])
        if state in (CellState.BURNING, CellState.BURNED):
            hits += 1
    return hits / float(len(priority_cells))


def evaluate_chromosome(
    scenario: Mapping[str, Any],
    genes: Iterable[Sequence[int] | Cell],
    *,
    k: int = cfg.DEFAULT_K_BARRIERS,
    priority_cells: Sequence[Sequence[int] | Cell] | None = None,
    weights: FitnessWeights | None = None,
    ca_seed: int | None = None,
    steps: int | None = None,
    forbidden: Sequence[Sequence[int] | Cell] | None = None,
) -> FitnessResult:
    """Lower is better.

    Score =
        weights.burned * burned_fraction
      + weights.priority * (share of priority cells that burned)
      + weights.over_budget * max(0, raw_unique_count - k)

    Barriers used in the CA are the repaired set (≤ k, unique, in bounds,
    not on forbidden / ignition cells). Over-budget is measured on the raw
    unique in-bounds genes *before* truncation so the penalty is honest.
    """
    w = FitnessWeights() if weights is None else weights
    width = int(scenario["grid_w"])
    height = int(scenario["grid_h"])
    ign = [as_cell(c) for c in scenario["ignition_cells"]]
    ban = list(ign)
    ban.extend(as_cell(c) for c in scenario.get("nonburnable_cells", []))
    ban.extend(as_cell(c) for c in scenario.get("forbidden_barrier_cells", []))
    if forbidden:
        ban.extend(as_cell(c) for c in forbidden)

    raw = as_chromosome(genes)
    raw_unique: list[Cell] = []
    seen: set[Cell] = set()
    for cell in raw:
        x, y = int(cell[0]), int(cell[1])
        if not (0 <= x < width and 0 <= y < height):
            continue
        if (x, y) in seen:
            continue
        seen.add((x, y))
        raw_unique.append((x, y))
    over = max(0, len(raw_unique) - int(k))

    barriers = repair_chromosome(
        raw_unique,
        width,
        height,
        int(k),
        forbidden=ban,
    )

    sim = simulation_from_scenario(
        scenario,
        barrier_cells=barriers,
        override_seed=ca_seed,
    )
    summary = sim.run(steps)
    pri = [as_cell(c) for c in (priority_cells or ())]
    pri_frac = _priority_hit_fraction(sim.grid, pri)

    fitness = (
        float(w.burned) * float(summary["burned_fraction"])
        + float(w.priority) * float(pri_frac)
        + float(w.over_budget) * float(over)
    )
    return FitnessResult(
        fitness=float(fitness),
        burned_fraction=float(summary["burned_fraction"]),
        containment_fraction=float(summary["containment_fraction"]),
        priority_hit_fraction=float(pri_frac),
        over_budget=int(over),
        barriers=barriers,
        raw_length=len(raw),
        counts=dict(summary["counts"]),
    )


def random_baseline(
    scenario: Mapping[str, Any],
    *,
    k: int = cfg.DEFAULT_K_BARRIERS,
    n_samples: int = 20,
    seed: int = 0,
    priority_cells: Sequence[Sequence[int] | Cell] | None = None,
    weights: FitnessWeights | None = None,
    ca_seed: int | None = None,
    steps: int | None = None,
) -> dict[str, Any]:
    """Evaluate ``n_samples`` random chromosomes; return mean / best stats."""
    import numpy as np

    from fireguard.ga.chromosome import random_chromosome

    rng = np.random.default_rng(seed)
    width = int(scenario["grid_w"])
    height = int(scenario["grid_h"])
    forbidden = [as_cell(c) for c in scenario["ignition_cells"]]
    scores: list[float] = []
    burned: list[float] = []
    best: FitnessResult | None = None
    for _ in range(int(n_samples)):
        chrom = random_chromosome(
            width, height, int(k), rng, forbidden=forbidden
        )
        result = evaluate_chromosome(
            scenario,
            chrom,
            k=k,
            priority_cells=priority_cells,
            weights=weights,
            ca_seed=ca_seed,
            steps=steps,
            forbidden=forbidden,
        )
        scores.append(result.fitness)
        burned.append(result.burned_fraction)
        if best is None or result.fitness < best.fitness:
            best = result
    assert best is not None
    return {
        "n_samples": int(n_samples),
        "mean_fitness": float(np.mean(scores)),
        "best_fitness": float(best.fitness),
        "mean_burned_fraction": float(np.mean(burned)),
        "best": best.as_dict(),
        "scores": scores,
    }
