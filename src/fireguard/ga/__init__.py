"""Genetic Algorithm resource-placement package (Stage 5).

Uses the Stage 4 CA as the fitness simulator. Chromosome = up to K barrier
cell placements. Lower fitness is better.
"""

from fireguard.ga.chromosome import (
    Chromosome,
    Cell,
    as_chromosome,
    has_unique_cells,
    is_within_budget,
    random_chromosome,
    repair_chromosome,
)
from fireguard.ga.evolve import GAConfig, GAResult, evolve
from fireguard.ga.fitness import (
    FitnessResult,
    FitnessWeights,
    evaluate_chromosome,
    random_baseline,
)
from fireguard.ga.operators import (
    crossover,
    mutate_chromosome,
    single_point_crossover,
    tournament_select,
    uniform_crossover,
)

__all__ = [
    "Cell",
    "Chromosome",
    "FitnessResult",
    "FitnessWeights",
    "GAConfig",
    "GAResult",
    "as_chromosome",
    "crossover",
    "evaluate_chromosome",
    "evolve",
    "has_unique_cells",
    "is_within_budget",
    "mutate_chromosome",
    "random_baseline",
    "random_chromosome",
    "repair_chromosome",
    "single_point_crossover",
    "tournament_select",
    "uniform_crossover",
]
