"""Main GA evolution loop (population, elitism, generations)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from fireguard import config as cfg
from fireguard.ga.chromosome import (
    Cell,
    Chromosome,
    as_cell,
    random_chromosome,
    repair_chromosome,
)
from fireguard.ga.fitness import FitnessResult, FitnessWeights, evaluate_chromosome
from fireguard.ga.operators import crossover, mutate_chromosome, tournament_select


@dataclass
class GAConfig:
    """Tunable GA knobs (defaults from ``fireguard.config``)."""

    k: int = cfg.DEFAULT_K_BARRIERS
    pop_size: int = cfg.DEFAULT_POP_SIZE
    generations: int = cfg.DEFAULT_GENERATIONS
    tournament_size: int = cfg.DEFAULT_TOURNAMENT_SIZE
    crossover_rate: float = cfg.DEFAULT_CROSSOVER_RATE
    mutation_rate: float = cfg.DEFAULT_MUTATION_RATE
    elitism: int = cfg.DEFAULT_ELITISM
    crossover_method: str = "uniform"
    nudge_radius: int = 2
    priority_weight: float = cfg.DEFAULT_PRIORITY_WEIGHT
    over_budget_penalty: float = cfg.DEFAULT_OVER_BUDGET_PENALTY
    ca_seed: int | None = None
    steps: int | None = None

    def weights(self) -> FitnessWeights:
        return FitnessWeights(
            burned=1.0,
            priority=float(self.priority_weight),
            over_budget=float(self.over_budget_penalty),
        )


@dataclass
class GAResult:
    """Best individual plus per-generation history."""

    best_chromosome: Chromosome
    best_fitness: float
    best_detail: FitnessResult
    history: list[float] = field(default_factory=list)
    mean_history: list[float] = field(default_factory=list)
    seed: int = 0
    evaluations: int = 0
    config: GAConfig = field(default_factory=GAConfig)

    def as_dict(self) -> dict[str, Any]:
        return {
            "best_chromosome": list(self.best_chromosome),
            "best_fitness": self.best_fitness,
            "best_detail": self.best_detail.as_dict(),
            "history": list(self.history),
            "mean_history": list(self.mean_history),
            "seed": self.seed,
            "evaluations": self.evaluations,
            "k": self.config.k,
            "pop_size": self.config.pop_size,
            "generations": self.config.generations,
        }


def _score_population(
    scenario: Mapping[str, Any],
    population: Sequence[Chromosome],
    *,
    config: GAConfig,
    priority_cells: Sequence[Cell],
    forbidden: Sequence[Cell],
) -> list[FitnessResult]:
    weights = config.weights()
    out: list[FitnessResult] = []
    for chrom in population:
        out.append(
            evaluate_chromosome(
                scenario,
                chrom,
                k=config.k,
                priority_cells=priority_cells,
                weights=weights,
                ca_seed=config.ca_seed,
                steps=config.steps,
                forbidden=forbidden,
            )
        )
    return out


def evolve(
    scenario: Mapping[str, Any],
    *,
    seed: int = 0,
    config: GAConfig | None = None,
    priority_cells: Sequence[Sequence[int] | Cell] | None = None,
) -> GAResult:
    """Run a seeded GA that places ≤K barriers to minimize CA fitness.

    Reproducible: the same ``seed`` + scenario + config → same best chromosome
    and fitness history. No hardcoded placements — every gene comes from
    random init / crossover / mutation under the RNG.
    """
    cfg_ga = config or GAConfig()
    if cfg_ga.pop_size < 2:
        raise ValueError("pop_size must be >= 2")
    if cfg_ga.generations < 1:
        raise ValueError("generations must be >= 1")
    if cfg_ga.k < 0:
        raise ValueError("k must be >= 0")

    width = int(scenario["grid_w"])
    height = int(scenario["grid_h"])
    forbidden = [as_cell(c) for c in scenario["ignition_cells"]]
    forbidden.extend(as_cell(c) for c in scenario.get("nonburnable_cells", []))
    forbidden.extend(as_cell(c) for c in scenario.get("forbidden_barrier_cells", []))
    pri = [as_cell(c) for c in (priority_cells or ())]

    rng = np.random.default_rng(seed)
    population: list[Chromosome] = [
        random_chromosome(
            width, height, cfg_ga.k, rng, forbidden=forbidden
        )
        for _ in range(cfg_ga.pop_size)
    ]

    scored = _score_population(
        scenario,
        population,
        config=cfg_ga,
        priority_cells=pri,
        forbidden=forbidden,
    )
    evaluations = len(scored)
    # Align stored chromosomes with repaired barriers used in fitness
    population = [list(r.barriers) for r in scored]
    fitnesses = [r.fitness for r in scored]

    best_i = int(np.argmin(fitnesses))
    best_chrom = list(population[best_i])
    best_detail = scored[best_i]
    best_fit = float(best_detail.fitness)
    history = [best_fit]
    mean_history = [float(np.mean(fitnesses))]

    elite_n = max(0, min(int(cfg_ga.elitism), cfg_ga.pop_size))

    for _gen in range(1, cfg_ga.generations):
        order = sorted(range(len(population)), key=lambda i: fitnesses[i])
        next_pop: list[Chromosome] = [
            list(population[i]) for i in order[:elite_n]
        ]

        while len(next_pop) < cfg_ga.pop_size:
            p1 = tournament_select(
                population,
                fitnesses,
                rng,
                tournament_size=cfg_ga.tournament_size,
            )
            p2 = tournament_select(
                population,
                fitnesses,
                rng,
                tournament_size=cfg_ga.tournament_size,
            )
            c1, c2 = crossover(
                p1,
                p2,
                rng,
                rate=cfg_ga.crossover_rate,
                method=cfg_ga.crossover_method,
            )
            c1 = mutate_chromosome(
                c1,
                width,
                height,
                cfg_ga.k,
                rng,
                mutation_rate=cfg_ga.mutation_rate,
                nudge_radius=cfg_ga.nudge_radius,
                forbidden=forbidden,
            )
            c2 = mutate_chromosome(
                c2,
                width,
                height,
                cfg_ga.k,
                rng,
                mutation_rate=cfg_ga.mutation_rate,
                nudge_radius=cfg_ga.nudge_radius,
                forbidden=forbidden,
            )
            c1 = repair_chromosome(
                c1, width, height, cfg_ga.k, forbidden=forbidden, rng=rng
            )
            c2 = repair_chromosome(
                c2, width, height, cfg_ga.k, forbidden=forbidden, rng=rng
            )
            next_pop.append(c1)
            if len(next_pop) < cfg_ga.pop_size:
                next_pop.append(c2)

        population = next_pop
        scored = _score_population(
            scenario,
            population,
            config=cfg_ga,
            priority_cells=pri,
            forbidden=forbidden,
        )
        evaluations += len(scored)
        population = [list(r.barriers) for r in scored]
        fitnesses = [r.fitness for r in scored]

        gen_best_i = int(np.argmin(fitnesses))
        gen_best = float(fitnesses[gen_best_i])
        if gen_best < best_fit:
            best_fit = gen_best
            best_chrom = list(population[gen_best_i])
            best_detail = scored[gen_best_i]
        history.append(best_fit)
        mean_history.append(float(np.mean(fitnesses)))

    return GAResult(
        best_chromosome=best_chrom,
        best_fitness=best_fit,
        best_detail=best_detail,
        history=history,
        mean_history=mean_history,
        seed=int(seed),
        evaluations=evaluations,
        config=cfg_ga,
    )
