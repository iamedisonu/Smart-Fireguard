"""Compare none / random / GA under shared seeds (Stage 7).

Every trial uses the same scenario base + env overrides + seed indexing so
the three modes see the same ignition / wind / moisture / CA noise stream
policy. GA placement RNG and random-barrier RNG are derived from the trial
seed; CA evaluation seed stays pinned to the scenario seed (same fairness
rule as Stage 5 fitness).
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fireguard import config as cfg
from fireguard.ca.spread import simulation_from_scenario
from fireguard.experiments.metrics import (
    MetricSummary,
    TrialMetrics,
    containment_time_from_history,
    summarize_all,
    trials_to_records,
)
from fireguard.ga.chromosome import random_chromosome
from fireguard.ga.evolve import GAConfig, evolve
from fireguard.scenarios import load_scenario_by_id


MODES: tuple[str, ...] = ("none", "random", "ga")


@dataclass(frozen=True)
class EnvCondition:
    """Named environment: a builtin scenario plus optional knob overrides."""

    id: str
    scenario_id: str
    label: str = ""
    overrides: Mapping[str, Any] = field(default_factory=dict)

    def resolve(self) -> dict[str, Any]:
        sc = deepcopy(load_scenario_by_id(self.scenario_id))
        for key, value in self.overrides.items():
            if key not in sc and key not in ("wind_speed", "moisture", "p_veg", "p_h", "max_steps"):
                # Still allow known CA knobs even if missing from JSON defaults.
                pass
            sc[key] = value
        return sc


# Default multi-env suite: three builtins + wet / dry calm variants.
DEFAULT_ENVS: tuple[EnvCondition, ...] = (
    EnvCondition(
        id="calm_as_built",
        scenario_id="ca_calm_small",
        label="Calm / as-built",
    ),
    EnvCondition(
        id="calm_wet",
        scenario_id="ca_calm_small",
        label="Calm / wetter moisture",
        overrides={"moisture": 0.40},
    ),
    EnvCondition(
        id="windy_as_built",
        scenario_id="ca_windy_ridge",
        label="Windy ridge / as-built",
    ),
    EnvCondition(
        id="dense_as_built",
        scenario_id="ca_dense_fuel",
        label="Dense fuel / as-built",
    ),
)


@dataclass
class ExperimentConfig:
    """Knobs for an offline multi-seed suite.

    Defaults are a **laptop demo budget** (small pop × gens) so a full
    4-env × 3-seed suite finishes in minutes on an M2, not hours. Larger
    search budgets are supported via CLI flags / explicit config.
    """

    seeds: tuple[int, ...] = (0, 1, 2)
    k: int = cfg.DEFAULT_K_BARRIERS
    ga_pop_size: int = 8
    ga_generations: int = 6
    ga_elitism: int = 1
    modes: tuple[str, ...] = MODES
    envs: tuple[EnvCondition, ...] = DEFAULT_ENVS

    def ga_config(self, scenario: Mapping[str, Any]) -> GAConfig:
        return GAConfig(
            k=int(self.k),
            pop_size=int(self.ga_pop_size),
            generations=int(self.ga_generations),
            elitism=int(self.ga_elitism),
            ca_seed=int(scenario["seed"]),
            steps=int(scenario["max_steps"]),
        )


@dataclass
class ExperimentResult:
    """All trial rows + summaries for one suite run."""

    trials: list[TrialMetrics]
    summaries: list[MetricSummary]
    config: ExperimentConfig
    notes: list[str] = field(default_factory=list)

    def trials_frame(self) -> pd.DataFrame:
        return pd.DataFrame(trials_to_records(self.trials))

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame([s.as_dict() for s in self.summaries])

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_trials": len(self.trials),
            "seeds": list(self.config.seeds),
            "k": self.config.k,
            "ga_pop_size": self.config.ga_pop_size,
            "ga_generations": self.config.ga_generations,
            "modes": list(self.config.modes),
            "envs": [
                {
                    "id": e.id,
                    "scenario_id": e.scenario_id,
                    "label": e.label,
                    "overrides": dict(e.overrides),
                }
                for e in self.config.envs
            ],
            "notes": list(self.notes),
            "summaries": [s.as_dict() for s in self.summaries],
        }


def _apply_priority(scenario: Mapping[str, Any]) -> list[tuple[int, int]]:
    return [tuple(c) for c in (scenario.get("priority_cells") or [])]  # type: ignore[misc]


def run_trial(
    scenario: Mapping[str, Any],
    *,
    mode: str,
    seed: int,
    env_id: str,
    k: int,
    ga_config: GAConfig | None = None,
) -> TrialMetrics:
    """Run one mode once. Same ``seed`` indexes random / GA RNGs fairly."""
    mode_l = str(mode).lower().strip()
    if mode_l not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    sc = dict(scenario)
    t0 = time.perf_counter()
    barriers: list[tuple[int, int]] = []
    fitness: float | None = None
    history_fit: tuple[float, ...] = ()
    forbidden = [tuple(c) for c in sc["ignition_cells"]]

    if mode_l == "none":
        sim = simulation_from_scenario(sc)
    elif mode_l == "random":
        rng = np.random.default_rng(int(seed) + 11_000)
        barriers = random_chromosome(
            int(sc["grid_w"]),
            int(sc["grid_h"]),
            int(k),
            rng,
            forbidden=forbidden,
            size=int(k),
        )
        sim = simulation_from_scenario(sc, barrier_cells=barriers)
    else:
        gcfg = ga_config or GAConfig(
            k=int(k),
            ca_seed=int(sc["seed"]),
            steps=int(sc["max_steps"]),
        )
        result = evolve(
            sc,
            seed=int(seed),
            config=gcfg,
            priority_cells=_apply_priority(sc),
        )
        barriers = list(result.best_chromosome)
        fitness = float(result.best_fitness)
        history_fit = tuple(float(x) for x in result.history)
        sim = simulation_from_scenario(sc, barrier_cells=barriers)

    summary = sim.run_until_extinguished()
    runtime = time.perf_counter() - t0
    ct = containment_time_from_history(summary["history"])

    return TrialMetrics(
        mode=mode_l,
        seed=int(seed),
        env_id=str(env_id),
        scenario_id=str(sc.get("id", "")),
        burned_fraction=float(summary["burned_fraction"]),
        protected_fraction=float(summary["containment_fraction"]),
        resources_used=len(barriers),
        containment_time=ct,
        runtime_seconds=float(runtime),
        fitness=fitness,
        barriers=tuple(barriers),
        ga_history=history_fit,
    )


def compare_modes_one_seed(
    scenario: Mapping[str, Any],
    *,
    seed: int,
    env_id: str,
    config: ExperimentConfig,
) -> list[TrialMetrics]:
    """none / random / GA for one seed under one resolved scenario."""
    gcfg = config.ga_config(scenario)
    return [
        run_trial(
            scenario,
            mode=mode,
            seed=seed,
            env_id=env_id,
            k=config.k,
            ga_config=gcfg,
        )
        for mode in config.modes
    ]


def run_experiment_suite(
    config: ExperimentConfig | None = None,
    *,
    progress: bool = False,
) -> ExperimentResult:
    """Full Stage 7 suite: every env × seed × mode."""
    cfg_exp = config or ExperimentConfig()
    trials: list[TrialMetrics] = []
    notes = [
        "CA evaluation seed is pinned to each scenario's built-in seed.",
        "Random / GA placement RNGs vary with the trial seed.",
        "Default GA budget is laptop-sized (small pop × gens); see config.",
        "NIROPS PNGs are qualitative scenario inspiration only — "
        "this suite does not measure perimeter accuracy against NIROPS.",
        "UCI Forest Fires values are meteo hints only, not CA validation.",
    ]

    total = len(cfg_exp.envs) * len(cfg_exp.seeds) * len(cfg_exp.modes)
    done = 0
    for env in cfg_exp.envs:
        sc = env.resolve()
        for seed in cfg_exp.seeds:
            for mode in cfg_exp.modes:
                if progress:
                    print(
                        f"[{done + 1}/{total}] env={env.id} seed={seed} mode={mode}",
                        flush=True,
                    )
                trials.append(
                    run_trial(
                        sc,
                        mode=mode,
                        seed=int(seed),
                        env_id=env.id,
                        k=cfg_exp.k,
                        ga_config=cfg_exp.ga_config(sc),
                    )
                )
                done += 1

    summaries = summarize_all(trials, modes=cfg_exp.modes)
    return ExperimentResult(
        trials=trials,
        summaries=summaries,
        config=cfg_exp,
        notes=notes,
    )


def reports_dir(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[3]
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_experiment_tables(
    result: ExperimentResult,
    *,
    out_dir: Path | None = None,
    stem: str = "stage7",
) -> dict[str, Path]:
    """Write trial CSV, summary CSV, and JSON metadata under ``reports/``."""
    directory = out_dir or reports_dir()
    directory.mkdir(parents=True, exist_ok=True)

    trials_path = directory / f"{stem}_trials.csv"
    summary_path = directory / f"{stem}_summary.csv"
    meta_path = directory / f"{stem}_meta.json"

    result.trials_frame().to_csv(trials_path, index=False)
    result.summary_frame().to_csv(summary_path, index=False)
    meta_path.write_text(
        json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "trials": trials_path,
        "summary": summary_path,
        "meta": meta_path,
    }
