"""Burned-area and related metrics for Stage 7 experiment tables.

Metrics match the Stage 6 compare panel so UI and offline experiments
report the same quantities: burned, protected, resources, containment
time, runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TrialMetrics:
    """One seeded trial for one intervention mode under one env condition."""

    mode: str
    seed: int
    env_id: str
    scenario_id: str
    burned_fraction: float
    protected_fraction: float
    resources_used: int
    containment_time: int | None
    runtime_seconds: float
    fitness: float | None = None
    barriers: tuple[tuple[int, int], ...] = ()
    ga_history: tuple[float, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["barriers"] = [list(c) for c in self.barriers]
        d["ga_history"] = list(self.ga_history)
        # Keep None for CSV / JSON consumers that expect missing containment.
        return d


@dataclass(frozen=True)
class MetricSummary:
    """Mean ± std (and n) for one mode × env aggregate."""

    mode: str
    env_id: str
    n: int
    burned_mean: float
    burned_std: float
    protected_mean: float
    protected_std: float
    resources_mean: float
    resources_std: float
    containment_time_mean: float | None
    containment_time_std: float | None
    contained_fraction: float
    runtime_mean: float
    runtime_std: float
    fitness_mean: float | None = None
    fitness_std: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def containment_time_from_history(
    history: Sequence[Mapping[str, Any]],
) -> int | None:
    """First step after start with zero burning cells; None if never out."""
    if not history:
        return None
    for snap in history[1:]:
        if int(snap.get("burning", 0)) == 0:
            return int(snap.get("step", 0))
    if int(history[-1].get("burning", 0)) == 0:
        return int(history[-1].get("step", 0))
    return None


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def summarize_trials(
    trials: Iterable[TrialMetrics],
    *,
    mode: str,
    env_id: str,
) -> MetricSummary:
    """Aggregate trials for one (mode, env_id) pair."""
    rows = [t for t in trials if t.mode == mode and t.env_id == env_id]
    if not rows:
        return MetricSummary(
            mode=mode,
            env_id=env_id,
            n=0,
            burned_mean=float("nan"),
            burned_std=float("nan"),
            protected_mean=float("nan"),
            protected_std=float("nan"),
            resources_mean=float("nan"),
            resources_std=float("nan"),
            containment_time_mean=None,
            containment_time_std=None,
            contained_fraction=0.0,
            runtime_mean=float("nan"),
            runtime_std=float("nan"),
        )

    burned_m, burned_s = _mean_std([t.burned_fraction for t in rows])
    prot_m, prot_s = _mean_std([t.protected_fraction for t in rows])
    res_m, res_s = _mean_std([float(t.resources_used) for t in rows])
    run_m, run_s = _mean_std([t.runtime_seconds for t in rows])

    contained = [t for t in rows if t.containment_time is not None]
    if contained:
        ct_m, ct_s = _mean_std([float(t.containment_time) for t in contained])  # type: ignore[arg-type]
        ct_mean: float | None = ct_m
        ct_std: float | None = ct_s
    else:
        ct_mean, ct_std = None, None

    fitness_vals = [float(t.fitness) for t in rows if t.fitness is not None]
    if fitness_vals:
        fit_m, fit_s = _mean_std(fitness_vals)
        fit_mean: float | None = fit_m
        fit_std: float | None = fit_s
    else:
        fit_mean, fit_std = None, None

    return MetricSummary(
        mode=mode,
        env_id=env_id,
        n=len(rows),
        burned_mean=burned_m,
        burned_std=burned_s,
        protected_mean=prot_m,
        protected_std=prot_s,
        resources_mean=res_m,
        resources_std=res_s,
        containment_time_mean=ct_mean,
        containment_time_std=ct_std,
        contained_fraction=len(contained) / float(len(rows)),
        runtime_mean=run_m,
        runtime_std=run_s,
        fitness_mean=fit_mean,
        fitness_std=fit_std,
    )


def summarize_all(
    trials: Sequence[TrialMetrics],
    *,
    modes: Sequence[str] = ("none", "random", "ga"),
) -> list[MetricSummary]:
    """Summaries for every (env_id, mode) present in ``trials``."""
    env_ids = sorted({t.env_id for t in trials})
    out: list[MetricSummary] = []
    for env_id in env_ids:
        for mode in modes:
            out.append(summarize_trials(trials, mode=mode, env_id=env_id))
    return out


def trials_to_records(trials: Sequence[TrialMetrics]) -> list[dict[str, Any]]:
    """Flat dict rows suitable for pandas / CSV (no nested barriers)."""
    rows: list[dict[str, Any]] = []
    for t in trials:
        rows.append(
            {
                "mode": t.mode,
                "seed": t.seed,
                "env_id": t.env_id,
                "scenario_id": t.scenario_id,
                "burned_fraction": t.burned_fraction,
                "protected_fraction": t.protected_fraction,
                "resources_used": t.resources_used,
                "containment_time": t.containment_time,
                "runtime_seconds": t.runtime_seconds,
                "fitness": t.fitness,
            }
        )
    return rows
