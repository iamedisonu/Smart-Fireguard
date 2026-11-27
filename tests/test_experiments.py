"""Stage 7: multi-seed none / random / GA experiments + palette plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from fireguard.experiments import (
    EnvCondition,
    ExperimentConfig,
    compare_modes_one_seed,
    run_experiment_suite,
    run_trial,
    save_experiment_tables,
    summarize_all,
)
from fireguard.experiments.compare import reports_dir
from fireguard.ga.evolve import GAConfig
from fireguard.scenarios import load_scenario_by_id
from fireguard.ui import palette as pal
from fireguard.viz.plots import MODE_RGB, save_stage7_figures


def _tiny_config(**kwargs) -> ExperimentConfig:
    base = dict(
        seeds=(0, 1),
        k=4,
        ga_pop_size=4,
        ga_generations=3,
        ga_elitism=1,
        envs=(
            EnvCondition(
                id="calm_as_built",
                scenario_id="ca_calm_small",
                label="Calm",
            ),
            EnvCondition(
                id="calm_wet",
                scenario_id="ca_calm_small",
                label="Wet",
                overrides={"moisture": 0.35},
            ),
        ),
    )
    base.update(kwargs)
    return ExperimentConfig(**base)


def test_run_trial_modes_share_scenario_seed_policy():
    sc = load_scenario_by_id("ca_calm_small")
    gcfg = GAConfig(
        k=4,
        pop_size=4,
        generations=2,
        elitism=1,
        ca_seed=int(sc["seed"]),
        steps=12,
    )
    # Shorter CA for speed
    sc = dict(sc)
    sc["max_steps"] = 12
    none = run_trial(sc, mode="none", seed=3, env_id="t", k=4, ga_config=gcfg)
    rnd = run_trial(sc, mode="random", seed=3, env_id="t", k=4, ga_config=gcfg)
    ga = run_trial(sc, mode="ga", seed=3, env_id="t", k=4, ga_config=gcfg)

    assert none.resources_used == 0
    assert rnd.resources_used == 4
    assert 0 < ga.resources_used <= 4
    assert none.fitness is None and rnd.fitness is None
    assert ga.fitness is not None
    assert ga.ga_history  # non-empty best-so-far
    for row in (none, rnd, ga):
        assert 0.0 <= row.burned_fraction <= 1.0
        assert 0.0 <= row.protected_fraction <= 1.0
        assert row.runtime_seconds >= 0.0
        assert row.containment_time is None or row.containment_time >= 0


def test_same_seed_reproducible_for_random_and_ga():
    sc = load_scenario_by_id("ca_calm_small")
    sc = dict(sc)
    sc["max_steps"] = 10
    gcfg = GAConfig(
        k=3,
        pop_size=4,
        generations=2,
        elitism=1,
        ca_seed=int(sc["seed"]),
        steps=10,
    )
    a = run_trial(sc, mode="random", seed=9, env_id="t", k=3, ga_config=gcfg)
    b = run_trial(sc, mode="random", seed=9, env_id="t", k=3, ga_config=gcfg)
    assert a.barriers == b.barriers
    assert a.burned_fraction == pytest.approx(b.burned_fraction)

    ga_a = run_trial(sc, mode="ga", seed=9, env_id="t", k=3, ga_config=gcfg)
    ga_b = run_trial(sc, mode="ga", seed=9, env_id="t", k=3, ga_config=gcfg)
    assert ga_a.barriers == ga_b.barriers
    assert ga_a.fitness == pytest.approx(ga_b.fitness)


def test_compare_modes_one_seed_returns_three_modes():
    sc = load_scenario_by_id("ca_calm_small")
    sc = dict(sc)
    sc["max_steps"] = 10
    cfg = _tiny_config()
    # Keep CA short inside resolved scenario by mutating after resolve path:
    rows = compare_modes_one_seed(sc, seed=0, env_id="calm_as_built", config=cfg)
    assert [r.mode for r in rows] == ["none", "random", "ga"]
    assert {r.seed for r in rows} == {0}


def test_suite_summaries_cover_modes_and_envs(tmp_path: Path):
    cfg = _tiny_config()
    # Shrink max_steps via overrides so the suite stays fast.
    cfg = ExperimentConfig(
        seeds=(0, 1),
        k=3,
        ga_pop_size=4,
        ga_generations=2,
        ga_elitism=1,
        envs=(
            EnvCondition(
                id="calm_as_built",
                scenario_id="ca_calm_small",
                overrides={"max_steps": 8},
            ),
            EnvCondition(
                id="calm_wet",
                scenario_id="ca_calm_small",
                overrides={"moisture": 0.4, "max_steps": 8},
            ),
        ),
    )
    result = run_experiment_suite(cfg)
    assert len(result.trials) == 2 * 2 * 3  # seeds × envs × modes
    summaries = summarize_all(result.trials)
    assert len(summaries) == 2 * 3
    for s in summaries:
        assert s.n == 2
        assert 0.0 <= s.burned_mean <= 1.0

    tables = save_experiment_tables(result, out_dir=tmp_path, stem="unit")
    assert tables["trials"].is_file()
    assert tables["summary"].is_file()
    assert tables["meta"].is_file()

    figs = save_stage7_figures(
        result.summaries, result.trials, out_dir=tmp_path, stem="unit"
    )
    assert "burned" in figs
    assert "protected" in figs
    assert "resources" in figs
    assert "containment_time" in figs
    assert "runtime" in figs
    for path in figs.values():
        assert path.is_file()
        assert path.stat().st_size > 0


def test_plot_mode_colors_come_from_shared_palette():
    assert MODE_RGB["none"] == pal.BURNED
    assert MODE_RGB["random"] == pal.FUEL_DRY
    assert MODE_RGB["ga"] == pal.BARRIER


def test_reports_dir_defaults_under_repo():
    d = reports_dir()
    assert d.name == "reports"
    assert d.parent.name == "FireGuard AI" or (d / ".gitkeep").exists() or d.is_dir()


def test_env_condition_override_moisture():
    env = EnvCondition(
        id="wet",
        scenario_id="ca_calm_small",
        overrides={"moisture": 0.55},
    )
    sc = env.resolve()
    assert sc["moisture"] == pytest.approx(0.55)
    assert sc["id"] == "ca_calm_small"
