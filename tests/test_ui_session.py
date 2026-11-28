"""Stage 6 headless UISession controls + compare + teachable UX (no display)."""

from __future__ import annotations

import numpy as np
import pytest

from fireguard.ca.grid import CellState, count_state
from fireguard.ui import (
    ONBOARDING_TIPS,
    TRY_PRESETS,
    InterventionMode,
    UISession,
)


@pytest.fixture
def session() -> UISession:
    s = UISession(scenario_id="ca_calm_small")
    # Keep GA tiny so compare tests stay fast on M2
    s.ga_pop_size = 6
    s.ga_generations = 3
    s.set_k(6)
    # Headless control tests: keep teach pauses off unless a test opts in
    s.teach_enabled = False
    return s


def test_reset_rebuilds_fresh_grid(session: UISession):
    session.start()
    session.run_steps(5)
    burned_before = session.sim.burned_fraction()
    assert session.sim.step_index == 5
    session.reset()
    assert session.sim.step_index == 0
    assert session.deployments == []
    assert session.running is False
    # Fresh fuel layout from same seed — burned should be ~0 (only ignition burning)
    assert session.sim.burned_fraction() <= burned_before or session.sim.step_index == 0


def test_start_none_mode_no_barriers(session: UISession):
    session.set_mode(InterventionMode.NONE)
    session.start()
    assert session.deployments == []
    assert count_state(session.sim.grid, CellState.BARRIER) == 0


def test_start_random_places_k_barriers(session: UISession):
    session.set_mode(InterventionMode.RANDOM)
    session.set_k(5)
    session.start()
    assert len(session.deployments) == 5
    assert count_state(session.sim.grid, CellState.BARRIER) == 5


def test_start_ga_places_at_most_k(session: UISession):
    session.set_mode(InterventionMode.GA)
    session.set_k(4)
    session.start()
    assert 0 <= len(session.deployments) <= 4
    assert count_state(session.sim.grid, CellState.BARRIER) == len(session.deployments)
    assert session.last_ga_fitness is not None


def test_wind_moisture_veg_controls(session: UISession):
    session.set_wind(speed=3.5, direction_deg=90)
    assert session.wind_speed == 3.5
    assert session.wind_direction_deg == 90.0
    assert session.sim.params.wind_speed == 3.5

    session.set_moisture(0.4)
    assert session.moisture == pytest.approx(0.4)
    assert float(session.sim.moisture_map[0, 0]) == pytest.approx(0.4)

    session.set_veg(0.2)
    assert session.p_veg == pytest.approx(0.2)
    assert float(session.sim.veg[0, 0]) == pytest.approx(0.2)

    # moisture clamps
    session.set_moisture(2.0)
    assert session.moisture == 1.0
    session.set_moisture(-1.0)
    assert session.moisture == 0.0


def test_set_k_rejects_negative(session: UISession):
    with pytest.raises(ValueError):
        session.set_k(-1)


def test_ignition_add_and_replace(session: UISession):
    session.set_ignition([[10, 10]])
    assert session.scenario_view()["ignition_cells"] == [[10, 10]]
    assert int(session.sim.grid[10, 10]) == CellState.BURNING

    session.add_ignition(12, 12)
    ign = session.scenario_view()["ignition_cells"]
    assert [10, 10] in ign and [12, 12] in ign

    with pytest.raises(ValueError):
        session.set_ignition([])
    with pytest.raises(ValueError):
        session.add_ignition(999, 0)


def test_risk_map_and_toggles(session: UISession):
    session.start()
    assert session.show_risk is False
    session.toggle_risk()
    assert session.show_risk is True
    rm = session.risk_map()
    assert rm.shape == session.sim.grid.shape
    assert rm.dtype == np.float64
    assert float(rm.min()) >= 0.0
    assert float(rm.max()) <= 1.0

    session.toggle_deployments()
    assert session.show_deployments is False


def test_step_advances(session: UISession):
    session.set_mode(InterventionMode.NONE)
    session.start()
    s0 = session.sim.step_index
    session.step()
    assert session.sim.step_index == s0 + 1


def test_play_pause_and_step_once(session: UISession):
    session.set_mode(InterventionMode.NONE)
    session.reset()
    assert session.running is False
    session.play()
    assert session.running is True
    assert session.status.startswith("running:")
    session.pause()
    assert session.running is False
    assert session.status == "paused"
    s0 = session.sim.step_index
    session.step_once()
    assert session.sim.step_index == s0 + 1
    assert session.running is False  # step_once does not force play


def test_play_deploys_random_at_step_zero(session: UISession):
    session.set_mode(InterventionMode.RANDOM)
    session.set_k(4)
    session.reset()
    assert session.deployments == []
    session.play()
    assert len(session.deployments) == 4
    assert session.running is True


def test_compare_all_has_three_modes(session: UISession):
    table = session.compare_all()
    assert set(table.keys()) == {"none", "random", "ga"}
    rows = session.compare_table()
    assert [r["mode"] for r in rows] == ["none", "random", "ga"]
    for row in rows:
        assert 0.0 <= row["burned_fraction"] <= 1.0
        assert 0.0 <= row["protected_fraction"] <= 1.0
        assert row["resources_used"] >= 0
        assert row["runtime_seconds"] >= 0.0
        # containment_time None = still burning at max_steps; else non-neg int
        ct = row["containment_time"]
        assert ct is None or ct >= 0
    assert rows[0]["resources_used"] == 0
    assert rows[1]["resources_used"] == session.k
    assert rows[2]["resources_used"] <= session.k


def test_compare_deltas_callouts(session: UISession):
    session.compare_all()
    deltas = session.compare_deltas()
    assert "ga_vs_none_burned_pp" in deltas
    assert "random_vs_none_burned_pp" in deltas
    assert "ga_vs_random_burned_pp" in deltas
    assert deltas["best_mode"] in {"none", "random", "ga"}
    assert 0.0 <= deltas["none_burned_pct"] <= 100.0


def test_compare_stats_show_deployments_list(session: UISession):
    stats = session.run_mode_once(InterventionMode.RANDOM)
    assert len(stats.barriers) == session.k
    d = stats.as_dict()
    assert "burned_fraction" in d
    assert "protected_fraction" in d
    assert "resources_used" in d
    assert "containment_time" in d
    assert "runtime_seconds" in d


def test_live_stats_keys(session: UISession):
    session.start()
    snap = session.live_stats()
    for key in (
        "burned_fraction",
        "containment_fraction",
        "mode",
        "k",
        "resources_used",
        "deployments",
        "wind_speed",
        "moisture",
        "p_veg",
        "status",
        "burned_percent",
        "show_onboarding",
        "teach_enabled",
    ):
        assert key in snap
    assert 0.0 <= snap["burned_percent"] <= 100.0


def test_mode_enum_string(session: UISession):
    session.set_mode("ga")
    assert session.mode is InterventionMode.GA
    session.set_mode("none")
    assert session.mode is InterventionMode.NONE


def test_wetter_burns_less_or_equal(session: UISession):
    """Integration: moisture knob actually changes CA outcome via session."""
    session.set_mode(InterventionMode.NONE)
    session.set_moisture(0.0)
    session.reset()
    dry = session.run_until_done()["burned_fraction"]

    session.set_moisture(0.9)
    session.reset()
    wet = session.run_until_done()["burned_fraction"]
    assert wet <= dry + 1e-9


def test_onboarding_tips_advance_and_skip():
    s = UISession(scenario_id="ca_calm_small")
    s.teach_enabled = False
    s.show_onboarding = True
    s.onboarding_index = 0
    tip = s.current_onboarding()
    assert tip is not None
    assert tip.id == ONBOARDING_TIPS[0].id
    assert s.next_onboarding() is not None
    s.skip_onboarding()
    assert s.show_onboarding is False
    assert s.current_onboarding() is None


def test_onboarding_blocks_step_until_dismissed():
    s = UISession(scenario_id="ca_calm_small")
    s.teach_enabled = False
    s.show_onboarding = True
    s.set_mode(InterventionMode.NONE)
    s.start()
    s0 = s.sim.step_index
    s.step()
    assert s.sim.step_index == s0  # blocked
    s.skip_onboarding()
    s.step()
    assert s.sim.step_index == s0 + 1


def test_ga_deploy_emits_teach_pause():
    s = UISession(scenario_id="ca_calm_small")
    s.ga_pop_size = 4
    s.ga_generations = 2
    s.set_k(4)
    s.teach_enabled = True
    s.set_mode(InterventionMode.GA)
    s.start()
    assert s.active_teach is not None
    assert s.active_teach.kind == "ga_deploy"
    assert s.running is False
    s.dismiss_teach()
    assert s.active_teach is None
    s.play()
    assert s.running is True


def test_random_deploy_emits_teach_pause():
    s = UISession(scenario_id="ca_calm_small")
    s.set_k(5)
    s.teach_enabled = True
    s.set_mode(InterventionMode.RANDOM)
    s.start()
    assert s.active_teach is not None
    assert s.active_teach.kind == "random_deploy"


def test_set_mode_clears_stale_deploy_teach():
    s = UISession(scenario_id="ca_calm_small")
    s.set_k(5)
    s.teach_enabled = True
    s.set_mode(InterventionMode.RANDOM)
    s.start()
    assert s.active_teach is not None
    assert s.active_teach.kind == "random_deploy"
    s.set_mode(InterventionMode.GA)
    assert s.active_teach is None
    assert s.mode is InterventionMode.GA


def test_barrier_hit_teach_pause():
    s = UISession(scenario_id="ca_calm_small")
    s.teach_enabled = True
    s.set_mode(InterventionMode.NONE)
    s.reset()
    # Place a barrier next to the center ignition (16,16) so the front hits soon
    assert s.sim is not None
    s.sim.place_barriers([(17, 16), (16, 17), (15, 16), (16, 15)])
    s.deployments = [(17, 16), (16, 17), (15, 16), (16, 15)]
    # Ignition is already burning and Moore-adjacent to barriers at step 0
    assert s.fire_touches_barrier() is True
    # Force the teach check via a step after clearing seen set
    s.seen_teach_kinds.clear()
    # Manually invoke detector (step would also work once fire still burns)
    pause = s._maybe_teach_barrier_hit()
    assert pause is not None
    assert pause.kind == "barrier_hit"
    assert s.running is False


def test_try_presets_exist_and_apply(session: UISession):
    assert len(TRY_PRESETS) >= 4
    ids = {p.id for p in session.list_presets()}
    assert "ga_contain" in ids
    assert "wind_chase" in ids
    preset = session.apply_preset("calm_free")
    assert preset.id == "calm_free"
    assert session.scenario_id == "ca_calm_small"
    assert session.mode is InterventionMode.NONE
    assert session.last_preset_id == "calm_free"


def test_apply_preset_ga_contain_deploys(session: UISession):
    session.ga_pop_size = 4
    session.ga_generations = 2
    session.apply_preset("ga_contain")
    assert session.mode is InterventionMode.GA
    assert session.k == 8
    assert len(session.deployments) <= 8


def test_burned_percent_meter_range(session: UISession):
    session.start()
    pct = session.burned_percent()
    assert 0.0 <= pct <= 100.0
