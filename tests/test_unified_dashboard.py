"""One screen and one incident state for every FireGuard workflow."""
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from fireguard.response.planning import ResponseSession
from fireguard.ga.evolve import GAConfig

APP = Path(__file__).resolve().parents[1] / 'src/fireguard/ui/streamlit_app.py'


def test_single_dashboard_has_controls_without_workspace_navigation():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert [t.value for t in app.title] == ['Smart Fireguard']
    assert not any(r.label == 'Workspace' for r in app.radio)
    assert any(b.label == 'Play' for b in app.button)
    assert not any(b.label == 'Data' for b in app.button)
    assert any(c.label == 'Strategy' for c in app.segmented_control)


def test_strategy_toggle_follows_a_condition_reset_back_to_random():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    session = app.session_state['response_session']
    session.strategy = 'ga'  # as after Optimize, without the slow GA run
    app.session_state['response_strategy'] = 'GA firebreaks'
    app.run()
    assert next(c for c in app.segmented_control if c.label == 'Strategy').value == 'GA firebreaks'
    session.reset()  # what Apply & reset and weather days do
    app.run()
    assert not app.exception
    assert next(c for c in app.segmented_control if c.label == 'Strategy').value == 'Random firebreaks'


def test_random_strategy_and_restart_use_the_same_incident():
    session = ResponseSession()
    session.apply_strategy('random', 5)
    initial = session.sim.grid.copy()
    layout = list(session.barriers)
    assert len(layout) == 5
    assert not set(layout) & (set(map(tuple, session.scenario['nonburnable_cells'])) | session.roads)
    session.sim.step()
    session.restart()
    assert session.sim.step_index == 0
    assert session.strategy == 'random' and session.barriers == layout
    np.testing.assert_array_equal(initial, session.sim.grid)


def test_preset_replaces_conditions_and_clears_old_plan():
    session = ResponseSession()
    session.apply_strategy('random', 3)
    session.set_scenario('Wind toward ocean')
    assert session.sim.params.wind_direction_deg == 180
    assert session.strategy == 'random' and len(session.barriers) == session.budget
    assert session.sim.step_index == 0 and not session.running


def test_comparison_uses_same_conditions_without_replacing_live_incident():
    import copy
    session = ResponseSession()
    session.apply_strategy('random', 3)
    session.advance(2)
    grid = session.sim.grid.copy()
    rng = copy.deepcopy(session.sim.rng.bit_generator.state)
    layout = list(session.barriers)
    rows = session.compare_strategies(ga_config=GAConfig(pop_size=2, generations=1, steps=3))
    assert [r['Strategy'] for r in rows] == ['Random firebreaks', 'GA firebreaks']
    assert all(r['Firebreak cells'] <= 3 for r in rows)
    np.testing.assert_array_equal(grid, session.sim.grid)
    assert rng == session.sim.rng.bit_generator.state
    assert session.barriers == layout and session.strategy == 'random'
    session.reset(wind_direction=180)
    assert not session.comparison


def test_play_pause_and_resume_share_one_state():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    session = app.session_state['response_session']
    app.button(key='response_play').click().run()
    assert not app.exception and session.running
    tick = session.sim.step_index
    app.button(key='response_play').click().run()
    assert not app.exception and not session.running
    assert not any(b.key=='response_step' for b in app.button)
    app.run()
    assert session.sim.step_index == tick
    app.button(key='response_play').click().run()
    session.last_tick_at -= 2
    app.run()
    assert session.sim.step_index == tick + 1


def test_desktop_launch_flag_is_retired():
    import pytest
    from fireguard.ui import main
    with pytest.raises(SystemExit, match='retired'):
        main(['--pygame'])
