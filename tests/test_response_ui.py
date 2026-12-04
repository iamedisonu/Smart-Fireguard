"""User workflows through the real Streamlit script and session state."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'src/fireguard/ui/streamlit_app.py'


def live_tick(app):
    session = app.session_state['response_session']
    if not session.running:
        app.button(key='response_play').click().run()
    session.last_tick_at -= 2
    app.run()
    assert not app.exception


def test_manual_end_state_is_removed_and_play_chooses_destinations():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.session_state['response_custom_target'] = (34,28)
    app.session_state['response_map_mode'] = 'Crew end'
    app.run()
    assert app.session_state['response_map_mode'] == 'Inspect'
    assert 'response_custom_target' not in app.session_state
    assert not any(b.label == 'Crew end' for b in app.button)
    app.button(key='response_play').click().run()
    assert not app.exception
    session = app.session_state['response_session']
    assert session.running and session.auto_dispatch
    assert all(c.target is not None and c.destination != 'Map destination' for c in session.crews)


def test_playback_reset_forecast_and_closures():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert not any(b.key == 'asset_A' for b in at.button)
    first = at.session_state['response_prediction'][1]
    at.session_state['response_selected_asset'] = 'E'
    at.run()
    assert not at.exception
    assert at.session_state['response_prediction'][1] is first
    assert at.session_state['response_selected_asset'] == 'E'
    assert not at.exception
    live_tick(at)
    assert not at.exception
    assert at.session_state['response_session'].sim.step_index == 1
    assert at.session_state['response_prediction'][1] is not first
    at.button(key='response_reset').click().run()
    assert not at.exception
    assert at.session_state['response_session'].sim.step_index == 0
    assert at.session_state['response_prediction'][1].horizon == 10
    assert not {'send_crew','send_crew_fire','response_step'} & {b.key for b in at.button}
    assert all(s.label != 'Look ahead' for s in at.segmented_control)



def test_fight_fire_waters_and_keeps_wet_cells_cool():
    """Play alone dispatches crews and keeps watered cells cool."""
    from fireguard.ca.grid import CellState

    at = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not at.exception
    at.button(key='response_play').click().run()
    assert not at.exception
    session = at.session_state['response_session']
    assert session.auto_dispatch
    assert any(c.destination == 'Active fire' for c in session.crews)
    assert session.crew_status in ('Moving', 'Watering', 'Arrived')
    for _ in range(80):
        if session.watered_cells and session.extinguished:
            break
        live_tick(at)
        session = at.session_state['response_session']
    assert session.watered_cells, 'crew never watered'
    assert session.extinguished >= 1
    assert all(
        float(session.sim.moisture_map[y, x]) >= 1.0 - 1e-9
        for x, y in session.watered_cells
    )
    for _ in range(20):
        pred = at.session_state['response_prediction'][1]
        if pred is not None:
            session.update_crew(pred, threshold=0.5)
        session.advance()
    wet_burning = [
        (x, y)
        for x, y in session.watered_cells
        if int(session.sim.grid[y, x]) == CellState.BURNING
    ]
    assert not wet_burning


def test_random_and_optimize_own_different_route_searches():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    s = app.session_state['response_session']
    assert (s.strategy,s.route_algorithm,s.route_metric) == ('random','random','distance')
    app.segmented_control(key='response_strategy').set_value('GA firebreaks').run()
    assert not app.exception
    assert (s.strategy,s.route_algorithm,s.route_metric) == ('ga','astar','distance')
    app.segmented_control(key='response_strategy').set_value('Random firebreaks').run()
    assert (s.strategy,s.route_algorithm,s.route_metric) == ('random','random','distance')


def test_settings_are_removed_and_defaults_are_consistent():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert not app.get('popover') or all(p.proto.popover.label != 'Settings' for p in app.get('popover'))
    assert not app.slider and not app.select_slider and not app.multiselect
    assert {w.label for w in app.number_input} == {'Wind (mph)','Fuel moisture (%)','Base spread (%)'}
    session = app.session_state['response_session']
    assert session.fleet_size == 3
    assert session.vehicle_feet_per_step == 480
    assert session.route_threshold == 2/3


def test_export_forecast_count_matches_the_displayed_assessment():
    from fireguard.ui.response_app import _assessment
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    session = app.session_state['response_session']
    prediction = session.get_forecast(horizon=10,samples=2)
    frame = _assessment(session,prediction)
    assert 'Reached runs (of 2)' in frame.columns
    assert all(v <= 2 for v in frame['Reached runs (of 2)'].dropna())
