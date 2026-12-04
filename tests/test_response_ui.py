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
    assert 'Cedar homes' in at.button(key='asset_A').label
    first = at.session_state['response_prediction'][1]
    at.button(key='asset_E').click().run()
    assert not at.exception
    assert at.session_state['response_prediction'][1] is first
    assert at.session_state['response_selected_asset'] == 'E'
    at.multiselect(key='response_closures').set_value(['East access']).run()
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



def test_weather_changes_reset_the_same_incident_and_keep_road_closures():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.multiselect(key='response_closures').set_value(['East access']).run()
    before = at.session_state['response_prediction'][1].probability.copy()
    at.selectbox(key='response_wind').select('West ←')
    at.slider(key='response_speed').set_value(8.0)
    at.slider(key='response_moisture').set_value(0.4)
    next(b for b in at.button if b.label == 'Apply & reset').click().run()
    assert not at.exception
    session = at.session_state['response_session']
    assert session.sim.params.wind_direction_deg == 180
    assert session.sim.params.wind_speed == 8.0
    assert session.sim.params.moisture == 0.4
    assert session.scenario_name == 'Custom conditions'
    assert session.closures == {'East access'}
    assert (before != at.session_state['response_prediction'][1].probability).any()
    assert at.selectbox(key='incident_scenario').value == 'Custom conditions'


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


def test_scenario_preset_synchronizes_wind_and_clears_barriers():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    session = at.session_state['response_session']
    assert session.strategy == 'random' and len(session.barriers) == session.budget
    assert at.segmented_control(key='response_strategy').value == 'Random firebreaks'
    at.selectbox(key='incident_scenario').select('Wind toward ocean').run()
    assert not at.exception
    next(b for b in at.button if b.label == 'Apply & reset').click().run()
    assert session.strategy == 'random' and len(session.barriers) == session.budget
    assert at.selectbox(key='response_wind').value == 'West ←'


def test_weather_day_survives_scale_edit_and_clears_on_wind_override():
    from fireguard.data.firecube_weather import load_daily_weather, weather_to_ca

    day = load_daily_weather()[0]
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.selectbox(key='response_weather_day').select(day['date']).run()
    exact = weather_to_ca(day)
    app.number_input(key='response_scale').set_value(150)
    next(b for b in app.button if b.label == 'Apply & reset').click().run()
    session = app.session_state['response_session']
    assert not app.exception
    assert session.weather_day == day and session.feet_per_cell == 150
    assert all(session.scenario[k] == v for k,v in exact.items())
    app.slider(key='response_speed').set_value(11.5)
    next(b for b in app.button if b.label == 'Apply & reset').click().run()
    assert not app.exception
    assert session.weather_day is None and app.selectbox(key='response_weather_day').value is None
    assert session.scenario['wind_speed'] == 11.5
    assert session.scenario['wind_direction_deg'] == exact['wind_direction_deg']
