"""User workflows through the real Streamlit script and session state."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'src/fireguard/ui/streamlit_app.py'


def test_response_step_reset_forecast_and_closures():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert '6/6' in at.button(key='asset_A').label
    first = at.session_state['response_prediction'][1]
    at.button(key='asset_E').click().run()
    assert not at.exception
    assert at.session_state['response_prediction'][1] is first
    assert at.session_state['response_selected_asset'] == 'E'
    at.multiselect(key='response_closures').set_value(['East access']).run()
    assert not at.exception
    at.button(key='response_step').click().run()
    assert not at.exception
    assert at.session_state['response_session'].sim.step_index == 1
    assert at.session_state['response_prediction'][1] is not first
    at.button(key='response_reset').click().run()
    assert not at.exception
    assert at.session_state['response_session'].sim.step_index == 0
    at.segmented_control(key='response_horizon').set_value(8).run()
    assert at.session_state['response_prediction'][1].horizon == 8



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


def test_strategy_form_and_scenario_preset_are_synchronized():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.number_input(key='response_budget').set_value(4)
    next(b for b in at.button if b.label == 'Apply & reset').click().run()
    at.segmented_control(key='response_strategy').set_value('Random firebreaks').run()
    assert not at.exception
    session = at.session_state['response_session']
    assert session.strategy == 'random' and len(session.barriers) == 4
    at.button(key='response_step').click().run()
    at.button(key='response_reset').click().run()
    assert session.sim.step_index == 0 and len(session.barriers) == 4
    at.selectbox(key='incident_scenario').select('Wind toward ocean').run()
    assert not at.exception
    assert session.strategy == 'random'  # Settings are staged until explicitly applied.
    next(b for b in at.button if b.label == 'Apply & reset').click().run()
    assert session.strategy == 'none' and not session.barriers
    assert at.segmented_control(key='response_strategy').value == 'No firebreaks'
    assert at.selectbox(key='response_wind').value == 'West ←'
