"""Truthful model labels and a compact, single-screen default view."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from fireguard.response.planning import ResponseSession

APP = Path(__file__).resolve().parents[1] / 'src/fireguard/ui/streamlit_app.py'


def test_default_view_is_map_and_assets_without_guide_or_confidence_claims():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert not app.sidebar.selectbox and not app.sidebar.slider
    assert not app.dataframe
    text = ' '.join(str(e.value) for e in list(app.markdown) + list(app.caption))
    assert 'First to assess' not in text
    assert '100%' not in text
    assert 'Estimated value' not in text
    assert not app.info and not app.warning
    assert any(b.key == 'asset_A' for b in app.button)
    assert any(b.label == 'Settings' for b in app.button) or app.get('popover')


def test_playback_does_not_advance_on_every_interaction():
    session = ResponseSession()
    session.toggle_playback()
    started = session.last_tick_at
    assert not session.tick_due(now=started + 0.2)
    assert session.sim.step_index == 0
    assert session.tick_due(now=started + 1.1)
    assert session.sim.step_index == 1
    assert not session.tick_due(now=started + 1.2)


def test_transient_empty_condition_selection_keeps_applied_model(monkeypatch):
    from fireguard.ui import response_app
    session = ResponseSession()
    name = session.scenario_name
    state = {'response_session':session,'incident_scenario':None}
    monkeypatch.setattr(response_app.st,'session_state',state)
    response_app._change_scenario()
    assert session.scenario_name == name
    assert state['incident_scenario'] == name


def test_comparison_reports_fuel_fraction_not_total_map_area():
    from fireguard.ca.spread import simulation_from_scenario
    from fireguard.ga.evolve import GAConfig
    session = ResponseSession()
    session.scenario['fuel_fraction'] = 0.25
    session.reset(moisture=1.0)
    session.budget = 0
    reference = simulation_from_scenario(session.scenario)
    reference.run_until_extinguished()
    rows = session.compare_strategies(ga_config=GAConfig(pop_size=2,generations=1,steps=1))
    ignited = reference.counts()['burned'] + reference.counts()['burning']
    fuel_fraction = round(100*ignited/reference.initial_fuel,1)
    whole_map_fraction = round(100*ignited/reference.grid.size,1)
    assert fuel_fraction != whole_map_fraction
    assert rows[0]['Fuel ignited (%)'] == fuel_fraction
    assert 'Land burned (%)' not in rows[0]
