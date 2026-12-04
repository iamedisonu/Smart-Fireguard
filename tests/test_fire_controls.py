"""Visible conditions control the actual CA without hidden firebreaks."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from fireguard.ca.grid import CellState
from fireguard.response.map_view import incident_svg
from fireguard.response.planning import ResponseSession

APP = Path(__file__).resolve().parents[1] / 'src/fireguard/ui/streamlit_app.py'


def test_zero_budget_never_runs_ga_or_adds_firebreaks(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No firebreak optimization in the response dashboard')
    monkeypatch.setattr('fireguard.response.planning.evolve',forbidden)
    s = ResponseSession(fleet_size=3,budget=0)
    for strategy in ('random','ga'):
        s.apply_strategy(strategy,0)
        assert not s.barriers and not np.any(s.sim.grid == CellState.BARRIER)
        assert s.route_algorithm == ('astar' if strategy == 'ga' else 'random')
        svg = incident_svg(s,s.get_forecast(horizon=1,samples=1),selected='A',route=None)
        assert '>Firebreak<' not in svg and 'Firebreak barrier' not in svg
        s.place_fire((16,16))
        assert not s.barriers


def test_conditions_change_real_parameters_and_preserve_stations_and_strategy():
    app = AppTest.from_file(str(APP),default_timeout=60).run()
    assert not app.exception
    assert app.number_input(key='response_spread').min == 1
    s = app.session_state['response_session']
    s.place_crew_start(1,(34,6))
    stations = [c.station for c in s.crews]
    app.segmented_control(key='response_strategy').set_value('GA firebreaks').run()
    assert not app.exception and s.route_algorithm == 'astar'
    before = s.get_forecast(horizon=10,samples=3).probability.copy()
    app.selectbox(key='response_wind_direction').select('West ←').run()
    assert not app.exception
    assert s.sim.params.wind_direction_deg == 180
    assert not np.array_equal(before,s.get_forecast(horizon=10,samples=3).probability)
    app.number_input(key='response_wind_mph').set_value(20.0).run()
    assert not app.exception and s.wind_mph == pytest.approx(20)
    app.number_input(key='response_moisture').set_value(70).run()
    assert not app.exception and s.sim.params.moisture == pytest.approx(.7)
    app.number_input(key='response_spread').set_value(25).run()
    assert not app.exception and s.sim.params.p_h == pytest.approx(.25)
    assert [c.station for c in s.crews] == stations
    assert s.strategy == 'ga' and s.route_algorithm == 'astar'
    assert s.motion_tick == 0 and not s.running and not s.barriers
    assert all(c.distance_ft == 0 for c in s.crews)
    assert not any(b.label == 'Data' for b in app.button)
    app.button(key='response_play').click().run()
    assert not app.exception and s.running and s.auto_dispatch
    assert app.selectbox(key='response_wind_direction').disabled
    assert all(widget.disabled for widget in app.number_input)
