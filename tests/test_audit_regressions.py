"""Asset-state and model-priority regressions retained after UI consolidation."""
import pytest

from fireguard.ui.session import UISession
from fireguard.ca.grid import CellState


@pytest.mark.parametrize('entrypoint', ['deploy_for_mode', 'run_mode_once'])
def test_lab_ga_receives_home_priorities(monkeypatch, entrypoint):
    import fireguard.ui.session as module
    original = module.evolve
    session = UISession(scenario_id='ca_calm_small', ga_pop_size=2, ga_generations=1,
                        teach_enabled=False)
    session.set_mode('ga')
    captured = []

    def check(*args, **kwargs):
        captured.append(kwargs.get('priority_cells'))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, 'evolve', check)
    if entrypoint == 'deploy_for_mode':
        session.deploy_for_mode()
    else:
        session.run_mode_once('ga')
    assert captured == [session.priority_cells]


@pytest.mark.parametrize('state,label', [(CellState.BURNED, 'Destroyed'), (CellState.BURNING, 'Burning')])
def test_map_shows_burning_and_lost_home_status(state, label):
    import xml.etree.ElementTree as ET
    from fireguard.response.planning import ResponseSession, forecast
    from fireguard.response.map_view import incident_svg

    response = ResponseSession()
    asset = response.assets[0]
    x, y = asset.cell
    response.sim.grid[y, x] = state
    prediction = forecast(response.sim, horizon=1, samples=1)
    root = ET.fromstring(incident_svg(response, prediction, selected=asset.id, route=None))
    assert any(label in (node.text or '') for node in root.iter('{http://www.w3.org/2000/svg}text'))
