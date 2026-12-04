"""Water effects must have a real, stationary source and a paid-for pulse."""
import xml.etree.ElementTree as ET

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.response.map_view import incident_svg
from fireguard.response.planning import Forecast, ResponseSession


def watered_session():
    s = ResponseSession(fleet_size=3)
    s.sim.grid[:,5:] = CellState.FUEL
    s.running = True
    s.active = 1
    s.crew_position, s.crew_status = (16,16), 'Watering'
    s.sim.grid[16,17] = CellState.BURNING
    assert s.apply_watering() == 1
    s.active = 0
    return s


def rendered(s):
    pred = Forecast(np.zeros(s.sim.grid.shape),np.full(s.sim.grid.shape,np.nan),16,6)
    return ET.fromstring(incident_svg(s,pred,selected='A',route=None))


def sprays(root):
    return [node for node in root.iter() if 'data-active-spray' in node.attrib]


def test_water_stream_belongs_to_the_truck_that_actually_sprayed():
    s = watered_session()
    root = rendered(s)
    stream, = sprays(root)
    parents = {child:parent for parent in root.iter() for child in parent}
    vehicle = parents[stream]
    assert stream.attrib['data-active-spray'] == vehicle.attrib['data-vehicle'] == 'Truck 2'
    assert stream.attrib['data-origin-x'] == vehicle.attrib['data-cx']
    assert stream.attrib['data-origin-y'] == vehicle.attrib['data-cy']
    target = (int(stream.attrib['data-target-x']),int(stream.attrib['data-target-y']))
    assert target in s.watered_cells


def test_watered_history_remains_but_moving_crew_cannot_leave_an_active_stream():
    s = watered_session()
    s.crews[1].position = (22,16)
    s.crews[1].status = 'Moving'
    root = rendered(s)
    assert not sprays(root)
    assert any('data-wet-history' in n.attrib for n in root.iter())


def test_pause_empty_tank_and_stale_status_cannot_emit_water():
    s = watered_session()
    s.running = False
    assert not sprays(rendered(s))
    s.running = True
    s.crews[1].water = 0
    assert not sprays(rendered(s))
    s.crews[1].water = s.tank_capacity
    s.crews[1].spray_tick = -1
    assert not sprays(rendered(s))  # Watering status alone is insufficient.


def test_all_truck_positions_are_independent_of_the_active_model_cursor():
    s = watered_session()
    s.active = 2
    root = rendered(s)
    nodes = {n.attrib['data-vehicle']:n for n in root.iter() if 'data-vehicle' in n.attrib}
    for crew in s.crews:
        node = nodes[crew.id]
        assert float(node.attrib['data-cx']) == (crew.position[0]+.5)*20
        assert float(node.attrib['data-cy']) == (crew.position[1]+.5)*16


def test_repeated_wetting_of_unchanged_ground_does_not_drain_the_tank():
    s = ResponseSession()
    s.sim.moisture_map = s.sim.moisture_map.astype(np.float32)
    s.crew_position, s.crew_status = (16,16), 'Arrived'
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[16,16] = CellState.BURNING
    s.apply_watering()
    assert s.watered_cells == {(16,16)}
    remaining = s.water
    for _ in range(10):
        s.apply_watering()
    assert s.water == remaining


def test_moving_truck_cannot_apply_water_and_reset_removes_all_effects():
    s = watered_session()
    s.active = 1
    s.crew_status = 'Moving'
    remaining = s.water
    assert not s.apply_watering()
    assert s.apply_watering() == 0 and s.water == remaining
    s.reset()
    assert not s.watered_cells
    assert all(c.spray_origin is None and c.spray_tick==-1 and not c.fresh_wet_cells for c in s.crews)
