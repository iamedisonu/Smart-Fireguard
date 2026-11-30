"""Routing geometry, crew motion, relocations and US distance invariants."""
import math

import numpy as np
import pytest

from fireguard.ca.grid import CellState
from fireguard.response.planning import ResponseSession, Forecast, STAGING
from fireguard.response.roads import Road, demo_roads, find_route, route_length, distance_label, cell_at


def clear_prediction(session):
    return Forecast(np.zeros(session.sim.grid.shape),np.full(session.sim.grid.shape,np.nan),16,6)


def test_weighted_route_uses_distance_not_sample_count_and_closures_remove_edges():
    roads = (Road('Direct',((0,0),(1,0),(2,0))),
             Road('Detour',((0,0),(1,3),(2,0))))
    route = find_route(roads,(0,0),(2,0),set(),set())
    assert route_length(route) == 2
    detour = find_route(roads,(0,0),(2,0),set(),{'Direct'})
    assert route_length(detour) == pytest.approx(2*math.sqrt(10))
    assert find_route(roads,(0,0),(2,0),{(1,0)},set()) == detour
    assert find_route(roads,(0,0),(2,0),set(),{'Direct','Detour'}) is None


def test_curved_roads_and_alternate_routes_share_actual_geometry():
    session = ResponseSession()
    pred = clear_prediction(session)
    direct = session.route((34,28),pred)
    assert direct
    assert route_length(direct) > 10  # bends add length beyond a straight line
    session.closures = {'South road'}
    detour = session.route((34,28),pred)
    assert detour and route_length(detour)>route_length(direct)
    assert direct[0] == detour[0] == STAGING
    edges = {frozenset((a,b)) for road in demo_roads() for a,b in zip(road.points,road.points[1:])}
    assert all(frozenset((a,b)) in edges for a,b in zip(detour,detour[1:]))


def test_crew_moves_only_on_tick_and_reroutes_without_teleporting():
    session = ResponseSession()
    pred = clear_prediction(session)
    session.send_crew((34,28),'Water works',pred)
    original = session.crew_path
    session.update_crew(pred)
    assert session.crew_position == STAGING
    session.closures = {'South road'}
    session.update_crew(pred)
    assert session.crew_status == 'Rerouted'
    assert session.crew_position == STAGING and session.crew_path != original
    session.advance()
    session.update_crew(pred)
    assert session.crew_position != STAGING
    assert route_length(session.crew_path)>0
    location = session.crew_position
    session.update_crew(pred)
    assert session.crew_position == location
    x,y = cell_at(location)
    pred.probability[y,x] = 1
    session.update_crew(pred)
    assert session.crew_status == 'Blocked' and session.crew_path is None
    assert session.crew_position == location


def test_hydrants_are_connected_and_supply_is_never_claimed_verified():
    session = ResponseSession()
    session.sim.grid[session.sim.grid == CellState.BURNING] = CellState.EMPTY
    pred = clear_prediction(session)
    assert len(session.hydrants) == 6
    for hydrant in session.hydrants:
        assert session.route(hydrant.cell,pred)
        assert 'Unverified' in hydrant.supply


def test_moving_building_rebuilds_fuel_priorities_roads_forecast_and_resets_crew():
    session = ResponseSession()
    session.advance()
    revision = session.revision
    session.move_asset('A',(42,24))
    asset = next(a for a in session.assets if a.id=='A')
    assert asset.cell == (42,24)
    assert session.sim.step_index == 0 and session.revision>revision
    assert [42,24] in session.scenario['fuel_cells']
    assert [42,24] in session.scenario['priority_cells']
    assert session.sim.grid[24,42] == CellState.FUEL
    assert (42,24) in session.roads
    assert session.route(asset.cell,clear_prediction(session))
    assert session.crew_position == STAGING and session.crew_target is None
    session.set_scenario('Wind toward ocean')
    assert [42,24] in session.scenario['priority_cells']
    with pytest.raises(ValueError,match='land'):
        session.move_asset('A',(2,20))
    with pytest.raises(ValueError,match='occupied'):
        session.move_asset('A',session.assets[1].cell)
    assert next(a for a in session.assets if a.id=='A').cell == (42,24)


def test_distances_use_us_units_and_assumed_scale():
    assert distance_label(1050) == '1,050 ft'
    assert distance_label(5280) == '1.00 mi'
    session = ResponseSession()
    route = session.route((34,28),clear_prediction(session))
    feet = route_length(route)*session.feet_per_cell
    assert 1000<feet<1100


def test_fire_and_crew_origins_rebuild_the_scenario_and_survive_weather_changes():
    session = ResponseSession()
    old_grid = session.sim.grid.copy()
    session.place_fire((39,24))
    assert session.scenario['ignition_cells'] == [[39,24]]
    assert session.sim.grid[24,39] == CellState.BURNING
    assert not np.array_equal(old_grid,session.sim.grid)
    session.place_staging((11,10))
    assert session.staging != STAGING
    assert session.crew_position == session.staging
    assert session.staging in {p for r in session.mapped_roads() for p in r.points}
    route = session.route((10,28),clear_prediction(session))
    assert route and route[0] == session.staging and route[-1] == (10,28)
    origin = session.staging
    session.set_scenario('Calm conditions')
    assert session.scenario['ignition_cells'] == [[39,24]]
    assert session.staging == session.crew_position == origin
    with pytest.raises(ValueError,match='land'):
        session.place_fire((1,20))
    with pytest.raises(ValueError,match='land'):
        session.place_staging((1,20))
    session.place_fire(session.assets[0].cell)
    x,y = session.assets[0].cell
    assert session.sim.grid[y,x] == CellState.BURNING
    session.place_staging(session.assets[2].cell)
    assert session.crew_position == session.assets[2].cell


def test_diagonal_road_edges_cannot_skip_a_blocked_corner_cell():
    from fireguard.response.roads import edge_cells
    road = Road('Diagonal',((.4,.4),(.6,.6)))
    assert {(0,0),(1,0),(0,1),(1,1)} <= edge_cells(*road.points)
    assert find_route((road,),road.points[0],road.points[-1],{(1,0)},set()) is None
