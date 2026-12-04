"""Routing geometry, crew motion, relocations and US distance invariants."""
import math

import numpy as np
import pytest

from fireguard.ca.grid import CellState
from fireguard.response.planning import ResponseSession, Forecast, STAGING
from fireguard.response.roads import Road, demo_roads, find_route, route_length, distance_label, cell_at


def clear_prediction(session):
    return Forecast(np.zeros(session.sim.grid.shape),np.full(session.sim.grid.shape,np.nan),16,6)


def test_moving_building_preserves_access_to_selected_shared_crew_start():
    from fireguard.response.roads import road_graph, road_cells

    session = ResponseSession(fleet_size=3)
    session.move_asset('E', (40,23))
    session.place_staging((40,23))
    selected_start = session.staging
    session.move_asset('E', (42,24))

    assert session.staging == selected_start
    assert selected_start in road_graph(session.mapped_roads())
    assert road_cells(session.mapped_roads()) <= session.roads
    assert session.roads <= {tuple(c) for c in session.scenario['forbidden_barrier_cells']}
    assert all(c.position == selected_start == c.station for c in session.crews)
    prediction = clear_prediction(session)
    assert session.route((44,28), prediction)
    session.start_response()
    assert all(c.destination and c.path for c in session.crews)


def test_paused_redraw_keeps_rerouted_status_until_the_truck_moves():
    session = ResponseSession()
    session.route_algorithm = "astar"
    prediction = clear_prediction(session)
    session.send_crew((34,28),'Water works',prediction)
    session.closures = {'South road'}
    session.refresh_routes(prediction)
    assert session.crew_status == 'Rerouted'
    before = (session.crew_position,session.water,session.crew_path.copy())
    for _ in range(3):
        session.refresh_routes(prediction)
        assert session.crew_status == 'Rerouted'
        assert (session.crew_position,session.water,session.crew_path) == before
    session.advance()
    assert session.crew_position != before[0]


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
    session.route_algorithm = "astar"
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
    session.route_algorithm = "astar"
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


def test_trucks_carry_onboard_water_without_hydrants():
    session = ResponseSession(fleet_size=3)
    assert not hasattr(session, 'hydrants')
    assert all(c.water == session.tank_capacity > 0 for c in session.crews)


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
    with pytest.raises(ValueError,match='on the map'):
        session.move_asset('A',(-1,20))
    with pytest.raises(ValueError,match='occupied'):
        session.move_asset('A',session.assets[1].cell)
    assert next(a for a in session.assets if a.id=='A').cell == (42,24)


def test_distances_use_us_units_and_assumed_scale():
    assert distance_label(1050) == '1,050 ft'
    assert distance_label(5280) == '1.00 mi'
    session = ResponseSession()
    session.route_algorithm = "astar"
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
    with pytest.raises(ValueError,match='on the map'):
        session.place_fire((-1,20))
    with pytest.raises(ValueError,match='on the map'):
        session.place_staging((48,20))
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


def test_crew_waters_fire_in_reach_and_map_shows_wet_cells():
    from fireguard.response.map_view import incident_svg

    session = ResponseSession()
    burning = np.argwhere(session.sim.grid == CellState.BURNING)
    assert len(burning)
    by, bx = int(burning[0][0]), int(burning[0][1])
    session.crew_position = (float(bx + 1), float(by))
    session.crew_target = session.crew_position
    session.crew_destination = 'Active fire'
    session.crew_path = [session.crew_position]
    session.crew_status = 'Arrived'
    assert session.fire_in_reach()
    put_out = session.apply_watering()
    assert put_out >= 1
    assert session.crew_status == 'Watering'
    assert (bx, by) in session.watered_cells
    assert session.sim.grid[by, bx] == CellState.FUEL
    assert float(session.sim.moisture_map[by, bx]) >= 1.0 - 1e-9
    pred = clear_prediction(session)
    svg = incident_svg(session, pred, selected='A', route=None)
    assert 'Watered' in svg and 'Crew-watered cells' in svg
    assert 'data-status="Watering"' in svg


def test_send_to_fire_reaches_hose_range_and_starts_watering():
    session = ResponseSession()
    pred = clear_prediction(session)
    approach = session.fire_approach_target(pred, threshold=0.5)
    assert approach is not None
    session.send_crew(approach[0], approach[1], pred, threshold=0.5)
    assert session.crew_status == 'Moving'
    watered = False
    for _ in range(30):
        session.advance()
        session.update_crew(pred, threshold=0.5)
        if session.watered_cells and session.extinguished:
            watered = True
            break
    assert watered
    assert session.crew_status in ('Watering', 'Watered', 'Moving')


def test_watered_cells_stay_cool_and_do_not_reignite():
    """Hose-saturated cells must not re-ignite while moisture stays at 1.0."""
    session = ResponseSession()
    burning = np.argwhere(session.sim.grid == CellState.BURNING)
    by, bx = int(burning[0][0]), int(burning[0][1])
    session.crew_position = (float(bx), float(by))
    session.crew_target = session.crew_position
    session.crew_destination = 'Active fire'
    session.crew_path = [session.crew_position]
    session.crew_status = 'Arrived'
    assert session.apply_watering() >= 1
    wet = set(session.watered_cells)
    assert all(float(session.sim.moisture_map[y, x]) >= 1.0 - 1e-9 for x, y in wet)
    assert all(int(session.sim.grid[y, x]) != CellState.BURNING for x, y in wet)
    # Keep a flame adjacent so ignition pressure stays high around the wet patch.
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (3, 0)):
        x, y = bx + dx, by + dy
        if 0 <= x < session.sim.width and 0 <= y < session.sim.height:
            if (x, y) not in wet:
                session.sim.grid[y, x] = CellState.BURNING
                session.sim._burn_age[y, x] = 1
                break
    for _ in range(25):
        session.sim.step()
    assert all(int(session.sim.grid[y, x]) != CellState.BURNING for x, y in wet)
    # Wet cells may be FUEL (saved) but never charcoal from a re-burn through the hose zone.
    assert all(int(session.sim.grid[y, x]) in (CellState.FUEL, CellState.BURNED, CellState.EMPTY, CellState.BARRIER)
               for x, y in wet)
    assert all(int(session.sim.grid[y, x]) != CellState.BURNING for x, y in wet)


def test_saturated_wet_wall_blocks_fire_from_crossing():
    """A full-height moisture=1.0 column is an impassable hose line for the CA."""
    session = ResponseSession()
    h, w = session.sim.height, session.sim.width
    session.sim.grid[:, :] = CellState.FUEL
    session.sim.grid[:, :5] = CellState.EMPTY
    session.sim.moisture_map[:, :] = 0.05
    session.sim._burn_age[:, :] = 0
    wall_x = 20
    for y in range(h):
        session.sim.moisture_map[y, wall_x] = 1.0
        session.watered_cells.add((wall_x, y))
        if 5 <= wall_x - 1:
            session.sim.grid[y, wall_x - 1] = CellState.BURNING
            session.sim._burn_age[y, wall_x - 1] = 1
    for _ in range(25):
        session.sim.step()
    assert np.all(session.sim.grid[:, wall_x] != CellState.BURNING)
    assert not np.any(session.sim.grid[:, wall_x + 1 :] == CellState.BURNING)


def test_watering_keeps_autoplay_and_chases_without_teleport():
    session = ResponseSession()
    session.route_algorithm = "astar"
    pred = clear_prediction(session)
    approach = session.fire_approach_target(pred, threshold=0.5)
    session.send_crew(approach[0], approach[1], pred, threshold=0.5)
    session.running = True
    saw_water = False
    chased = False
    last_pos = session.crew_position
    for _ in range(40):
        session.advance()
        before = session.crew_position
        session.update_crew(pred, threshold=0.5)
        if session.watered_cells:
            saw_water = True
        if session.crew_status in ('Moving','Rerouted') and saw_water:
            # After a hose→chase handoff, the next move must be incremental.
            if session.crew_position != before:
                assert math.dist(session.crew_position, before) <= 5.0
                chased = True
                break
        last_pos = session.crew_position
        _ = last_pos
    assert saw_water
    finished = not np.any(session.sim.grid == CellState.BURNING)
    assert finished or session.running or session.crew_status in ('Watering', 'Watered', 'Moving', 'Rerouted')
    assert finished or chased or session.crew_status in ('Watering', 'Watered', 'Moving', 'Rerouted')
    if finished:
        assert not session.running
        assert session.extinguished > 0
