"""Independent routing and motion invariants for the submission."""
import copy
import math

import numpy as np
import pytest

from fireguard.ca.grid import CellState
from fireguard.response.planning import ResponseSession, forecast
from fireguard.response.roads import Road,find_route,route_cost,route_edges,route_length,search_roads,edge_cells


def test_astar_matches_dijkstra_and_uses_a_connected_shortcut():
    session=ResponseSession()
    roads=session.mapped_roads()
    start,goal=(22,28),(34,16)
    for metric in ('distance','travel'):
        a=search_roads(roads,start,set(),set(),goal=goal,algorithm='astar',metric=metric)
        d=search_roads(roads,start,set(),set(),goal=goal,algorithm='dijkstra',metric=metric)
        assert a.costs[goal]==pytest.approx(d.costs[goal])
        assert a.expanded<d.expanded
        assert 'Forest loop' in {e.road for e in route_edges(roads,a.path_to(goal))}
        without=find_route(roads,start,goal,set(),{'Forest loop'},metric=metric)
        assert route_cost(roads,without,metric=metric)>a.costs[goal]


def test_fastest_and_shortest_are_different_cost_objectives():
    roads=(Road('Narrow',((0,0),(1,0),(2,0)),.25),
           Road('Main',((0,0),(1,1),(2,0)),1.0))
    shortest=find_route(roads,(0,0),(2,0),set(),set(),metric='distance')
    fastest=find_route(roads,(0,0),(2,0),set(),set(),metric='travel')
    assert route_length(shortest)<route_length(fastest)
    assert route_cost(roads,fastest)<route_cost(roads,shortest)


def test_search_cannot_reuse_cached_edges_after_a_closure_or_hazard():
    s=ResponseSession();roads=s.mapped_roads()
    direct=find_route(roads,(44,28),(34,28),set(),set())
    assert direct
    assert find_route(roads,(44,28),(34,28),set(),{'South road','East access','Staging shortcut'}) is None
    assert find_route(roads,(44,28),(34,28),{(44,28)},set()) is None


def quiet_session():
    s=ResponseSession();s.reset(moisture=1)
    s.route_algorithm="astar"
    return s


def test_vehicle_speed_changes_transport_not_fire_clock():
    fast=quiet_session();slow=quiet_session()
    slow.vehicle_feet_per_step=400
    for s in (slow,fast):
        s.send_crew((34,28),'Water works',forecast(s.sim,horizon=1,samples=1))
        s.advance()
    assert route_length(fast.crew_path)<route_length(slow.crew_path)
    assert fast.sim.step_index==slow.sim.step_index==1
    assert fast.motion_tick==slow.motion_tick==1
    assert 700<route_length(fast.crew_travelled)*fast.feet_per_cell<=800


def test_slow_vehicle_keeps_progress_on_access_roads_at_large_scale():
    s=quiet_session()
    s.move_asset('E',(33,28))
    s.reset(moisture=1)
    s.route_algorithm='astar'
    s.feet_per_cell=1000
    s.vehicle_feet_per_step=400
    s.send_crew((33,28),'Water works',s.get_forecast(horizon=1,samples=1))
    s.advance(100)
    assert s.crew_position==(33,28) and s.crew_status=='Arrived'


def test_ui_refresh_does_not_move_spray_or_resume_paused_simulation():
    s=ResponseSession();pred=s.get_forecast(horizon=1,samples=1)
    target=s.fire_approach_target(pred)
    s.send_crew(*target,pred)
    s.running=False
    before=(s.crew_position,s.extinguished,set(s.watered_cells),s.revision)
    grid=s.sim.grid.copy();rng=copy.deepcopy(s.sim.rng.bit_generator.state)
    for _ in range(10):s.update_crew(pred)
    assert (s.crew_position,s.extinguished,s.watered_cells,s.revision)==before
    np.testing.assert_array_equal(s.sim.grid,grid)
    assert s.sim.rng.bit_generator.state==rng and not s.running


def test_fire_call_stops_instead_of_stitching_a_broken_route():
    s=ResponseSession();pred=s.get_forecast(horizon=1,samples=1)
    s.send_crew(*s.fire_approach_target(pred),pred)
    position=s.crew_position
    s.closures={'South road','East access','Staging shortcut'}
    s.update_crew(pred)
    assert s.crew_position==position and s.crew_path is None and s.crew_status=='Blocked'


def test_batch_and_individual_steps_match_with_a_dispatched_vehicle():
    a=quiet_session();b=quiet_session()
    for s in (a,b):s.send_crew((34,28),'Water works',s.get_forecast(horizon=1,samples=1))
    a.advance(3)
    for _ in range(3):b.advance()
    assert a.crew_position==b.crew_position
    assert a.crew_status==b.crew_status
    np.testing.assert_array_equal(a.sim.grid,b.sim.grid)


def test_random_route_is_connected_and_astar_is_no_longer():
    s=quiet_session()
    s.route_algorithm='random'
    pred=forecast(s.sim,horizon=1,samples=1)
    baseline=s.route((22,16),pred)
    s.strategy='ga'
    s.route_algorithm='astar'
    shortest=s.route((22,16),pred)
    assert baseline and shortest
    assert route_length(shortest)<=route_length(baseline)
    assert s.navigation_roads()==ResponseSession().navigation_roads()


def test_reassignment_keeps_the_arrival_path_for_animation():
    s=quiet_session()
    s.motion_tick=1
    s.crew_step=1
    s.crew_travelled=[(44,28),(43.8,28.0648)]
    traveled=list(s.crew_travelled)
    s.send_crew((34,28),'Water works',forecast(s.sim,horizon=1,samples=1))
    assert s.crew_travelled==traveled


def test_random_route_does_not_call_shortest_path_search(monkeypatch):
    import fireguard.response.roads as roads
    def forbidden(*args,**kwargs):
        raise AssertionError('Random must not use shortest-path search')
    monkeypatch.setattr(roads,'search_roads',forbidden)
    network=(roads.Road('Upper',((0,0),(0,2),(2,2),(2,0))),
             roads.Road('Lower',((0,0),(1,0),(2,0))))
    path=roads.find_route(network,(0,0),(2,0),set(),set(),algorithm='random')
    assert path[0]==(0,0) and path[-1]==(2,0) and len(path)==len(set(path))
    roads.route_edges(network,path)
    assert roads.find_route(network,(0,0),(2,0),set(),{'Upper','Lower'},algorithm='random') is None


def test_random_route_never_tours_farther_away_from_the_fire():
    from fireguard.response.roads import Road,find_route
    roads=(Road('Toward fire',((0,0),(2,0),(4,0))),
           Road('Away from fire',((0,0),(-8,0),(-8,4),(4,4),(4,0))))
    path=find_route(roads,(0,0),(4,0),set(),set(),algorithm='random')
    assert path == [(0,0),(2,0),(4,0)]


def test_moving_crew_retargets_when_fire_leaves_its_destination(monkeypatch):
    s=quiet_session()
    s.crew_position=(44,6)
    s.crew_target=(44,28)
    s.crew_destination='Active fire'
    s.crew_status='Moving'
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[6,32]=CellState.BURNING
    pred=forecast(s.sim,horizon=1,samples=1)
    s.motion_tick=1
    monkeypatch.setattr(s,'plan_mission',lambda *a,**k:((34,6),'Active fire','Follow the live fire'))
    s.update_crew(pred)
    assert s.crew_target==(34,6)
    assert s.crew_position[0]<44 and s.crew_position[1]<10


def test_random_never_falls_back_to_an_away_from_fire_tour():
    roads=(Road('Backward only',((0,0),(-10,0),(-10,10),(4,10),(4,0))),)
    assert find_route(roads,(0,0),(4,0),set(),set(),algorithm='random') is None
    assert find_route(roads,(0,0),(4,0),set(),set(),algorithm='astar')


def test_vehicle_remembers_heading_when_tick_geometry_is_cleared():
    s=quiet_session()
    s.send_crew((34,28),'Water works',s.get_forecast(horizon=1,samples=1))
    s.advance()
    heading=s.crew.heading
    assert math.hypot(*heading)>0
    s.crew_travelled=[]
    assert s.crew.heading==heading


def test_numbered_building_does_not_block_a_road():
    s=quiet_session()
    goal=s.assets[0].cell
    prediction=s.get_forecast(horizon=1,samples=1)
    for algorithm in ('random','astar'):
        s.route_algorithm=algorithm
        route=s.route(goal,prediction,approach_fire=True)
        assert route and route[-1]==goal


def test_individual_truck_starts_and_mileage_reset_independently_of_layout():
    s=ResponseSession(fleet_size=3)
    initial=[c.station for c in s.crews]
    s.place_crew_start(1,(34,6))
    assert s.crews[0].station==initial[0] and s.crews[2].station==initial[2]
    assert s.crews[1].station==(34,6)
    s.restart()
    assert s.crews[1].station==(34,6)
    s.route_algorithm='astar'
    pred=forecast(s.sim,horizon=1,samples=1)
    s.send_crew((34,28),'Water works',pred)
    s.advance()
    assert s.crews[0].distance_ft == pytest.approx(route_length(s.crews[0].travelled)*s.feet_per_cell)
    assert s.crews[0].distance_ft>0 and s.crews[1].distance_ft==0
    distance=s.crews[0].distance_ft
    s.refresh_routes(pred)
    assert s.crews[0].distance_ft==distance
    s.restart()
    assert all(c.distance_ft==0 for c in s.crews)
