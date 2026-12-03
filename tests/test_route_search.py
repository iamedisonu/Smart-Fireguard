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
    assert find_route(roads,(44,28),(34,28),set(),{'South road','East access'}) is None
    assert find_route(roads,(44,28),(34,28),{(44,28)},set()) is None


def quiet_session():
    s=ResponseSession();s.reset(moisture=1)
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
    s.feet_per_cell=1000
    s.vehicle_feet_per_step=400
    s.send_crew((33,28),'Water works',s.get_forecast(horizon=1,samples=1))
    s.advance(100)
    # Arriving at a building pre-wets it, so the arrived crew reports Watered.
    assert s.crew_position==(33,28) and s.crew_status=='Watered'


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
    s.closures={'South road','East access'}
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
