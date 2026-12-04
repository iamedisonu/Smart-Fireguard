"""Observable fire motion and real routing decisions, without invented mph."""
import copy

import numpy as np
import pytest

from fireguard.ca.grid import CellState
from fireguard.response.planning import ResponseSession
from fireguard.response.roads import route_splits, road_graph


def test_splits_follow_shared_routes_and_real_branch_nodes():
    a,b,c,d,e = (0,0),(1,0),(2,0),(1,1),(0,1)
    splits = route_splits({'T1':[a,b,c],'T2':[a,b,d],'T3':[a,e]})
    by_point = {split.point:split.groups for split in splits}
    assert by_point[a] == (('T1','T2'),('T3',))
    assert by_point[b] == (('T1',),('T2',))
    assert c not in by_point and d not in by_point


def test_separate_crews_do_not_get_a_fake_common_split():
    assert not route_splits({'T1':[(0,0),(1,0)],'T2':[(0,1),(1,0)]})
    assert not route_splits({'T1':[(0,0)],'T2':[(0,0)]})


def test_default_fleet_has_a_calculated_split_on_the_road_network():
    s = ResponseSession(fleet_size=3)
    s.start_response()
    splits = s.split_plan()
    assert all(c.path and len(c.path) > 1 for c in s.crews)
    graph = road_graph(s.mapped_roads())
    assert all(split.point in graph for split in splits)
    assert all(len(split.groups)>1 for split in splits)
    assert all(name in {c.id for c in s.crews} for split in splits for group in split.groups for name in group)


def test_route_refresh_reacts_for_every_truck_without_moving_or_spraying():
    s = ResponseSession(fleet_size=3)
    s.start_response()
    s.closures = {r.name for r in s.mapped_roads()}
    s.active = 1
    before = [(c.position,c.water) for c in s.crews]
    grid = s.sim.grid.copy()
    rng = copy.deepcopy(s.sim.rng.bit_generator.state)
    s.refresh_routes(s.get_forecast())
    assert s.active == 1
    assert [(c.position,c.water) for c in s.crews] == before
    assert all(c.status=='Blocked' and c.path is None for c in s.crews)
    assert not s.split_plan()
    np.testing.assert_array_equal(s.sim.grid,grid)
    assert s.sim.rng.bit_generator.state == rng


def test_front_advance_is_measured_in_feet_per_update_and_does_not_retreat():
    s = ResponseSession()
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[15,15] = CellState.BURNING
    s.sim.moisture_map.fill(0)
    s.sim.params.p_h = 1
    s.sim.params.wind_speed = 6
    s.sim.params.wind_direction_deg = 0
    s.reset_crew()
    s.advance()
    assert s.fire_advance_ft == pytest.approx(100)
    assert s.fire_growth_acres > 0
    s.sim.grid[s.sim.grid==CellState.BURNING] = CellState.FUEL
    s.advance()
    assert s.fire_advance_ft == 0 and s.fire_growth_acres == 0
    s.restart()
    assert s.fire_advance_ft is None and s.fire_growth_acres is None


def test_wind_display_converts_the_input_not_the_fire_clock():
    s = ResponseSession()
    s.sim.params.wind_speed = 10
    assert s.wind_mph == pytest.approx(22.369362920544)
    assert s.motion_tick == 0 and s.fire_advance_ft is None
