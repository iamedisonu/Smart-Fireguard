"""AI dispatch, water supply and real FireCube weather."""
import math

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.data.firecube_weather import load_daily_weather, ranked_days, weather_to_ca
from fireguard.response.planning import ResponseSession, route_hazards
from fireguard.response.roads import search_roads


def _lost_value(auto: bool) -> float:
    # The dashboard's default fleet under Optimize (priority) dispatch.
    s = ResponseSession(fleet_size=3)
    s.strategy = 'ga'
    s.route_algorithm = 'astar'
    s.auto_dispatch = auto
    for _ in range(60):
        s.advance()
        if not np.any(s.sim.grid == CellState.BURNING) and s.crew_status not in ('Moving', 'Rerouted', 'Watering'):
            break
    return sum(a.value for a in s.assets
               if s.sim.grid[a.cell[1], a.cell[0]] in (CellState.BURNING, CellState.BURNED))


def test_real_weather_maps_wind_humidity_heat_and_rain():
    days = load_daily_weather()
    assert len(days) == 308
    assert ranked_days(days)[0]['date'] == '2021-08-02'  # largest real fire in the subset
    south = weather_to_ca({'wind_u_ms': 0, 'wind_v_ms': -4, 'humidity': .4, 'precipitation_mm': 0, 'temperature_c': 30})
    assert south['wind_speed'] == 4 and south['wind_direction_deg'] == 90  # v<0 blows south = grid +y
    east = weather_to_ca({'wind_u_ms': 3, 'wind_v_ms': 0, 'humidity': .4, 'precipitation_mm': 0, 'temperature_c': 30})
    assert east['wind_direction_deg'] == 0
    dry = weather_to_ca({'wind_u_ms': 0, 'wind_v_ms': 0, 'humidity': .35, 'precipitation_mm': 0, 'temperature_c': 33})
    wet = weather_to_ca({'wind_u_ms': 0, 'wind_v_ms': 0, 'humidity': .8, 'precipitation_mm': 5, 'temperature_c': 20})
    assert dry['moisture'] < wet['moisture'] <= .45 and dry['p_h'] > wet['p_h']
    s = ResponseSession()
    s.apply_weather_day(days[0])
    assert s.scenario_name == f"FireCube {days[0]['date']}"
    assert s.sim.params.wind_speed == weather_to_ca(days[0])['wind_speed']


def test_spraying_uses_water_and_an_empty_tank_puts_nothing_out():
    s = ResponseSession()
    s.sim.grid[14, 16] = CellState.BURNING
    s.crew_position, s.crew_status = (16, 16), 'Watering'
    before = s.water
    assert s.apply_watering() >= 1 and s.water == before - 1
    s.sim.grid[14, 16] = CellState.BURNING
    s.water = 0
    assert s.apply_watering() == 0 and s.crew_status == 'Out of water'
    assert s.sim.grid[14, 16] == CellState.BURNING


def test_larger_tank_sustains_suppression_beyond_the_old_supply():
    s = ResponseSession()
    s.crew_position, s.crew_status = (16, 16), 'Watering'
    # Repeated fire exposure tests endurance, independently of the CA's wetness.
    # The old 16-pulse tank could not suppress all of these exposures.
    for _ in range(40):
        s.sim.grid[16, 16] = CellState.BURNING
        assert s.apply_watering() >= 1
        assert s.sim.grid[16, 16] == CellState.FUEL
    assert s.water == s.tank_capacity - 40 > 0


def test_unburned_flank_stays_dry_and_all_trucks_reset_water():
    s = ResponseSession(fleet_size=3)
    s.crew_position, s.crew_status = (16, 16), 'Watering'
    s.sim.grid[16, 16] = CellState.BURNING
    s.sim.grid[16, 20] = CellState.FUEL  # just outside the core hose radius
    s.sim.moisture_map[16, 20] = 0
    s.apply_watering()
    assert s.sim.moisture_map[16, 20] == 0
    for s.active in range(3):
        s.water = 0
    s.reset()
    assert all(c.water == s.tank_capacity for c in s.crews)


def test_unburned_building_stays_dry():
    s = ResponseSession()
    s.reset(moisture=1)  # no spread: isolate the crew
    home = next(a for a in s.assets if a.name == 'Ridge school')
    s.send_crew(home.cell, home.name, s.get_forecast(horizon=1, samples=1))
    s.advance(40)
    assert home.id not in s.protected_assets and home.cell not in s.watered_cells
    assert s.sim.moisture_map[home.cell[1], home.cell[0]] == 1.0  # saturated: cannot ignite


def test_mission_defends_value_and_stops_when_out_of_water():
    s = ResponseSession()
    s.strategy = 'ga'
    s.route_algorithm = 'astar'
    pred = s.get_forecast(horizon=16, samples=6)
    target, name, reason = s.plan_mission(pred)
    assert (any(a.name == name for a in s.assets) and reason.startswith('Defending')) or name == 'Active fire'
    s.water = 0
    assert s.plan_mission(pred) is None


def test_ai_dispatch_protects_more_value_than_no_crew():
    assert _lost_value(True) < _lost_value(False)


def test_firebreak_plans_explain_themselves():
    s = ResponseSession()
    s.apply_strategy('random', 6)
    why = s.explain_layout()
    assert 'Control group' in why['summary']
    assert [r['Layout'] for r in why['scores']] == ['Random firebreaks']
    assert len(why['cells']) == len(s.barriers)
    assert all(('downwind' in c['Where it sits']) or ('flank' in c['Where it sits'])
               or ('upwind' in c['Where it sits']) for c in why['cells'])


def _run_fleet(n: int, steps: int = 80) -> tuple[int, float]:
    s = ResponseSession(fleet_size=n)
    s.strategy = 'ga'
    s.route_algorithm = 'astar'
    s.start_response()
    for _ in range(steps):
        s.advance()
        if not np.any(s.sim.grid == CellState.BURNING) and not s.fleet_busy():
            break
    lost = sum(s.sim.grid[a.cell[1], a.cell[0]] in (CellState.BURNING, CellState.BURNED) for a in s.assets)
    return lost, s.sim.burned_fraction()


def test_fleet_starts_and_restarts_at_the_shared_editable_location():
    s = ResponseSession(fleet_size=3)
    assert [c.id for c in s.crews] == ['Truck 1', 'Truck 2', 'Truck 3']
    assert [c.station for c in s.crews] == [(44, 28), (44, 16), (44, 6)]
    assert all(c.station == c.position and c.water == s.tank_capacity for c in s.crews)
    s.place_staging((44,16))
    assert all(c.station == c.position == s.staging for c in s.crews)
    s.restart()
    assert all(c.station == c.position == s.staging for c in s.crews)
    assert s.crew_position == s.crews[0].position  # single-truck accessors read truck 1
    s.set_fleet_size(1)
    assert len(s.crews) == 1
    s.set_fleet_size(3)
    assert all(c.station == c.position == s.staging for c in s.crews)


def test_play_starts_coordinated_response_without_advancing_the_model():
    s = ResponseSession(fleet_size=3)
    positions = [c.position for c in s.crews]
    grid = s.sim.grid.copy()
    s.start_response()
    assert s.running and s.auto_dispatch
    assert s.motion_tick == s.sim.step_index == 0
    assert [c.position for c in s.crews] == positions
    np.testing.assert_array_equal(s.sim.grid, grid)
    assert all(c.target is not None for c in s.crews)
    assert any(c.destination == 'Active fire' for c in s.crews)
    buildings = [c.destination for c in s.crews if c.destination != 'Active fire']
    assert len(buildings) == len(set(buildings))


def test_response_restart_and_resume_restore_onboard_water():
    s = ResponseSession(fleet_size=3)
    s.start_response()
    s.running = False
    s.water = 0
    s.start_response()
    assert s.running and s.crew_status == 'Out of water'
    s.restart()
    assert all(c.water == s.tank_capacity and c.target is None for c in s.crews)
    s.start_response()
    assert s.running and all(c.target is not None for c in s.crews)


def test_trucks_split_the_work():
    s = ResponseSession(fleet_size=3)
    s.auto_dispatch = True
    s.advance()
    jobs = [c.destination for c in s.crews]
    buildings = [j for j in jobs if j != 'Active fire']
    assert 'Active fire' in jobs  # the closest truck attacks while the fire is small
    assert len(buildings) == len(set(buildings))  # no two trucks on one building


def test_three_trucks_beat_one():
    lost1, burned1 = _run_fleet(1)
    lost3, burned3 = _run_fleet(3)
    assert lost3 < lost1
    assert burned3 < burned1


def test_burned_ground_is_passable_and_idle_hose_saves_water():
    s = ResponseSession()
    s.sim.grid[20, 20] = CellState.BURNED
    pred = s.get_forecast(horizon=1, samples=1)
    assert (20, 20) not in route_hazards(s.sim, pred, tight=True)
    s.reset(moisture=1)
    s.sim.grid[:, :] = np.where(s.sim.grid == CellState.BURNING, CellState.BURNED, s.sim.grid)
    s.crew_status, before = 'Watering', s.water
    assert s.apply_watering() == 0 and s.water == before  # no flame near: no water spent


def test_random_truck_three_targets_fire_when_no_building_is_threatened():
    from fireguard.response.planning import Forecast
    s = ResponseSession(fleet_size=3)
    s.active = 2
    pred = Forecast(np.zeros(s.sim.grid.shape),np.full(s.sim.grid.shape,np.nan),10,3)
    mission = s.plan_mission(pred)
    assert mission and mission[1] == 'Active fire'


def test_random_truck_three_leaves_a_completed_defense():
    from unittest.mock import patch
    s = ResponseSession(fleet_size=3)
    s.active = 2
    asset = s.assets[0]
    s.crew_position = asset.cell
    s.crew_target = asset.cell
    s.crew_destination = asset.name
    s.crew_status = 'Watered'
    s.protected_assets.add(asset.id)
    s.sim.grid.fill(CellState.FUEL)
    x,y=asset.cell
    s.sim.grid[y,min(x+4,s.sim.width-1)] = CellState.BURNING
    pred=s.get_forecast(horizon=1,samples=1)
    with patch.object(s,'plan_mission',return_value=None) as planner:
        s.auto_step(pred)
    planner.assert_called_once()


def test_random_uses_fire_priority_without_shortest_path_search(monkeypatch):
    import fireguard.response.planning as planning
    def forbidden(*args,**kwargs):
        raise AssertionError('Random dispatch must not call shortest-path search')
    s=ResponseSession(fleet_size=3)
    pred=s.get_forecast(horizon=10,samples=3)
    monkeypatch.setattr(planning,'search_roads',forbidden)
    mission=s.plan_mission(pred)
    assert mission and mission[1]=='Active fire'
    assert 'Random road route' in mission[2]
    assert s.route(mission[0],pred,approach_fire=True)


def test_fleet_splits_fire_equally_and_avoids_going_behind():
    s = ResponseSession(fleet_size=3)
    s.start_response()
    targets = [c.target for c in s.crews]
    assert all(t is not None for t in targets)
    assert len({(round(t[0], 1), round(t[1], 1)) for t in targets}) == 3
    burning = [(int(x), int(y)) for y, x in np.argwhere(s.sim.grid == CellState.BURNING)]
    fc_x = sum(x for x, _ in burning) / len(burning)
    assert all(t[0] >= fc_x for t in targets)


def test_both_modes_attack_reachable_flank_when_front_is_blocked():
    s = ResponseSession(fleet_size=3)
    pred = s.get_forecast(horizon=10, samples=3)
    # Force all front-side road nodes around the fire to be blocked by fire/hazards.
    burning = [(int(x), int(y)) for y, x in np.argwhere(s.sim.grid == CellState.BURNING)]
    fc_x = sum(x for x, _ in burning) / len(burning)
    orig_route = s.route

    def front_blocked_route(target, prediction, *, threshold=0.5, approach_fire=False):
        if target[0] >= fc_x - 1.0:
            return None
        return orig_route(target, prediction, threshold=threshold, approach_fire=approach_fire)

    s.route = front_blocked_route
    fallback = s.fire_approach_target(pred)
    assert fallback is not None and fallback[0][0] < fc_x
    s.route_algorithm = 'astar'
    fallback = s.fire_approach_target(pred)
    assert fallback is not None and fallback[0][0] < fc_x


def test_close_burning_flank_is_not_abandoned_to_preserve_heading():
    s = ResponseSession(budget=0)
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[16,14] = CellState.BURNING
    s.sim.grid[16,31] = CellState.BURNING
    s.crew.position = (22,16)
    s.crew.heading = (1.0,0.0)
    s.route_algorithm = 'astar'
    pred = s.get_forecast(horizon=1,samples=1)
    target = s.fire_approach_target(pred)
    assert target is not None and target[0][0] < 22


def test_fire_out_finishes_stale_moving_and_spraying_missions():
    s = ResponseSession(fleet_size=3,budget=0)
    s.sim.grid.fill(CellState.FUEL)
    s.sim.moisture_map.fill(1.0)
    s.sim.grid[16,14] = CellState.BURNING
    for crew in s.crews:
        crew.destination = 'Active fire'
        crew.target = (17,16)
        crew.status = 'Moving'
    s.crews[0].position = (16,16)
    s.crews[0].status = 'Watering'
    s.auto_dispatch = s.running = True
    s.advance()
    assert not np.any(s.sim.grid == CellState.BURNING)
    assert not s.running and not s.fleet_busy()
    assert all(c.target is None and not c.path and not c.destination for c in s.crews)
    assert all(c.status == 'Standing by' for c in s.crews)
