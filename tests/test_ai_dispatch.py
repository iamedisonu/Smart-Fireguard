"""AI dispatch, water supply and real FireCube weather."""
import math

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.data.firecube_weather import load_daily_weather, ranked_days, weather_to_ca
from fireguard.response.planning import ResponseSession, route_hazards
from fireguard.response.roads import search_roads


def _lost_value(auto: bool) -> float:
    s = ResponseSession()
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


def test_best_hydrant_minimises_drive_there_plus_onward():
    s = ResponseSession()
    pred = s.get_forecast(horizon=4, samples=2)
    onward = next(a for a in s.assets if a.name == 'Coastal homes').cell
    hydrant, cost = s.best_hydrant(pred, then=onward)
    blocked = s._safe_blocked(pred, .5)
    there = search_roads(s.mapped_roads(), s.crew_position, blocked, s.closures, algorithm='dijkstra', metric='travel').costs
    back = search_roads(s.mapped_roads(), onward, blocked, s.closures, algorithm='dijkstra', metric='travel').costs
    brute = min(there[h.cell] + back.get(h.cell, math.inf) for h in s.hydrants if h.cell in there)
    assert math.isclose(cost, brute)
    assert math.isclose(there[hydrant.cell] + back[hydrant.cell], brute)


def test_hydrant_refills_and_building_is_prewet():
    s = ResponseSession()
    s.reset(moisture=1)  # no spread: isolate the crew
    pred = s.get_forecast(horizon=1, samples=1)
    s.water = 2
    h = s.hydrants[0]
    s.send_crew(h.cell, f'{h.id} hydrant', pred)
    s.advance(40)
    assert s.water == s.tank_capacity
    home = next(a for a in s.assets if a.name == 'Ridge school')
    s.send_crew(home.cell, home.name, s.get_forecast(horizon=1, samples=1))
    s.advance(40)
    assert home.id in s.protected_assets
    assert s.sim.moisture_map[home.cell[1], home.cell[0]] == 1.0  # saturated: cannot ignite


def test_mission_refills_when_low_and_otherwise_defends_value():
    s = ResponseSession()
    pred = s.get_forecast(horizon=16, samples=6)
    target, name, reason = s.plan_mission(pred)
    assert any(a.name == name for a in s.assets) and reason.startswith('Defending')
    s.water = s.refill_level
    target, name, reason = s.plan_mission(pred)
    assert name.endswith('hydrant') and 'refilling' in reason


def test_ai_dispatch_protects_more_value_than_no_crew():
    assert _lost_value(True) < _lost_value(False) * .5


def test_firebreak_plans_explain_themselves():
    s = ResponseSession()
    s.apply_strategy('random', 6)
    why = s.explain_layout()
    assert 'Control group' in why['summary']
    assert [r['Layout'] for r in why['scores']] == ['No firebreaks', 'Random firebreaks']
    assert len(why['cells']) == len(s.barriers)
    assert all(('downwind' in c['Where it sits']) or ('flank' in c['Where it sits'])
               or ('upwind' in c['Where it sits']) for c in why['cells'])


def _run_fleet(n: int, steps: int = 80) -> tuple[int, float]:
    s = ResponseSession(fleet_size=n)
    s.auto_dispatch = True
    for _ in range(steps):
        s.advance()
        if not np.any(s.sim.grid == CellState.BURNING) and not s.fleet_busy():
            break
    lost = sum(s.sim.grid[a.cell[1], a.cell[0]] in (CellState.BURNING, CellState.BURNED) for a in s.assets)
    return lost, s.sim.burned_fraction()


def test_fleet_starts_three_trucks_at_their_own_stations():
    s = ResponseSession(fleet_size=3)
    assert [c.id for c in s.crews] == ['Truck 1', 'Truck 2', 'Truck 3']
    assert len({c.station for c in s.crews}) == 3 and all(c.water == s.tank_capacity for c in s.crews)
    assert s.crew_position == s.crews[0].position  # single-truck accessors read truck 1
    s.set_fleet_size(1)
    assert len(s.crews) == 1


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
    assert lost3 == 0 and lost3 <= lost1
    assert burned3 < burned1 * .6


def test_burned_ground_is_passable_and_idle_hose_saves_water():
    s = ResponseSession()
    s.sim.grid[20, 20] = CellState.BURNED
    pred = s.get_forecast(horizon=1, samples=1)
    assert (20, 20) not in route_hazards(s.sim, pred, tight=True)
    s.reset(moisture=1)
    s.sim.grid[:, :] = np.where(s.sim.grid == CellState.BURNING, CellState.BURNED, s.sim.grid)
    s.crew_status, before = 'Watering', s.water
    assert s.apply_watering() == 0 and s.water == before  # no flame near: no water spent
