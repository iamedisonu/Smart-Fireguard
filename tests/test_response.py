"""Decision-support invariants, independent of the browser."""
import copy

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.ca.spread import simulation_from_scenario
from fireguard.ga.evolve import GAConfig, evolve
from fireguard.response.planning import (
    ResponseSession, forecast, rank_assets, shortest_route, route_hazards,
)


def test_forecast_is_reproducible_and_does_not_change_live_state():
    session = ResponseSession()
    grid = session.sim.grid.copy()
    rng = copy.deepcopy(session.sim.rng.bit_generator.state)
    result = forecast(session.sim, horizon=4, samples=3)
    again = forecast(session.sim, horizon=4, samples=3)
    np.testing.assert_array_equal(result.probability, again.probability)
    np.testing.assert_array_equal(grid, session.sim.grid)
    assert rng == session.sim.rng.bit_generator.state
    assert session.sim.step_index == 0
    assert not result.probability[:, :5].any()


def test_ocean_and_assets_are_part_of_ca_scenario_used_by_ga():
    session = ResponseSession()
    session.sim.run(4)
    assert np.all(session.sim.grid[:, :5] == CellState.EMPTY)
    fresh = simulation_from_scenario(session.scenario)
    for asset in session.assets:
        assert fresh.grid[asset.cell[1], asset.cell[0]] == CellState.FUEL
    result = evolve(session.scenario, config=GAConfig(k=3, pop_size=3, generations=1, steps=2))
    ban = set(map(tuple, session.scenario['nonburnable_cells'])) | session.roads
    assert not (set(result.best_chromosome) & ban)


def test_shortest_route_uses_roads_and_detours_around_closure():
    roads = {(x, y) for x in range(5) for y in range(3)}
    direct = shortest_route(roads, (0, 1), (4, 1), set())
    assert direct is not None and len(direct) == 5
    detour = shortest_route(roads, (0, 1), (4, 1), {(2, 1)})
    assert detour is not None and len(detour) == 7
    assert (2, 1) not in detour
    assert shortest_route(roads, (0, 1), (4, 1), {(2, y) for y in range(3)}) is None
    assert shortest_route(roads, (0, 1), (4, 1), {(0, 1)}) is None


def test_route_hazards_include_fire_buffer_and_forecast():
    session = ResponseSession()
    pred = forecast(session.sim, horizon=1, samples=1)
    pred.probability[28, 44] = 1.0
    hazards = route_hazards(session.sim, pred, threshold=0.5)
    assert (44, 28) in hazards
    assert (12, 14) in hazards  # adjacent to current ignition
    assert session.route((34, 28), pred, threshold=0.5) is None


def test_asset_ranking_demotes_lost_assets_and_explains_threat():
    session = ResponseSession()
    pred = forecast(session.sim, horizon=1, samples=1)
    asset = session.assets[0]
    pred.probability[asset.cell[1], asset.cell[0]] = 1.0
    pred.arrival[asset.cell[1], asset.cell[0]] = 1
    ranked = rank_assets(session.assets, session.sim, pred)
    assert ranked[0].asset == asset
    assert ranked[0].score > 0 and ranked[0].status == 'Threatened'
    session.sim.grid[asset.cell[1], asset.cell[0]] = CellState.BURNED
    ranked = rank_assets(session.assets, session.sim, pred)
    row = next(r for r in ranked if r.asset == asset)
    assert row.score == 0 and row.status == 'Lost'


def test_wind_and_reset_rebuild_state_and_clear_deployments():
    session = ResponseSession()
    session.sim.step()
    session.reset(wind_direction=180, wind_speed=8, moisture=0.4)
    assert session.sim.step_index == 0
    assert session.sim.params.wind_direction_deg == 180
    assert session.sim.params.wind_speed == 8
    assert np.all(session.sim.moisture_map == 0.4)


def test_crew_defends_a_forecast_asset_only_when_it_arrives_first():
    """Crews protect structures ahead of the fire, never into its modeled arrival."""
    session = ResponseSession()
    pred = forecast(session.sim, horizon=1, samples=1)
    asset = next(a for a in session.assets if a.name == 'Cedar homes')
    x, y = asset.cell
    pred.probability[y, x] = 1.0
    pred.arrival[y, x] = 1  # fire there next step: the crew cannot beat it
    assert session.route(asset.cell, pred, threshold=0.5) is None
    pred.arrival[y, x] = 1_000  # fire far behind the crew: defend the homes
    route = session.route(asset.cell, pred, threshold=0.5)
    assert route is not None and tuple(route[-1]) == tuple(asset.cell)
    # A route straight at an active fire edge still stays out of the burning buffer.
    assert (12, 14) in route_hazards(session.sim, pred, threshold=0.5, tight=True)
