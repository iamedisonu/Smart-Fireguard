"""Transparent model-based priorities and road routing; no external services."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math
import time
from typing import Any, Generic, TypeVar

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.ca.spread import WildfireCA, simulation_from_scenario
from fireguard.ga.evolve import GAConfig, evolve
from fireguard.ga.chromosome import random_chromosome
from fireguard.response.roads import (
    Point, Road, cell_at, demo_roads, find_route, with_access_roads, road_cells, route_length,
    search_roads, route_edges, road_graph, route_cost,
    RouteSplit, route_splits,
)
from fireguard.data.firecube_weather import weather_to_ca

Cell = tuple[int, int]
# Steps of lead time a crew needs over the modeled fire to enter its forecast path.
SAFETY_STEPS = 2
# Only hold a truck at a building when fire is forecast to arrive within this many steps.
IMMEDIATE_THREAT_STEPS = 12


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    kind: str
    cell: Cell
    value: int
    occupants: int
    criticality: float = 1.0

    @property
    def label(self) -> str:
        return f'Asset {ord(self.id)-64}'


ASSETS = (
    Asset('A', 'Cedar homes', '12 homes', (22, 16), 12_500_000, 120, 2.0),
    Asset('G', 'Oakridge apartments', '24 homes', (16, 11), 10_800_000, 96, 1.8),
    Asset('B', 'Ridge school', 'School / shelter', (34, 16), 9_200_000, 90, 1.5),
    Asset('C', 'Eastside clinic', 'Medical facility', (34, 6), 8_500_000, 45, 1.8),
    Asset('D', 'Water works', 'Water infrastructure', (34, 28), 7_400_000, 12, 1.7),
    Asset('H', 'Valley fire station', 'Emergency hub', (28, 22), 6_800_000, 18, 1.6),
    Asset('E', 'North substation', 'Power infrastructure', (22, 6), 6_200_000, 4, 1.4),
    Asset('I', 'Pinecrest plaza', 'Commercial center', (39, 11), 5_900_000, 60, 1.3),
    Asset('F', 'Westside homes', '8 homes', (10, 28), 5_100_000, 24),
    Asset('J', 'Southwood homes', '10 homes', (22, 28), 4_500_000, 30),
    Asset('K', 'East relay tower', 'Comms infrastructure', (44, 16), 3_800_000, 2, 1.3),
    Asset('L', 'Northgate homes', '6 homes', (10, 6), 3_200_000, 18),
)
ROAD_ROWS = {'North road': 6, 'Valley road': 16, 'South road': 28}
ROAD_COLS = {'Coast road': 10, 'Cedar road': 22, 'Ridge road': 34, 'East access': 44}
STAGING: Cell = (44, 28)
STATIONS: tuple[Cell, ...] = ((44, 28), (44, 16), (44, 6))


MAX_CREWS = 3


@dataclass
class Crew:
    """One fire engine: where it is, its job and its tank."""
    id: str
    station: Point
    position: Point
    water: int
    target: Point | None = None
    destination: str = ''
    status: str = 'At staging'
    path: list[Point] | None = None
    step: int = 0
    travelled: list[Point] = field(default_factory=list)
    travel_credit: float = 0.0
    mission_reason: str = ''
    spray_origin: Point | None = None
    spray_target: Cell | None = None
    spray_tick: int = -1
    fresh_wet_cells: set[Cell] = field(default_factory=set)
    heading: Point = (0.0, 0.0)
    distance_ft: float = 0.0


T = TypeVar('T')


class _ActiveCrew(Generic[T]):
    """``session.crew_status`` etc. read and write the truck being updated."""
    def __set_name__(self, owner: type, name: str) -> None:
        self.attr = name.removeprefix('crew_')

    def __get__(self, obj: Any, owner: Any = None) -> T:
        return getattr(obj.crew, self.attr)

    def __set__(self, obj: Any, value: T) -> None:
        setattr(obj.crew, self.attr, value)


SCENARIOS = {
    'Calm conditions': {},
    'Wind toward homes': {'wind_direction_deg': 0.0, 'wind_speed': 5.5, 'moisture': 0.10, 'p_h': 0.48, 'fuel_fraction': 0.88},
    'Dense dry fuel': {'wind_direction_deg': 0.0, 'wind_speed': 5.5, 'moisture': 0.04, 'p_h': 0.52, 'fuel_fraction': 0.94},
    'Wind toward ocean': {'wind_direction_deg': 180.0, 'wind_speed': 6.0, 'moisture': 0.14, 'p_h': 0.44, 'fuel_fraction': 0.82},
}
STRATEGIES = {'Random firebreaks': 'random', 'GA firebreaks': 'ga'}


def road_network() -> set[Cell]:
    return road_cells(demo_roads())


def coastal_scenario() -> dict[str, Any]:
    """Illustrative town, buildings and roads, deliberately separate from Stage 7."""
    return {
        'id': 'coastal_response_demo', 'title': 'Cedar Bay',
        'grid_w': 48, 'grid_h': 34, 'fuel_fraction': 0.88,
        'ignition_cells': [[13, 14], [13, 15], [13, 16]],
        'priority_cells': [list(a.cell) for a in ASSETS],
        'fuel_cells': [list(a.cell) for a in ASSETS],
        'nonburnable_cells': [],
        'forbidden_barrier_cells': [list(c) for c in sorted(road_network())],
        'wind_speed': 2.4, 'wind_direction_deg': 0.0, 'p_h': 0.38,
        'moisture': 0.22, 'burn_residence': 2, 'max_steps': 60, 'seed': 27,
    }


@dataclass
class Forecast:
    probability: np.ndarray
    arrival: np.ndarray
    horizon: int
    samples: int


def forecast(sim: WildfireCA, *, horizon: int = 16, samples: int = 6) -> Forecast:
    """Share of independent continuations reaching each cell within the horizon.

    Arrival is the mean first-arrival tick among the continuations that reach a
    cell. It is conditional, not a promised arrival or a real-world time estimate.
    """
    if horizon < 1 or samples < 1:
        raise ValueError('horizon and samples must be positive')
    hits = np.zeros(sim.grid.shape, dtype=float)
    arrivals = np.zeros_like(hits)
    for sample in range(samples):
        branch = sim.copy()
        branch.rng = np.random.default_rng(np.random.SeedSequence(
            [sim.params.seed, sim.step_index, sample, 431]
        ))
        first = np.full(sim.grid.shape, np.nan)
        first[(branch.grid == CellState.BURNING) | (branch.grid == CellState.BURNED)] = 0
        for tick in range(1, horizon + 1):
            if not np.any(branch.grid == CellState.BURNING):
                break
            branch.step()
            caught = (branch.grid == CellState.BURNING) | (branch.grid == CellState.BURNED)
            first[caught & np.isnan(first)] = tick
        reached = np.isfinite(first)
        hits += reached
        arrivals += np.nan_to_num(first)
    average = np.full_like(hits, np.nan)
    np.divide(arrivals, hits, out=average, where=hits > 0)
    return Forecast(hits / samples, average, horizon, samples)


@dataclass(frozen=True)
class AssetRisk:
    asset: Asset
    probability: float
    arrival: float | None
    score: float
    status: str


def rank_assets(assets: tuple[Asset, ...], sim: WildfireCA, prediction: Forecast) -> list[AssetRisk]:
    """Exposure × urgency × (occupants + critical service + secondary value)."""
    rows = []
    for asset in assets:
        x, y = asset.cell
        probability = float(prediction.probability[y, x])
        raw_arrival = float(prediction.arrival[y, x])
        arrival = raw_arrival if np.isfinite(raw_arrival) else None
        state = int(sim.grid[y, x])
        status = ('Lost' if state == CellState.BURNED else
                  'Burning' if state == CellState.BURNING else
                  'Threatened' if probability > 0 else 'Outside forecast')
        urgency = 1.0 + (1.0 - (arrival or 0) / prediction.horizon)
        consequence = (1 + min(asset.occupants / 40, 3)
                       + asset.criticality + min(asset.value / 10_000_000, 2) * 0.25)
        score = probability * urgency * consequence
        if status == 'Lost':
            score = 0
        rows.append(AssetRisk(asset, probability, arrival, score, status))
    return sorted(rows, key=lambda r: (-r.score, r.status in ('Lost', 'Burning'), r.asset.id))


def route_hazards(sim: WildfireCA, prediction: Forecast, *, threshold: float = 0.5,
                  tight: bool = False) -> set[Cell]:
    """Cells crews should avoid.

    Both modes keep a one-cell buffer around burning cells. Burned ground has no
    fuel left, so crews may cross it, as real crews use "the black" for safety. Firefighting
    approaches omit the forecast exclusion so a road standoff within modeled
    hose range can be reached. This is a simulation rule, not a safety standard.
    """
    if not 0 < threshold <= 1:
        raise ValueError('threshold must be in (0, 1]')
    blocked: set[Cell] = set()
    for y, x in np.argwhere(sim.grid == CellState.BURNING):
        x_i, y_i = int(x), int(y)
        blocked.update((x_i + dx, y_i + dy)
                       for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    if not tight:
        blocked.update((int(x), int(y)) for y, x in np.argwhere(prediction.probability >= threshold))
    return blocked


def shortest_route(roads: set[Cell], start: Cell, goal: Cell, blocked: set[Cell]) -> list[Cell] | None:
    """BFS gives minimum edge count on equal-length four-neighbor road segments."""
    allowed = roads - blocked
    if start not in allowed or goal not in allowed:
        return None
    queue = deque([start])
    parents: dict[Cell, Cell | None] = {start: None}
    while queue:
        cell = queue.popleft()
        if cell == goal:
            path: list[Cell] = []
            current: Cell | None = goal
            while current is not None:
                path.append(current)
                current = parents[current]
            return path[::-1]
        x, y = cell
        for neighbor in ((x+1, y), (x, y-1), (x-1, y), (x, y+1)):
            if neighbor in allowed and neighbor not in parents:
                parents[neighbor] = cell
                queue.append(neighbor)
    return None


@dataclass
class ResponseSession:
    scenario: dict[str, Any] = field(default_factory=coastal_scenario)
    assets: tuple[Asset, ...] = ASSETS
    roads: set[Cell] = field(default_factory=road_network)
    closures: set[str] = field(default_factory=set)
    barriers: list[Cell] = field(default_factory=list)
    sim: WildfireCA = field(init=False)
    ga_fitness: float | None = None
    strategy: str = 'random'
    budget: int = 12
    running: bool = False
    revision: int = 0
    scenario_name: str = 'Calm conditions'
    comparison: list[dict[str, Any]] = field(default_factory=list)
    last_tick_at: float = 0.0
    fleet_size: int = 1
    crews: list[Crew] = field(default_factory=list)
    crew_starts: tuple[Point, ...] | None = None
    active: int = 0
    motion_tick: int = 0
    feet_per_cell: float = 100.0
    staging: Point = STAGING
    watered_cells: set[Cell] = field(default_factory=set)
    # Hose lay plus stream: 3 cells = 300 modeled ft at the default scale.
    water_radius: int = 3
    # Saturated moisture → p_m = 0 in the CA, so wet cells cannot re-ignite.
    water_moisture: float = 1.0

    extinguished: int = 0
    vehicle_feet_per_step: float = 800.0
    route_algorithm: str = 'random'
    route_metric: str = 'distance'
    route_threshold: float = .5
    navigation_horizon: int = 16
    navigation_samples: int = 6
    # One unit is one hose pulse; each truck carries its own water tank.
    tank_capacity: int = 64
    auto_dispatch: bool = False
    protected_assets: set[str] = field(default_factory=set)
    weather_day: dict[str, Any] | None = None
    last_ga: Any = field(default=None, repr=False)
    decisions: list[str] = field(default_factory=list)
    fire_advance_ft: float | None = None
    fire_growth_acres: float | None = None
    _fire_reached: np.ndarray = field(init=False,repr=False)
    _asset_exposure: dict[str,float] = field(default_factory=dict,init=False,repr=False)
    _forecast_key: tuple | None = field(default=None,init=False,repr=False)
    _forecast_value: Forecast | None = field(default=None,init=False,repr=False)

    crew_position = _ActiveCrew[Point]()
    crew_target = _ActiveCrew[Point | None]()
    crew_destination = _ActiveCrew[str]()
    crew_status = _ActiveCrew[str]()
    crew_path = _ActiveCrew[list[Point] | None]()
    crew_step = _ActiveCrew[int]()
    crew_travelled = _ActiveCrew[list[Point]]()
    crew_travel_credit = _ActiveCrew[float]()
    water = _ActiveCrew[int]()
    mission_reason = _ActiveCrew[str]()

    def __post_init__(self) -> None:
        self.sim = simulation_from_scenario(self.scenario)
        if not self.barriers and self.strategy == 'random':
            self.barriers, self.ga_fitness = self._strategy_layout('random', self.budget)
            self.sim = simulation_from_scenario(self.scenario, barrier_cells=self.barriers)
        self.reset_crew()

    @property
    def crew(self) -> Crew:
        return self.crews[self.active]

    def set_fleet_size(self, n: int) -> None:
        if not 1 <= n <= MAX_CREWS:
            raise ValueError(f'fleet size must be 1-{MAX_CREWS}')
        self.fleet_size = n
        self.restart()

    def reset(self, *, wind_direction: float | None = None,
              wind_speed: float | None = None, moisture: float | None = None) -> None:
        for key, value in (('wind_direction_deg', wind_direction),
                           ('wind_speed', wind_speed), ('moisture', moisture)):
            if value is not None:
                self.scenario[key] = float(value)
        self.strategy = 'random'
        self.route_algorithm = 'random'
        self.route_metric = 'distance'
        self.ga_fitness = None
        self.sim = simulation_from_scenario(self.scenario)
        self.barriers, _ = self._strategy_layout('random', self.budget)
        self.sim = simulation_from_scenario(self.scenario, barrier_cells=self.barriers)
        self.running = False
        self.comparison = []
        self.revision += 1
        self.reset_crew()

    def restart(self) -> None:
        """Replay the current strategy without replacing the chosen layout."""
        self.sim = simulation_from_scenario(self.scenario, barrier_cells=self.barriers)
        self.running = False
        self.revision += 1
        self.reset_crew()

    def reset_crew(self) -> None:
        self.auto_dispatch = False
        stations = self.crew_starts or ((self.staging, (44, 16), (44, 6)) if self.staging == STAGING else (self.staging,) * self.fleet_size)
        self.crews = [
            Crew(f'Truck {i+1}', stations[i % len(stations)], stations[i % len(stations)], self.tank_capacity)
            for i in range(self.fleet_size)
        ]
        self.active = 0
        self.motion_tick = 0
        self.watered_cells = set()
        self.extinguished = 0
        self.protected_assets = set()
        self.decisions = []
        self.fire_advance_ft = None
        self.fire_growth_acres = None
        self._fire_reached = np.isin(self.sim.grid,(CellState.BURNING,CellState.BURNED))
        self._asset_exposure = {}
        self._record_asset_exposure()

    def asset_damage(self, asset: Asset) -> str:
        """Current structural proxy, retaining exposure after a hose puts fire out."""
        x,y = asset.cell
        state = self.sim.grid[y,x]
        if state == CellState.BURNED:
            return 'Destroyed'
        if state == CellState.BURNING:
            return 'Burning'
        return 'Damaged' if self._fire_reached[y,x] else 'Unburned'

    def asset_damage_fraction(self, asset: Asset) -> float:
        """Illustrative linear severity: peak burn age / burn-through age.

        This is a demo assumption, not a calibrated structural or insurance
        model. Reading the estimate never advances exposure or model time.
        """
        x,y = asset.cell
        state = self.sim.grid[y,x]
        fraction = self._asset_exposure.get(asset.id,0.0)
        if state == CellState.BURNED:
            return 1.0
        if state == CellState.BURNING:
            age = min(self.sim.params.burn_residence,max(1,int(self.sim._burn_age[y,x])))
            fraction = max(fraction,age/(self.sim.params.burn_residence+1))
        elif self._fire_reached[y,x]:
            fraction = max(fraction,1/(self.sim.params.burn_residence+1))
        return fraction

    def _record_asset_exposure(self) -> None:
        for asset in self.assets:
            fraction = self.asset_damage_fraction(asset)
            if fraction:
                self._asset_exposure[asset.id] = fraction

    def asset_repair_estimate(self, asset: Asset) -> int:
        """Estimated repairs for non-destroyed assets, rounded to $1,000."""
        if self.asset_damage(asset) in ('Unburned','Destroyed'):
            return 0
        estimate = int(round(asset.value*self.asset_damage_fraction(asset)/1000)*1000)
        return min(asset.value,estimate)

    def damage_summary(self) -> dict[str,int]:
        """Full asset values plus explicitly illustrative damage estimates.

        Affected includes burning, extinguished/damaged and destroyed assets.
        Destroyed is a subset of affected, never an additional dollar charge.
        """
        states = [(asset,self.asset_damage(asset)) for asset in self.assets]
        affected = [a for a,status in states if status != 'Unburned']
        destroyed = [a for a,status in states if status == 'Destroyed']
        affected_value = sum(a.value for a in affected)
        destroyed_value = sum(a.value for a in destroyed)
        partial_damage_estimate = sum(self.asset_repair_estimate(a) for a,_ in states)
        return {'total_value':sum(a.value for a in self.assets),
                'affected_value':affected_value,'destroyed_value':destroyed_value,
                'damaged_value':affected_value-destroyed_value,
                'partial_damage_estimate':partial_damage_estimate,
                'estimated_total_loss':destroyed_value+partial_damage_estimate,
                'affected_assets':len(affected),'destroyed_assets':len(destroyed)}

    @property
    def wind_mph(self) -> float:
        """Convert the wind term's m/s input to US display units."""
        return float(self.sim.params.wind_speed)*2.2369362920544

    def _fire_extent(self) -> float:
        y,x = np.nonzero(self._fire_reached)
        if not len(x):
            return 0.0
        if self.sim.params.wind_speed == 0:
            origin = np.asarray(self.scenario['ignition_cells'],dtype=float).mean(axis=0)
            return float(np.hypot(x-origin[0],y-origin[1]).max())
        angle = math.radians(self.sim.params.wind_direction_deg)
        return float((x*math.cos(angle)+y*math.sin(angle)).max())

    def refresh_routes(self, prediction: Forecast, *, threshold: float = .5) -> None:
        """Revalidate every crew against current roads without advancing time."""
        selected = self.active
        try:
            for self.active in range(len(self.crews)):
                self.update_crew(prediction,threshold=threshold)
        finally:
            self.active = selected

    def split_plan(self) -> list[RouteSplit]:
        """Upcoming splits in actual, open routes of trucks still traveling together."""
        paths: dict[str,list[Point]] = {}
        for crew in self.crews:
            if crew.path and len(crew.path)>1:
                try:
                    route_edges(self.mapped_roads(),crew.path,self.closures)
                except ValueError:
                    continue
                paths[crew.id] = crew.path
        return route_splits(paths)

    def get_forecast(self, *, horizon: int = 16, samples: int = 6) -> Forecast:
        key = (self.revision,self.sim.step_index,self.motion_tick,horizon,samples)
        if key != self._forecast_key or self._forecast_value is None:
            self._forecast_value = forecast(self.sim,horizon=horizon,samples=samples)
            self._forecast_key = key
        return self._forecast_value

    def mapped_roads(self) -> tuple[Road, ...]:
        return with_access_roads(tuple(a.cell for a in self.assets) + (self.crew_starts or ()), self.staging)

    def move_asset(self, asset_id: str, cell: Cell) -> None:
        """Relocating synthetic infrastructure starts a fresh, coherent scenario."""
        if not any(a.id == asset_id for a in self.assets):
            raise ValueError('Unknown building')
        x,y = cell
        occupied = {a.cell for a in self.assets if a.id != asset_id} | {cell_at(self.staging)}
        if not (0 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Buildings must stay on the map')
        if cell in occupied or list(cell) in self.scenario['ignition_cells']:
            raise ValueError('That location is occupied')
        self.assets = tuple(replace(a,cell=cell) if a.id == asset_id else a for a in self.assets)
        self.scenario['priority_cells'] = [list(a.cell) for a in self.assets]
        self.scenario['fuel_cells'] = [list(a.cell) for a in self.assets]
        self.roads = road_cells(self.mapped_roads())
        self.scenario['forbidden_barrier_cells'] = [list(c) for c in sorted(self.roads)]
        self.reset()

    def place_fire(self, cell: Cell) -> None:
        x,y = cell
        if not (0 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Fire must start on the map')
        if cell in {cell_at(c.station) for c in self.crews}:
            raise ValueError('Move the crew start before igniting that location')
        self.scenario['ignition_cells'] = [list(cell)]
        self.reset()

    def place_staging(self, cell: Cell) -> None:
        x,y = cell
        if not (0 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Crew start must stay on the map')
        nodes = {p for road in self.mapped_roads() for p in road.points}
        origin = min(nodes,key=lambda p:math.dist(p,cell))
        origin_cell = cell_at(origin)
        if any(max(abs(origin_cell[0]-ix),abs(origin_cell[1]-iy))<=1 for ix,iy in self.scenario['ignition_cells']):
            raise ValueError('Crew start is too close to the initial fire')
        self.staging = origin
        self.roads = road_cells(self.mapped_roads())
        self.scenario['forbidden_barrier_cells'] = [list(c) for c in sorted(self.roads)]
        self.reset()

    def place_crew_start(self, index: int, cell: Cell) -> None:
        """Move one selected truck's station and restart the incident."""
        if not 0 <= index < self.fleet_size:
            raise ValueError('Unknown truck')
        x,y = cell
        if not (0 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Crew start must stay on the map')
        nodes = {p for road in self.mapped_roads() for p in road.points}
        origin = min(nodes,key=lambda p:(math.dist(p,cell),p))
        ox,oy = cell_at(origin)
        if any(max(abs(ox-ix),abs(oy-iy)) <= 1 for ix,iy in self.scenario['ignition_cells']):
            raise ValueError('Crew start is too close to the initial fire')
        stations = list(self.crew_starts or tuple(c.station for c in self.crews))
        stations[index] = origin
        self.crew_starts = tuple(stations)
        self.staging = stations[0]
        self.roads = road_cells(self.mapped_roads())
        self.scenario['forbidden_barrier_cells'] = [list(c) for c in sorted(self.roads)]
        self.reset()

    def _fighting_fire(self) -> bool:
        return self.crew_destination == 'Active fire'

    def send_crew(self, target: Point, name: str, prediction: Forecast, *, threshold: float = .5) -> None:
        self.navigation_horizon, self.navigation_samples = prediction.horizon, prediction.samples
        self.route_threshold = threshold
        # Keep this update's traveled geometry when arrival immediately assigns
        # another job. The renderer still needs it to animate the arrival.
        if self.crew_step != self.motion_tick:
            self.crew_travelled = []
        self.crew_travel_credit = 0.0
        path = self.route(
            target, prediction, threshold=threshold, approach_fire=(name == 'Active fire'),
        )
        self.crew_target = target
        self.crew_destination = name
        self.crew_path = path
        self.crew_status = 'Moving' if path and len(path)>1 else 'Arrived' if path else 'Blocked'
        self.crew_step = self.motion_tick
        if self.crew_status == 'Arrived':
            self._refresh_watering_status(prediction, threshold=threshold)
            if self.crew_status == 'Watering':
                self.apply_watering()

    def update_crew(self, prediction: Forecast, *, threshold: float = .5) -> None:
        """Revalidate current roads; consume movement only once per model tick."""
        if self.crew_target is None:
            return
        elapsed = max(0,self.motion_tick-self.crew_step)
        self.crew_step = self.motion_tick
        if self.crew_status == 'Watered' and not self.fire_in_reach():
            if not elapsed or not self._refresh_watering_status(prediction,threshold=threshold):
                return
        if self.crew_status == 'Watering':
            if not elapsed or not self._refresh_watering_status(prediction,threshold=threshold):
                return
        fighting = self._fighting_fire()
        if fighting and elapsed:
            if self.fire_in_reach():
                self.crew_status = 'Watering'
                self.crew_path = [self.crew_position]
                self.apply_watering()
                return
            tx,ty = cell_at(self.crew_target)
            target_has_fire = any(max(abs(int(x)-tx),abs(int(y)-ty)) <= self.water_radius
                                  for y,x in np.argwhere(self.sim.grid == CellState.BURNING))
            if not target_has_fire:
                mission = self.plan_mission(prediction,threshold=threshold)
                if mission is None:
                    self.crew_status = 'Blocked'
                    self.crew_path = None
                    self.crew_travel_credit = 0.0
                    return
                self.crew_target,self.crew_destination,reason = mission
                self.crew_path = None
                self._explain(reason)
        if (not fighting and self.crew_status in ('Arrived', 'Watering', 'Watered')
                and cell_at(self.crew_position) == cell_at(self.crew_target)):
            self.crew_path = [self.crew_position]
            if self.fire_in_reach():
                self.crew_travel_credit = 0.0
                self.crew_status = 'Watering'
                if elapsed:
                    self.apply_watering()
            elif elapsed:
                self._refresh_watering_status(prediction, threshold=threshold)
            return
        path = self.route(self.crew_target,prediction,threshold=threshold,approach_fire=fighting)
        if not path and fighting:
            approach = self.fire_approach_target(prediction,threshold=threshold)
            if approach is not None:
                self.crew_target,self.crew_destination = approach
                path = self.route(self.crew_target,prediction,threshold=threshold,approach_fire=True)
        changed = self.crew_path is not None and path != self.crew_path
        if not path:
            self.crew_path = None
            self.crew_status = 'Blocked'
            self.crew_travel_credit = 0.0
            return
        if elapsed and len(path)>1:
            budget = self.vehicle_feet_per_step/self.feet_per_cell*elapsed+self.crew_travel_credit
            spent,index = 0.0,0
            travelled = [self.crew_position]
            for edge in route_edges(self.mapped_roads(),path,self.closures):
                if spent+edge.travel_cost>budget:
                    break
                spent += edge.travel_cost
                index += 1
                self.crew_position = path[index]
                travelled.append(self.crew_position)
                if fighting and self.fire_in_reach():
                    break
            self.crew_travelled = travelled
            self.crew.distance_ft += route_length(travelled)*self.feet_per_cell
            if len(travelled)>1:
                self.crew.heading = (travelled[-1][0]-travelled[0][0],
                                     travelled[-1][1]-travelled[0][1])
            path = path[index:]
            # Preserve sub-edge progress at large map scales / slow paces.
            self.crew_travel_credit = max(0.0,budget-spent) if len(path)>1 else 0.0
        self.crew_path = path
        if fighting and self.fire_in_reach():
            self.crew_travel_credit = 0.0
            self.crew_status = 'Watering'
            self.crew_path = [self.crew_position]
            if elapsed:
                self.apply_watering()
            return
        rerouted = changed or (not elapsed and self.crew_status == 'Rerouted')
        self.crew_status = 'Arrived' if len(path)==1 else 'Rerouted' if rerouted else 'Moving'
        if self.crew_status == 'Arrived' and elapsed:
            self._refresh_watering_status(prediction,threshold=threshold)
            if self.crew_status == 'Watering':
                self.apply_watering()

    def crew_neighborhood(self, *, radius: int | None = None) -> set[Cell]:
        """Grid cells within Chebyshev distance ``radius`` of the crew."""
        r = self.water_radius if radius is None else radius
        cx, cy = cell_at(self.crew_position)
        cells: set[Cell] = set()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x, y = cx + dx, cy + dy
                if 0 <= x < self.sim.width and 0 <= y < self.sim.height:
                    cells.add((x, y))
        return cells

    def fire_in_reach(self, *, radius: int | None = None) -> bool:
        """True when active fire sits inside the watering radius."""
        neighborhood = self.crew_neighborhood(radius=radius)
        grid = self.sim.grid
        return any(int(grid[y, x]) == CellState.BURNING for x, y in neighborhood)

    def _refresh_watering_status(self, prediction: Forecast | None = None,
                                 *, threshold: float = 0.5) -> bool:
        """Update Arrived/Watering/Watered. Returns True if a chase retarget fired."""
        if self.crew_status in ('Moving', 'Rerouted', 'Blocked', 'At staging'):
            return False
        if self.fire_in_reach():
            self.crew_status = 'Watering'
            return False
        still_burning = bool(np.any(self.sim.grid == CellState.BURNING))
        if self._fighting_fire() and still_burning and prediction is not None:
            nxt = self.plan_mission(prediction, threshold=threshold)
            if nxt is not None and cell_at(nxt[0]) != cell_at(self.crew_position):
                self.crew_target, self.crew_destination = nxt[:2]
                path = self.route(
                    self.crew_target, prediction, threshold=threshold, approach_fire=True,
                )
                if path:
                    self._explain(nxt[2])
                    self.crew_status = 'Moving'
                    self.crew_path = path
                    self.crew_step = self.motion_tick
                    # Keep autoplay alive across hose → drive → hose.
                    return True
            self.crew_status = 'Watered' if self.crew_neighborhood() & self.watered_cells else 'Arrived'
            self.crew_path = [self.crew_position]
            return False
        if self.crew_neighborhood() & self.watered_cells:
            self.crew_status = 'Watered'
        else:
            self.crew_status = 'Arrived'
        return False

    def apply_watering(self) -> int:
        """Spend one pulse only on currently burning cells within hose reach."""
        if self.crew_status not in ('Arrived', 'Watering', 'Watered'):
            return 0
        flames = {cell for cell in self.crew_neighborhood()
                  if self.sim.grid[cell[1],cell[0]] == CellState.BURNING}
        if not flames:
            if self.crew_status == 'Watering':
                self.crew_status = 'Watered' if self.crew_neighborhood() & self.watered_cells else 'Arrived'
            return 0
        if self.water <= 0:
            self.crew_status = 'Out of water'
            return 0
        crew = self.crew
        self._record_asset_exposure()
        if crew.spray_origin != crew.position:
            crew.fresh_wet_cells.clear()
        crew.fresh_wet_cells.update(flames - self.watered_cells)
        for x,y in flames:
            self._fire_reached[y,x] = True
            self.sim.grid[y,x] = CellState.FUEL
            self.sim._burn_age[y,x] = 0
            self.sim.moisture_map[y,x] = self.water_moisture
        self.watered_cells.update(flames)
        self.protected_assets.update(a.id for a in self.assets if a.cell in flames)
        self.extinguished += len(flames)
        self.water -= 1
        crew.spray_origin = crew.position
        crew.spray_target = min(flames,key=lambda c:(math.dist(c,crew.position),c))
        crew.spray_tick = self.motion_tick
        self.crew_status = 'Watering' if self.water else 'Out of water'
        self.revision += 1
        return len(flames)

    def _team_fire_slice(self, burning: list[Cell]) -> tuple[set[Cell], set[Cell]]:
        """Split the map into equal zones per truck; clear zones help teammates."""
        covered_by_others: set[Cell] = set()
        burning_set = set(burning)
        for i, crew in enumerate(self.crews):
            if i == self.active or crew.water <= 0 or crew.status in ('Blocked', 'Out of water'):
                continue
            if crew.destination != 'Active fire':
                continue
            ref = cell_at(crew.position) if crew.status == 'Watering' else (
                cell_at(crew.target) if crew.target is not None else None
            )
            if ref is None:
                continue
            rx, ry = ref
            for fx, fy in burning:
                if max(abs(fx - rx), abs(fy - ry)) <= self.water_radius:
                    covered_by_others.add((fx, fy))

        active_crews = [
            i for i, c in enumerate(self.crews)
            if c.water > 0 and c.status != 'Out of water'
        ]
        if len(active_crews) <= 1 or self.active not in active_crews or not burning:
            return burning_set, covered_by_others

        xs = [self.crews[i].station[0] for i in active_crews]
        ys = [self.crews[i].station[1] for i in active_crews]
        use_y = (max(ys) - min(ys)) >= (max(xs) - min(xs))
        span = self.sim.height if use_y else self.sim.width

        ordered_crews = sorted(
            active_crews,
            key=lambda i: (self.crews[i].station[1] if use_y else self.crews[i].station[0], i),
        )
        rank = ordered_crews.index(self.active)
        k = len(ordered_crews)
        lo = (rank * span) / k
        hi = ((rank + 1) * span) / k
        zone_fire = {
            (x, y) for x, y in burning
            if lo <= (y if use_y else x) < hi or (rank == k - 1 and (y if use_y else x) >= hi)
        }
        return zone_fire, covered_by_others

    def fire_approach_target(self, prediction: Forecast, *, threshold: float = .5,
                             toward: Cell | None = None) -> tuple[Point,str] | None:
        """Attack nearby live flanks, splitting the remaining fire among trucks."""
        burning = [(int(x),int(y)) for y,x in np.argwhere(self.sim.grid==CellState.BURNING)]
        if not burning:
            return None
        focus = toward or self.fire_head() or burning[0]
        blocked = route_hazards(self.sim,prediction,threshold=threshold,tight=True)
        others = [cell_at(c.target) for i,c in enumerate(self.crews)
                  if i != self.active and c.target is not None and c.destination == 'Active fire']
        my_slice, covered_by_others = self._team_fire_slice(burning)
        nodes = {p for road in self.navigation_roads() for p in road.points}
        burning_set = set(burning)
        # Dense road sampling shares grid cells. Compute hose coverage once per
        # cell, rather than scanning every burning cell for every road point.
        coverage_by_cell = {
            (cx,cy): [(x,y)
                      for y in range(cy-self.water_radius,cy+self.water_radius+1)
                      for x in range(cx-self.water_radius,cx+self.water_radius+1)
                      if (x,y) in burning_set]
            for cx,cy in {cell_at(p) for p in nodes}
        }
        coverage = {p:coverage_by_cell[cell_at(p)] for p in nodes if cell_at(p) not in blocked}
        candidates = [p for p,flames in coverage.items() if flames]

        fc_x = sum(x for x, _ in burning) / len(burning)
        fc_y = sum(y for _, y in burning) / len(burning)
        cx, cy = self.crew_position
        wind_a = math.radians(self.sim.params.wind_direction_deg)
        wx, wy = math.cos(wind_a), math.sin(wind_a)
        active_crews = [
            i for i, c in enumerate(self.crews)
            if c.water > 0 and c.status not in ('Blocked', 'Out of water')
        ]
        sneak_cells = {
            (fx, fy) for fx, fy in burning
            if self.sim.params.wind_speed > 0 and any(
                c.water > 0 and c.status not in ('Blocked', 'Out of water')
                and ((fx - c.position[0]) * wx + (fy - c.position[1]) * wy) >= -0.5
                for c in self.crews
            )
        }
        my_sneak_cells = {
            cell for cell in sneak_cells
            if not active_crews or min(
                active_crews,
                key=lambda i: (math.dist(self.crews[i].position, cell), i),
            ) == self.active
        }

        min_wind = min(x * wx + y * wy for x, y in burning)

        def is_behind(p: Point) -> bool:
            if self.sim.params.wind_speed > 0:
                return (p[0] * wx + p[1] * wy) < min_wind
            return (p[0] - fc_x) * (cx - fc_x) + (p[1] - fc_y) * (cy - fc_y) < -2.0

        hx,hy = self.crew.heading
        h_norm = math.hypot(hx, hy)

        def position_score(p: Point) -> tuple:
            flames = coverage[p]
            uncovered = [f for f in flames if f not in covered_by_others]
            sneak_uncovered = [f for f in uncovered if f in my_sneak_cells]
            uncovered_in_slice = [f for f in uncovered if f in my_slice]
            in_slice = [f for f in flames if f in my_slice]
            crowded = sum(max(abs(p[0]-o[0]),abs(p[1]-o[1])) <= self.water_radius for o in others)
            tier = 0 if uncovered_in_slice else (1 if uncovered else (2 if in_slice else 3))
            cover_count = len(uncovered_in_slice) if uncovered_in_slice else len(uncovered)
            lead_wind = max((f[0] * wx + f[1] * wy) for f in (uncovered or flames))
            p_dist = math.dist(p, self.crew_position)
            nearby_leftover = bool(uncovered) and p_dist <= 2*self.water_radius
            # Asset priority helps choose a useful flank, without making a
            # small improvement in proximity outweigh a large driving detour.
            asset_gap = min(min(math.dist(f,focus) for f in flames),2*self.water_radius) if toward is not None else 0.0
            reverses = (
                1 if (h_norm > 0.5 and p_dist > self.water_radius
                      and ((p[0] - cx) * hx + (p[1] - cy) * hy) < -0.5 * p_dist * h_norm)
                else 0
            )
            return (
                0 if nearby_leftover else (1 if sneak_uncovered else 2),
                tier,
                crowded,
                round(p_dist+asset_gap,2),
                round(p_dist, 2),
                min(math.dist(f,focus) for f in flames),
                reverses,
                -round(lead_wind, 2),
                -cover_count,
                p,
            )

        front = [p for p in candidates if not is_behind(p)]
        for node in sorted(front, key=position_score):
            if self.route(node,prediction,threshold=threshold,approach_fire=True):
                return node,'Active fire'
        # A missed burning flank still needs help. Wind-facing preference must
        # not strand Random when its reachable attack positions are upwind.
        behind = [p for p in candidates if is_behind(p)]
        for node in sorted(behind, key=position_score):
            if self.route(node,prediction,threshold=threshold,approach_fire=True):
                return node,'Active fire'
        return None

    def set_scenario(self, name: str) -> None:
        if name not in SCENARIOS:
            raise ValueError(f'Unknown scenario: {name}')
        self._fresh_scenario(SCENARIOS[name])
        self.scenario_name = name
        self.weather_day = None
        self.reset()

    def apply_weather_day(self, day: dict[str, Any]) -> None:
        """Run the town under one real FireCube day's wind, humidity, heat and rain."""
        self._fresh_scenario(weather_to_ca(day))
        self.scenario_name = f"FireCube {day['date']}"
        self.weather_day = day
        self.reset()

    def _fresh_scenario(self, conditions: dict[str, Any]) -> None:
        ignition = self.scenario['ignition_cells']
        self.scenario = coastal_scenario()
        self.scenario['ignition_cells'] = ignition
        self.scenario['priority_cells'] = [list(a.cell) for a in self.assets]
        self.scenario['fuel_cells'] = [list(a.cell) for a in self.assets]
        self.scenario['forbidden_barrier_cells'] = [list(c) for c in sorted(self.roads)]
        self.scenario.update(conditions)

    def advance(self, ticks: int = 1) -> None:
        """Advance complete fire/vehicle/suppression steps, including batch runs."""
        if ticks<1:
            raise ValueError('ticks must be positive')
        for _ in range(ticks):
            previous_tick = self.motion_tick
            self._fire_reached |= np.isin(self.sim.grid,(CellState.BURNING,CellState.BURNED))
            self._record_asset_exposure()
            previous_extent = self._fire_extent()
            for crew in self.crews:
                crew.spray_origin = None
                crew.spray_target = None
                crew.spray_tick = -1
                crew.fresh_wet_cells.clear()
            for self.active in range(len(self.crews)):
                self.crew_travelled = []
                if self.crew_status in ('Arrived','Watering'):
                    self.apply_watering()
            self.sim.run_until_extinguished(max_steps=1)
            new_fire = (self.sim.grid==CellState.BURNING) & ~self._fire_reached
            self.fire_growth_acres = float(new_fire.sum())*self.feet_per_cell**2/43560
            self._fire_reached |= np.isin(self.sim.grid,(CellState.BURNING,CellState.BURNED))
            self._record_asset_exposure()
            self.fire_advance_ft = max(0.0,self._fire_extent()-previous_extent)*self.feet_per_cell
            self.motion_tick += 1
            prediction: Forecast | None = None
            for self.active in range(len(self.crews)):
                if self.crew_status in ('Arrived','Watering'):
                    self.apply_watering()
                if self.crew_target is not None or self.auto_dispatch:
                    # One shared forecast per tick: the trucks plan against the same outlook.
                    prediction = prediction or self.get_forecast(
                        horizon=self.navigation_horizon, samples=self.navigation_samples)
                    self.update_crew(prediction,threshold=self.route_threshold)
                    if self.auto_dispatch:
                        self.auto_step(prediction,threshold=self.route_threshold)
            self.active = 0
            for crew in self.crews:
                if crew.spray_tick == previous_tick:
                    crew.spray_tick = self.motion_tick
            self._finish_response_if_out()

    def _finish_response_if_out(self) -> None:
        """Finish attack missions, including an initial pulse that needs no tick."""
        if np.any(self.sim.grid==CellState.BURNING):
            return
        self.running = False
        for crew in self.crews:
            if crew.destination != 'Active fire':
                continue
            crew.target = None
            crew.destination = ''
            crew.path = None
            crew.travel_credit = 0.0
            crew.status = 'Standing by' if crew.water else 'Out of water'
            crew.mission_reason = 'Fire out: standing by'
            crew.spray_origin = crew.spray_target = None
            crew.spray_tick = -1

    def fleet_busy(self) -> bool:
        return any(c.status in ('Moving', 'Rerouted', 'Watering') for c in self.crews)

    def start_response(self) -> None:
        """Start coordinated dispatch and playback without advancing model time."""
        self.auto_dispatch = True
        self.running = bool(np.any(self.sim.grid == CellState.BURNING)) or self.fleet_busy()
        if not self.running:
            return
        prediction = self.get_forecast(horizon=self.navigation_horizon,
                                       samples=self.navigation_samples)
        selected = self.active
        try:
            for self.active in range(len(self.crews)):
                self.auto_step(prediction, threshold=self.route_threshold)
        finally:
            self.active = selected
        self._finish_response_if_out()
        self.last_tick_at = time.monotonic()

    def toggle_playback(self) -> None:
        active = bool(np.any(self.sim.grid == CellState.BURNING)) or self.fleet_busy()
        self.running = not self.running and active
        self.last_tick_at = time.monotonic()

    def tick_due(self, *, now: float | None = None) -> bool:
        """A control interaction must not count as another animation tick."""
        current = time.monotonic() if now is None else now
        # Vehicle pace must not silently accelerate the fire's playback clock.
        interval = 0.55
        if not self.running or current - self.last_tick_at < interval:
            return False
        self.advance()
        self.last_tick_at = current
        return True

    def _strategy_layout(self, strategy: str, k: int,
                         ga_config: GAConfig | None = None) -> tuple[list[Cell], float | None]:
        if strategy not in STRATEGIES.values():
            raise ValueError(f'Unknown strategy: {strategy}')
        if k < 0:
            raise ValueError('budget must be nonnegative')
        if strategy == 'none' or k == 0:
            return [], None
        if strategy == 'random':
            legend_ban = [[x, y] for x in range(30) for y in range(3)]
            forbidden = (self.scenario['ignition_cells'] + self.scenario['nonburnable_cells']
                         + self.scenario['forbidden_barrier_cells'] + legend_ban)
            return random_chromosome(self.sim.width, self.sim.height, k,
                                     np.random.default_rng(11), forbidden=forbidden, size=k), None
        config = ga_config or GAConfig(pop_size=6, generations=4, steps=18)
        config = replace(config, k=k, ca_seed=int(self.scenario['seed']), priority_weight=2.0)
        result = evolve(self.scenario, seed=7, config=config,
                        priority_cells=[a.cell for a in self.assets])
        self.last_ga = result
        return list(result.best_chromosome), result.best_fitness

    def apply_strategy(self, strategy: str, k: int) -> None:
        """Apply any containment strategy to this incident's starting conditions."""
        barriers, fitness = self._strategy_layout(strategy, k)
        self.barriers, self.ga_fitness = barriers, fitness
        self.strategy, self.budget = strategy, k
        self.route_algorithm = 'astar' if strategy == 'ga' else 'random'
        self.route_metric = 'distance'
        self.comparison = []
        self.restart()

    def compare_strategies(self, *, ga_config: GAConfig | None = None) -> list[dict[str, Any]]:
        """Compare identical starting conditions without changing the live fire."""
        rows = []
        self.running = False
        for label, strategy in STRATEGIES.items():
            started = time.perf_counter()
            barriers, fitness = self._strategy_layout(strategy, self.budget, ga_config)
            sim = simulation_from_scenario(self.scenario, barrier_cells=barriers)
            sim.run_until_extinguished()
            affected = [a for a in self.assets if sim.grid[a.cell[1], a.cell[0]] in
                        (CellState.BURNING, CellState.BURNED)]
            rows.append({'Strategy': label, 'Fuel ignited (%)': round(sim.burned_fraction()*100, 1),
                         'Assets reached': len(affected),
                         'Demo value reached ($)': sum(a.value for a in affected),
                         'Firebreak cells': len(barriers), 'Fitness': fitness,
                         'Runtime (s)': round(time.perf_counter()-started, 2)})
        self.comparison = rows
        return rows

    def navigation_roads(self) -> tuple[Road, ...]:
        """Both strategies use the same physical network."""
        return self.mapped_roads()

    def route(self, target: Point, prediction: Forecast, *, threshold: float = 0.5,
              approach_fire: bool = False) -> list[Point] | None:
        blocked = route_hazards(self.sim, prediction, threshold=threshold, tight=True)
        blocked.update(tuple(c) for c in self.scenario['nonburnable_cells'])
        blocked.discard(cell_at(self.crew_position))
        if not approach_fire and self.route_algorithm != 'random':
            blocked |= self.unsafe_forecast_cells(prediction, blocked, threshold=threshold)
        if self.route_algorithm == 'random' and self.crew_path:
            path = self.crew_path
            if path[0] == self.crew_position and path[-1] == target:
                try:
                    edges = route_edges(self.navigation_roads(),path,self.closures)
                    if not any(edge.footprint & blocked for edge in edges):
                        return list(path)
                except ValueError:
                    pass
        return find_route(self.navigation_roads(), self.crew_position, target, blocked, self.closures,
                          algorithm=self.route_algorithm,metric=self.route_metric)

    def unsafe_forecast_cells(self, prediction: Forecast, blocked: set[Cell], *,
                              threshold: float = .5) -> set[Cell]:
        """Forecast cells the crew could not clear before the modeled fire.

        Crews defend structures ahead of a fire when they can get there first:
        a likely-burn cell stays open only if the crew's road ETA plus a safety
        margin comes before the fire's mean modeled arrival. This is a
        simulation rule, not a safety standard.
        """
        likely = {(int(x), int(y)) for y, x in np.argwhere(prediction.probability >= threshold)}
        if not likely:
            return set()
        roads = self.mapped_roads()
        reach = search_roads(roads, self.crew_position, blocked, self.closures,
                             algorithm='dijkstra', metric='travel')
        graph = road_graph(roads)
        eta: dict[Cell, float] = {}
        for node, cost in reach.costs.items():
            for edge in graph.get(node, ()):
                if edge.road in self.closures:
                    continue
                done = cost + edge.travel_cost
                for cell in edge.footprint | {cell_at(node), cell_at(edge.end)}:
                    eta[cell] = min(eta.get(cell, math.inf), done)
        per_step = self.vehicle_feet_per_step / self.feet_per_cell
        unsafe = set()
        for x, y in likely:
            steps = eta.get((x, y), math.inf) / per_step
            if not prediction.arrival[y, x] > steps + SAFETY_STEPS:  # NaN arrival counts as unsafe
                unsafe.add((x, y))
        return unsafe

    def _safe_blocked(self, prediction: Forecast, threshold: float) -> set[Cell]:
        blocked = route_hazards(self.sim, prediction, threshold=threshold, tight=True)
        blocked.update(tuple(c) for c in self.scenario['nonburnable_cells'])
        return blocked | self.unsafe_forecast_cells(prediction, blocked, threshold=threshold)

    def plan_mission(self, prediction: Forecast, *, threshold: float = .5
                     ) -> tuple[Point,str,str] | None:
        """Both modes attack live fire, focusing on the highest-priority threatened asset."""
        if self.water <= 0:
            return None
        threatened = [r for r in rank_assets(self.assets,self.sim,prediction)
                      if r.status in ('Threatened','Burning') and r.score > 0]
        priority = threatened[0].asset if threatened else None
        approach = self.fire_approach_target(prediction,threshold=threshold,
                                             toward=priority.cell if priority else self.fire_head())
        if approach is None:
            return None
        focus = f'asset {ord(priority.id)-64}' if priority else 'the advancing fire'
        method = 'Random road route' if self.strategy == 'random' else 'A* shortest road route'
        return approach[0],approach[1],f'{method}: attack active fire threatening {focus}'

    def fire_head(self) -> Cell | None:
        """The burning cell furthest downwind: where the fire spreads fastest."""
        fire = np.argwhere(self.sim.grid == CellState.BURNING)
        if not len(fire):
            return None
        a = math.radians(self.sim.params.wind_direction_deg)
        y, x = fire[int(np.argmax(fire[:, 1] * math.cos(a) + fire[:, 0] * math.sin(a)))]
        return int(x), int(y)

    def _initial_attack_truck(self) -> bool:
        """True when no other truck is on the fire and this one is closest to it."""
        if any(c.destination == 'Active fire' and c.status not in ('Blocked', 'Out of water')
               for i, c in enumerate(self.crews) if i != self.active):
            return False
        fire = np.argwhere(self.sim.grid == CellState.BURNING)
        def gap(c: Crew) -> float:
            x, y = cell_at(c.position)
            return float(np.min(np.maximum(abs(fire[:, 1] - x), abs(fire[:, 0] - y))))
        free = [i for i, c in enumerate(self.crews) if c.water > 0]
        return bool(free) and min(free, key=lambda i: gap(self.crews[i])) == self.active

    def _explain(self, reason: str) -> None:
        """Current reason, plus a short step-stamped log for the live demo."""
        self.mission_reason = reason
        who = f'{self.crew.id}: ' if len(self.crews) > 1 else ''
        entry = f'Step {self.motion_tick}: {who}{reason}'
        if not any(d.split(': ', 1)[1] == who + reason for d in self.decisions[-len(self.crews):]):
            self.decisions = (self.decisions + [entry])[-12:]

    def auto_step(self, prediction: Forecast, *, threshold: float = .5) -> bool:
        """Give an idle crew its next job. Returns True when a new job started."""
        if self.water <= 0:
            self.crew_status = 'Out of water'
            return False
        idle = self.crew_status in ('At staging', 'Arrived', 'Watered', 'Blocked')
        # A building already burning is no longer worth driving to.
        lost = self.crew_status in ('Moving', 'Rerouted') and any(
            a.name == self.crew_destination
            and int(self.sim.grid[a.cell[1], a.cell[0]]) in (CellState.BURNING, CellState.BURNED)
            for a in self.assets)
        if not (idle or lost):
            return False
        # Hold an arrived building if active fire is still close by.
        if (self.crew_status in ('Arrived', 'Watered')
                and any(a.name == self.crew_destination and a.id not in self.protected_assets
                        for a in self.assets)):
            cx, cy = cell_at(self.crew_position)
            fire_coords = np.argwhere(self.sim.grid == CellState.BURNING)
            if len(fire_coords) and int(np.min(np.maximum(abs(fire_coords[:, 1] - cx), abs(fire_coords[:, 0] - cy)))) <= self.water_radius + 2:
                return False
        mission = self.plan_mission(prediction, threshold=threshold)
        if mission is None:
            if self.crew_status in ('Arrived', 'Watered') and not np.any(self.sim.grid == CellState.BURNING):
                self._explain('Fire out: standing by')
            return False
        target, name, reason = mission
        if cell_at(target) == cell_at(self.crew_position) and name == self.crew_destination:
            return False
        self.send_crew(target, name, prediction, threshold=threshold)
        self._explain(reason)
        return self.crew_status in ('Moving', 'Rerouted', 'Watering')

    def explain_layout(self) -> dict[str, Any]:
        """Plain reasons for the current firebreak plan, for the live demo."""
        from fireguard.ga.fitness import FitnessWeights, evaluate_chromosome
        weights = FitnessWeights(burned=1.0, priority=2.0, over_budget=1.0)
        forbidden = (self.scenario['ignition_cells'] + self.scenario['nonburnable_cells']
                     + self.scenario['forbidden_barrier_cells'])
        def score(cells: list[Cell]) -> dict[str, float]:
            r = evaluate_chromosome(self.scenario, cells, k=self.budget, priority_cells=[a.cell for a in self.assets],
                                    weights=weights, ca_seed=int(self.scenario['seed']), forbidden=forbidden)
            return {'Burned (%)': round(r.burned_fraction*100, 1),
                    'Buildings burned (%)': round(r.priority_hit_fraction*100, 1),
                    'Fitness (lower is better)': round(r.fitness, 3)}
        random_cells, _ = self._strategy_layout('random', self.budget)
        rows = [{'Layout': 'Random firebreaks', **score(random_cells)}]
        label = {'none': 'No firebreaks', 'random': 'Random firebreaks', 'ga': 'GA firebreaks'}[self.strategy]
        if self.strategy not in ('none', 'random'):
            rows.append({'Layout': label, **score(list(self.barriers))})
        n = len(self.barriers)
        summary = {
            'none': 'No firebreaks placed.',
            'random': f'Control group: {n} firebreak cells dropped at random, with the same budget as the GA. '
                      'No reasoning is involved, so it shows whether the GA\'s choices really matter.',
            'ga': '',
        }[self.strategy]
        history = None
        ga = self.last_ga
        if self.strategy == 'ga' and ga is not None:
            cfg = ga.config
            summary = (f'Genetic algorithm: started from {cfg.pop_size} random layouts of up to {self.budget} cells, '
                       f'then for {cfg.generations} generations kept the fittest (tournament selection), mixed pairs '
                       f'(crossover) and nudged cells (mutation): {ga.evaluations} layouts tried, each scored by running '
                       f'the fire model. Fitness = burned share + 2 × share of buildings burned '
                       f'(+ a penalty over budget); lower is better.')
            history = {'Best layout': list(ga.history), 'Population average': list(ga.mean_history)}
        ix = sum(c[0] for c in self.scenario['ignition_cells']) / len(self.scenario['ignition_cells'])
        iy = sum(c[1] for c in self.scenario['ignition_cells']) / len(self.scenario['ignition_cells'])
        angle = math.radians(float(self.scenario['wind_direction_deg']))
        cells = []
        for x, y in self.barriers:
            dx, dy = x - ix, y - iy
            norm = math.hypot(dx, dy) or 1.0
            along = (dx*math.cos(angle) + dy*math.sin(angle)) / norm
            side = ('downwind of the fire' if along > .4 else 'on the fire\'s flank' if along > -.4
                    else 'upwind of the fire')
            asset = min(self.assets, key=lambda a: math.dist(a.cell, (x, y)))
            between = math.dist((x, y), asset.cell) < math.dist((ix, iy), asset.cell) and math.dist((ix, iy), (x, y)) < math.dist((ix, iy), asset.cell)
            cells.append({'Cell': f'({x}, {y})',
                          'Where it sits': f'{side}, {math.dist((x, y), asset.cell):.0f} cells from {asset.name}'
                                          + (', between the fire and it' if between else '')})
        return {'summary': summary, 'scores': rows, 'cells': cells, 'history': history}

    def plan_firebreaks(self, k: int) -> None:
        if self.sim.step_index != 0:
            raise ValueError('Reset the incident before planning firebreaks')
        self.apply_strategy('ga', k)
