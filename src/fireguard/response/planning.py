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
)
from fireguard.data.firecube_weather import weather_to_ca

Cell = tuple[int, int]
# Steps of lead time a crew needs over the modeled fire to enter its forecast path.
SAFETY_STEPS = 2


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    kind: str
    cell: Cell
    value: int
    occupants: int
    criticality: float = 1.0


ASSETS = (
    Asset('A', 'Cedar homes', '12 homes', (22, 16), 6_600_000, 36),
    Asset('B', 'Ridge school', 'School / shelter', (34, 16), 9_200_000, 120, 1.5),
    Asset('C', 'Eastside clinic', 'Medical facility', (34, 6), 12_500_000, 45, 2.0),
    Asset('D', 'North substation', 'Power infrastructure', (22, 6), 4_800_000, 2, 1.7),
    Asset('E', 'Water works', 'Water infrastructure', (34, 28), 7_400_000, 8, 1.8),
    Asset('F', 'Coastal homes', '8 homes', (10, 28), 4_200_000, 24),
)
ROAD_ROWS = {'North road': 6, 'Valley road': 16, 'South road': 28}
ROAD_COLS = {'Coast road': 10, 'Cedar road': 22, 'Ridge road': 34, 'East access': 44}
STAGING: Cell = (44, 28)


# Fire stations for trucks 2 and 3; truck 1 uses the editable crew start.
STATIONS: tuple[Cell, ...] = ((10, 6), (22, 28))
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
    resume_fight: bool = False


T = TypeVar('T')


class _ActiveCrew(Generic[T]):
    """``session.crew_status`` etc. read and write the truck being updated."""
    def __set_name__(self, owner: type, name: str) -> None:
        self.attr = name.removeprefix('crew_')

    def __get__(self, obj: Any, owner: Any = None) -> T:
        return getattr(obj.crew, self.attr)

    def __set__(self, obj: Any, value: T) -> None:
        setattr(obj.crew, self.attr, value)


@dataclass(frozen=True)
class Hydrant:
    id: str
    cell: Cell
    supply: str = 'Unverified demo supply'


HYDRANTS = tuple(Hydrant(f'H{i+1}',cell) for i,cell in enumerate(
    ((16,22),(28,22),(39,11),(28,11),(44,6),(22,28))))
SCENARIOS = {
    'Wind toward homes': {},
    'Calm conditions': {'wind_speed': 1.5, 'moisture': 0.2, 'p_h': 0.45, 'fuel_fraction': 0.8},
    'Dense dry fuel': {'wind_speed': 6.0, 'moisture': 0.02, 'p_h': 0.72, 'fuel_fraction': 0.98},
    'Wind toward ocean': {'wind_direction_deg': 180.0, 'wind_speed': 8.0},
}
STRATEGIES = {'No firebreaks': 'none', 'Random firebreaks': 'random', 'GA firebreaks': 'ga'}


def road_network() -> set[Cell]:
    return road_cells(demo_roads())


def coastal_scenario() -> dict[str, Any]:
    """Illustrative coast, buildings and roads, deliberately separate from Stage 7."""
    return {
        'id': 'coastal_response_demo', 'title': 'Cedar Bay',
        'grid_w': 48, 'grid_h': 34, 'fuel_fraction': 0.92,
        'ignition_cells': [[13, 14], [13, 15], [13, 16]],
        'priority_cells': [list(a.cell) for a in ASSETS],
        'fuel_cells': [list(a.cell) for a in ASSETS],
        'nonburnable_cells': [[x, y] for x in range(5) for y in range(34)],
        'forbidden_barrier_cells': [list(c) for c in sorted(road_network())],
        'wind_speed': 6.0, 'wind_direction_deg': 0.0, 'p_h': 0.68,
        'moisture': 0.08, 'burn_residence': 2, 'max_steps': 60, 'seed': 27,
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
        if status in ('Lost', 'Burning'):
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
    strategy: str = 'none'
    budget: int = 8
    running: bool = False
    revision: int = 0
    scenario_name: str = 'Wind toward homes'
    comparison: list[dict[str, Any]] = field(default_factory=list)
    last_tick_at: float = 0.0
    hydrants: tuple[Hydrant, ...] = HYDRANTS
    fleet_size: int = 1
    crews: list[Crew] = field(default_factory=list)
    active: int = 0
    motion_tick: int = 0
    feet_per_cell: float = 100.0
    staging: Point = STAGING
    watered_cells: set[Cell] = field(default_factory=set)
    # Hose lay plus stream: 3 cells = 300 modeled ft at the default scale.
    water_radius: int = 3
    # Saturated moisture → p_m = 0 in the CA, so wet cells cannot re-ignite.
    water_moisture: float = 1.0
    # Outer soak ring (radius + soak_extra) slows flanking without full extinguish.
    soak_extra: int = 1
    soak_moisture: float = 0.75
    extinguished: int = 0
    vehicle_feet_per_step: float = 800.0
    route_algorithm: str = 'astar'
    route_metric: str = 'travel'
    route_threshold: float = .5
    navigation_horizon: int = 16
    navigation_samples: int = 6
    # One unit is one hose pulse; the truck refills to full at a hydrant.
    tank_capacity: int = 16
    refill_level: int = 3
    auto_dispatch: bool = False
    protected_assets: set[str] = field(default_factory=set)
    weather_day: dict[str, Any] | None = None
    last_ga: Any = field(default=None, repr=False)
    decisions: list[str] = field(default_factory=list)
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
    resume_fight = _ActiveCrew[bool]()

    def __post_init__(self) -> None:
        self.sim = simulation_from_scenario(self.scenario)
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
        self.sim = simulation_from_scenario(self.scenario)
        self.barriers = []
        self.ga_fitness = None
        self.strategy = 'none'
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
        nodes = {p for road in self.mapped_roads() for p in road.points}
        def snap(cell: Cell) -> Point:
            return min(nodes, key=lambda p: math.dist(p, cell))
        stations = [self.staging] + [snap(s) for s in STATIONS]
        self.crews = [Crew(f'Truck {i+1}', st, st, self.tank_capacity)
                      for i, st in enumerate(stations[:self.fleet_size])]
        self.active = 0
        self.motion_tick = 0
        self.watered_cells = set()
        self.extinguished = 0
        self.protected_assets = set()
        self.decisions = []

    def get_forecast(self, *, horizon: int = 16, samples: int = 6) -> Forecast:
        key = (self.revision,self.sim.step_index,self.motion_tick,horizon,samples)
        if key != self._forecast_key or self._forecast_value is None:
            self._forecast_value = forecast(self.sim,horizon=horizon,samples=samples)
            self._forecast_key = key
        return self._forecast_value

    def mapped_roads(self) -> tuple[Road, ...]:
        return with_access_roads(tuple(a.cell for a in self.assets))

    def move_asset(self, asset_id: str, cell: Cell) -> None:
        """Relocating synthetic infrastructure starts a fresh, coherent scenario."""
        if not any(a.id == asset_id for a in self.assets):
            raise ValueError('Unknown building')
        x,y = cell
        occupied = {a.cell for a in self.assets if a.id != asset_id} | {h.cell for h in self.hydrants} | {cell_at(self.staging)}
        if not (5 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Buildings must stay on land')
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
        if not (5 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Fire must start on land')
        if cell == cell_at(self.staging):
            raise ValueError('Move the crew start before igniting that location')
        self.scenario['ignition_cells'] = [list(cell)]
        self.reset()

    def place_staging(self, cell: Cell) -> None:
        x,y = cell
        if not (5 <= x < self.sim.width and 0 <= y < self.sim.height):
            raise ValueError('Crew start must stay on land')
        nodes = {p for road in self.mapped_roads() for p in road.points}
        origin = min(nodes,key=lambda p:math.dist(p,cell))
        origin_cell = cell_at(origin)
        if any(max(abs(origin_cell[0]-ix),abs(origin_cell[1]-iy))<=1 for ix,iy in self.scenario['ignition_cells']):
            raise ValueError('Crew start is too close to the initial fire')
        self.staging = origin
        self.reset()

    def _fighting_fire(self) -> bool:
        return self.crew_destination == 'Active fire'

    def send_crew(self, target: Point, name: str, prediction: Forecast, *, threshold: float = .5) -> None:
        self.navigation_horizon, self.navigation_samples = prediction.horizon, prediction.samples
        self.route_threshold = threshold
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
            self._on_arrival()
            self._refresh_watering_status(prediction, threshold=threshold)
            if self.crew_status == 'Watering':
                self.apply_watering()

    def _on_arrival(self) -> None:
        """Hydrants refill the tank; a threatened building is pre-wet so it cannot ignite."""
        if self.crew_destination.endswith('hydrant'):
            self.water = self.tank_capacity
            self._explain(f'Tank refilled at {self.crew_destination}')
        elif any(a.name == self.crew_destination for a in self.assets) and not self.fire_in_reach():
            self.prewet()

    def update_crew(self, prediction: Forecast, *, threshold: float = .5) -> None:
        """Revalidate current roads; consume movement only once per model tick."""
        if self.crew_target is None:
            return
        elapsed = max(0,self.motion_tick-self.crew_step)
        self.crew_step = self.motion_tick
        if self.crew_status == 'Watered' and not self.fire_in_reach():
            if elapsed:
                self._refresh_watering_status(prediction,threshold=threshold)
            return
        if self.crew_status == 'Watering':
            if elapsed:
                self._refresh_watering_status(prediction,threshold=threshold)
            return
        fighting = self._fighting_fire()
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
        self.crew_status = 'Arrived' if len(path)==1 else 'Rerouted' if changed else 'Moving'
        if self.crew_status == 'Arrived' and elapsed:
            self._on_arrival()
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
            nxt = self.fire_approach_target(prediction, threshold=threshold)
            if nxt is not None and cell_at(nxt[0]) != cell_at(self.crew_position):
                self.crew_target, self.crew_destination = nxt
                path = self.route(
                    self.crew_target, prediction, threshold=threshold, approach_fire=True,
                )
                if path:
                    self.crew_status = 'Moving'
                    self.crew_path = path
                    self.crew_step = self.motion_tick
                    # Keep autoplay alive across hose → drive → hose.
                    return True
            self.crew_status = 'Blocked'
            self.crew_path = None
            return False
        if self.crew_neighborhood() & self.watered_cells:
            self.crew_status = 'Watered'
        else:
            self.crew_status = 'Arrived'
        return False

    def apply_watering(self) -> int:
        """Cool the local patch: saturate moisture and put out reachable flame.

        Hose core (``water_radius``): moisture → 1.0 (CA ``p_m = 0``, so these
        cells cannot re-ignite) and any BURNING cell becomes wet FUEL.
        Outer soak ring: raise moisture toward ``soak_moisture`` to slow flanks.
        Returns how many burning cells were extinguished this pulse.
        """
        if self.crew_status not in ('Arrived', 'Watering', 'Watered'):
            return 0
        if not self.fire_in_reach() and self.crew_status != 'Watering':
            return 0
        if self.water <= 0:
            self.crew_status = 'Out of water'
            return 0
        if not self.fire_in_reach(radius=self.water_radius + self.soak_extra + 1):
            return 0  # no flame close enough to matter: keep the water
        put_out = self._spray()
        # Mark watering whenever this pulse touched the fire zone (even if the
        # last nearby flame was just put out — chase logic runs afterward).
        if put_out or self.fire_in_reach() or self.watered_cells:
            self.crew_status = 'Watering'
        return put_out

    def prewet(self) -> bool:
        """Soak the ground around a building ahead of the fire (one pulse)."""
        if self.water <= 0:
            self.crew_status = 'Out of water'
            return False
        self._spray()
        core = self.crew_neighborhood()
        self.protected_assets |= {a.id for a in self.assets if a.cell in core}
        self.crew_status = 'Watered'
        return True

    def _spray(self) -> int:
        """One hose pulse at the crew position; uses one unit of water."""
        put_out = 0
        changed = False
        grid = self.sim.grid
        moist = self.sim.moisture_map
        level = float(np.clip(self.water_moisture, 0.0, 1.0))
        soak = float(np.clip(self.soak_moisture, 0.0, 1.0))
        core = self.crew_neighborhood()
        outer = self.crew_neighborhood(radius=self.water_radius + max(0, self.soak_extra))
        for x, y in outer - core:
            state = int(grid[y, x])
            if state in (CellState.EMPTY, CellState.BARRIER):
                continue
            changed |= float(moist[y,x]) < soak
            moist[y, x] = max(float(moist[y, x]), soak)
        for x, y in core:
            state = int(grid[y, x])
            if state == CellState.EMPTY or state == CellState.BARRIER:
                continue
            changed |= float(moist[y,x]) < level or (x,y) not in self.watered_cells
            moist[y, x] = max(float(moist[y, x]), level)
            self.watered_cells.add((x, y))
            if state == CellState.BURNING:
                grid[y, x] = CellState.FUEL
                self.sim._burn_age[y, x] = 0
                put_out += 1
        self.extinguished += put_out
        self.water -= 1
        if changed or put_out:
            self.revision += 1
        return put_out

    def fire_approach_target(self, prediction: Forecast, *, threshold: float = .5,
                             toward: Cell | None = None) -> tuple[Point,str] | None:
        """One Dijkstra search finds the nearest reachable road hose position.

        Each candidate must actually reach a flame from the road; a point behind
        a closure or across a broken route is never stitched into a shortcut.
        """
        burning = {(int(x),int(y)) for y,x in np.argwhere(self.sim.grid==CellState.BURNING)}
        if not burning:
            return None
        # Other trucks already on the fire: work a different stretch of it.
        others = [cell_at(c.target) for i, c in enumerate(self.crews)
                  if i != self.active and c.target is not None and c.destination == 'Active fire']
        spacing = 2 * self.water_radius + 1
        # Stopping the downwind head stops the spread; the tail is already burning out.
        toward = toward or self.fire_head()
        blocked = route_hazards(self.sim,prediction,threshold=threshold,tight=True)
        blocked.update(tuple(c) for c in self.scenario['nonburnable_cells'])
        result = search_roads(self.mapped_roads(),self.crew_position,blocked,self.closures,
                              algorithm='dijkstra',metric=self.route_metric)
        per_step = self.vehicle_feet_per_step / self.feet_per_cell
        candidates = []
        for node,cost in result.costs.items():
            cx,cy = cell_at(node)
            covered = [(x,y) for x,y in burning if max(abs(cx-x),abs(cy-y))<=self.water_radius]
            if not covered:
                continue
            # With a target, attack the flames closest to it (the side the fire is heading).
            danger = 0.0 if toward is None else min(max(abs(x-toward[0]),abs(y-toward[1])) for x,y in covered)
            crowded = sum(max(abs(cx-ox),abs(cy-oy)) < spacing for ox,oy in others)
            candidates.append((cost/per_step + .5*danger + 4*crowded, -len(covered), node))
        return (min(candidates)[2],'Active fire') if candidates else None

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
            for self.active in range(len(self.crews)):
                self.crew_travelled = []
                if self.crew_status in ('Arrived','Watering'):
                    self.apply_watering()
            self.sim.run_until_extinguished(max_steps=1)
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
                    else:
                        self._keep_fighting(prediction,threshold=self.route_threshold)
            self.active = 0
            if not np.any(self.sim.grid==CellState.BURNING) and not self.fleet_busy():
                self.running = False

    def fleet_busy(self) -> bool:
        return any(c.status in ('Moving', 'Rerouted', 'Watering') for c in self.crews)

    def toggle_playback(self) -> None:
        active = bool(np.any(self.sim.grid == CellState.BURNING)) or self.fleet_busy()
        self.running = not self.running and active
        self.last_tick_at = time.monotonic()

    def tick_due(self, *, now: float | None = None) -> bool:
        """A control interaction must not count as another animation tick."""
        current = time.monotonic() if now is None else now
        # Vehicle pace must not silently accelerate the fire's playback clock.
        interval = 1.0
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
        if strategy == 'none':
            return [], None
        if strategy == 'random':
            forbidden = (self.scenario['ignition_cells'] + self.scenario['nonburnable_cells']
                         + self.scenario['forbidden_barrier_cells'])
            return random_chromosome(self.sim.width, self.sim.height, k,
                                     np.random.default_rng(11), forbidden=forbidden, size=k), None
        config = ga_config or GAConfig(pop_size=8, generations=6)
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

    def route(self, target: Point, prediction: Forecast, *, threshold: float = 0.5,
              approach_fire: bool = False) -> list[Point] | None:
        blocked = route_hazards(self.sim, prediction, threshold=threshold, tight=True)
        blocked.update(tuple(c) for c in self.scenario['nonburnable_cells'])
        if not approach_fire:
            blocked |= self.unsafe_forecast_cells(prediction, blocked, threshold=threshold)
        return find_route(self.mapped_roads(), self.crew_position, target, blocked, self.closures,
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

    def best_hydrant(self, prediction: Forecast, *, threshold: float = .5,
                     then: Point | None = None) -> tuple[Hydrant, float] | None:
        """Hydrant with the least drive there plus the drive on to the next job."""
        roads, blocked = self.mapped_roads(), self._safe_blocked(prediction, threshold)
        def costs(start: Point) -> dict[Point, float]:
            return search_roads(roads, start, blocked, self.closures, algorithm='dijkstra',
                                metric=self.route_metric).costs
        there = costs(self.crew_position)
        onward = costs(then) if then is not None else {}
        options = [(there[h.cell] + (onward.get(h.cell, math.inf) if then is not None else 0), h.id, h)
                   for h in self.hydrants if h.cell in there]
        options = [o for o in options if math.isfinite(o[0])] or [
            (there[h.cell], h.id, h) for h in self.hydrants if h.cell in there]
        if not options:
            return None
        cost, _, hydrant = min(options)
        return hydrant, cost

    def plan_mission(self, prediction: Forecast, *, threshold: float = .5
                     ) -> tuple[Point, str, str] | None:
        """Choose the crew's next job and say why.

        1. Refill at the best hydrant when the tank is low.
        2. Defend the threatened building with the most value at risk
           (probability x urgency x consequence, see rank_assets), lightly
           favouring closer ones, if the crew can get there before the fire.
        3. Otherwise attack the flames heading toward the most valuable building.
        """
        per_step = self.vehicle_feet_per_step / self.feet_per_cell
        roads = self.mapped_roads()
        claimed = {c.destination for i, c in enumerate(self.crews)
                   if i != self.active and c.status not in ('Blocked', 'Out of water')}
        threatened = [r for r in rank_assets(self.assets, self.sim, prediction)
                      if r.status == 'Threatened' and r.score > 0 and r.asset.id not in self.protected_assets
                      and r.asset.name not in claimed]
        burning = bool(np.any(self.sim.grid == CellState.BURNING))
        top = threatened[0] if threatened else None
        if self.water <= self.refill_level:
            onward: Point | None = top.asset.cell if top else None
            best = self.best_hydrant(prediction, threshold=threshold, then=onward)
            if best is not None:
                hydrant, cost = best
                return (hydrant.cell, f'{hydrant.id} hydrant',
                        f'Tank low ({self.water}/{self.tank_capacity}): refilling at {hydrant.id}, '
                        f'the hydrant with the shortest drive there and on to the next job')
        if burning and len(self.crews) > 1 and self._initial_attack_truck():
            approach = self.fire_approach_target(prediction, threshold=threshold, toward=self.fire_head())
            if approach is not None:
                return (approach[0], approach[1],
                        'Initial attack: the truck closest to the fire hits it while it is small; '
                        'the other trucks defend buildings')
        options = []
        for risk in threatened:
            path = self.route(risk.asset.cell, prediction, threshold=threshold)
            if path:
                eta = route_cost(roads, path, metric='travel') / per_step
                options.append((risk.score / (1 + eta / prediction.horizon), risk, eta))
        if options:
            _, risk, eta = max(options, key=lambda o: (o[0], -o[2]))
            fire_eta = f', fire in about {risk.arrival:.0f}' if risk.arrival is not None else ''
            steps = 'step' if round(eta) == 1 else 'steps'
            return (risk.asset.cell, risk.asset.name,
                    f'Defending {risk.asset.name}: ${risk.asset.value/1e6:.1f}M, '
                    f'{round(risk.probability*prediction.samples)}/{prediction.samples} model runs reach it; '
                    f'crew there in {eta:.0f} {steps}{fire_eta}')
        if burning:
            approach = self.fire_approach_target(prediction, threshold=threshold,
                                                 toward=top.asset.cell if top else self.fire_head())
            if approach is not None:
                why = (f'Attacking toward {top.asset.name}: no building can be reached before the fire, '
                       f'so hit the flames heading for it' if top else
                       'Attacking the fire head: buildings are safe, so hit the downwind edge where it spreads fastest')
                return approach[0], approach[1], why
        return None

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
        free = [i for i, c in enumerate(self.crews) if not c.destination.endswith('hydrant')]
        return bool(free) and min(free, key=lambda i: gap(self.crews[i])) == self.active

    def _keep_fighting(self, prediction: Forecast, *, threshold: float = .5) -> None:
        """A manual Fight fire job refills at the best hydrant when empty, then returns."""
        if self._fighting_fire() and self.water <= 0:
            best = self.best_hydrant(prediction, threshold=threshold, then=self.crew_position)
            if best is not None:
                self.send_crew(best[0].cell, f'{best[0].id} hydrant', prediction, threshold=threshold)
                self.resume_fight = True
                self._explain(f'Out of water: refilling at {best[0].id}, then back to the fire')
        elif (self.resume_fight and self.crew_destination.endswith('hydrant')
              and self.crew_status == 'Arrived' and self.water == self.tank_capacity):
            self.resume_fight = False
            approach = self.fire_approach_target(prediction, threshold=threshold)
            if approach is not None:
                self.send_crew(approach[0], approach[1], prediction, threshold=threshold)
                self._explain('Tank full: back to the nearest flames')

    def _explain(self, reason: str) -> None:
        """Current reason, plus a short step-stamped log for the live demo."""
        self.mission_reason = reason
        who = f'{self.crew.id}: ' if len(self.crews) > 1 else ''
        entry = f'Step {self.motion_tick}: {who}{reason}'
        if not any(d.split(': ', 1)[1] == who + reason for d in self.decisions[-len(self.crews):]):
            self.decisions = (self.decisions + [entry])[-12:]

    def auto_step(self, prediction: Forecast, *, threshold: float = .5) -> bool:
        """Give an idle crew its next job. Returns True when a new job started."""
        idle = self.crew_status in ('At staging', 'Arrived', 'Watered', 'Blocked', 'Out of water')
        low = self.water <= self.refill_level and not self.crew_destination.endswith('hydrant')
        # A building already burning is no longer worth driving to.
        lost = self.crew_status in ('Moving', 'Rerouted') and any(
            a.name == self.crew_destination
            and int(self.sim.grid[a.cell[1], a.cell[0]]) in (CellState.BURNING, CellState.BURNED)
            for a in self.assets)
        if not (idle or low or lost):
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
        rows = [{'Layout': 'No firebreaks', **score([])}]
        label = {'none': 'No firebreaks', 'random': 'Random firebreaks', 'ga': 'GA firebreaks'}[self.strategy]
        if self.strategy != 'none':
            rows.append({'Layout': label, **score(list(self.barriers))})
        n = len(self.barriers)
        summary = {
            'none': 'Baseline: no firebreaks. The fire spreads only by wind, fuel and moisture. '
                    'This is what the other two plans must beat.',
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
