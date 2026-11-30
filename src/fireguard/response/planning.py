"""Transparent model-based priorities and road routing; no external services."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math
import time
from typing import Any

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.ca.spread import WildfireCA, simulation_from_scenario
from fireguard.ga.evolve import GAConfig, evolve
from fireguard.ga.chromosome import random_chromosome
from fireguard.response.roads import (
    Point, Road, cell_at, demo_roads, find_route, with_access_roads, road_cells, route_length,
)

Cell = tuple[int, int]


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

    Default: burned/fire plus a one-cell buffer, and forecast exposure.
    ``tight=True`` (firefighting approach): only the burning/burned cells
    themselves, so a crew can stand just outside the flame and hose it.
    """
    if not 0 < threshold <= 1:
        raise ValueError('threshold must be in (0, 1]')
    blocked: set[Cell] = set()
    fire = (sim.grid == CellState.BURNING) | (sim.grid == CellState.BURNED)
    for y, x in np.argwhere(fire):
        x_i, y_i = int(x), int(y)
        if tight:
            blocked.add((x_i, y_i))
        else:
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
    crew_position: Point = STAGING
    crew_target: Point | None = None
    crew_destination: str = ''
    crew_status: str = 'At staging'
    crew_path: list[Point] | None = None
    crew_step: int = 0
    motion_tick: int = 0
    feet_per_cell: float = 100.0
    staging: Point = STAGING
    watered_cells: set[Cell] = field(default_factory=set)
    water_radius: int = 2
    # Saturated moisture → p_m = 0 in the CA, so wet cells cannot re-ignite.
    water_moisture: float = 1.0
    # Outer soak ring (radius + soak_extra) slows flanking without full extinguish.
    soak_extra: int = 1
    soak_moisture: float = 0.75
    extinguished: int = 0

    def __post_init__(self) -> None:
        self.sim = simulation_from_scenario(self.scenario)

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
        self.crew_position = self.staging
        self.crew_target = None
        self.crew_path = None
        self.crew_destination = ''
        self.crew_status = 'At staging'
        self.crew_step = 0
        self.motion_tick = 0
        self.watered_cells = set()
        self.extinguished = 0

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
        """Reassess on every interaction; move only on a new simulation step."""
        if self.crew_target is None:
            return
        if self.crew_status == 'Watering':
            # Hose this patch, then chase the next front if fire remains elsewhere.
            # Keep crew_step aligned so a chase does not teleport on the next tick.
            self.crew_step = self.motion_tick
            self.apply_watering()
            chased = self._refresh_watering_status(prediction, threshold=threshold)
            if chased and self.running:
                # Stay in autoplay while driving to the next flame.
                self.last_tick_at = time.monotonic()
            return
        fighting = self._fighting_fire()
        ablaze = {
            (int(x), int(y))
            for y, x in np.argwhere(
                (self.sim.grid == CellState.BURNING) | (self.sim.grid == CellState.BURNED)
            )
        }
        # If the original standoff burned over, pick a fresh hose-up point.
        if fighting and self.crew_target is not None and cell_at(self.crew_target) in ablaze:
            retarget = self.fire_approach_target(prediction, threshold=threshold)
            if retarget is not None:
                self.crew_target, self.crew_destination = retarget
        path = self.route(
            self.crew_target, prediction, threshold=threshold, approach_fire=fighting,
        )
        # Sticky path for fire calls: if a fresh route fails, keep walking the
        # remaining plan until an actual flame sits on the next cell.
        if not path and fighting and self.crew_path:
            sticky = [p for p in self.crew_path if cell_at(p) not in ablaze]
            if sticky and cell_at(sticky[0]) == cell_at(self.crew_position):
                path = sticky
            elif sticky:
                path = [self.crew_position] + [p for p in sticky if p != self.crew_position]
        changed = self.crew_path is not None and path != self.crew_path
        elapsed = max(0, self.motion_tick - self.crew_step)
        self.crew_step = self.motion_tick
        if not path:
            self.crew_path = None
            # Still hose if flame is already in reach.
            if fighting and self.fire_in_reach():
                self.crew_status = 'Watering'
                self.crew_path = [self.crew_position]
                self.apply_watering()
            else:
                self.crew_status = 'Blocked'
            return
        # Fire crews drive faster so they can beat the front to hose range.
        speed = 4.0 if fighting else 2.0
        if elapsed and len(path) > 1:
            distance, index = 0.0, 0
            while (index + 1 < len(path)
                   and distance + math.dist(path[index], path[index + 1]) <= speed * elapsed):
                distance += math.dist(path[index], path[index + 1])
                index += 1
            self.crew_position = path[index]
            path = path[index:]
        self.crew_path = path
        # Start watering as soon as flame is in hose range — no need to kiss the node.
        if fighting and self.fire_in_reach():
            self.crew_status = 'Watering'
            self.crew_path = [self.crew_position]
            self.apply_watering()
            return
        self.crew_status = 'Arrived' if len(path) == 1 else 'Rerouted' if changed else 'Moving'
        if self.crew_status == 'Arrived':
            self._refresh_watering_status(prediction, threshold=threshold)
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

    def fire_in_reach(self) -> bool:
        """True when active fire sits inside the watering radius."""
        neighborhood = self.crew_neighborhood()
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
                    if not self.running and still_burning:
                        self.running = True
                        self.last_tick_at = time.monotonic()
                    return True
            # No better standoff yet — keep soaking this pad while fire burns elsewhere.
            if self.watered_cells:
                self.crew_status = 'Watering'
                return False
        if self.watered_cells:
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
        put_out = 0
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
            moist[y, x] = max(float(moist[y, x]), soak)
        for x, y in core:
            state = int(grid[y, x])
            if state == CellState.EMPTY or state == CellState.BARRIER:
                continue
            moist[y, x] = max(float(moist[y, x]), level)
            self.watered_cells.add((x, y))
            if state == CellState.BURNING:
                grid[y, x] = CellState.FUEL
                self.sim._burn_age[y, x] = 0
                put_out += 1
        self.extinguished += put_out
        # Mark watering whenever this pulse touched the fire zone (even if the
        # last nearby flame was just put out — chase logic runs afterward).
        if put_out or self.fire_in_reach() or self.watered_cells:
            self.crew_status = 'Watering'
        return put_out

    def fire_approach_target(self, prediction: Forecast, *, threshold: float = 0.5
                             ) -> tuple[Point, str] | None:
        """Closest routable road node to active fire (standoff for watering)."""
        burning = [(int(x), int(y)) for y, x in np.argwhere(self.sim.grid == CellState.BURNING)]
        if not burning:
            return None
        nodes = {p for road in self.mapped_roads() for p in road.points}
        # Tight hazards so approach points next to flame stay eligible.
        blocked = route_hazards(self.sim, prediction, threshold=threshold, tight=True)
        blocked.update(tuple(c) for c in self.scenario['nonburnable_cells'])
        candidates: list[tuple[float, float, Point]] = []
        for node in nodes:
            if cell_at(node) in blocked:
                continue
            to_fire = min(math.dist(node, fire) for fire in burning)
            path = find_route(self.mapped_roads(), self.crew_position, node, blocked, self.closures)
            if not path:
                continue
            # Prefer hose-range first (bucket 0), then any closer standoff (bucket 1).
            bucket = 0 if to_fire <= self.water_radius + 0.75 else 1
            candidates.append((bucket, to_fire, route_length(path), node))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][3], 'Active fire'

    def set_scenario(self, name: str) -> None:
        if name not in SCENARIOS:
            raise ValueError(f'Unknown scenario: {name}')
        ignition = self.scenario['ignition_cells']
        self.scenario = coastal_scenario()
        self.scenario['ignition_cells'] = ignition
        self.scenario['priority_cells'] = [list(a.cell) for a in self.assets]
        self.scenario['fuel_cells'] = [list(a.cell) for a in self.assets]
        self.scenario['forbidden_barrier_cells'] = [list(c) for c in sorted(self.roads)]
        self.scenario.update(SCENARIOS[name])
        self.scenario_name = name
        self.reset()

    def advance(self, ticks: int = 1) -> None:
        if ticks < 1:
            raise ValueError('ticks must be positive')
        # Cool first so the CA cannot march through the hose zone this tick,
        # then step the fire, then mop up anything that reached the rim.
        if self.crew_status in ('Arrived', 'Watering'):
            self.apply_watering()
        elif self.crew_target is not None and self.crew_path is not None and len(self.crew_path) == 1:
            self.crew_status = 'Arrived'
            self.apply_watering()
        self.sim.run_until_extinguished(max_steps=ticks)
        self.motion_tick += ticks
        if self.crew_status in ('Arrived', 'Watering'):
            self.apply_watering()
            self.crew_step = self.motion_tick
        busy = self.crew_status in ('Moving', 'Rerouted', 'Watering')
        if not np.any(self.sim.grid == CellState.BURNING) and not busy:
            self.running = False

    def toggle_playback(self) -> None:
        active = (bool(np.any(self.sim.grid == CellState.BURNING))
                  or self.crew_status in ('Moving', 'Rerouted', 'Watering'))
        self.running = not self.running and active
        self.last_tick_at = time.monotonic()

    def tick_due(self, *, now: float | None = None) -> bool:
        """A control interaction must not count as another animation tick."""
        current = time.monotonic() if now is None else now
        # Snappier while the crew is driving or hosing so watering reads clearly.
        interval = 0.65 if self.crew_status in ('Moving', 'Rerouted', 'Watering') else 1.0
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
        blocked = route_hazards(
            self.sim, prediction, threshold=threshold, tight=approach_fire,
        )
        blocked.update(tuple(c) for c in self.scenario['nonburnable_cells'])
        return find_route(self.mapped_roads(), self.crew_position, target, blocked, self.closures)

    def plan_firebreaks(self, k: int) -> None:
        if self.sim.step_index != 0:
            raise ValueError('Reset the incident before planning firebreaks')
        self.apply_strategy('ga', k)
