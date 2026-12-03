"""Synthetic curved roads; drawing, closures and routing share one geometry."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import heapq
import math

Point = tuple[float, float]
Cell = tuple[int, int]


def cell_at(p: Point) -> Cell:
    return math.floor(p[0] + .5), math.floor(p[1] + .5)


def route_length(points: list[Point]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def distance_label(feet: float) -> str:
    return f'{feet/5280:.2f} mi' if feet >= 5280 else f'{feet:,.0f} ft'


@lru_cache(maxsize=8192)
def edge_cells(a: Point, b: Point) -> frozenset[Cell]:
    """Conservative grid footprint, including cells at diagonal crossings."""
    steps = max(1,math.ceil(max(abs(b[0]-a[0]),abs(b[1]-a[1]))*4))
    previous = cell_at(a)
    cells = {previous}
    for i in range(1,steps+1):
        t = i/steps
        current = cell_at((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])))
        cells.add(current)
        if current[0]!=previous[0] and current[1]!=previous[1]:
            cells.update(((current[0],previous[1]),(previous[0],current[1])))
        previous = current
    return frozenset(cells)


@dataclass(frozen=True)
class Road:
    name: str
    points: tuple[Point, ...]
    speed_factor: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.speed_factor) or self.speed_factor <= 0:
            raise ValueError('Road speed factor must be positive and finite')


def curved_road(name: str, a: Point, b: Point, bend: float, *, speed_factor: float = 1.0) -> Road:
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    bend = max(-length*.3,min(bend,length*.3))
    control = ((a[0]+b[0])/2-dy/length*bend, (a[1]+b[1])/2+dx/length*bend)
    steps = max(2, math.ceil(length*5))
    points = tuple((round((1-t)**2*a[0]+2*(1-t)*t*control[0]+t*t*b[0], 4),
                    round((1-t)**2*a[1]+2*(1-t)*t*control[1]+t*t*b[1], 4))
                   for t in (i/steps for i in range(steps+1)))
    return Road(name, points, speed_factor)


@lru_cache(maxsize=1)
def demo_roads() -> tuple[Road, ...]:
    roads = []
    xs, ys = (10,22,34,44), (6,16,28)
    for j, (name,y) in enumerate(zip(('North road','Valley road','South road'),ys)):
        for i,(a,b) in enumerate(zip(xs,xs[1:])):
            roads.append(curved_road(name,(a,y),(b,y),(-1 if (i+j)%2 else 1)*1.8))
    for i,(name,x) in enumerate(zip(('Coast road','Cedar road','Ridge road','East access'),xs)):
        for j,(a,b) in enumerate(zip(ys,ys[1:])):
            roads.append(curved_road(name,(x,a),(x,b),(-1 if (i+j)%2 else 1)*1.6))
    # Each connector stays inside its block and joins at an explicit junction.
    for name,center,corners in (
        ('Western bypass',(16,22),((10,16),(10,28),(22,28))),
        ('Forest loop',(28,22),((22,16),(22,28),(34,16),(34,28))),
        ('Clinic link',(39,11),((34,6),(44,6),(44,16))),
        ('North connector',(28,11),((22,6),(22,16),(34,6))),
    ):
        for i,corner in enumerate(corners):
            roads.append(curved_road(name,center,corner,.5 if i%2 else -.5,speed_factor=.8))
    return tuple(roads)


ROAD_NAMES = tuple(dict.fromkeys(r.name for r in demo_roads()))


@lru_cache(maxsize=32)
def with_access_roads(destinations: tuple[Cell, ...]) -> tuple[Road, ...]:
    roads = list(demo_roads())
    nodes = {p for r in roads for p in r.points}
    for i,target in enumerate(destinations):
        if target not in nodes:
            nearest = min(nodes,key=lambda p:(math.dist(p,target),p))
            roads.append(curved_road(f'Building access {i+1}',nearest,target,.25,speed_factor=.4))
    return tuple(roads)


def road_cells(roads: tuple[Road, ...]) -> set[Cell]:
    return {cell for road in roads for a,b in zip(road.points,road.points[1:]) for cell in edge_cells(a,b)}


@dataclass(frozen=True)
class Edge:
    end: Point
    length: float
    travel_cost: float
    road: str
    footprint: frozenset[Cell]


@lru_cache(maxsize=32)
def road_graph(roads: tuple[Road, ...]) -> dict[Point,tuple[Edge,...]]:
    """Cache geometry only; every search still checks current hazards/closures."""
    graph: dict[Point,list[Edge]] = {}
    for road in roads:
        for a,b in zip(road.points,road.points[1:]):
            distance = math.dist(a,b)
            footprint = edge_cells(a,b)
            graph.setdefault(a,[]).append(Edge(b,distance,distance/road.speed_factor,road.name,footprint))
            graph.setdefault(b,[]).append(Edge(a,distance,distance/road.speed_factor,road.name,footprint))
    return {node:tuple(edges) for node,edges in graph.items()}


@dataclass
class SearchResult:
    start: Point
    costs: dict[Point,float]
    parents: dict[Point,Point]
    expanded: int

    def path_to(self, goal: Point) -> list[Point] | None:
        if goal not in self.costs:
            return None
        path = [goal]
        while path[-1] != self.start:
            path.append(self.parents[path[-1]])
        return path[::-1]


def search_roads(roads: tuple[Road,...], start: Point, blocked: set[Cell],
                 closures: set[str], *, goal: Point | None = None,
                 algorithm: str = 'astar', metric: str = 'distance') -> SearchResult:
    """A* for one destination; Dijkstra for all destinations or as a reference.

    The straight-distance heuristic is a lower bound on the sum of road lengths.
    For travel cost it is divided by the greatest modeled road speed factor.
    """
    if algorithm not in ('astar','dijkstra') or metric not in ('distance','travel'):
        raise ValueError('Unknown route algorithm or cost metric')
    graph = road_graph(roads)
    if start not in graph or cell_at(start) in blocked or (goal is not None and cell_at(goal) in blocked):
        return SearchResult(start,{}, {},0)
    maximum = max((r.speed_factor for r in roads),default=1.0) if metric=='travel' else 1.0
    def heuristic(node: Point) -> float:
        return math.dist(node,goal)/maximum if goal is not None and algorithm=='astar' else 0.0
    queue = [(heuristic(start),0.0,start)]
    distances = {start:0.0}
    parents: dict[Point,Point] = {}
    expanded = 0
    while queue:
        _,cost,node = heapq.heappop(queue)
        if cost > distances[node]:
            continue
        expanded += 1
        if node == goal:
            break
        for edge in graph[node]:
            if edge.road in closures or edge.footprint & blocked:
                continue
            distance = edge.travel_cost if metric=='travel' else edge.length
            new = cost+distance
            if new < distances.get(edge.end,float('inf')):
                distances[edge.end] = new
                parents[edge.end] = node
                heapq.heappush(queue,(new+heuristic(edge.end),new,edge.end))
    return SearchResult(start,distances,parents,expanded)


def find_route(roads: tuple[Road, ...], start: Point, goal: Point,
               blocked: set[Cell], closures: set[str], *, algorithm: str = 'astar',
               metric: str = 'distance') -> list[Point] | None:
    return search_roads(roads,start,blocked,closures,goal=goal,algorithm=algorithm,metric=metric).path_to(goal)


def route_edges(roads: tuple[Road,...], path: list[Point], closures: set[str] | None = None) -> list[Edge]:
    graph = road_graph(roads)
    edges = []
    for a,b in zip(path,path[1:]):
        options = [e for e in graph.get(a,()) if e.end==b and e.road not in (closures or set())]
        if not options:
            raise ValueError('Route contains a missing or closed road connection')
        edges.append(min(options,key=lambda e:e.travel_cost))
    return edges


def route_cost(roads: tuple[Road,...], path: list[Point], *, metric: str = 'travel') -> float:
    return sum(e.travel_cost if metric=='travel' else e.length for e in route_edges(roads,path))
