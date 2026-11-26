"""Grid cell states and Moore (8-connected) neighborhood helpers."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from fireguard import config as cfg


class CellState(IntEnum):
    """Discrete CA cell states."""

    EMPTY = 0  # non-burnable (rock, water, already cleared)
    FUEL = 1  # can ignite
    BURNING = 2  # currently on fire
    BURNED = 3  # consumed
    BARRIER = 4  # protected / firebreak — never ignites


# Friendly alias used in Stage 4 docs / tests
PROTECTED = CellState.BARRIER

# Moore neighborhood offsets: (dx, dy) for the 8 neighbors
MOORE_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


def empty_grid(width: int, height: int, *, fill: int = CellState.EMPTY) -> np.ndarray:
    """Allocate a (height, width) int8 state grid filled with ``fill``."""
    if width < 1 or height < 1:
        raise ValueError("width and height must be >= 1")
    return np.full((height, width), int(fill), dtype=np.int8)


def build_fuel_grid(
    width: int,
    height: int,
    fuel_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random fuel layout: each cell is FUEL with probability ``fuel_fraction``, else EMPTY.

    Shape is (height, width) with x = column, y = row.
    """
    if not (0.0 <= fuel_fraction <= 1.0):
        raise ValueError("fuel_fraction must be in [0, 1]")
    grid = empty_grid(width, height, fill=CellState.EMPTY)
    mask = rng.random((height, width)) < float(fuel_fraction)
    grid[mask] = CellState.FUEL
    return grid


def in_bounds(x: int, y: int, width: int, height: int) -> bool:
    return 0 <= x < width and 0 <= y < height


def moore_neighbors(x: int, y: int, width: int, height: int) -> list[tuple[int, int]]:
    """Return in-bounds Moore (8) neighbor coordinates for cell (x, y)."""
    out: list[tuple[int, int]] = []
    for dx, dy in MOORE_OFFSETS:
        nx, ny = x + dx, y + dy
        if in_bounds(nx, ny, width, height):
            out.append((nx, ny))
    return out


def place_ignitions(
    grid: np.ndarray,
    ignition_cells: list[tuple[int, int]] | list[list[int]],
    *,
    require_fuel: bool = False,
) -> int:
    """Set ignition cells to BURNING. Returns how many cells were ignited.

    If ``require_fuel`` is True, only FUEL cells ignite (others skipped).
    Otherwise EMPTY/FUEL at the point become BURNING (BARRIER never changes).
    """
    h, w = grid.shape
    count = 0
    for cell in ignition_cells:
        x, y = int(cell[0]), int(cell[1])
        if not in_bounds(x, y, w, h):
            raise ValueError(f"ignition cell {(x, y)} outside grid {w}x{h}")
        state = int(grid[y, x])
        if state == CellState.BARRIER:
            continue
        if require_fuel and state != CellState.FUEL:
            continue
        if state in (CellState.EMPTY, CellState.FUEL, CellState.BURNING):
            # Ensure fuel under ignition for EMPTY: treat as fuel that catches now
            grid[y, x] = CellState.BURNING
            count += 1
    return count


def place_barriers(
    grid: np.ndarray,
    barrier_cells: list[tuple[int, int]] | list[list[int]],
) -> int:
    """Mark cells as BARRIER (protected). Skips out-of-bounds with ValueError."""
    h, w = grid.shape
    count = 0
    for cell in barrier_cells:
        x, y = int(cell[0]), int(cell[1])
        if not in_bounds(x, y, w, h):
            raise ValueError(f"barrier cell {(x, y)} outside grid {w}x{h}")
        grid[y, x] = CellState.BARRIER
        count += 1
    return count


def count_state(grid: np.ndarray, state: int | CellState) -> int:
    return int(np.sum(grid == int(state)))


def burned_fraction(grid: np.ndarray, *, initial_fuel: int | None = None) -> float:
    """Burned / (burned + burning + remaining fuel), or vs ``initial_fuel`` if given."""
    burned = count_state(grid, CellState.BURNED)
    burning = count_state(grid, CellState.BURNING)
    fuel = count_state(grid, CellState.FUEL)
    if initial_fuel is not None:
        if initial_fuel <= 0:
            return 0.0
        return (burned + burning) / float(initial_fuel)
    denom = burned + burning + fuel
    if denom <= 0:
        return 0.0
    return (burned + burning) / float(denom)


def make_uniform_layer(
    width: int,
    height: int,
    value: float,
    *,
    dtype=np.float64,
) -> np.ndarray:
    """Constant env layer (moisture, density, veg) shaped (height, width)."""
    return np.full((height, width), float(value), dtype=dtype)


def default_density_map(
    width: int,
    height: int,
    p_den: float = cfg.DEFAULT_P_DEN,
) -> np.ndarray:
    return make_uniform_layer(width, height, p_den)


def default_veg_map(
    width: int,
    height: int,
    p_veg: float = cfg.DEFAULT_P_VEG,
) -> np.ndarray:
    return make_uniform_layer(width, height, p_veg)


def default_moisture_map(
    width: int,
    height: int,
    moisture: float = cfg.DEFAULT_MOISTURE,
) -> np.ndarray:
    if not (0.0 <= moisture <= 1.0):
        raise ValueError("moisture must be in [0, 1]")
    return make_uniform_layer(width, height, moisture)
