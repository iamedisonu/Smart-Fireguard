"""Probabilistic burn update step for one CA time tick."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from fireguard import config as cfg
from fireguard.ca.grid import (
    MOORE_OFFSETS,
    CellState,
    build_fuel_grid,
    burned_fraction,
    count_state,
    default_density_map,
    default_moisture_map,
    default_veg_map,
    place_barriers,
    place_ignitions,
)
from fireguard.ca.wind import wind_factor


def moisture_factor(moisture: float | np.ndarray) -> float | np.ndarray:
    """Damp ignition: dry (0) → 1.0, saturated (1) → 0.0."""
    return np.clip(1.0 - np.asarray(moisture, dtype=np.float64), 0.0, 1.0)


def ignition_probability(
    *,
    p_h: float,
    p_veg: float,
    p_den: float,
    p_w: float,
    p_s: float = cfg.DEFAULT_P_SLOPE,
    moisture: float = 0.0,
) -> float:
    """Alexandridis-style p_burn clipped to [0, 1], with moisture damping.

    p_burn = p_h * (1 + p_veg) * (1 + p_den) * p_w * p_s * p_m
    where p_m = clip(1 - moisture, 0, 1).
    """
    p_m = float(moisture_factor(moisture))
    raw = (
        float(p_h)
        * (1.0 + float(p_veg))
        * (1.0 + float(p_den))
        * float(p_w)
        * float(p_s)
        * p_m
    )
    return float(np.clip(raw, 0.0, 1.0))


@dataclass
class CAParams:
    """Environment / rule knobs for one simulation."""

    p_h: float = cfg.DEFAULT_P_H
    p_veg: float = cfg.DEFAULT_P_VEG
    p_den: float = cfg.DEFAULT_P_DEN
    p_s: float = cfg.DEFAULT_P_SLOPE
    moisture: float = cfg.DEFAULT_MOISTURE
    wind_speed: float = cfg.DEFAULT_WIND_SPEED
    wind_direction_deg: float = cfg.DEFAULT_WIND_DIRECTION_DEG
    c1: float = cfg.DEFAULT_C1
    c2: float = cfg.DEFAULT_C2
    burn_residence: int = cfg.DEFAULT_BURN_RESIDENCE
    max_steps: int = cfg.DEFAULT_MAX_STEPS
    seed: int = cfg.DEFAULT_SEED

    def __post_init__(self) -> None:
        if not (0.0 < self.p_h <= 1.0):
            raise ValueError("p_h must be in (0, 1]")
        if self.wind_speed < 0:
            raise ValueError("wind_speed must be >= 0")
        if not (0.0 <= self.moisture <= 1.0):
            raise ValueError("moisture must be in [0, 1]")
        if self.burn_residence < 1:
            raise ValueError("burn_residence must be >= 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.wind_direction_deg = float(self.wind_direction_deg) % 360.0


@dataclass
class WildfireCA:
    """Probabilistic Moore-neighborhood wildfire cellular automaton."""

    grid: np.ndarray
    params: CAParams
    rng: np.random.Generator
    veg: np.ndarray = field(repr=False)
    density: np.ndarray = field(repr=False)
    moisture_map: np.ndarray = field(repr=False)
    step_index: int = 0
    initial_fuel: int = 0
    _burn_age: np.ndarray = field(repr=False, init=False)

    def __post_init__(self) -> None:
        self.grid = np.asarray(self.grid, dtype=np.int8)
        h, w = self.grid.shape
        self.veg = np.asarray(self.veg, dtype=np.float64)
        self.density = np.asarray(self.density, dtype=np.float64)
        self.moisture_map = np.asarray(self.moisture_map, dtype=np.float64)
        for name, arr in (
            ("veg", self.veg),
            ("density", self.density),
            ("moisture_map", self.moisture_map),
        ):
            if arr.shape != (h, w):
                raise ValueError(f"{name} shape {arr.shape} != grid {(h, w)}")
        self._burn_age = np.zeros((h, w), dtype=np.int16)
        burning = self.grid == CellState.BURNING
        self._burn_age[burning] = 1
        if self.initial_fuel <= 0:
            self.initial_fuel = int(
                np.sum(
                    (self.grid == CellState.FUEL) | (self.grid == CellState.BURNING)
                )
            )

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    def copy(self) -> WildfireCA:
        """Deep copy of grid/layers; RNG is a fresh Generator with same bit state."""
        new_rng = np.random.default_rng()
        new_rng.bit_generator.state = self.rng.bit_generator.state
        return WildfireCA(
            grid=self.grid.copy(),
            params=CAParams(**self.params.__dict__),
            rng=new_rng,
            veg=self.veg.copy(),
            density=self.density.copy(),
            moisture_map=self.moisture_map.copy(),
            step_index=self.step_index,
            initial_fuel=self.initial_fuel,
        )

    def counts(self) -> dict[str, int]:
        g = self.grid
        return {
            "empty": count_state(g, CellState.EMPTY),
            "fuel": count_state(g, CellState.FUEL),
            "burning": count_state(g, CellState.BURNING),
            "burned": count_state(g, CellState.BURNED),
            "barrier": count_state(g, CellState.BARRIER),
            "step": self.step_index,
        }

    def burned_fraction(self) -> float:
        return burned_fraction(self.grid, initial_fuel=self.initial_fuel)

    def step(self) -> dict[str, int]:
        """One synchronous CA update. Returns counts after the step."""
        g = self.grid
        h, w = g.shape
        p = self.params
        new_grid = g.copy()
        new_age = self._burn_age.copy()

        # BURNING → BURNED after residence time
        burning_yx = np.argwhere(g == CellState.BURNING)
        for y, x in burning_yx:
            age = int(self._burn_age[y, x]) + 1
            if age > p.burn_residence:
                new_grid[y, x] = CellState.BURNED
                new_age[y, x] = 0
            else:
                new_age[y, x] = age

        # Candidate FUEL cells: need ≥1 BURNING Moore neighbor
        fuel_yx = np.argwhere(g == CellState.FUEL)

        for y, x in fuel_yx:
            # Max wind-biased link among burning Moore neighbors
            best_pw = 0.0
            has_burning = False
            for dx, dy in MOORE_OFFSETS:
                nx, ny = int(x) + dx, int(y) + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                if g[ny, nx] != CellState.BURNING:
                    continue
                has_burning = True
                # Neighbor is at fuel+(dx,dy); spread burning→fuel is (-dx,-dy)
                pw = wind_factor(
                    p.wind_speed,
                    p.wind_direction_deg,
                    -dx,
                    -dy,
                    c1=p.c1,
                    c2=p.c2,
                )
                if pw > best_pw:
                    best_pw = pw
            if not has_burning:
                continue

            p_burn = ignition_probability(
                p_h=p.p_h,
                p_veg=float(self.veg[y, x]),
                p_den=float(self.density[y, x]),
                p_w=best_pw,
                p_s=p.p_s,
                moisture=float(self.moisture_map[y, x]),
            )
            if self.rng.random() < p_burn:
                new_grid[y, x] = CellState.BURNING
                new_age[y, x] = 1

        self.grid = new_grid
        self._burn_age = new_age
        self.step_index += 1
        return self.counts()

    def run(self, steps: int | None = None) -> dict[str, Any]:
        """Run ``steps`` ticks (default ``params.max_steps``). Returns summary."""
        n = int(self.params.max_steps if steps is None else steps)
        if n < 0:
            raise ValueError("steps must be >= 0")
        history = [self.counts()]
        for _ in range(n):
            history.append(self.step())
        return {
            "steps_run": n,
            "final_step": self.step_index,
            "counts": self.counts(),
            "burned_fraction": self.burned_fraction(),
            "history": history,
            "grid": self.grid,
        }

    def run_until_extinguished(self, max_steps: int | None = None) -> dict[str, Any]:
        """Step until no BURNING cells or max_steps reached."""
        n = int(self.params.max_steps if max_steps is None else max_steps)
        history = [self.counts()]
        for _ in range(n):
            if count_state(self.grid, CellState.BURNING) == 0:
                break
            history.append(self.step())
        return {
            "steps_run": len(history) - 1,
            "final_step": self.step_index,
            "counts": self.counts(),
            "burned_fraction": self.burned_fraction(),
            "history": history,
            "grid": self.grid,
        }


def create_simulation(
    width: int,
    height: int,
    *,
    fuel_fraction: float = cfg.DEFAULT_FUEL_FRACTION,
    ignition_cells: list[tuple[int, int]] | list[list[int]] | None = None,
    barrier_cells: list[tuple[int, int]] | list[list[int]] | None = None,
    params: CAParams | None = None,
    seed: int | None = None,
    veg: np.ndarray | None = None,
    density: np.ndarray | None = None,
    moisture_map: np.ndarray | None = None,
) -> WildfireCA:
    """Build a seeded WildfireCA from size + fuel fraction + optional barriers."""
    p = params or CAParams()
    if seed is not None:
        p = CAParams(**{**p.__dict__, "seed": int(seed)})
    rng = np.random.default_rng(p.seed)
    grid = build_fuel_grid(width, height, fuel_fraction, rng)
    if barrier_cells:
        place_barriers(grid, barrier_cells)
    ign = ignition_cells or [(width // 2, height // 2)]
    # Ensure ignition points are burnable (place_ignitions also bounds-checks)
    for cell in ign:
        x, y = int(cell[0]), int(cell[1])
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"ignition cell {(x, y)} outside grid {width}x{height}")
        if grid[y, x] == CellState.BARRIER:
            continue
        grid[y, x] = CellState.FUEL
    place_ignitions(grid, ign)
    veg_arr = veg if veg is not None else default_veg_map(width, height, p.p_veg)
    den_arr = (
        density if density is not None else default_density_map(width, height, p.p_den)
    )
    moist_arr = (
        moisture_map
        if moisture_map is not None
        else default_moisture_map(width, height, p.moisture)
    )
    return WildfireCA(
        grid=grid,
        params=p,
        rng=rng,
        veg=veg_arr,
        density=den_arr,
        moisture_map=moist_arr,
    )


def simulation_from_scenario(
    scenario: Mapping[str, Any],
    *,
    barrier_cells: list[tuple[int, int]] | list[list[int]] | None = None,
    moisture: float | None = None,
    override_seed: int | None = None,
) -> WildfireCA:
    """Create a CA run from a validated scenario dict (Stage 3 JSON)."""
    moisture_val = (
        float(moisture)
        if moisture is not None
        else float(scenario.get("moisture", cfg.DEFAULT_MOISTURE))
    )
    seed = int(override_seed) if override_seed is not None else int(scenario["seed"])
    params = CAParams(
        p_h=float(scenario["p_h"]),
        p_veg=float(scenario.get("p_veg", cfg.DEFAULT_P_VEG)),
        p_den=float(scenario.get("p_den", cfg.DEFAULT_P_DEN)),
        p_s=float(scenario.get("p_s", cfg.DEFAULT_P_SLOPE)),
        moisture=moisture_val,
        wind_speed=float(scenario["wind_speed"]),
        wind_direction_deg=float(scenario["wind_direction_deg"]),
        c1=float(scenario.get("c1", cfg.DEFAULT_C1)),
        c2=float(scenario.get("c2", cfg.DEFAULT_C2)),
        burn_residence=int(
            scenario.get("burn_residence", cfg.DEFAULT_BURN_RESIDENCE)
        ),
        max_steps=int(scenario["max_steps"]),
        seed=seed,
    )
    return create_simulation(
        int(scenario["grid_w"]),
        int(scenario["grid_h"]),
        fuel_fraction=float(scenario["fuel_fraction"]),
        ignition_cells=list(scenario["ignition_cells"]),
        barrier_cells=barrier_cells,
        params=params,
    )
