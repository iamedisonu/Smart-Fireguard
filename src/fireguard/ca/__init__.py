"""Cellular Automata spread engine (Stage 4)."""

from fireguard.ca.grid import (
    PROTECTED,
    CellState,
    MOORE_OFFSETS,
    build_fuel_grid,
    burned_fraction,
    containment_fraction,
    count_state,
    moore_neighbors,
    place_barriers,
    place_ignitions,
)
from fireguard.ca.spread import (
    CAParams,
    WildfireCA,
    create_simulation,
    ignition_probability,
    moisture_factor,
    simulation_from_scenario,
)
from fireguard.ca.wind import (
    moore_wind_factors,
    spread_direction_deg,
    wind_factor,
    wind_factor_array,
)

__all__ = [
    "PROTECTED",
    "CAParams",
    "CellState",
    "MOORE_OFFSETS",
    "WildfireCA",
    "build_fuel_grid",
    "burned_fraction",
    "containment_fraction",
    "count_state",
    "create_simulation",
    "ignition_probability",
    "moisture_factor",
    "moore_neighbors",
    "moore_wind_factors",
    "place_barriers",
    "place_ignitions",
    "simulation_from_scenario",
    "spread_direction_deg",
    "wind_factor",
    "wind_factor_array",
]
