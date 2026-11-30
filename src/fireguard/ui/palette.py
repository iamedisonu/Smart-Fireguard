"""Canonical map / chart / slide colors for FireGuard Stages 6–8.

Import these RGB tuples in Streamlit, pygame, Stage 7 experiment plots, and
Stage 8 slides so the legend always matches the map. Do not invent parallel
palettes in chart code — reuse this module.
"""

from __future__ import annotations

from fireguard.ca.grid import CellState

# --- Legend anchors (chips, charts, slides) ---------------------------------
EMPTY = (72, 78, 58)  # bare olive ground (distinct from charcoal)
FUEL = (48, 128, 56)  # mid canopy — canonical unburned fuel
FUEL_DRY = (132, 148, 58)  # dry grass / sparse veg
FUEL_DENSE = (22, 92, 40)  # deep canopy
BURNING = (255, 96, 24)  # bright orange-red active fire
BURNED = (32, 30, 28)  # charcoal ash (near-black, not brown)
BARRIER = (40, 180, 210)  # cyan-blue firebreak
PRIORITY = (210, 140, 48)  # warm amber — homes / assets to protect (not purple)
RISK_TINT = (255, 200, 40)  # ignition-risk overlay on fuel
DEPLOY_OUTLINE = (255, 255, 255)
IGNITION_MARK = (255, 36, 36)
MOISTURE_WET = (28, 72, 58)  # wet-fuel chip (dark cool green)

# --- Render ramps (Streamlit terrain; still legend-aligned) -----------------
FIRE_CORE = (255, 220, 96)
FIRE_EDGE = (240, 64, 16)
BURNED_COOL = (28, 28, 30)
BURNED_WARM = (48, 44, 40)  # still charcoal family, slight warm ash
BARRIER_BASE = BARRIER
EMPTY_BASE = EMPTY

# Flat cell-state map for pygame / simple charts
COLORS: dict[int | CellState, tuple[int, int, int]] = {
    int(CellState.EMPTY): EMPTY,
    int(CellState.FUEL): FUEL,
    int(CellState.BURNING): BURNING,
    int(CellState.BURNED): BURNED,
    int(CellState.BARRIER): BARRIER,
    CellState.EMPTY: EMPTY,
    CellState.FUEL: FUEL,
    CellState.BURNING: BURNING,
    CellState.BURNED: BURNED,
    CellState.BARRIER: BARRIER,
}

# Ordered legend for UI chips + Stage 7/8 reuse
LEGEND: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Fuel", FUEL),
    ("Dry fuel", FUEL_DRY),
    ("Dense fuel", FUEL_DENSE),
    ("Burning", BURNING),
    ("Burned", BURNED),
    ("Firebreak", BARRIER),
    ("Homes", PRIORITY),
    ("Wet (moisture)", MOISTURE_WET),
    ("Clearing / road", EMPTY),
    ("Risk", RISK_TINT),
    ("Ignition", IGNITION_MARK),
)

LEGEND_ITEMS: tuple[tuple[str, tuple[int, int, int], str], ...] = (
    ("Fuel", FUEL, "Unburned vegetation (mid)"),
    ("Dry fuel", FUEL_DRY, "Sparse / dry grass"),
    ("Dense fuel", FUEL_DENSE, "Deep canopy"),
    ("Burning", BURNING, "Active fire"),
    ("Burned", BURNED, "Charcoal — already consumed"),
    ("Firebreak", BARRIER, "Barrier cells the GA/random mode places"),
    ("Homes", PRIORITY, "Priority housing cells to keep unburned"),
    ("Wet (moisture)", MOISTURE_WET, "Higher moisture darkens fuel"),
    ("Clearing / road", EMPTY, "Non-burnable ground (clearings / roads)"),
    ("Risk", RISK_TINT, "Higher ignition chance on fuel"),
    ("Ignition", IGNITION_MARK, "Start cell (red ring)"),
)
