"""Streamlit browser UI over ``UISession`` (Stage 6 primary demo).

Entry point for the unified FireGuard dashboard, with one incident map and
shared simulation, forecasting, containment and road-access controls.

Run from the project root (venv on)::

    streamlit run src/fireguard/ui/streamlit_app.py

Or::

    python -m fireguard.ui
"""

from __future__ import annotations

import math

import numpy as np
import streamlit as st

from fireguard.ca.grid import CellState
from fireguard.ui import palette as pal
from fireguard.ui.session import UISession

# Meaningful palette (Stages 6–8): greens by fuel, bright fire, charcoal
# burned, cyan barriers, distinct priority, readable moisture. Legend-aligned.
COLORS = {
    int(CellState.EMPTY): pal.EMPTY,
    int(CellState.FUEL): pal.FUEL,
    int(CellState.BURNING): pal.BURNING,
    int(CellState.BURNED): pal.BURNED,
    int(CellState.BARRIER): pal.BARRIER,
}
_FUEL_DRY = np.array(pal.FUEL_DRY, dtype=np.float64)
_FUEL_MID = np.array(pal.FUEL, dtype=np.float64)
_FUEL_DENSE = np.array(pal.FUEL_DENSE, dtype=np.float64)
_BURNED_COOL = np.array(pal.BURNED_COOL, dtype=np.float64)
_BURNED_WARM = np.array(pal.BURNED_WARM, dtype=np.float64)
_EMPTY_BASE = np.array(pal.EMPTY_BASE, dtype=np.float64)
_BARRIER_BASE = np.array(pal.BARRIER_BASE, dtype=np.float64)
_FIRE_CORE = np.array(pal.FIRE_CORE, dtype=np.float64)
_FIRE_EDGE = np.array(pal.FIRE_EDGE, dtype=np.float64)
_PRIORITY = np.array(pal.PRIORITY, dtype=np.float64)
RISK_TINT = np.array(pal.RISK_TINT, dtype=np.float64)
DEPLOY_OUTLINE = pal.DEPLOY_OUTLINE
IGNITION_MARK = pal.IGNITION_MARK


def _hash_noise(yy: np.ndarray, xx: np.ndarray, seed: float) -> np.ndarray:
    """Stable fractional noise in [0, 1) from integer-ish coordinates."""
    # Classic GLSL-style hash: frac(sin(dot) * large).
    v = np.sin(xx * 12.9898 + yy * 78.233 + seed * 19.19) * 43758.5453
    return v - np.floor(v)


def _terrain_noise(h: int, w: int, seed: int) -> np.ndarray:
    """Two-octave spatial noise in roughly [-0.5, 0.5] (cell patchiness)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    n1 = _hash_noise(yy, xx, float(seed))
    # Softer clumps: sample a coarser lattice.
    n2 = _hash_noise(np.floor(yy / 3.0), np.floor(xx / 3.0), float(seed) + 17.0)
    return (n1 - 0.5) * 0.55 + (n2 - 0.5) * 0.45


def _lerp_rgb(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    t3 = np.clip(t, 0.0, 1.0)[..., None]
    return a * (1.0 - t3) + b * t3


def _box_blur(a: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur (2D float) via cumulative sums; preserves shape."""
    if radius < 1:
        return a
    k = 2 * radius + 1
    pad = np.pad(a, ((0, 0), (radius, radius)), mode="edge")
    c = np.pad(np.cumsum(pad, axis=1), ((0, 0), (1, 0)), constant_values=0.0)
    hblur = (c[:, k:] - c[:, :-k]) / k
    pad = np.pad(hblur, ((radius, radius), (0, 0)), mode="edge")
    c = np.pad(np.cumsum(pad, axis=0), ((1, 0), (0, 0)), constant_values=0.0)
    return (c[k:, :] - c[:-k, :]) / k


def grid_to_rgb(
    session: UISession,
    cell_px: int | None = None,
    *,
    cell_w: int | None = None,
    cell_h: int | None = None,
) -> np.ndarray:
    """Render the live CA grid to an HxWx3 uint8 image (numpy, no pygame).

    Legend-aligned palette (``fireguard.ui.palette``): unburned greens by
    fuel load, bright orange/red burning, charcoal burned, cyan-blue barriers,
    distinct priority markers, readable moisture darkening. Stage 7 charts /
    Stage 8 slides should reuse the same palette module.

    Pass ``cell_px`` for square cells (tests), or ``cell_w`` / ``cell_h`` for a
    landscape rectangle that fills the main pane without burying chrome.
    """
    assert session.sim is not None
    sim = session.sim
    grid = np.asarray(sim.grid)
    h, w = grid.shape
    if cell_w is None and cell_h is None:
        cw = ch = max(4, int(cell_px if cell_px is not None else 18))
    else:
        cw = max(4, int(cell_w if cell_w is not None else cell_h or 18))
        ch = max(4, int(cell_h if cell_h is not None else cell_w or 18))

    veg = np.asarray(sim.veg, dtype=np.float64)
    density = np.asarray(sim.density, dtype=np.float64)
    moisture = np.clip(np.asarray(sim.moisture_map, dtype=np.float64), 0.0, 1.0)
    seed = int(getattr(sim.params, "seed", 42) or 42)
    noise = _terrain_noise(h, w, seed)
    patch = np.clip(noise + 0.5, 0.0, 1.0)  # [0, 1] fuel-load texture

    # Fuel fullness spans dry grass → dense canopy even when veg/density are
    # uniform (typical scenarios); veg/density still bias toward denser greens.
    fuel_score = np.clip(
        0.08 + 0.72 * patch + 0.38 * veg + 0.28 * density,
        0.0,
        1.0,
    )
    # Two-segment green ramp: dry grass → mid canopy → deep forest.
    fuel_lo = _lerp_rgb(_FUEL_DRY, _FUEL_MID, np.clip(fuel_score / 0.5, 0.0, 1.0))
    fuel_hi = _lerp_rgb(
        _FUEL_MID, _FUEL_DENSE, np.clip((fuel_score - 0.5) / 0.5, 0.0, 1.0)
    )
    fuel_rgb = np.where(fuel_score[..., None] < 0.5, fuel_lo, fuel_hi)

    burned_t = np.clip(0.25 + 0.55 * patch, 0.0, 1.0)
    burned_rgb = _lerp_rgb(_BURNED_COOL, _BURNED_WARM, burned_t)

    empty_rgb = _EMPTY_BASE + (patch - 0.5)[..., None] * np.array([12.0, 12.0, 10.0])
    # Cyan-blue barriers with light spatial variation (still reads as barrier).
    barrier_rgb = _BARRIER_BASE + (patch - 0.5)[..., None] * np.array(
        [10.0, 18.0, 20.0]
    )

    # Burning: warm edge → bright core (cell-level; glow after upscale).
    burn_mix = np.clip(0.2 + 0.75 * patch, 0.0, 1.0)
    burning_rgb = _lerp_rgb(_FIRE_EDGE, _FIRE_CORE, burn_mix)

    colors = np.zeros((h, w, 3), dtype=np.float64)
    empty_m = grid == int(CellState.EMPTY)
    fuel_m = grid == int(CellState.FUEL)
    burning_m = grid == int(CellState.BURNING)
    burned_m = grid == int(CellState.BURNED)
    barrier_m = grid == int(CellState.BARRIER)

    colors[empty_m] = empty_rgb[empty_m]
    colors[fuel_m] = fuel_rgb[fuel_m]
    colors[burning_m] = burning_rgb[burning_m]
    colors[burned_m] = burned_rgb[burned_m]
    colors[barrier_m] = barrier_rgb[barrier_m]

    # Moisture: wetter → darker + slight cool shift (readable on fuel greens).
    moist_scale = 1.0 - 0.48 * moisture
    damp_mask = fuel_m | burned_m | empty_m
    colors[damp_mask] *= moist_scale[damp_mask][..., None]
    if np.any(fuel_m):
        wet = colors[fuel_m].copy()
        wet[:, 0] = np.clip(wet[:, 0] - 18.0 * moisture[fuel_m], 0.0, 255.0)
        wet[:, 2] = np.clip(wet[:, 2] + 14.0 * moisture[fuel_m], 0.0, 255.0)
        colors[fuel_m] = wet
    # Barriers pick up a cooler cyan when wet.
    if np.any(barrier_m):
        cool = colors[barrier_m].copy()
        cool[:, 1] = np.clip(cool[:, 1] + 12.0 * moisture[barrier_m], 0.0, 255.0)
        cool[:, 2] = np.clip(cool[:, 2] + 28.0 * moisture[barrier_m], 0.0, 255.0)
        cool *= (1.0 - 0.12 * moisture[barrier_m])[..., None]
        colors[barrier_m] = cool

    if session.show_risk:
        risk = session.risk_map()
        r = np.clip(risk, 0.0, 1.0)[..., None]
        blended = colors * (1.0 - r) + RISK_TINT * r
        colors = np.where(fuel_m[..., None], blended, colors)

    colors = np.clip(colors, 0.0, 255.0)

    # Upscale cells (nearest neighbor); independent axes → landscape map.
    img = np.repeat(np.repeat(colors, ch, axis=0), cw, axis=1)

    # Soft per-cell vignette — breaks flat fills without hiding the CA lattice.
    if ch >= 4 and cw >= 4:
        yy = (np.arange(ch) + 0.5) / ch - 0.5
        xx = (np.arange(cw) + 0.5) / cw - 0.5
        gy, gx = np.meshgrid(yy, xx, indexing="ij")
        vignette = 0.88 + 0.18 * np.clip(
            1.0 - (gx * gx + gy * gy) * 2.8, 0.0, 1.0
        )
        img = img * np.tile(vignette, (h, w))[..., None]

    # Per-pixel terrain grain (readable after Streamlit stretch; still educational).
    ih, iw = img.shape[:2]
    py, px = np.mgrid[0:ih, 0:iw].astype(np.float64)
    g1 = _hash_noise(py, px, float(seed) + 3.0)
    g2 = _hash_noise(np.floor(py / 2.0), np.floor(px / 2.0), float(seed) + 9.0)
    grain = ((g1 - 0.5) * 14.0 + (g2 - 0.5) * 10.0)[..., None]
    img = np.clip(img + grain, 0.0, 255.0)

    # Soft fire glow: bright cores + blurred bloom (numpy; educational heat halo).
    if np.any(burning_m) and ch >= 4 and cw >= 4:
        yy = (np.arange(ch) + 0.5) / ch - 0.5
        xx = (np.arange(cw) + 0.5) / cw - 0.5
        gy, gx = np.meshgrid(yy, xx, indexing="ij")
        radial = np.clip(1.0 - np.sqrt(gx * gx + gy * gy) * 1.25, 0.0, 1.0)
        core = radial[..., None] * (_FIRE_CORE - _FIRE_EDGE)
        # Stamp cores via tiling where burning (vectorized).
        burn_u = np.repeat(np.repeat(burning_m.astype(np.float64), ch, 0), cw, 1)
        core_tile = np.tile(core, (h, w, 1))
        img = np.clip(img + core_tile * burn_u[..., None] * 1.05, 0.0, 255.0)
        # Blurred bloom so fire reads as a glow, not only flat orange cells.
        radius = max(2, min(cw, ch) // 2 + 1)
        bloom = _box_blur(burn_u, radius)
        bloom = np.clip(bloom * 1.35, 0.0, 1.0)[..., None]
        glow_rgb = np.array([255.0, 120.0, 36.0])
        img = np.clip(img + bloom * glow_rgb * 0.48, 0.0, 255.0)

    # Light cell grid so the CA lattice stays readable.
    img = img.copy()
    grid_line = np.array([22.0, 24.0, 18.0])
    img[0::ch, :, :] = np.clip(img[0::ch, :, :] - grid_line, 0.0, 255.0)
    img[:, 0::cw, :] = np.clip(img[:, 0::cw, :] - grid_line, 0.0, 255.0)

    img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)

    if session.show_deployments:
        edge_y = max(1, ch // 6)
        edge_x = max(1, cw // 6)
        for x, y in session.deployments:
            y0, x0 = int(y) * ch, int(x) * cw
            img_u8[y0 : y0 + edge_y, x0 : x0 + cw] = DEPLOY_OUTLINE
            img_u8[y0 + ch - edge_y : y0 + ch, x0 : x0 + cw] = DEPLOY_OUTLINE
            img_u8[y0 : y0 + ch, x0 : x0 + edge_x] = DEPLOY_OUTLINE
            img_u8[y0 : y0 + ch, x0 + cw - edge_x : x0 + cw] = DEPLOY_OUTLINE

    # Homes / priority assets: warm amber inset (distinct from cyan firebreaks).
    pri = getattr(session, "priority_cells", None) or ()
    if pri:
        inset_y = max(2, ch // 4)
        inset_x = max(2, cw // 4)
        pri_rgb = tuple(int(c) for c in pal.PRIORITY)
        for cell in pri:
            x, y = int(cell[0]), int(cell[1])
            if not (0 <= x < w and 0 <= y < h):
                continue
            y0, x0 = y * ch, x * cw
            y1, x1 = y0 + inset_y, x0 + inset_x
            y2, x2 = y0 + ch - inset_y, x0 + cw - inset_x
            img_u8[y1:y2, x1:x2] = pri_rgb
            # Thin white ring so priority stays readable on dense greens.
            edge = max(1, min(inset_y, inset_x) // 3)
            img_u8[y1 : y1 + edge, x1:x2] = DEPLOY_OUTLINE
            img_u8[y2 - edge : y2, x1:x2] = DEPLOY_OUTLINE
            img_u8[y1:y2, x1 : x1 + edge] = DEPLOY_OUTLINE
            img_u8[y1:y2, x2 - edge : x2] = DEPLOY_OUTLINE

    ring_y = max(1, ch // 5)
    ring_x = max(1, cw // 5)
    for cell in session.scenario_view()["ignition_cells"]:
        x, y = int(cell[0]), int(cell[1])
        y0, x0 = y * ch, x * cw
        img_u8[y0 : y0 + ring_y, x0 : x0 + cw] = IGNITION_MARK
        img_u8[y0 + ch - ring_y : y0 + ch, x0 : x0 + cw] = IGNITION_MARK
        img_u8[y0 : y0 + ch, x0 : x0 + ring_x] = IGNITION_MARK
        img_u8[y0 : y0 + ch, x0 + cw - ring_x : x0 + cw] = IGNITION_MARK

    return img_u8


def wind_arrow_svg(direction_deg: float, speed: float, size: int = 40) -> str:
    """Inline SVG compass: 0° = +x (right), 90° = +y (down)."""
    cx = cy = size / 2
    length = size * 0.28 + min(14.0, float(speed)) * 0.9
    rad = math.radians(float(direction_deg) % 360.0)
    dx, dy = math.cos(rad), math.sin(rad)
    tip_x, tip_y = cx + dx * length, cy + dy * length
    left = math.radians(direction_deg + 150)
    right = math.radians(direction_deg - 150)
    head = 7
    p1 = (tip_x + math.cos(left) * head, tip_y + math.sin(left) * head)
    p2 = (tip_x + math.cos(right) * head, tip_y + math.sin(right) * head)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="{cx}" cy="{cy}" r="{size/2 - 2}" fill="#1c2430" '
        f'stroke="#78c8ff" stroke-width="1.5"/>'
        f'<line x1="{cx}" y1="{cy}" x2="{tip_x}" y2="{tip_y}" '
        f'stroke="#78c8ff" stroke-width="2.5" stroke-linecap="round"/>'
        f'<polygon points="{tip_x},{tip_y} {p1[0]},{p1[1]} {p2[0]},{p2[1]}" '
        f'fill="#78c8ff"/>'
        f"</svg>"
    )


def render_app() -> None:
    st.set_page_config(
        page_title="Smart Fireguard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    from fireguard.ui.response_app import render_dashboard

    st.session_state.pop("ui", None)
    render_dashboard()


def main() -> None:
    render_app()


if __name__ == "__main__":
    main()
