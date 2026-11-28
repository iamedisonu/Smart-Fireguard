"""Streamlit browser UI over ``UISession`` (Stage 6 primary demo).

Map-first landscape layout for a typical MacBook (~1440×900): a wide rectangle
CA map fills the main pane; transport, knobs, tips, and presets stay compact in
the sidebar; live stats + compare sit in a readable side column. Tips collapsed.

Run from the project root (venv on)::

    streamlit run src/fireguard/ui/streamlit_app.py

Or::

    python -m fireguard.ui
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import numpy as np
import streamlit as st

from fireguard.ca.grid import CellState
from fireguard.ui import palette as pal
from fireguard.ui.session import (
    ONBOARDING_TIPS,
    TRY_PRESETS,
    InterventionMode,
    UISession,
)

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

LEGEND = pal.LEGEND

_TICK_SEC = 0.15
# Landscape map targets for a typical MacBook main pane (~1440×900 with sidebar).
# Wide rectangle fills the map column; height leaves room for burned % / wind / legend.
_MAP_TARGET_W = 880
_MAP_TARGET_H = 520
# Match Stage 7 laptop GA budget (honest single-seed demo; offline suite owns means).
_UI_GA_POP = 8
_UI_GA_GENS = 6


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

    # Priority assets: magenta-violet inset (distinct from cyan barriers).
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


def _cell_size_for(session: UISession) -> tuple[int, int]:
    """Landscape cell size (w, h) so the map fills width and stays under the fold."""
    assert session.sim is not None
    gw, gh = int(session.sim.width), int(session.sim.height)
    # Wider than tall: ~1.8:1 overall for a square grid → fills main column.
    cell_w = max(12, min(30, _MAP_TARGET_W // gw))
    cell_h = max(9, min(20, _MAP_TARGET_H // gh))
    # Keep mild landscape even on non-square grids.
    if cell_w < cell_h:
        cell_w = cell_h
    return cell_w, cell_h


def _get_session() -> UISession:
    if "ui" not in st.session_state:
        # Windy default so none / random / GA actually separate (calm barely burns).
        ui = UISession(scenario_id="ca_windy_ridge")
        ui.ga_pop_size = _UI_GA_POP
        ui.ga_generations = _UI_GA_GENS
        # Tips stay collapsed; teach pauses off so the live talk is not interrupted.
        ui.show_onboarding = False
        ui.onboarding_index = 0
        ui.teach_enabled = False
        st.session_state.ui = ui
    return st.session_state.ui  # type: ignore[return-value]


def _sync_teach_from_widget(ui: UISession) -> None:
    """Trust the keyed checkbox (default off); never resurrect dataclass True."""
    ui.set_teach_enabled(bool(st.session_state.get("teach_pauses", False)))


def _start_with_spinner(ui: UISession) -> None:
    """Reset + deploy + run; show a spinner while GA evolves."""
    _sync_teach_from_widget(ui)
    if ui.mode is InterventionMode.GA:
        with st.spinner(
            f"GA evolving barriers (pop={ui.ga_pop_size}, gens={ui.ga_generations})…"
        ):
            ui.start()
    else:
        ui.start()


def _play_with_spinner(ui: UISession) -> None:
    """Resume / deploy-at-step-0; spinner only when GA must run first."""
    _sync_teach_from_widget(ui)
    needs_ga = (
        ui.mode is InterventionMode.GA
        and not ui.deployments
        and ui.sim is not None
        and ui.sim.step_index == 0
    )
    if needs_ga:
        with st.spinner(
            f"GA evolving barriers (pop={ui.ga_pop_size}, gens={ui.ga_generations})…"
        ):
            ui.play()
    else:
        ui.play()


def _fmt_delta(pp: float) -> str:
    sign = "+" if pp >= 0 else ""
    return f"{sign}{pp:.1f} pp"


def _inject_compact_css() -> None:
    """Tight chrome; map stays large but never buries legend / stats / compare."""
    st.markdown(
        """
        <style>
        /* Keep toolbar thin; main content must clear it so Step isn't clipped. */
        header[data-testid="stHeader"] {
            height: 2.75rem !important;
            background: transparent !important;
        }
        .stAppDeployButton, #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        .block-container {
            /* Must clear ~56px Streamlit toolbar so Step metric is fully visible. */
            padding-top: 3.1rem !important;
            padding-bottom: 0.55rem !important;
            padding-left: 0.9rem !important;
            padding-right: 1rem !important;
            max-width: 100% !important;
        }
        [data-testid="stSidebar"] {
            min-width: 16rem !important;
            max-width: 18rem !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 0.55rem;
            padding-bottom: 0.5rem;
        }
        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            font-size: 0.95rem !important;
            margin: 0.2rem 0 0.3rem 0 !important;
        }
        h1, h2, h3 { font-size: 1.1rem !important; margin: 0 0 0.25rem 0 !important;
                     padding: 0 !important; line-height: 1.25 !important; }
        [data-testid="stCaption"] { font-size: 0.8rem !important;
                                    margin-bottom: 0.2rem !important;
                                    opacity: 0.92 !important; }
        /* Readable live stats (were ~0.65rem / hard to see). */
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
            line-height: 1.15 !important;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
            opacity: 0.92 !important;
        }
        div[data-testid="stMetricDelta"] { font-size: 0.78rem !important; }
        [data-testid="stMetric"] {
            padding: 0.15rem 0.35rem 0.25rem 0.35rem !important;
            background: rgba(255,255,255,0.04);
            border-radius: 0.35rem;
        }
        [data-testid="stVerticalBlock"] > div { gap: 0.32rem !important; }
        [data-testid="stHorizontalBlock"] { gap: 0.55rem !important; }
        .stButton > button { padding-top: 0.28rem !important;
                             padding-bottom: 0.28rem !important;
                             min-height: 2rem !important;
                             font-size: 0.9rem !important; }
        /* Landscape map fills column width; height capped so chrome stays visible. */
        [data-testid="stImage"] {
            margin-bottom: 0.15rem !important;
        }
        [data-testid="stImage"] img {
            width: 100% !important;
            max-width: 100% !important;
            max-height: min(62vh, 540px) !important;
            height: auto !important;
            object-fit: fill;
            /* Soft terrain + fire glow; avoid harsh nearest-neighbor stretch. */
            image-rendering: auto;
            display: block;
        }
        [data-testid="stProgress"] { margin: 0.2rem 0 0.25rem 0 !important; }
        [data-testid="stDataFrame"] { margin-top: 0.2rem !important; }
        .fg-legend {
            font-size: 0.82rem;
            line-height: 1.55;
            opacity: 1;
            color: #e8e6e3;
            margin-top: 0.15rem;
        }
        .fg-legend span { margin-right: 0.65rem; white-space: nowrap; }
        .fg-side-title {
            font-size: 0.95rem;
            font-weight: 600;
            margin: 0.35rem 0 0.2rem 0;
            color: #e8e6e3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _legend_html() -> str:
    chips = []
    for name, color in LEGEND:
        r, g, b = color
        chips.append(
            f'<span>'
            f'<span style="display:inline-block;width:11px;height:11px;'
            f'background:rgb({r},{g},{b});border:1px solid #aaa;'
            f'vertical-align:middle;margin-right:4px;"></span>'
            f'{name}</span>'
        )
    return '<div class="fg-legend">' + " ".join(chips) + "</div>"


def render_app() -> None:
    st.set_page_config(
        page_title="FireGuard AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_compact_css()

    ui = _get_session()
    assert ui.sim is not None
    # Apply teach default before any Start/Compare handler can deploy.
    if "teach_pauses" not in st.session_state:
        st.session_state.teach_pauses = False
    _sync_teach_from_widget(ui)

    # ---- sidebar: all controls (keep main pane for the map) ------------
    with st.sidebar:
        st.markdown("**FireGuard AI**")
        st.caption("CA + GA · none / random / GA")
        st.caption("Demo: windy → Start each mode → Compare")

        st.header("Run")
        r1, r2 = st.columns(2)
        with r1:
            if st.button("Play" if not ui.running else "Pause", width="stretch"):
                if ui.running:
                    ui.pause()
                else:
                    _play_with_spinner(ui)
                st.rerun()
            if st.button("Reset", width="stretch"):
                ui.reset()
                st.rerun()
        with r2:
            if st.button("Step", width="stretch"):
                if ui.active_teach is not None:
                    ui.dismiss_teach()
                ui.step_once()
                st.rerun()
            if st.button(
                "Start",
                width="stretch",
                help="Reset, deploy for the selected mode, then run",
            ):
                _start_with_spinner(ui)
                st.rerun()
        if st.button(
            "Compare modes",
            width="stretch",
            help="Re-sim none / random / GA on this seed (~30–90 s on windy)",
        ):
            _sync_teach_from_widget(ui)
            with st.spinner(
                "Comparing none / random / GA on this seed "
                f"(GA pop={ui.ga_pop_size}, gens={ui.ga_generations})…"
            ):
                ui.compare_all()
            st.rerun()

        st.header("Scenario & mode")
        scenarios = ui.list_scenario_ids()
        sc_idx = scenarios.index(ui.scenario_id) if ui.scenario_id in scenarios else 0
        new_sc = st.selectbox("Scenario", scenarios, index=sc_idx)
        if new_sc != ui.scenario_id:
            # Load in-place; avoid early rerun so sidebar widgets stay mounted.
            ui.load_scenario(new_sc)
            ui.compare.clear()

        mode_labels = {
            InterventionMode.NONE: "none",
            InterventionMode.RANDOM: "random",
            InterventionMode.GA: "GA",
        }
        mode_choice = st.radio(
            "Intervention",
            list(InterventionMode),
            index=list(InterventionMode).index(ui.mode),
            format_func=lambda m: mode_labels[m],
            horizontal=True,
        )
        if mode_choice != ui.mode:
            # Do not st.rerun() here — that unmounts widgets below (teach
            # checkbox) mid-run and was flipping Teach pauses back on.
            ui.set_mode(mode_choice)

        k = st.slider("K (budget)", 0, 24, int(ui.k))
        if k != ui.k:
            ui.set_k(k)

        with st.expander("Environment", expanded=False):
            wind_speed = st.slider("Wind speed", 0.0, 12.0, float(ui.wind_speed), 0.5)
            wind_dir = st.slider(
                "Wind ° (0=E, 90=S)",
                0.0,
                359.0,
                float(ui.wind_direction_deg) % 360.0,
                15.0,
            )
            if wind_speed != ui.wind_speed or wind_dir != ui.wind_direction_deg:
                ui.set_wind(speed=wind_speed, direction_deg=wind_dir)

            moisture = st.slider("Moisture", 0.0, 1.0, float(ui.moisture), 0.05)
            if moisture != ui.moisture:
                ui.set_moisture(moisture)

            p_veg = st.slider("Vegetation (p_veg)", 0.0, 1.0, float(ui.p_veg), 0.05)
            if abs(p_veg - ui.p_veg) > 1e-9:
                ui.set_veg(p_veg)

        show_risk = st.checkbox("Risk overlay", value=ui.show_risk)
        show_dep = st.checkbox("Deploy outlines", value=ui.show_deployments)
        ui.show_risk = bool(show_risk)
        ui.show_deployments = bool(show_dep)
        teach_on = st.checkbox(
            "Teach pauses",
            key="teach_pauses",
            persist_state="session",
            help="Pause with a short explanation after deploy / barrier hit / compare",
        )
        ui.set_teach_enabled(bool(teach_on))

        with st.expander("Ignition", expanded=False):
            w, h = int(ui.sim.width), int(ui.sim.height)
            ix = st.number_input("x", 0, max(0, w - 1), 0, key="ign_x")
            iy = st.number_input("y", 0, max(0, h - 1), 0, key="ign_y")
            if st.button("Add ignition", width="stretch"):
                ui.add_ignition(int(ix), int(iy))
                st.rerun()

        with st.expander("Try this", expanded=True):
            for preset in TRY_PRESETS:
                label = preset.label
                if ui.last_preset_id == preset.id:
                    label = f"✓ {label}"
                if st.button(
                    label,
                    key=f"preset_{preset.id}",
                    help=preset.tip,
                    width="stretch",
                ):
                    _sync_teach_from_widget(ui)
                    label_spin = preset.label
                    with st.spinner(f"Loading {label_spin}…"):
                        if preset.mode is InterventionMode.GA:
                            ui.ga_pop_size = _UI_GA_POP
                            ui.ga_generations = _UI_GA_GENS
                        ui.apply_preset(preset.id)
                    st.rerun()

        # Tips are read-only help — never freeze the CA via show_onboarding.
        tip_box = st.expander("Tips", expanded=False, key="tips_exp")
        with tip_box:
            tip_i = int(st.session_state.get("tips_i", 0)) % len(ONBOARDING_TIPS)
            tip = ONBOARDING_TIPS[tip_i]
            st.markdown(f"**{tip_i + 1}/{len(ONBOARDING_TIPS)} — {tip.title}**")
            st.caption(tip.body)
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Next", key="tip_next", width="stretch"):
                    st.session_state.tips_i = (tip_i + 1) % len(ONBOARDING_TIPS)
                    st.rerun()
            with b2:
                if st.button("Reset tips", key="tip_reset", width="stretch"):
                    st.session_state.tips_i = 0
                    st.rerun()

        w, h = int(ui.sim.width), int(ui.sim.height)
        st.caption(f"{w}×{h} · `{ui.status}` · {ui.mode.value}")

    # Live fragment only while playing — avoids full-page sleep/rerun flicker.
    if ui.running and ui.active_teach is None and not ui.show_onboarding:
        _render_main_panel_live(ui)
    else:
        _draw_main_panel(ui)


@st.fragment(run_every=timedelta(seconds=_TICK_SEC))
def _render_main_panel_live(ui: UISession) -> None:
    """Tick CA inside a fragment so the sidebar does not rebuild every frame."""
    ui.step()
    _draw_main_panel(ui)
    if not ui.running or ui.active_teach is not None:
        st.rerun()


def _draw_main_panel(ui: UISession) -> None:
    """Map + live stats + compare table (shared by live and paused paths)."""
    if ui.active_teach is not None:
        teach = ui.active_teach
        st.info(teach.body, icon=":material/school:", title=teach.title)
        if st.button("Got it — continue", key="teach_dismiss"):
            ui.dismiss_teach()
            st.rerun()

    map_col, side_col = st.columns([2.7, 1.0], gap="medium")

    burned = ui.burned_percent()
    stats = ui.live_stats()

    with map_col:
        cell_w, cell_h = _cell_size_for(ui)
        rgb = grid_to_rgb(ui, cell_w=cell_w, cell_h=cell_h)
        st.image(
            rgb,
            caption=(
                f"{ui.scenario_id} · step {ui.sim.step_index} · "
                f"{cell_w}×{cell_h}px/cell · {rgb.shape[1]}×{rgb.shape[0]}"
            ),
            width="stretch",
            alt="Wildfire cellular automata grid",
        )
        st.progress(min(1.0, burned / 100.0), text=f"Burned {burned:.1f}%")
        wind_c, meta_c = st.columns([1, 6], vertical_alignment="center")
        with wind_c:
            st.markdown(
                wind_arrow_svg(ui.wind_direction_deg, ui.wind_speed, size=44),
                unsafe_allow_html=True,
            )
        with meta_c:
            st.caption(
                f"Wind {ui.wind_speed:.1f} · {ui.wind_direction_deg:.0f}° · "
                f"protected {stats['containment_fraction'] * 100:.1f}% · "
                f"resources {stats['resources_used']}/{ui.k} · **{ui.mode.value}**"
            )
            st.markdown(_legend_html(), unsafe_allow_html=True)

    with side_col:
        counts = ui.sim.counts()
        # Prefer live step_index so the metric matches the map caption.
        st.metric("Step", int(ui.sim.step_index))
        st.metric("Burning", int(counts.get("burning", 0)))
        st.metric("Burned %", f"{burned:.1f}")
        st.metric("K used", int(stats["resources_used"]))

        st.markdown('<div class="fg-side-title">Compare</div>', unsafe_allow_html=True)
        if not ui.compare:
            st.caption("Run **Compare modes** (~30–90 s on windy).")
        else:
            rows: list[dict[str, Any]] = []
            for row in ui.compare_table():
                ct = row["containment_time"]
                rows.append(
                    {
                        "mode": row["mode"],
                        "burn%": round(row["burned_fraction"] * 100, 1),
                        "prot%": round(row["protected_fraction"] * 100, 1),
                        "K": int(row["resources_used"]),
                        # Always str so Arrow never sees mixed int/str in column t.
                        "t": "—" if ct is None else str(int(ct)),
                    }
                )
            st.dataframe(rows, hide_index=True, width="stretch", height=180)
            deltas = ui.compare_deltas()
            if deltas:
                st.metric(
                    "GA vs none",
                    _fmt_delta(float(deltas["ga_vs_none_burned_pp"])),
                    help="+pp = less burned than none (good)",
                )
                st.metric(
                    "GA vs random",
                    _fmt_delta(float(deltas["ga_vs_random_burned_pp"])),
                )
                st.caption(
                    f"Best: **{deltas['best_mode']}** · single-seed live run "
                    "(Stage 7 suite owns the spoken means)"
                )


def main() -> None:
    render_app()


if __name__ == "__main__":
    main()
