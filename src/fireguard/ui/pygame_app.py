"""Pygame teachable demo over ``UISession`` (Stage 6).

Prioritizes player understanding: onboarding tips, legend, wind arrow,
burned % meter, try-this presets, A/B compare callouts, and pause
explanations when fire hits a barrier or GA places resources.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any

from fireguard.ca.grid import CellState
from fireguard.ui import palette as pal
from fireguard.ui.fonts import UiFont, make_font
from fireguard.ui.session import (
    ONBOARDING_TIPS,
    TRY_PRESETS,
    InterventionMode,
    OnboardingTip,
    TeachPause,
    UISession,
)

# Shared Stages 6–8 palette (legend-aligned with Streamlit / charts / slides)
COLORS = {
    CellState.EMPTY: pal.EMPTY,
    CellState.FUEL: pal.FUEL,
    CellState.BURNING: pal.BURNING,
    CellState.BURNED: pal.BURNED,
    CellState.BARRIER: pal.BARRIER,
}
RISK_TINT = pal.RISK_TINT
DEPLOY_OUTLINE = pal.DEPLOY_OUTLINE
IGNITION_MARK = pal.IGNITION_MARK
PANEL_BG = (18, 22, 28)
STRIP_BG = (12, 14, 18)
BTN_BG = (42, 48, 58)
BTN_BG_HOVER = (58, 68, 82)
BTN_BG_ON = (70, 110, 160)
BTN_BG_RUN = (55, 120, 70)
BTN_BG_PAUSE = (140, 90, 40)
BTN_BG_PRESET = (55, 78, 98)
BTN_BORDER = (90, 100, 118)
TEXT = (235, 236, 238)
MUTED = (155, 162, 175)
ACCENT = (255, 176, 55)
DANGER = (230, 90, 70)
OK = (110, 205, 130)
CALL_OUT = (255, 210, 90)
OVERLAY_DIM = (8, 10, 14)
CARD_BG = (28, 34, 44)
WIND_COLOR = (120, 200, 255)
METER_BG = (35, 40, 48)
METER_FILL = (220, 95, 45)
METER_OK = (90, 180, 110)

LEGEND_ITEMS = pal.LEGEND_ITEMS


@dataclass
class Button:
    """Clickable HUD control with optional hotkey hint + tooltip."""

    id: str
    label: str
    rect: Any  # pygame.Rect
    hotkey: str = ""
    tip: str = ""
    toggle: bool = False
    on: bool = False
    group: str | None = None
    enabled: bool = True
    style: str = "default"  # default | preset | accent

    def draw(self, pygame, screen, font: UiFont, mouse_pos) -> None:
        hover = self.rect.collidepoint(mouse_pos) and self.enabled
        if not self.enabled:
            bg = (32, 34, 38)
            fg = (110, 110, 110)
        elif self.on:
            bg = BTN_BG_ON if self.toggle else BTN_BG_RUN
            fg = TEXT
        elif hover:
            bg = BTN_BG_HOVER
            fg = TEXT
        elif self.style == "preset":
            bg = BTN_BG_PRESET
            fg = TEXT
        elif self.style == "accent":
            bg = (90, 70, 40)
            fg = TEXT
        else:
            bg = BTN_BG
            fg = TEXT
        if self.id == "play" and self.on:
            bg = BTN_BG_PAUSE if hover else BTN_BG_RUN
        pygame.draw.rect(screen, bg, self.rect, border_radius=4)
        pygame.draw.rect(screen, BTN_BORDER, self.rect, width=1, border_radius=4)
        label = self.label
        if self.hotkey:
            label = f"{self.label}  {self.hotkey}"
        img = font.render(label, True, fg)
        tx = self.rect.x + (self.rect.w - img.get_width()) // 2
        ty = self.rect.y + (self.rect.h - img.get_height()) // 2
        screen.blit(img, (tx, ty))


@dataclass
class UiChrome:
    """Layout rects + button list for the side panel / help strip."""

    buttons: list[Button] = field(default_factory=list)
    panel_x: int = 0
    help_y: int = 0
    help_h: int = 28
    tip: str = ""
    meter_rect: Any = None
    legend_origin: tuple[int, int] = (0, 0)
    compare_origin: tuple[int, int] = (0, 0)
    stats_origin: tuple[int, int] = (0, 0)


def _try_import_pygame():
    try:
        import pygame
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "pygame is required for the UI. Install with: pip install pygame"
        ) from exc
    return pygame


def _wrap_text(font: UiFont, text: str, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        trial = f"{cur} {word}"
        if font.size(trial)[0] <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def grid_to_surface(pygame, session: UISession, cell_px: int):
    """Draw the CA grid (and optional risk / deployment overlays) to a Surface."""
    assert session.sim is not None
    h, w = session.sim.grid.shape
    surf = pygame.Surface((w * cell_px, h * cell_px))
    grid = session.sim.grid
    risk = session.risk_map() if session.show_risk else None

    for y in range(h):
        for x in range(w):
            state = int(grid[y, x])
            color = list(COLORS.get(state, (255, 0, 255)))
            if risk is not None and state == CellState.FUEL and risk[y, x] > 0:
                r = float(risk[y, x])
                color[0] = int(color[0] * (1 - r) + RISK_TINT[0] * r)
                color[1] = int(color[1] * (1 - r) + RISK_TINT[1] * r)
                color[2] = int(color[2] * (1 - r) + RISK_TINT[2] * r)
            pygame.draw.rect(
                surf,
                tuple(color),
                (x * cell_px, y * cell_px, cell_px, cell_px),
            )

    if session.show_deployments:
        for x, y in session.deployments:
            pygame.draw.rect(
                surf,
                DEPLOY_OUTLINE,
                (x * cell_px, y * cell_px, cell_px, cell_px),
                width=max(1, cell_px // 6),
            )

    # Priority assets — magenta-violet inset (shared palette)
    inset = max(2, cell_px // 4)
    for cell in getattr(session, "priority_cells", ()) or ():
        x, y = int(cell[0]), int(cell[1])
        pygame.draw.rect(
            surf,
            pal.PRIORITY,
            (
                x * cell_px + inset,
                y * cell_px + inset,
                cell_px - 2 * inset,
                cell_px - 2 * inset,
            ),
        )

    for cell in session.scenario_view()["ignition_cells"]:
        x, y = int(cell[0]), int(cell[1])
        cx = x * cell_px + cell_px // 2
        cy = y * cell_px + cell_px // 2
        pygame.draw.circle(surf, IGNITION_MARK, (cx, cy), max(2, cell_px // 3), 1)

    return surf


def draw_wind_arrow(
    pygame,
    screen,
    session: UISession,
    *,
    origin: tuple[int, int],
    size: int = 54,
) -> None:
    """Draw a compass-style wind arrow (0° = +x / right, 90° = +y / down)."""
    ox, oy = origin
    cx, cy = ox + size // 2, oy + size // 2
    pygame.draw.circle(screen, (28, 36, 48), (cx, cy), size // 2)
    pygame.draw.circle(screen, WIND_COLOR, (cx, cy), size // 2, 1)
    # Length scales lightly with wind speed for visual punch
    length = int(size * 0.32 + min(18.0, session.wind_speed) * 1.4)
    rad = math.radians(session.wind_direction_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    tip = (int(cx + dx * length), int(cy + dy * length))
    pygame.draw.line(screen, WIND_COLOR, (cx, cy), tip, 3)
    # Arrow head
    left = math.radians(session.wind_direction_deg + 150)
    right = math.radians(session.wind_direction_deg - 150)
    head = 10
    pygame.draw.polygon(
        screen,
        WIND_COLOR,
        [
            tip,
            (int(tip[0] + math.cos(left) * head), int(tip[1] + math.sin(left) * head)),
            (int(tip[0] + math.cos(right) * head), int(tip[1] + math.sin(right) * head)),
        ],
    )
    label = f"wind {session.wind_speed:.1f}"
    # caller blits text separately if needed


def draw_burned_meter(
    pygame,
    screen,
    font: UiFont,
    session: UISession,
    rect,
) -> None:
    """Live burned % bar under / beside the grid."""
    pct = session.burned_percent()
    pygame.draw.rect(screen, METER_BG, rect, border_radius=4)
    fill_w = int(rect.w * max(0.0, min(1.0, pct / 100.0)))
    if fill_w > 0:
        fill_color = METER_FILL if pct >= 35 else METER_OK
        pygame.draw.rect(
            screen,
            fill_color,
            (rect.x, rect.y, fill_w, rect.h),
            border_radius=4,
        )
    pygame.draw.rect(screen, BTN_BORDER, rect, width=1, border_radius=4)
    label = font.render(f"Burned  {pct:.1f}%", True, TEXT)
    screen.blit(
        label,
        (
            rect.x + 8,
            rect.y + (rect.h - label.get_height()) // 2,
        ),
    )
    prot = font.render(
        f"protected {session.live_stats()['containment_fraction'] * 100:.1f}%",
        True,
        MUTED,
    )
    screen.blit(
        prot,
        (
            rect.right - prot.get_width() - 8,
            rect.y + (rect.h - prot.get_height()) // 2,
        ),
    )


def draw_legend(
    pygame,
    screen,
    font: UiFont,
    font_sm: UiFont,
    origin: tuple[int, int],
    width: int,
) -> int:
    """Color key for states / barriers / risk. Returns y after block."""
    x, y = origin
    title = font.render("Legend", True, ACCENT)
    screen.blit(title, (x, y))
    y += title.get_height() + 4
    sw = 14
    for name, color, tip in LEGEND_ITEMS:
        pygame.draw.rect(screen, color, (x, y + 2, sw, sw), border_radius=2)
        if name in ("Barrier", "Firebreak"):
            pygame.draw.rect(screen, DEPLOY_OUTLINE, (x, y + 2, sw, sw), width=1)
        if name == "Ignition":
            pygame.draw.circle(screen, color, (x + sw // 2, y + 2 + sw // 2), 5, 1)
        label = font_sm.render(f"{name} — {tip}", True, MUTED)
        screen.blit(label, (x + sw + 8, y))
        y += max(sw, label.get_height()) + 3
        if y > origin[1] + 160:
            break
    _ = width
    return y


def draw_compare_panel(
    pygame,
    screen,
    font: UiFont,
    font_lg: UiFont,
    font_sm: UiFont,
    session: UISession,
    origin: tuple[int, int],
    width: int,
) -> int:
    """Side-by-side mode table + big burned-% delta callouts."""
    x, y = origin
    title = font.render("A/B compare  none · random · GA", True, ACCENT)
    screen.blit(title, (x, y))
    y += title.get_height() + 6

    if not session.compare:
        tip = font_sm.render("Press Compare (C) for a full three-mode run.", True, MUTED)
        screen.blit(tip, (x, y))
        return y + tip.get_height() + 4

    # Header
    header = font_sm.render("mode     burned   protected   K    t", True, MUTED)
    screen.blit(header, (x, y))
    y += header.get_height() + 2

    for row in session.compare_table():
        ct = row["containment_time"]
        ct_s = "—" if ct is None else str(ct)
        line = (
            f"{row['mode']:7s}  {row['burned_fraction'] * 100:5.1f}%   "
            f"{row['protected_fraction'] * 100:5.1f}%   "
            f"{row['resources_used']:2d}   {ct_s}"
        )
        img = font_sm.render(line, True, TEXT)
        screen.blit(img, (x, y))
        y += img.get_height() + 2

    deltas = session.compare_deltas()
    y += 8
    callouts = [
        (
            f"Random vs none: {deltas['random_vs_none_burned_pp']:+.1f} pp burned",
            OK if deltas["random_vs_none_burned_pp"] >= 0 else DANGER,
        ),
        (
            f"GA vs none: {deltas['ga_vs_none_burned_pp']:+.1f} pp burned",
            OK if deltas["ga_vs_none_burned_pp"] >= 0 else DANGER,
        ),
        (
            f"GA vs random: {deltas['ga_vs_random_burned_pp']:+.1f} pp burned",
            OK if deltas["ga_vs_random_burned_pp"] >= 0 else DANGER,
        ),
    ]
    best = font_lg.render(
        f"Best so far: {deltas['best_mode'].upper()}",
        True,
        CALL_OUT,
    )
    screen.blit(best, (x, y))
    y += best.get_height() + 4
    for text, color in callouts:
        # Positive pp = acres saved vs baseline
        card = pygame.Rect(x, y, width - 8, 22)
        pygame.draw.rect(screen, CARD_BG, card, border_radius=3)
        img = font.render(text, True, color)
        screen.blit(img, (x + 6, y + 3))
        y += 26
    note = font_sm.render(
        "+pp = less burned than baseline (good)",
        True,
        MUTED,
    )
    screen.blit(note, (x, y))
    return y + note.get_height() + 4


def _blit_lines(
    screen,
    font: UiFont,
    lines: list[tuple[str, tuple[int, int, int]]],
    x: int,
    y: int,
    lh: int,
) -> int:
    """Blit HUD text lines; return y after last line."""
    for i, (text, color) in enumerate(lines):
        if text == "":
            continue
        img = font.render(text, True, color)
        screen.blit(img, (x, y + i * lh))
    return y + len(lines) * lh


def _stats_lines(session: UISession) -> list[tuple[str, tuple[int, int, int]]]:
    snap = session.live_stats()
    counts = snap.get("counts") or {}
    burning = int(counts.get("burning", 0))
    burned = int(counts.get("burned", 0))
    fuel = int(counts.get("fuel", 0))
    barriers = int(counts.get("barrier", 0))
    run_color = OK if session.running else (ACCENT if session.status == "paused" else MUTED)
    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"Smart Fireguard  ·  {session.scenario_id}", ACCENT),
        (
            f"{'PLAYING' if session.running else session.status.upper()}   "
            f"step {snap['step']}",
            run_color,
        ),
        (
            f"burned {snap['burned_fraction']:.3f}   "
            f"protected {snap['containment_fraction']:.3f}",
            TEXT,
        ),
        (
            f"cells  burn={burning}  char={burned}  fuel={fuel}  barr={barriers}",
            MUTED,
        ),
        (
            f"resources {snap['resources_used']} / K={session.k}   "
            f"wind {session.wind_speed:.1f} @ {session.wind_direction_deg:.0f}°",
            TEXT,
        ),
        (
            f"moist {session.moisture:.2f}   veg {session.p_veg:.2f}",
            MUTED,
        ),
    ]
    if session.last_ga_fitness is not None:
        lines.append((f"last GA fitness {session.last_ga_fitness:.4f}", MUTED))
    if session.last_preset_id:
        lines.append((f"preset  {session.last_preset_id}", MUTED))
    return lines


def draw_onboarding_overlay(
    pygame,
    screen,
    font: UiFont,
    font_lg: UiFont,
    font_sm: UiFont,
    tip: OnboardingTip,
    index: int,
    total: int,
    win_size: tuple[int, int],
) -> None:
    """Dimmed first-run tip card."""
    w, h = win_size
    veil = pygame.Surface((w, h), pygame.SRCALPHA)
    veil.fill((*OVERLAY_DIM, 180))
    screen.blit(veil, (0, 0))

    card_w, card_h = min(520, w - 40), 220
    card = pygame.Rect((w - card_w) // 2, (h - card_h) // 2 - 10, card_w, card_h)
    pygame.draw.rect(screen, CARD_BG, card, border_radius=10)
    pygame.draw.rect(screen, ACCENT, card, width=2, border_radius=10)

    progress = font_sm.render(f"Tip {index + 1} / {total}", True, MUTED)
    screen.blit(progress, (card.x + 20, card.y + 16))
    title = font_lg.render(tip.title, True, ACCENT)
    screen.blit(title, (card.x + 20, card.y + 40))

    body_y = card.y + 78
    for line in _wrap_text(font, tip.body, card_w - 40):
        img = font.render(line, True, TEXT)
        screen.blit(img, (card.x + 20, body_y))
        body_y += img.get_height() + 3

    footer = font_sm.render(
        "Enter / Space / click  → next     Esc / S  skip all",
        True,
        MUTED,
    )
    screen.blit(footer, (card.x + 20, card.bottom - 36))


def draw_teach_overlay(
    pygame,
    screen,
    font: UiFont,
    font_lg: UiFont,
    font_sm: UiFont,
    pause: TeachPause,
    grid_w: int,
    grid_h: int,
) -> None:
    """Banner over the grid when a teachable event pauses the sim."""
    banner_h = 110
    banner = pygame.Rect(8, max(8, grid_h - banner_h - 8), max(200, grid_w - 16), banner_h)
    pygame.draw.rect(screen, CARD_BG, banner, border_radius=8)
    pygame.draw.rect(screen, ACCENT, banner, width=2, border_radius=8)
    title = font_lg.render(pause.title, True, ACCENT)
    screen.blit(title, (banner.x + 14, banner.y + 12))
    body_y = banner.y + 42
    for line in _wrap_text(font, pause.body, banner.w - 28):
        img = font.render(line, True, TEXT)
        screen.blit(img, (banner.x + 14, body_y))
        body_y += img.get_height() + 2
        if body_y > banner.bottom - 28:
            break
    foot = font_sm.render("Space / click banner  ·  continue", True, MUTED)
    screen.blit(foot, (banner.x + 14, banner.bottom - 22))


def _build_chrome(pygame, session: UISession, panel_x: int, panel_w: int, help_y: int) -> UiChrome:
    """Create / refresh button geometry for the current session state."""
    chrome = UiChrome(panel_x=panel_x, help_y=help_y)
    x0 = panel_x + 12
    y = 8
    bw, bh, gap = 100, 28, 6
    row1 = [
        ("play", "Pause" if session.running else "Play", "Space",
         "Run or pause the live CA", not session.running, False),
        ("step", "Step", "N", "Advance one CA tick", False, False),
        ("reset", "Reset", "R", "Rebuild grid; clear deployments", False, False),
        ("start", "Start", "Enter", "Reset, deploy for mode, then play", False, False),
    ]
    buttons: list[Button] = []
    for i, (bid, label, hot, tip, on, toggle) in enumerate(row1):
        col = i % 2
        row = i // 2
        rect = pygame.Rect(x0 + col * (bw + gap), y + row * (bh + gap), bw, bh)
        buttons.append(
            Button(id=bid, label=label, rect=rect, hotkey=hot, tip=tip, on=on, toggle=toggle)
        )
    y += 2 * (bh + gap) + 8

    # Mode group
    mw = 86
    for i, (mode, hot, tip) in enumerate(
        (
            (InterventionMode.NONE, "1", "No barriers — free burn"),
            (InterventionMode.RANDOM, "2", "Place K random legal barriers"),
            (InterventionMode.GA, "3", "Evolve best K barriers (Stage 5 GA)"),
        )
    ):
        rect = pygame.Rect(x0 + i * (mw + gap), y, mw, bh)
        buttons.append(
            Button(
                id=f"mode_{mode.value}",
                label=mode.value,
                rect=rect,
                hotkey=hot,
                tip=tip,
                toggle=True,
                on=(session.mode is mode),
                group="mode",
            )
        )
    y += bh + gap + 10

    # Try-this presets
    tip_label_y = y
    y += 18
    pw, ph = 118, 26
    for i, preset in enumerate(TRY_PRESETS):
        col = i % 2
        row = i // 2
        if i == len(TRY_PRESETS) - 1 and len(TRY_PRESETS) % 2 == 1:
            # last odd button spans full width-ish
            rect = pygame.Rect(x0, y + row * (ph + gap), 2 * pw + gap, ph)
        else:
            rect = pygame.Rect(x0 + col * (pw + gap), y + row * (ph + gap), pw, ph)
        buttons.append(
            Button(
                id=f"preset_{preset.id}",
                label=preset.label,
                rect=rect,
                tip=preset.tip,
                style="preset",
                on=(session.last_preset_id == preset.id),
                toggle=True,
            )
        )
    rows = (len(TRY_PRESETS) + 1) // 2
    y += rows * (ph + gap) + 8
    chrome.legend_origin = (x0, tip_label_y)  # overwritten below; keep slot

    # K + overlays + tips toggle
    for i, (bid, label, hot, tip, on) in enumerate(
        (
            ("k_minus", "K −", "[", "Fewer barrier resources", False),
            ("k_plus", "K +", "]", "More barrier resources", False),
            ("risk", "Risk", "T", "Tint fuel by ignition risk", session.show_risk),
            ("deploy", "Barr", "D", "Outline deployed barrier cells", session.show_deployments),
        )
    ):
        col = i % 2
        row = i // 2
        rect = pygame.Rect(x0 + col * (bw + gap), y + row * (bh + gap), bw, bh)
        buttons.append(
            Button(
                id=bid,
                label=label,
                rect=rect,
                hotkey=hot,
                tip=tip,
                toggle=bid in ("risk", "deploy"),
                on=on,
            )
        )
    y += 2 * (bh + gap) + 4

    buttons.append(
        Button(
            id="compare",
            label="Compare modes",
            rect=pygame.Rect(x0, y, 2 * bw + gap, bh),
            hotkey="C",
            tip="Run none / random / GA once each — big delta callouts",
            style="accent",
        )
    )
    y += bh + gap
    buttons.append(
        Button(
            id="scenario",
            label="Next scenario",
            rect=pygame.Rect(x0, y, bw, bh),
            hotkey="Tab",
            tip="Load the next builtin scenario",
        )
    )
    buttons.append(
        Button(
            id="tips",
            label="Tips",
            rect=pygame.Rect(x0 + bw + gap, y, bw, bh),
            hotkey="H",
            tip="Replay the first-run onboarding tips",
            toggle=True,
            on=session.show_onboarding,
        )
    )
    y += bh + gap + 8

    chrome.buttons = buttons
    chrome.legend_origin = (x0, y)
    chrome.compare_origin = (x0, y + 150)
    chrome.stats_origin = (x0, y + 320)
    chrome.tip = (
        "Try-this presets · Compare for A/B deltas · H tips · Esc quit"
    )
    return chrome


def _button_at(chrome: UiChrome, pos) -> Button | None:
    for btn in chrome.buttons:
        if btn.enabled and btn.rect.collidepoint(pos):
            return btn
    return None


def _sync_button_state(chrome: UiChrome, session: UISession) -> None:
    for btn in chrome.buttons:
        if btn.id == "play":
            btn.label = "Pause" if session.running else "Play"
            btn.on = session.running
            btn.tip = "Pause live run" if session.running else "Resume / start ticking"
        elif btn.id.startswith("mode_"):
            mode_name = btn.id.split("_", 1)[1]
            btn.on = session.mode.value == mode_name
        elif btn.id.startswith("preset_"):
            btn.on = session.last_preset_id == btn.id.split("preset_", 1)[1]
        elif btn.id == "risk":
            btn.on = session.show_risk
        elif btn.id == "deploy":
            btn.on = session.show_deployments
        elif btn.id == "tips":
            btn.on = session.show_onboarding


def _handle_button(
    btn: Button,
    session: UISession,
    scenario_ids: list[str],
) -> bool:
    """Dispatch a chrome button. Return False to quit."""
    if session.show_onboarding:
        if btn.id == "tips":
            session.skip_onboarding()
            return True
        session.next_onboarding()
        return True
    if session.active_teach is not None and btn.id not in {"tips", "reset", "scenario"}:
        if btn.id.startswith("preset_"):
            pass  # allow switching presets while paused
        elif btn.id != "play":
            session.dismiss_teach()

    if btn.id == "play":
        if session.active_teach is not None:
            session.dismiss_teach()
            session.play()
        elif session.running:
            session.pause()
        else:
            session.play()
    elif btn.id == "step":
        if session.active_teach is not None:
            session.dismiss_teach()
        session.step_once()
    elif btn.id == "reset":
        session.reset()
    elif btn.id == "start":
        session.start()
    elif btn.id == "mode_none":
        session.set_mode(InterventionMode.NONE)
    elif btn.id == "mode_random":
        session.set_mode(InterventionMode.RANDOM)
    elif btn.id == "mode_ga":
        session.set_mode(InterventionMode.GA)
    elif btn.id == "k_minus":
        session.set_k(max(0, session.k - 1))
    elif btn.id == "k_plus":
        session.set_k(session.k + 1)
    elif btn.id == "risk":
        session.toggle_risk()
    elif btn.id == "deploy":
        session.toggle_deployments()
    elif btn.id == "compare":
        session.status = "comparing…"
        session.compare_all()
    elif btn.id == "tips":
        session.show_onboarding = True
        session.onboarding_index = 0
        session.running = False
        session.status = "onboarding"
    elif btn.id.startswith("preset_"):
        preset_id = btn.id.split("preset_", 1)[1]
        session.apply_preset(preset_id)
    elif btn.id == "scenario" and scenario_ids:
        ids = scenario_ids
        i = ids.index(session.scenario_id) if session.scenario_id in ids else -1
        session.load_scenario(ids[(i + 1) % len(ids)])
    return True


def _handle_key(event, session: UISession, scenario_ids: list[str]) -> bool:
    """Return False to quit the app."""
    pygame = _try_import_pygame()
    key = event.key
    mods = event.mod
    shift = bool(mods & pygame.KMOD_SHIFT)

    if session.show_onboarding:
        if key == pygame.K_ESCAPE or key == pygame.K_s:
            session.skip_onboarding()
            return True
        if key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_n):
            session.next_onboarding()
            return True
        return True

    if session.active_teach is not None:
        if key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_n):
            session.dismiss_teach()
            session.play()
            return True
        if key == pygame.K_ESCAPE:
            session.dismiss_teach()
            return True

    if key == pygame.K_ESCAPE:
        return False
    if key == pygame.K_SPACE:
        if session.running:
            session.pause()
        else:
            session.play()
    elif key == pygame.K_RETURN:
        session.start()
    elif key == pygame.K_n:
        session.step_once()
    elif key == pygame.K_r:
        session.reset()
    elif key == pygame.K_1:
        session.set_mode(InterventionMode.NONE)
    elif key == pygame.K_2:
        session.set_mode(InterventionMode.RANDOM)
    elif key == pygame.K_3:
        session.set_mode(InterventionMode.GA)
    elif key == pygame.K_c:
        session.status = "comparing…"
        session.compare_all()
    elif key == pygame.K_h:
        session.show_onboarding = True
        session.onboarding_index = 0
        session.running = False
        session.status = "onboarding"
    elif key == pygame.K_LEFTBRACKET:
        session.set_k(max(0, session.k - 1))
    elif key == pygame.K_RIGHTBRACKET:
        session.set_k(session.k + 1)
    elif key == pygame.K_LEFT:
        session.set_wind(direction_deg=session.wind_direction_deg - 15)
    elif key == pygame.K_RIGHT:
        session.set_wind(direction_deg=session.wind_direction_deg + 15)
    elif key == pygame.K_COMMA:
        session.set_wind(speed=max(0.0, session.wind_speed - 0.5))
    elif key == pygame.K_PERIOD:
        session.set_wind(speed=session.wind_speed + 0.5)
    elif key == pygame.K_m:
        delta = -0.05 if shift else 0.05
        session.set_moisture(session.moisture + delta)
    elif key == pygame.K_v:
        delta = -0.05 if shift else 0.05
        session.set_veg(session.p_veg + delta)
    elif key == pygame.K_t:
        session.toggle_risk()
    elif key == pygame.K_d:
        session.toggle_deployments()
    elif key == pygame.K_TAB and scenario_ids:
        i = (
            scenario_ids.index(session.scenario_id)
            if session.scenario_id in scenario_ids
            else -1
        )
        session.load_scenario(scenario_ids[(i + 1) % len(scenario_ids)])
    return True


def _grid_cache_key(session: UISession) -> tuple:
    assert session.sim is not None
    return (
        session.sim.step_index,
        session.show_risk,
        session.show_deployments,
        tuple(session.deployments),
        tuple(tuple(c) for c in session.scenario_view()["ignition_cells"]),
        id(session.sim),
    )


def run_app(
    *,
    scenario_id: str = "ca_calm_small",
    cell_px: int = 14,
    panel_w: int = 520,
    ui_fps: int = 30,
    sim_fps: int = 10,
    auto_start: bool = False,
    show_onboarding: bool = True,
) -> None:
    """Open the interactive window. Blocks until quit."""
    pygame = _try_import_pygame()
    pygame.init()
    pygame.display.set_caption("Smart Fireguard — Stage 6 · teachable demo")
    pygame.mouse.set_visible(True)

    session = UISession(scenario_id=scenario_id)
    session.show_onboarding = bool(show_onboarding)
    assert session.sim is not None
    help_h = 34
    meter_h = 28
    meter_gap = 8
    clock = pygame.time.Clock()
    font = make_font(pygame, 13)
    font_sm = make_font(pygame, 12)
    font_lg = make_font(pygame, 18)

    def _layout():
        assert session.sim is not None
        gw = session.sim.width * cell_px
        gh = session.sim.height * cell_px
        content_h = gh + meter_gap + meter_h
        wh = max(content_h, 640) + help_h
        scr = pygame.display.set_mode((gw + panel_w, wh))
        ch = _build_chrome(pygame, session, gw, panel_w, wh - help_h)
        ch.meter_rect = pygame.Rect(8, gh + meter_gap, max(120, gw - 16), meter_h)
        return gw, gh, wh, scr, ch

    grid_w, grid_h, win_h, screen, chrome = _layout()
    layout_id = (session.sim.width, session.sim.height, session.scenario_id)

    scenario_ids = session.list_scenario_ids()

    if auto_start and not session.show_onboarding:
        session.start()

    cached_grid = None
    cache_key = None
    sim_accum = 0.0
    sim_interval = 1.0 / max(1, sim_fps)

    running_ui = True
    while running_ui:
        dt = clock.tick(ui_fps) / 1000.0
        mouse = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running_ui = False
            elif event.type == pygame.KEYDOWN:
                running_ui = _handle_key(event, session, scenario_ids)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if session.show_onboarding:
                    session.next_onboarding()
                    continue
                if session.active_teach is not None and mx < grid_w and my < grid_h:
                    session.dismiss_teach()
                    session.play()
                    continue
                btn = _button_at(chrome, (mx, my))
                if btn is not None:
                    running_ui = _handle_button(btn, session, scenario_ids)
                elif mx < grid_w and my < grid_h and not session.show_onboarding:
                    gx = mx // cell_px
                    gy = my // cell_px
                    try:
                        session.add_ignition(gx, gy)
                        session.status = f"ignition+({gx},{gy})"
                    except ValueError:
                        session.status = "ignition rejected"
            elif event.type == pygame.MOUSEMOTION:
                btn = _button_at(chrome, event.pos)
                if btn is not None:
                    chrome.tip = f"{btn.tip}  [{btn.hotkey}]" if btn.hotkey else btn.tip
                elif event.pos[0] < grid_w and event.pos[1] < grid_h:
                    gx, gy = event.pos[0] // cell_px, event.pos[1] // cell_px
                    chrome.tip = (
                        f"Grid ({gx},{gy}) — click ignition · ←/→ wind · "
                        ",/. speed · H tips · Esc quit"
                    )
                else:
                    chrome.tip = (
                        "Try-this presets · Compare for A/B deltas · "
                        "H tips · Esc quit"
                    )

        # Scenario Tab / presets may change grid size — rebuild window + chrome
        assert session.sim is not None
        new_layout = (session.sim.width, session.sim.height, session.scenario_id)
        if new_layout != layout_id:
            grid_w, grid_h, win_h, screen, chrome = _layout()
            layout_id = new_layout
            cached_grid = None
            cache_key = None

        # Keep chrome origins aligned under the last button
        if chrome.buttons:
            base_y = chrome.buttons[-1].rect.bottom + 12
            chrome.legend_origin = (grid_w + 12, base_y)
            chrome.compare_origin = (grid_w + 12, base_y + 148)
            chrome.stats_origin = (grid_w + 12, base_y + 330)

        _sync_button_state(chrome, session)

        # Throttled CA steps while playing (UI can redraw faster)
        can_tick = (
            session.running
            and session.sim is not None
            and not session.show_onboarding
            and session.active_teach is None
        )
        if can_tick:
            sim_accum += dt
            while sim_accum >= sim_interval:
                sim_accum -= sim_interval
                if session.sim.counts()["burning"] == 0:
                    session.running = False
                    session.status = "extinguished"
                    break
                if session.sim.step_index >= session.sim.params.max_steps:
                    session.running = False
                    session.status = "max_steps"
                    break
                session.step()
                if not session.running or session.active_teach is not None:
                    break
        else:
            sim_accum = 0.0

        # Smooth redraw: only rebuild grid pixels when CA / overlays change
        key = _grid_cache_key(session)
        if cached_grid is None or key != cache_key:
            cached_grid = grid_to_surface(pygame, session, cell_px)
            cache_key = key

        screen.fill(PANEL_BG)
        screen.blit(cached_grid, (0, 0))

        # Wind arrow (top-left of grid)
        draw_wind_arrow(pygame, screen, session, origin=(10, 10), size=56)
        wind_lbl = font_sm.render(
            f"{session.wind_direction_deg:.0f}°",
            True,
            WIND_COLOR,
        )
        screen.blit(wind_lbl, (18, 68))

        if chrome.meter_rect is not None:
            draw_burned_meter(pygame, screen, font, session, chrome.meter_rect)

        # Side panel buttons
        try_title = font_sm.render("Try this", True, ACCENT)
        # Place near first preset button if present
        preset_btns = [b for b in chrome.buttons if b.id.startswith("preset_")]
        if preset_btns:
            screen.blit(
                try_title,
                (preset_btns[0].rect.x, preset_btns[0].rect.y - 16),
            )

        for btn in chrome.buttons:
            btn.draw(pygame, screen, font_sm, mouse)

        # Legend + compare + compact stats
        legend_bottom = draw_legend(
            pygame,
            screen,
            font,
            font_sm,
            chrome.legend_origin,
            panel_w - 24,
        )
        compare_y = max(chrome.compare_origin[1], legend_bottom + 10)
        compare_bottom = draw_compare_panel(
            pygame,
            screen,
            font,
            font_lg,
            font_sm,
            session,
            (chrome.compare_origin[0], compare_y),
            panel_w - 24,
        )
        stats_y = max(chrome.stats_origin[1], compare_bottom + 8)
        if stats_y + 80 < chrome.help_y:
            _blit_lines(
                screen,
                font_sm,
                _stats_lines(session),
                chrome.stats_origin[0],
                stats_y,
                15,
            )

        # Mode strip under meter if space
        legend = (
            f"mode={session.mode.value}  K={session.k}  "
            f"risk={'ON' if session.show_risk else 'off'}  "
            f"barr={'ON' if session.show_deployments else 'off'}"
        )
        leg = font_sm.render(legend, True, MUTED)
        strip_y = chrome.meter_rect.bottom + 4 if chrome.meter_rect else grid_h + 4
        if strip_y + leg.get_height() < chrome.help_y:
            screen.blit(leg, (8, strip_y))

        if session.active_teach is not None and not session.show_onboarding:
            draw_teach_overlay(
                pygame,
                screen,
                font,
                font_lg,
                font_sm,
                session.active_teach,
                grid_w,
                grid_h,
            )

        # Help strip
        pygame.draw.rect(screen, STRIP_BG, (0, chrome.help_y, grid_w + panel_w, help_h))
        tip_img = font_sm.render(chrome.tip, True, MUTED)
        screen.blit(tip_img, (10, chrome.help_y + (help_h - tip_img.get_height()) // 2))

        tip = session.current_onboarding()
        if tip is not None:
            draw_onboarding_overlay(
                pygame,
                screen,
                font,
                font_lg,
                font_sm,
                tip,
                session.onboarding_index,
                len(ONBOARDING_TIPS),
                (grid_w + panel_w, win_h),
            )

        pygame.display.flip()

    pygame.quit()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    scenario = "ca_calm_small"
    skip_tips = False
    filtered: list[str] = []
    for arg in argv:
        if arg in {"--no-tips", "--skip-onboarding"}:
            skip_tips = True
        else:
            filtered.append(arg)
    if filtered:
        scenario = filtered[0]
    run_app(scenario_id=scenario, show_onboarding=not skip_tips)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
