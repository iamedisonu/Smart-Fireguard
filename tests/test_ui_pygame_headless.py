"""Optional headless Pygame surface smoke (SDL dummy driver)."""

from __future__ import annotations

import os

import pytest

# Must set before pygame import in this process
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

pygame = pytest.importorskip("pygame")

from fireguard.ui.fonts import make_font  # noqa: E402
from fireguard.ui.pygame_app import (  # noqa: E402
    LEGEND_ITEMS,
    _build_chrome,
    _button_at,
    _handle_button,
    _stats_lines,
    draw_burned_meter,
    draw_compare_panel,
    draw_legend,
    draw_onboarding_overlay,
    draw_teach_overlay,
    draw_wind_arrow,
    grid_to_surface,
)
from fireguard.ui.session import (  # noqa: E402
    ONBOARDING_TIPS,
    InterventionMode,
    TeachPause,
    UISession,
)


@pytest.fixture(scope="module", autouse=True)
def _init_pygame():
    pygame.init()
    yield
    pygame.quit()


def test_grid_to_surface_draws():
    session = UISession(scenario_id="ca_calm_small")
    session.ga_pop_size = 4
    session.ga_generations = 2
    session.teach_enabled = False
    session.set_mode(InterventionMode.RANDOM)
    session.set_k(3)
    session.start()
    session.toggle_risk()
    surf = grid_to_surface(pygame, session, cell_px=4)
    assert surf.get_width() == session.sim.width * 4
    assert surf.get_height() == session.sim.height * 4


def test_make_font_renders():
    font = make_font(pygame, 14)
    surf = font.render("FireGuard", True, (255, 255, 255))
    assert surf.get_width() > 0
    assert surf.get_height() > 0


def test_chrome_buttons_presets_and_mode_click():
    session = UISession(scenario_id="ca_calm_small")
    session.ga_pop_size = 4
    session.ga_generations = 2
    session.teach_enabled = False
    chrome = _build_chrome(pygame, session, panel_x=400, panel_w=520, help_y=640)
    ids = {b.id for b in chrome.buttons}
    assert {"play", "step", "reset", "start", "mode_none", "mode_random", "mode_ga"} <= ids
    assert {"compare", "tips", "preset_ga_contain", "preset_calm_free"} <= ids
    assert any(b.on for b in chrome.buttons if b.id == "mode_none")

    ga_btn = next(b for b in chrome.buttons if b.id == "mode_ga")
    assert _button_at(chrome, ga_btn.rect.center) is ga_btn
    _handle_button(ga_btn, session, session.list_scenario_ids())
    assert session.mode is InterventionMode.GA

    lines = _stats_lines(session)
    assert any("Smart Fireguard" in t for t, _ in lines)


def test_legend_wind_meter_compare_draw():
    session = UISession(scenario_id="ca_calm_small")
    session.ga_pop_size = 4
    session.ga_generations = 2
    session.teach_enabled = False
    session.compare_all()
    screen = pygame.display.set_mode((900, 700))
    font = make_font(pygame, 13)
    font_sm = make_font(pygame, 12)
    font_lg = make_font(pygame, 18)

    assert len(LEGEND_ITEMS) >= 5
    y = draw_legend(pygame, screen, font, font_sm, (500, 20), 380)
    assert y > 20

    draw_wind_arrow(pygame, screen, session, origin=(10, 10), size=48)
    meter = pygame.Rect(10, 400, 300, 24)
    draw_burned_meter(pygame, screen, font, session, meter)

    y2 = draw_compare_panel(
        pygame, screen, font, font_lg, font_sm, session, (500, y + 10), 380
    )
    assert y2 > y

    tip = ONBOARDING_TIPS[0]
    draw_onboarding_overlay(
        pygame, screen, font, font_lg, font_sm, tip, 0, len(ONBOARDING_TIPS), (900, 700)
    )
    pause = TeachPause(
        kind="ga_deploy",
        title="GA placed resources",
        body="Test banner body for teach overlay.",
        step=0,
    )
    draw_teach_overlay(pygame, screen, font, font_lg, font_sm, pause, 400, 400)


def test_tips_button_reopens_onboarding():
    session = UISession(scenario_id="ca_calm_small")
    session.teach_enabled = False
    session.show_onboarding = False
    chrome = _build_chrome(pygame, session, panel_x=400, panel_w=520, help_y=640)
    tips = next(b for b in chrome.buttons if b.id == "tips")
    _handle_button(tips, session, session.list_scenario_ids())
    assert session.show_onboarding is True
    assert session.onboarding_index == 0


def test_preset_button_applies_recipe():
    session = UISession(scenario_id="ca_calm_small")
    session.ga_pop_size = 4
    session.ga_generations = 2
    session.teach_enabled = False
    chrome = _build_chrome(pygame, session, panel_x=400, panel_w=520, help_y=640)
    btn = next(b for b in chrome.buttons if b.id == "preset_wind_chase")
    _handle_button(btn, session, session.list_scenario_ids())
    assert session.scenario_id == "ca_windy_ridge"
    assert session.mode is InterventionMode.NONE
    assert session.show_risk is True
    assert session.last_preset_id == "wind_chase"
