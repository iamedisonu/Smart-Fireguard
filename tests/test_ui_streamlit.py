"""Smoke: Streamlit UI module imports without launching a server."""

from __future__ import annotations


def test_streamlit_importable():
    import streamlit  # noqa: F401

    assert streamlit.__version__


def test_streamlit_app_module_imports():
    from fireguard.ui import streamlit_app
    from fireguard.ui.session import UISession

    assert callable(streamlit_app.render_app)
    assert callable(streamlit_app.grid_to_rgb)
    assert callable(streamlit_app.wind_arrow_svg)

    ui = UISession(scenario_id="ca_calm_small")
    ui.teach_enabled = False
    ui.reset()
    rgb = streamlit_app.grid_to_rgb(ui, cell_px=4)
    assert rgb.ndim == 3
    assert rgb.shape[2] == 3
    assert rgb.dtype.str.endswith("u1")
    assert rgb.shape[0] == ui.sim.height * 4
    assert rgb.shape[1] == ui.sim.width * 4


def test_package_exports_run_streamlit():
    from fireguard import ui as ui_pkg

    assert callable(ui_pkg.run_streamlit)
    assert "UISession" in ui_pkg.__all__
