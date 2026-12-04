"""Stage 6 UI package.

The unified Streamlit dashboard is the application. Legacy helpers remain
importable for model tests; the desktop UI launch flag is retired.
"""

from fireguard.ui.session import (
    ONBOARDING_TIPS,
    TRY_PRESETS,
    CompareStats,
    InterventionMode,
    OnboardingTip,
    TeachPause,
    TryPreset,
    UISession,
)

__all__ = [
    "ONBOARDING_TIPS",
    "TRY_PRESETS",
    "CompareStats",
    "InterventionMode",
    "OnboardingTip",
    "TeachPause",
    "TryPreset",
    "UISession",
    "main",
    "make_font",
    "run_app",
    "run_streamlit",
]


def make_font(*args, **kwargs):
    from fireguard.ui.fonts import make_font as _make

    return _make(*args, **kwargs)


def run_app(**kwargs):
    """Legacy Pygame window (optional dependency)."""
    from fireguard.ui.pygame_app import run_app as _run

    return _run(**kwargs)


def run_streamlit(*, scenario_id: str | None = None, show_onboarding: bool = True) -> int:
    """Launch the Streamlit browser UI (Stage 6 primary)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    app = Path(__file__).resolve().parent / "streamlit_app.py"
    src_root = Path(__file__).resolve().parents[2]  # .../src
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(src_root) if not prev else f"{src_root}{os.pathsep}{prev}"
    )
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.headless",
        "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    # Scenario / tips are chosen inside the browser session; argv reserved for
    # future flags. Keep signature aligned with pygame run_app for callers.
    _ = (scenario_id, show_onboarding)
    return subprocess.call(cmd, env=env)


def main(argv=None):
    """Launch the single Smart Fireguard dashboard."""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        raise SystemExit('The separate desktop interface is retired. Run python -m fireguard.ui to open Smart Fireguard.')
    # Direct ``streamlit run`` is preferred; this path still works for
    # ``python -m fireguard.ui``.
    return run_streamlit()
