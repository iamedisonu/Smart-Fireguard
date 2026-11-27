"""Safe pygame font helpers (Python 3.14 / missing font*.so).

On some pygame 2.6.x + CPython 3.14 builds there is no ``font*.so``, and the
pure-Python ``ftfont`` / ``sysfont`` path can raise ``NotImplementedError``
(circular import). Prefer loading the bundled TTF or ``pygame.freetype``
directly so the app does not depend on a patched site-packages tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class UiFont:
    """Thin ``.render(text, antialias, color) -> Surface`` adapter."""

    def __init__(self, backend: Any, *, kind: str) -> None:
        self._backend = backend
        self.kind = kind

    def render(self, text: str, antialias: bool, color) -> Any:
        if self.kind == "pygame_font":
            return self._backend.render(text, antialias, color)
        # freetype: render(text, fgcolor=..., size=...) -> (Surface, Rect)
        surf, _rect = self._backend.render(text, fgcolor=color)
        return surf

    def size(self, text: str) -> tuple[int, int]:
        if self.kind == "pygame_font":
            return self._backend.size(text)
        rect = self._backend.get_rect(text)
        return int(rect.width), int(rect.height)

    @property
    def get_height(self):
        if self.kind == "pygame_font":
            return self._backend.get_height
        return lambda: int(self._backend.get_sized_height())


def _bundled_ttf(pygame) -> str:
    return str(Path(pygame.__file__).resolve().parent / "freesansbold.ttf")


def make_font(pygame, size: int, *, name: str | None = None) -> UiFont:
    """Create a renderable UI font, falling back past broken SysFont paths."""
    size = max(8, int(size))
    ttf = _bundled_ttf(pygame)

    # 1) Direct TTF via pygame.font.Font — skips SysFont / sysfont import.
    try:
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(ttf, size)
        return UiFont(font, kind="pygame_font")
    except Exception:
        pass

    # 2) Named SysFont when the module is healthy (patched or with font.so).
    if name:
        try:
            font = pygame.font.SysFont(name, size)
            return UiFont(font, kind="pygame_font")
        except Exception:
            pass

    # 3) freetype extension module (present even when font.so is missing).
    try:
        import pygame.freetype

        if not pygame.freetype.get_init():
            pygame.freetype.init()
        ft = pygame.freetype.Font(ttf, size)
        return UiFont(ft, kind="freetype")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Could not create a pygame font. Install pygame with font support "
            "or ensure freesansbold.ttf is present beside the pygame package."
        ) from exc
