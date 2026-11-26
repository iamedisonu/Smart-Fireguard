"""Wind factor p_w from speed and direction (Alexandridis/Freire-style)."""

from __future__ import annotations

import math

import numpy as np

from fireguard import config as cfg
from fireguard.ca.grid import MOORE_OFFSETS


def angle_diff_deg(a: float, b: float) -> float:
    """Smallest signed difference a - b in degrees, result in (-180, 180]."""
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    if d <= -180.0:
        d += 360.0
    return d


def spread_direction_deg(dx: int, dy: int) -> float:
    """Direction of spread from a burning neighbor into the target cell.

    ``dx, dy`` are target - burning (column, row). 0° = +x, 90° = +y.
    """
    if dx == 0 and dy == 0:
        return 0.0
    return math.degrees(math.atan2(dy, dx)) % 360.0


def wind_factor(
    wind_speed: float,
    wind_direction_deg: float,
    dx: int,
    dy: int,
    *,
    c1: float = cfg.DEFAULT_C1,
    c2: float = cfg.DEFAULT_C2,
) -> float:
    """Alexandridis-style wind multiplier for one neighbor→cell link.

    p_w = exp( V * (c1 + c2 * (cos(θ) - 1)) )

    where θ is the angle between the wind blow-toward direction and the
    spread direction (burning → fuel). Downwind links get p_w > 1 when V > 0;
    upwind links get p_w < 1.
    """
    v = float(wind_speed)
    if v < 0:
        raise ValueError("wind_speed must be >= 0")
    if v == 0.0:
        return 1.0
    theta = angle_diff_deg(spread_direction_deg(dx, dy), wind_direction_deg)
    cos_t = math.cos(math.radians(theta))
    return float(math.exp(v * (float(c1) + float(c2) * (cos_t - 1.0))))


def moore_wind_factors(
    wind_speed: float,
    wind_direction_deg: float,
    *,
    c1: float = cfg.DEFAULT_C1,
    c2: float = cfg.DEFAULT_C2,
) -> dict[tuple[int, int], float]:
    """Precompute p_w for each Moore offset (dx, dy)."""
    return {
        (dx, dy): wind_factor(
            wind_speed, wind_direction_deg, dx, dy, c1=c1, c2=c2
        )
        for dx, dy in MOORE_OFFSETS
    }


def wind_factor_array(
    wind_speed: float,
    wind_direction_deg: float,
    *,
    c1: float = cfg.DEFAULT_C1,
    c2: float = cfg.DEFAULT_C2,
) -> np.ndarray:
    """Return length-8 array of p_w aligned with ``MOORE_OFFSETS`` order."""
    return np.array(
        [
            wind_factor(wind_speed, wind_direction_deg, dx, dy, c1=c1, c2=c2)
            for dx, dy in MOORE_OFFSETS
        ],
        dtype=np.float64,
    )
