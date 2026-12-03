"""Real daily weather from the FireCube subset, mapped onto the CA's inputs.

``python -m fireguard.data.firecube_weather`` (needs requirements-firecube.txt)
averages each day over the Attica / Evia window and writes a small JSON file
that the dashboard reads with the standard library only. The town map stays
synthetic; only the weather is real.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fireguard.data.firecube import DEFAULT_SUBSET, sha256_file

WEATHER_FILE = Path(__file__).resolve().parents[3] / 'data/samples/firecube_daily_weather.json'


def extract_daily_weather(path: Path = DEFAULT_SUBSET) -> dict[str, Any]:
    import numpy as np
    import xarray as xr

    with xr.open_dataset(path, engine='h5netcdf') as cube:
        names = ['avg_t2m', 'avg_rh', 'avg_u10', 'avg_v10', 'avg_tp', 'ndvi']
        means = cube[names].mean(['x', 'y'])
        burned = cube.burned_areas.fillna(0).sum(['x', 'y'])
        ignitions = cube.ignition_points.fillna(0).sum(['x', 'y'])
        days = []
        for i, stamp in enumerate(cube.time.values):
            row = {k: float(means[k][i]) for k in names}
            days.append({
                'date': str(np.datetime_as_string(stamp, unit='D')),
                'temperature_c': round(row['avg_t2m'] - 273.15, 2),
                'humidity': round(row['avg_rh'], 4),
                'wind_u_ms': round(row['avg_u10'], 3),
                'wind_v_ms': round(row['avg_v10'], 3),
                'precipitation_mm': round(row['avg_tp'] * 1000, 3),
                'ndvi': round(row['ndvi'], 4),
                'burned_cells': int(burned[i]),
                'ignitions': int(ignitions[i]),
            })
    return {
        'source': 'FireCube 1.0, DOI 10.5281/zenodo.6475592, CC BY 4.0',
        'subset_sha256': sha256_file(path),
        'note': ('Daily means over the Attica / Evia window. avg_rh is labelled % in the source '
                 'but stored on a 0-1 scale; it is kept as stored. burned_cells counts 1 km cells '
                 'in the burned footprint of fires dated that day.'),
        'days': days,
    }


def load_daily_weather(path: Path = WEATHER_FILE) -> list[dict[str, Any]]:
    return json.loads(path.read_text())['days'] if path.is_file() else []


def weather_to_ca(day: dict[str, Any]) -> dict[str, float]:
    """CA parameters for one real day.

    Wind: the Alexandridis wind term is defined in m/s, so the 10 m wind is used
    as measured; u blows east and v north, and grid +y points south. Fuel
    moisture and base spread probability are simple, stated assumptions: drier
    air, no rain and heat make ignition easier.
    """
    u, v = float(day['wind_u_ms']), float(day['wind_v_ms'])
    moisture = (float(day['humidity']) - 0.30) * 0.6 + float(day['precipitation_mm']) * 0.05
    return {
        'wind_speed': round(math.hypot(u, v), 2),
        'wind_direction_deg': round(math.degrees(math.atan2(-v, u)) % 360, 1),
        'moisture': round(min(max(moisture, 0.02), 0.45), 3),
        'p_h': round(min(max(0.50 + 0.02 * (float(day['temperature_c']) - 22), 0.40), 0.80), 3),
    }


def compass(direction_deg: float) -> str:
    """Grid blow-toward angle (0 east, 90 south) as a compass word."""
    names = ('east', 'southeast', 'south', 'southwest', 'west', 'northwest', 'north', 'northeast')
    return names[round(direction_deg / 45) % 8]


def day_label(day: dict[str, Any]) -> str:
    ca = weather_to_ca(day)
    fire = f" · {day['burned_cells']} cells burned" if day['burned_cells'] else ''
    return (f"{day['date']}{fire} · {day['temperature_c']:.0f} °C · humidity {day['humidity']:.2f}"
            f" · wind {ca['wind_speed']:.1f} m/s toward {compass(ca['wind_direction_deg'])}")


def ranked_days(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Real fire days first (largest burned area), then the rest by date."""
    return sorted(days, key=lambda d: (-d['burned_cells'], d['date']))


def main() -> None:
    payload = extract_daily_weather()
    WEATHER_FILE.write_text(json.dumps(payload, indent=1))
    print(f"{WEATHER_FILE.name}: {len(payload['days'])} days")


if __name__ == '__main__':
    main()
