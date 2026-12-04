"""Measure AI dispatch (one and three trucks) against no crew on the demo town.

``python -m fireguard.experiments.dispatch`` runs every built-in condition and
the five largest real FireCube fire days with no crew, one AI truck and three
AI trucks, and writes reports/dispatch_summary.csv. Same fire seed in every run.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.data.firecube_weather import load_daily_weather, ranked_days
from fireguard.response.planning import SCENARIOS, ResponseSession

OUT = Path(__file__).resolve().parents[3] / 'reports/dispatch_summary.csv'


def run(setup, auto: bool, trucks: int = 1, steps: int = 80) -> dict:
    s = ResponseSession(fleet_size=trucks)
    setup(s)
    s.strategy = 'ga'  # Compare A* crew response under the same starting layout.
    s.route_algorithm = 'astar'
    s.auto_dispatch = auto
    for _ in range(steps):
        s.advance()
        if not np.any(s.sim.grid == CellState.BURNING) and not s.fleet_busy():
            break
    lost = [a for a in s.assets if s.sim.grid[a.cell[1], a.cell[0]] in (CellState.BURNING, CellState.BURNED)]
    return {'buildings_lost': len(lost), 'value_lost_musd': round(sum(a.value for a in lost) / 1e6, 1),
            'burned_pct': round(s.sim.burned_fraction() * 100, 1), 'flames_put_out': s.extinguished}


def main() -> None:
    cases = [(name, lambda s, n=name: s.set_scenario(n)) for name in SCENARIOS]
    cases += [(f"FireCube {d['date']}", lambda s, d=d: s.apply_weather_day(d))
              for d in ranked_days(load_daily_weather())[:5]]
    rows = []
    for name, setup in cases:
        base, ai, fleet = run(setup, False), run(setup, True), run(setup, True, trucks=3)
        rows.append({'conditions': name, **{f'none_{k}': v for k, v in base.items()},
                     **{f'ai_{k}': v for k, v in ai.items()},
                     **{f'ai3_{k}': v for k, v in fleet.items()}})
        print(f"{name:22} lost/burned% none {base['buildings_lost']}/{base['burned_pct']} "
              f"-> 1 truck {ai['buildings_lost']}/{ai['burned_pct']} -> 3 trucks {fleet['buildings_lost']}/{fleet['burned_pct']}")
    with OUT.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(OUT)


if __name__ == '__main__':
    main()
