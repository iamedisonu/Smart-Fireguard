"""Random vs Optimize over many fire seeds, as the dashboard plays them.

``python -m fireguard.experiments.strategy [--seeds 10]`` runs every built-in
condition with three trucks at the dashboard defaults. Each seed changes the
fire's random spread; both strategies face the same fire seed (paired runs).
Writes reports/strategy_runs.csv (one row per run) and
reports/strategy_summary.csv (mean, spread and wins per condition).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.response.planning import SCENARIOS, ResponseSession

OUT = Path(__file__).resolve().parents[3] / 'reports'
STRATEGIES = {'Random': 'random', 'Optimize': 'ga'}


def run(conditions: str, strategy: str, seed: int, *, trucks: int = 3, steps: int = 80) -> dict:
    """One dashboard Play from reset to fire out (or the step cap)."""
    s = ResponseSession(fleet_size=trucks)
    s.set_scenario(conditions)
    s.scenario['seed'] = seed
    s.reset()  # rebuild the fire and random firebreaks for this seed
    if strategy != 'random':
        s.apply_strategy(strategy, s.budget)
    # Dashboard defaults: 1,200 ft per step, block cells reached in 2 of 6 runs.
    s.vehicle_feet_per_step, s.route_threshold = 1200.0, 2 / 6
    s.start_response()
    for _ in range(steps):
        s.advance()
        if not np.any(s.sim.grid == CellState.BURNING) and not s.fleet_busy():
            break
    lost = [a for a in s.assets if s.sim.grid[a.cell[1], a.cell[0]] in (CellState.BURNING, CellState.BURNED)]
    return {'conditions': conditions, 'strategy': strategy, 'seed': seed,
            'buildings_lost': len(lost), 'value_lost_musd': round(sum(a.value for a in lost) / 1e6, 1),
            'burned_pct': round(s.sim.burned_fraction() * 100, 1)}


def summarize(rows: list[dict]) -> list[dict]:
    """Per condition: mean ± sd for each strategy and paired wins on value lost."""
    out = []
    for conditions in dict.fromkeys(r['conditions'] for r in rows):
        pair = {name: {r['seed']: r for r in rows if r['conditions'] == conditions and r['strategy'] == key}
                for name, key in STRATEGIES.items()}
        seeds = sorted(pair['Random'].keys() & pair['Optimize'].keys())
        row: dict = {'conditions': conditions, 'seeds': len(seeds)}
        for name in STRATEGIES:
            for metric in ('value_lost_musd', 'buildings_lost', 'burned_pct'):
                values = [pair[name][s][metric] for s in seeds]
                row[f'{name}_{metric}_mean'] = round(statistics.fmean(values), 1)
                row[f'{name}_{metric}_sd'] = round(statistics.stdev(values), 1) if len(values) > 1 else 0.0
        diffs = [pair['Optimize'][s]['value_lost_musd'] - pair['Random'][s]['value_lost_musd'] for s in seeds]
        row['optimize_better'] = sum(d < 0 for d in diffs)
        row['tied'] = sum(d == 0 for d in diffs)
        row['random_better'] = sum(d > 0 for d in diffs)
        out.append(row)
    return out


def _write(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Random vs Optimize over many fire seeds')
    parser.add_argument('--seeds', type=int, default=10, help='fire seeds per condition (default 10)')
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error('--seeds must be positive')
    rows = []
    for conditions in SCENARIOS:
        for seed in range(args.seeds):
            for name, key in STRATEGIES.items():
                rows.append(run(conditions, key, seed))
                r = rows[-1]
                print(f"{conditions:18} seed {seed:2} {name:8} lost {r['buildings_lost']:2} "
                      f"(${r['value_lost_musd']}M) burned {r['burned_pct']}%", flush=True)
    OUT.mkdir(exist_ok=True)
    _write(OUT / 'strategy_runs.csv', rows)
    summary = summarize(rows)
    _write(OUT / 'strategy_summary.csv', summary)
    for r in summary:
        print(f"{r['conditions']:18} value lost $M Random {r['Random_value_lost_musd_mean']} ± {r['Random_value_lost_musd_sd']}"
              f" | Optimize {r['Optimize_value_lost_musd_mean']} ± {r['Optimize_value_lost_musd_sd']}"
              f" | Optimize better {r['optimize_better']}, tied {r['tied']}, Random better {r['random_better']}")


if __name__ == '__main__':
    main()
