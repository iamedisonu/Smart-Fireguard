"""CLI: ``python -m fireguard.experiments`` → tables + PNGs under reports/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fireguard.experiments.compare import (
    DEFAULT_ENVS,
    ExperimentConfig,
    reports_dir,
    run_experiment_suite,
    save_experiment_tables,
)
from fireguard.viz.plots import save_stage7_figures


def _parse_seeds(text: str) -> tuple[int, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("seeds must be a non-empty comma list")
    return tuple(int(p) for p in parts)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m fireguard.experiments",
        description=(
            "Stage 7: multi-seed none / random / GA comparison across "
            "environment conditions. Writes CSV/JSON/PNG under reports/."
        ),
    )
    p.add_argument(
        "--seeds",
        type=_parse_seeds,
        default="0,1,2",
        help="Comma-separated trial seeds (default: 0,1,2)",
    )
    p.add_argument("--k", type=int, default=8, help="Barrier budget K")
    p.add_argument(
        "--pop",
        type=int,
        default=8,
        help="GA population size (default: 8 laptop budget)",
    )
    p.add_argument(
        "--gens",
        type=int,
        default=6,
        help="GA generations (default: 6 laptop budget)",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Tiny suite for smoke (2 seeds, calm+wet only, pop=6 gens=4)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: <repo>/reports)",
    )
    p.add_argument(
        "--stem",
        type=str,
        default="stage7",
        help="Filename stem for CSV/PNG/JSON",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = args.out or reports_dir()
    out.mkdir(parents=True, exist_ok=True)

    if args.quick:
        cfg = ExperimentConfig(
            seeds=(0, 1),
            k=min(args.k, 6),
            ga_pop_size=6,
            ga_generations=4,
            ga_elitism=1,
            envs=(
                DEFAULT_ENVS[0],
                DEFAULT_ENVS[1],
            ),
        )
    else:
        cfg = ExperimentConfig(
            seeds=tuple(args.seeds),
            k=int(args.k),
            ga_pop_size=int(args.pop),
            ga_generations=int(args.gens),
            envs=DEFAULT_ENVS,
        )

    print(
        f"Running Stage 7 suite: {len(cfg.envs)} envs × "
        f"{len(cfg.seeds)} seeds × {len(cfg.modes)} modes "
        f"(GA pop={cfg.ga_pop_size}, gens={cfg.ga_generations}, K={cfg.k})",
        flush=True,
    )
    result = run_experiment_suite(cfg, progress=True)
    tables = save_experiment_tables(result, out_dir=out, stem=args.stem)
    figures = save_stage7_figures(
        result.summaries,
        result.trials,
        out_dir=out,
        stem=args.stem,
    )

    print(f"Wrote {tables['trials']}")
    print(f"Wrote {tables['summary']}")
    print(f"Wrote {tables['meta']}")
    for name, path in sorted(figures.items()):
        print(f"Wrote [{name}] {path}")

    # Compact mean burned table for the terminal.
    print("\nBurned fraction (mean ± std):")
    for s in result.summaries:
        print(
            f"  {s.env_id:18s} {s.mode:6s}  "
            f"{s.burned_mean:.3f} ± {s.burned_std:.3f}  (n={s.n})"
        )
    for note in result.notes:
        print(f"Note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
