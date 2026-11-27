"""Matplotlib helpers for Stage 7 experiment figures.

All series colors come from ``fireguard.ui.palette`` so charts match the
Streamlit / pygame legend. Do not invent a second green/fire palette here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from fireguard.experiments.metrics import MetricSummary, TrialMetrics
from fireguard.ui import palette as pal

# Mode → shared palette RGB
MODE_RGB: dict[str, tuple[int, int, int]] = {
    "none": pal.BURNED,
    "random": pal.FUEL_DRY,
    "ga": pal.BARRIER,
}

MODE_LABELS: dict[str, str] = {
    "none": "None",
    "random": "Random",
    "ga": "GA",
}


def _rgb01(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _mode_color(mode: str) -> tuple[float, float, float]:
    return _rgb01(MODE_RGB.get(mode, pal.EMPTY))


def _apply_style(ax: Any) -> None:
    ax.set_facecolor(_rgb01(pal.EMPTY))
    ax.figure.patch.set_facecolor((0.96, 0.96, 0.94))
    ax.grid(True, axis="y", alpha=0.35, color=_rgb01(pal.BURNED_COOL))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _grouped_bar(
    summaries: Sequence[MetricSummary],
    *,
    mean_attr: str,
    std_attr: str,
    ylabel: str,
    title: str,
    modes: Sequence[str] = ("none", "random", "ga"),
    y_scale: float = 1.0,
    allow_none_mean: bool = False,
) -> plt.Figure:
    env_ids = sorted({s.env_id for s in summaries})
    lookup = {(s.env_id, s.mode): s for s in summaries}
    x = np.arange(len(env_ids), dtype=float)
    width = 0.8 / max(len(modes), 1)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=120)
    _apply_style(ax)

    for i, mode in enumerate(modes):
        means: list[float] = []
        stds: list[float] = []
        for env_id in env_ids:
            s = lookup.get((env_id, mode))
            if s is None:
                means.append(float("nan"))
                stds.append(0.0)
                continue
            raw_m = getattr(s, mean_attr)
            raw_s = getattr(s, std_attr)
            if raw_m is None:
                if allow_none_mean:
                    means.append(float("nan"))
                    stds.append(0.0)
                else:
                    means.append(float("nan"))
                    stds.append(0.0)
            else:
                means.append(float(raw_m) * y_scale)
                stds.append(0.0 if raw_s is None else float(raw_s) * y_scale)
        offset = (i - (len(modes) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            label=MODE_LABELS.get(mode, mode),
            color=_mode_color(mode),
            edgecolor=_rgb01(pal.DEPLOY_OUTLINE),
            linewidth=0.6,
            capsize=3,
            error_kw={"ecolor": _rgb01(pal.BURNED), "elinewidth": 1.0},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(env_ids, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    return fig


def plot_burned_bars(
    summaries: Sequence[MetricSummary],
    *,
    modes: Sequence[str] = ("none", "random", "ga"),
) -> plt.Figure:
    return _grouped_bar(
        summaries,
        mean_attr="burned_mean",
        std_attr="burned_std",
        ylabel="Burned fraction",
        title="Burned area — mean ± std by mode",
        modes=modes,
    )


def plot_protected_bars(
    summaries: Sequence[MetricSummary],
    *,
    modes: Sequence[str] = ("none", "random", "ga"),
) -> plt.Figure:
    return _grouped_bar(
        summaries,
        mean_attr="protected_mean",
        std_attr="protected_std",
        ylabel="Protected fraction",
        title="Protected (containment) — mean ± std by mode",
        modes=modes,
    )


def plot_resources_bars(
    summaries: Sequence[MetricSummary],
    *,
    modes: Sequence[str] = ("none", "random", "ga"),
) -> plt.Figure:
    return _grouped_bar(
        summaries,
        mean_attr="resources_mean",
        std_attr="resources_std",
        ylabel="Barriers used",
        title="Resources used — mean ± std by mode",
        modes=modes,
    )


def plot_containment_time_bars(
    summaries: Sequence[MetricSummary],
    *,
    modes: Sequence[str] = ("none", "random", "ga"),
) -> plt.Figure:
    """Mean containment step among trials that extinguished; NaN bars if none."""
    return _grouped_bar(
        summaries,
        mean_attr="containment_time_mean",
        std_attr="containment_time_std",
        ylabel="Containment step (among extinguished)",
        title="Containment time — mean ± std by mode",
        modes=modes,
        allow_none_mean=True,
    )


def plot_runtime_bars(
    summaries: Sequence[MetricSummary],
    *,
    modes: Sequence[str] = ("none", "random", "ga"),
) -> plt.Figure:
    return _grouped_bar(
        summaries,
        mean_attr="runtime_mean",
        std_attr="runtime_std",
        ylabel="Runtime (seconds)",
        title="Wall-clock runtime — mean ± std by mode",
        modes=modes,
    )


def plot_ga_fitness_curves(
    trials: Sequence[TrialMetrics],
    *,
    env_id: str | None = None,
) -> plt.Figure:
    """Overlay GA best-so-far histories (one line per seed)."""
    ga_trials = [
        t
        for t in trials
        if t.mode == "ga" and t.ga_history and (env_id is None or t.env_id == env_id)
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=120)
    _apply_style(ax)
    if not ga_trials:
        ax.set_title("GA fitness curves (no GA history)")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best fitness (lower better)")
        fig.tight_layout()
        return fig

    cmap_anchor = _rgb01(pal.BARRIER)
    n = len(ga_trials)
    for i, t in enumerate(ga_trials):
        # Fade from barrier cyan toward priority violet across seeds.
        blend = i / max(n - 1, 1)
        pri = _rgb01(pal.PRIORITY)
        color = tuple(
            cmap_anchor[j] * (1.0 - blend) + pri[j] * blend for j in range(3)
        )
        ys = list(t.ga_history)
        ax.plot(
            range(len(ys)),
            ys,
            color=color,
            linewidth=1.6,
            alpha=0.85,
            label=f"seed {t.seed} · {t.env_id}",
        )
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness (lower better)")
    title = "GA fitness (best-so-far)"
    if env_id:
        title += f" — {env_id}"
    ax.set_title(title)
    if n <= 12:
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def save_stage7_figures(
    summaries: Sequence[MetricSummary],
    trials: Sequence[TrialMetrics],
    *,
    out_dir: Path,
    stem: str = "stage7",
) -> dict[str, Path]:
    """Write the standard Stage 7 PNG set into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    specs: list[tuple[str, Any]] = [
        ("burned", plot_burned_bars(summaries)),
        ("protected", plot_protected_bars(summaries)),
        ("resources", plot_resources_bars(summaries)),
        ("containment_time", plot_containment_time_bars(summaries)),
        ("runtime", plot_runtime_bars(summaries)),
    ]

    # One fitness figure per env that has GA history (keeps legends readable).
    env_ids = sorted({t.env_id for t in trials if t.mode == "ga" and t.ga_history})
    for env_id in env_ids:
        specs.append((f"ga_fitness_{env_id}", plot_ga_fitness_curves(trials, env_id=env_id)))

    for name, fig in specs:
        path = out_dir / f"{stem}_{name}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths[name] = path

    return paths


def palette_legend_swatches() -> list[tuple[str, tuple[int, int, int]]]:
    """Expose legend anchors for docs / slides (Stages 7–8)."""
    return list(pal.LEGEND)
