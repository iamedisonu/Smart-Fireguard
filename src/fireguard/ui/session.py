"""Headless UI session: CA + GA controls without Pygame.

Stage 6 keeps the interactive logic here so pytest can drive start/reset,
ignition, wind/veg/moisture, K, intervention modes, risk, deployments,
compare stats, onboarding, teachable pauses, and try-this presets —
with ``SDL_VIDEODRIVER=dummy`` never required.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from fireguard import config as cfg
from fireguard.ca.grid import MOORE_OFFSETS, CellState, count_state
from fireguard.ca.spread import WildfireCA, simulation_from_scenario
from fireguard.ga.chromosome import random_chromosome
from fireguard.ga.evolve import GAConfig, evolve
from fireguard.scenarios import load_builtin_scenarios, load_scenario_by_id


class InterventionMode(str, Enum):
    """How barriers are chosen before / while running the CA."""

    NONE = "none"
    RANDOM = "random"
    GA = "ga"


@dataclass(frozen=True)
class CompareStats:
    """One mode's numbers for the compare panel / Stage 6 HUD."""

    mode: str
    burned_fraction: float
    protected_fraction: float
    resources_used: int
    containment_time: int | None
    runtime_seconds: float
    barriers: list[tuple[int, int]] = field(default_factory=list)
    fitness: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "burned_fraction": self.burned_fraction,
            "protected_fraction": self.protected_fraction,
            "resources_used": self.resources_used,
            "containment_time": self.containment_time,
            "runtime_seconds": self.runtime_seconds,
            "barriers": [list(c) for c in self.barriers],
            "fitness": self.fitness,
        }


@dataclass(frozen=True)
class OnboardingTip:
    """One dismissable first-run tip card."""

    id: str
    title: str
    body: str


@dataclass(frozen=True)
class TeachPause:
    """Pause-the-sim explanation when something teachable happens."""

    kind: str
    title: str
    body: str
    step: int = 0


@dataclass(frozen=True)
class TryPreset:
    """One-click demo recipe for new players."""

    id: str
    label: str
    tip: str
    scenario_id: str
    mode: InterventionMode
    k: int
    auto_start: bool = True
    show_risk: bool = False


ONBOARDING_TIPS: tuple[OnboardingTip, ...] = (
    OnboardingTip(
        id="welcome",
        title="Welcome to Smart Fireguard",
        body=(
            "Teachable wildfire demo. Orange cells are burning; fire spreads "
            "to neighboring fuel each step. Prefer scenario ca_windy_ridge "
            "for a clear none / random / GA story."
        ),
    ),
    OnboardingTip(
        id="wind",
        title="Wind pushes the fire",
        body=(
            "The wind arrow shows blow-toward direction. Change speed and "
            "angle under Environment in the sidebar (pygame also has keys)."
        ),
    ),
    OnboardingTip(
        id="barriers",
        title="Barriers are firebreaks",
        body=(
            "Blue cells (outlined in white) never ignite. They block Moore "
            "spread — fire cannot jump a continuous wall."
        ),
    ),
    OnboardingTip(
        id="modes",
        title="None · Random · GA",
        body=(
            "None = no barriers. Random = K legal cells at random. "
            "GA = Genetic Algorithm searches for a stronger K-cell layout. "
            "Use Start (reset + deploy + run) when you change mode."
        ),
    ),
    OnboardingTip(
        id="compare",
        title="Compare to see the delta",
        body=(
            "Hit Compare modes in the sidebar for a none / random / GA table "
            "on this seed. GA may take ~30–90 s on windy. Try-this presets "
            "jump into ready demos."
        ),
    ),
)


TRY_PRESETS: tuple[TryPreset, ...] = (
    TryPreset(
        id="calm_free",
        label="Calm free-burn",
        tip="Small calm map, no barriers — see natural spread",
        scenario_id="ca_calm_small",
        mode=InterventionMode.NONE,
        k=6,
    ),
    TryPreset(
        id="wind_chase",
        label="Wind chase",
        tip="Windy ridge, no barriers — watch the arrow steer the fire",
        scenario_id="ca_windy_ridge",
        mode=InterventionMode.NONE,
        k=8,
        show_risk=True,
    ),
    TryPreset(
        id="random_wall",
        label="Random K",
        tip="Calm map + random barriers — sometimes lucky, often leaky",
        scenario_id="ca_calm_small",
        mode=InterventionMode.RANDOM,
        k=8,
    ),
    TryPreset(
        id="ga_contain",
        label="GA contain",
        tip="Same calm map, GA places K barriers — pause explains the deploy",
        scenario_id="ca_calm_small",
        mode=InterventionMode.GA,
        k=8,
    ),
    TryPreset(
        id="dense_ga",
        label="Dense + GA",
        tip="Two ignitions + dense fuel; GA tries to contain with K=10",
        scenario_id="ca_dense_fuel",
        mode=InterventionMode.GA,
        k=10,
    ),
)


def _clone_scenario(scenario: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(scenario)
    out["ignition_cells"] = [list(c) for c in scenario["ignition_cells"]]
    return out


def _containment_time(history: Sequence[Mapping[str, int]]) -> int | None:
    """First step index where burning == 0 after start, else None if never out."""
    if not history:
        return None
    # history[0] is step 0 (initial). Find first later frame with no burning.
    for snap in history[1:]:
        if int(snap.get("burning", 0)) == 0:
            return int(snap.get("step", 0))
    # Still burning at end → not contained within max steps
    if int(history[-1].get("burning", 0)) == 0:
        return int(history[-1].get("step", 0))
    return None


def _preset_by_id(preset_id: str) -> TryPreset:
    for preset in TRY_PRESETS:
        if preset.id == preset_id:
            return preset
    raise KeyError(f"unknown preset: {preset_id}")


@dataclass
class UISession:
    """Mutable demo state: scenario overrides + live CA + compare cache."""

    scenario_id: str = "ca_calm_small"
    wind_speed: float = cfg.DEFAULT_WIND_SPEED
    wind_direction_deg: float = cfg.DEFAULT_WIND_DIRECTION_DEG
    moisture: float = cfg.DEFAULT_MOISTURE
    p_veg: float = cfg.DEFAULT_P_VEG
    k: int = cfg.DEFAULT_K_BARRIERS
    mode: InterventionMode = InterventionMode.NONE
    show_risk: bool = False
    show_deployments: bool = True
    ga_pop_size: int = 12
    ga_generations: int = 8
    ga_seed: int = 7
    random_seed: int = 11
    running: bool = False
    status: str = "ready"
    compare: dict[str, CompareStats] = field(default_factory=dict)
    deployments: list[tuple[int, int]] = field(default_factory=list)
    priority_cells: list[tuple[int, int]] = field(default_factory=list)
    last_ga_fitness: float | None = None
    # Teachable demo UX (run_app turns onboarding on for first-run tips)
    show_onboarding: bool = False
    onboarding_index: int = 0
    teach_enabled: bool = True
    active_teach: TeachPause | None = None
    seen_teach_kinds: set[str] = field(default_factory=set)
    last_preset_id: str | None = None
    _base: dict[str, Any] = field(default_factory=dict, repr=False)
    _scenario: dict[str, Any] = field(default_factory=dict, repr=False)
    sim: WildfireCA | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.load_scenario(self.scenario_id)

    # ------------------------------------------------------------------ load /
    def list_scenario_ids(self) -> list[str]:
        return [sc["id"] for sc in load_builtin_scenarios()]

    def list_presets(self) -> list[TryPreset]:
        return list(TRY_PRESETS)

    def load_scenario(self, scenario_id: str) -> None:
        base = load_scenario_by_id(scenario_id)
        self.scenario_id = str(base["id"])
        self._base = _clone_scenario(base)
        self.wind_speed = float(base["wind_speed"])
        self.wind_direction_deg = float(base["wind_direction_deg"])
        self.moisture = float(base.get("moisture", cfg.DEFAULT_MOISTURE))
        self.p_veg = float(base.get("p_veg", cfg.DEFAULT_P_VEG))
        raw_pri = base.get("priority_cells") or []
        self.priority_cells = [
            (int(c[0]), int(c[1])) for c in raw_pri
        ]
        self.reset()

    def scenario_view(self) -> dict[str, Any]:
        """Effective scenario dict (overrides applied)."""
        return dict(self._scenario)

    def _apply_overrides(self) -> dict[str, Any]:
        sc = _clone_scenario(self._base)
        sc["wind_speed"] = float(self.wind_speed)
        sc["wind_direction_deg"] = float(self.wind_direction_deg) % 360.0
        sc["moisture"] = float(np.clip(self.moisture, 0.0, 1.0))
        sc["p_veg"] = float(self.p_veg)
        self._scenario = sc
        return sc

    # ---------------------------------------------------------------- controls
    def set_mode(self, mode: InterventionMode | str) -> InterventionMode:
        new_mode = InterventionMode(mode)
        if new_mode is not self.mode:
            # Drop mode-specific teach banners so GA never shows "Random…" copy.
            if self.active_teach is not None and self.active_teach.kind in {
                "random_deploy",
                "ga_deploy",
            }:
                self.dismiss_teach()
            self.mode = new_mode
        return self.mode

    def set_k(self, k: int) -> int:
        if int(k) < 0:
            raise ValueError("k must be >= 0")
        self.k = int(k)
        return self.k

    def set_wind(
        self,
        *,
        speed: float | None = None,
        direction_deg: float | None = None,
    ) -> tuple[float, float]:
        if speed is not None:
            if float(speed) < 0:
                raise ValueError("wind_speed must be >= 0")
            self.wind_speed = float(speed)
        if direction_deg is not None:
            self.wind_direction_deg = float(direction_deg) % 360.0
        # Live params if sim exists and we have not stepped yet with barriers —
        # still rebuild on next reset; also push into live params for mid-run tweaks.
        if self.sim is not None:
            self.sim.params.wind_speed = self.wind_speed
            self.sim.params.wind_direction_deg = self.wind_direction_deg
        self._apply_overrides()
        return self.wind_speed, self.wind_direction_deg

    def set_moisture(self, moisture: float) -> float:
        m = float(np.clip(moisture, 0.0, 1.0))
        self.moisture = m
        if self.sim is not None:
            self.sim.params.moisture = m
            self.sim.moisture_map[:] = m
        self._apply_overrides()
        return self.moisture

    def set_veg(self, p_veg: float) -> float:
        self.p_veg = float(p_veg)
        if self.sim is not None:
            self.sim.params.p_veg = self.p_veg
            self.sim.veg[:] = self.p_veg
        self._apply_overrides()
        return self.p_veg

    def set_ignition(self, cells: Sequence[Sequence[int]]) -> list[list[int]]:
        """Replace ignition list (validated against grid). Triggers rebuild."""
        w = int(self._base["grid_w"])
        h = int(self._base["grid_h"])
        cleaned: list[list[int]] = []
        for cell in cells:
            x, y = int(cell[0]), int(cell[1])
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"ignition {(x, y)} outside {w}x{h}")
            cleaned.append([x, y])
        if not cleaned:
            raise ValueError("ignition_cells must be non-empty")
        self._base["ignition_cells"] = cleaned
        self.reset()
        return cleaned

    def add_ignition(self, x: int, y: int) -> list[list[int]]:
        cells = [list(c) for c in self._base["ignition_cells"]]
        pair = [int(x), int(y)]
        if pair not in cells:
            cells.append(pair)
        return self.set_ignition(cells)

    def toggle_risk(self) -> bool:
        self.show_risk = not self.show_risk
        return self.show_risk

    def toggle_deployments(self) -> bool:
        self.show_deployments = not self.show_deployments
        return self.show_deployments

    # ---------------------------------------------------------- teachable UX
    def current_onboarding(self) -> OnboardingTip | None:
        if not self.show_onboarding:
            return None
        if not (0 <= self.onboarding_index < len(ONBOARDING_TIPS)):
            return None
        return ONBOARDING_TIPS[self.onboarding_index]

    def next_onboarding(self) -> OnboardingTip | None:
        """Advance tip; dismiss overlay after the last card."""
        if not self.show_onboarding:
            return None
        self.onboarding_index += 1
        if self.onboarding_index >= len(ONBOARDING_TIPS):
            self.show_onboarding = False
            self.status = "onboarding:done"
            return None
        return self.current_onboarding()

    def skip_onboarding(self) -> None:
        self.show_onboarding = False
        self.onboarding_index = len(ONBOARDING_TIPS)
        self.status = "onboarding:skipped"

    def dismiss_teach(self) -> None:
        """Clear the active teach pause so play can resume."""
        self.active_teach = None
        if self.status.startswith("teach:"):
            self.status = "paused"

    def set_teach_enabled(self, enabled: bool) -> bool:
        self.teach_enabled = bool(enabled)
        if not self.teach_enabled:
            self.active_teach = None
        return self.teach_enabled

    def apply_preset(self, preset_id: str) -> TryPreset:
        """Load a try-this recipe, optionally auto-start the run."""
        preset = _preset_by_id(preset_id)
        self.last_preset_id = preset.id
        self.load_scenario(preset.scenario_id)
        self.set_mode(preset.mode)
        self.set_k(preset.k)
        self.show_risk = bool(preset.show_risk)
        self.show_deployments = True
        self.seen_teach_kinds.discard("barrier_hit")
        if preset.auto_start:
            self.start()
        else:
            self.reset()
            self.status = f"preset:{preset.id}"
        return preset

    def fire_touches_barrier(self) -> bool:
        """True when any BURNING cell shares a Moore edge with a BARRIER."""
        if self.sim is None:
            return False
        grid = self.sim.grid
        h, w = grid.shape
        burning = np.argwhere(grid == CellState.BURNING)
        for y, x in burning:
            for dx, dy in MOORE_OFFSETS:
                nx, ny = int(x) + dx, int(y) + dy
                if 0 <= nx < w and 0 <= ny < h and int(grid[ny, nx]) == CellState.BARRIER:
                    return True
        return False

    def _emit_teach(self, kind: str, title: str, body: str) -> TeachPause | None:
        if not self.teach_enabled:
            return None
        if kind in self.seen_teach_kinds and kind != "compare_done":
            return None
        if self.active_teach is not None:
            return self.active_teach
        step = int(self.sim.step_index) if self.sim is not None else 0
        pause = TeachPause(kind=kind, title=title, body=body, step=step)
        self.active_teach = pause
        self.seen_teach_kinds.add(kind)
        self.running = False
        self.status = f"teach:{kind}"
        return pause

    def _maybe_teach_barrier_hit(self) -> TeachPause | None:
        if "barrier_hit" in self.seen_teach_kinds:
            return None
        if not self.deployments:
            return None
        if not self.fire_touches_barrier():
            return None
        return self._emit_teach(
            "barrier_hit",
            "Fire hit a barrier",
            (
                "Burning cells now touch a blue firebreak. Barriers never ignite, "
                "so the wall forces the front to stop or go around. Watch whether "
                "the line holds or the fire leaks past the ends."
            ),
        )

    # ------------------------------------------------------------- sim lifecycle
    def reset(self) -> WildfireCA:
        """Rebuild CA from scenario + current knobs; clear deployments / run flag."""
        sc = self._apply_overrides()
        self.sim = simulation_from_scenario(sc)
        self.deployments = []
        self.running = False
        self.last_ga_fitness = None
        self.active_teach = None
        self.seen_teach_kinds.discard("barrier_hit")
        self.status = "reset"
        return self.sim

    def start(self) -> WildfireCA:
        """Reset, deploy barriers for current mode, mark running."""
        self.reset()
        self.deploy_for_mode()
        if self.active_teach is None:
            self.running = True
            self.status = f"running:{self.mode.value}"
        assert self.sim is not None
        return self.sim

    def pause(self) -> None:
        self.running = False
        self.status = "paused"

    def play(self) -> None:
        """Resume ticking. Deploys for current mode if still at step 0 with no barriers."""
        if self.active_teach is not None:
            self.dismiss_teach()
        if self.show_onboarding:
            return
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        if (
            not self.deployments
            and self.mode is not InterventionMode.NONE
            and self.sim.step_index == 0
        ):
            self.deploy_for_mode()
            if self.active_teach is not None:
                return
        self.running = True
        self.status = f"running:{self.mode.value}"

    def step_once(self) -> dict[str, Any]:
        """Advance one CA tick without forcing ``running`` on."""
        return self.step()

    def deploy_for_mode(self) -> list[tuple[int, int]]:
        """Place barriers according to ``mode`` onto the live sim (after reset)."""
        if self.sim is None:
            self.reset()
        assert self.sim is not None

        if self.mode is InterventionMode.NONE:
            self.deployments = []
            self.last_ga_fitness = None
            self.status = "deploy:none"
            return []

        if self.mode is InterventionMode.RANDOM:
            rng = np.random.default_rng(self.random_seed)
            chrom = random_chromosome(
                self.sim.width,
                self.sim.height,
                self.k,
                rng,
                forbidden=[tuple(c) for c in self._scenario["ignition_cells"]],
                size=self.k,
            )
            self.sim.place_barriers(chrom)
            self.deployments = list(chrom)
            self.last_ga_fitness = None
            self.status = f"deploy:random:{len(chrom)}"
            self._emit_teach(
                "random_deploy",
                "Random barriers placed",
                (
                    f"Dropped {len(chrom)} barriers at random legal cells (K={self.k}). "
                    "Random walls can help, but often leave gaps. Compare with GA next."
                ),
            )
            return self.deployments

        # GA
        t0 = time.perf_counter()
        ga_cfg = GAConfig(
            k=self.k,
            pop_size=self.ga_pop_size,
            generations=self.ga_generations,
            ca_seed=int(self._scenario["seed"]),
        )
        result = evolve(self._scenario, seed=self.ga_seed, config=ga_cfg,
                        priority_cells=self.priority_cells)
        chrom = list(result.best_chromosome)
        self.sim.place_barriers(chrom)
        self.deployments = chrom
        self.last_ga_fitness = float(result.best_fitness)
        elapsed = time.perf_counter() - t0
        self.status = f"deploy:ga:{len(chrom)}:{elapsed:.2f}s"
        self._emit_teach(
            "ga_deploy",
            "GA placed resources",
            (
                f"Genetic Algorithm evolved a {len(chrom)}-cell layout "
                f"(fitness {result.best_fitness:.3f}, {elapsed:.1f}s). "
                "White outlines mark the firebreaks. Press Play to watch containment."
            ),
        )
        return self.deployments

    def step(self) -> dict[str, Any]:
        if self.show_onboarding:
            if self.sim is None:
                self.reset()
            assert self.sim is not None
            return self.sim.stats() | {"counts": self.sim.counts()}
        if self.active_teach is not None:
            if self.sim is None:
                self.reset()
            assert self.sim is not None
            return self.sim.stats() | {"counts": self.sim.counts()}
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        counts = self.sim.step()
        if count_state(self.sim.grid, CellState.BURNING) == 0:
            self.running = False
            self.status = "extinguished"
        else:
            self._maybe_teach_barrier_hit()
        return self.sim.stats() | {"counts": counts}

    def run_steps(self, n: int | None = None) -> dict[str, Any]:
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        # Headless bulk runs skip teach pauses so tests / compare stay deterministic.
        prev_teach = self.teach_enabled
        self.teach_enabled = False
        self.active_teach = None
        try:
            summary = self.sim.run(n)
        finally:
            self.teach_enabled = prev_teach
        self.running = False
        self.status = "finished"
        return summary

    def run_until_done(self) -> dict[str, Any]:
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        prev_teach = self.teach_enabled
        self.teach_enabled = False
        self.active_teach = None
        try:
            summary = self.sim.run_until_extinguished()
        finally:
            self.teach_enabled = prev_teach
        self.running = False
        self.status = "finished"
        return summary

    def risk_map(self) -> np.ndarray:
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        return self.sim.risk_map()

    def burned_percent(self) -> float:
        """Live burned share as 0..100 for the HUD meter."""
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        return float(self.sim.burned_fraction() * 100.0)

    def housing_snapshot(self) -> dict[str, int]:
        """Count priority (homes) cells: total / safe / lost / at risk (burning)."""
        from fireguard.ca.grid import CellState

        cells = list(self.priority_cells or ())
        total = len(cells)
        if total == 0 or self.sim is None:
            return {"total": total, "safe": 0, "lost": 0, "at_risk": 0}
        grid = self.sim.grid
        h, w = grid.shape
        safe = lost = at_risk = 0
        # priority_cells are (x, y); numpy grid is [row=y, col=x].
        for x, y in cells:
            xi, yi = int(x), int(y)
            if not (0 <= yi < h and 0 <= xi < w):
                continue
            st = int(grid[yi, xi])
            if st == int(CellState.BURNED):
                lost += 1
            elif st == int(CellState.BURNING):
                at_risk += 1
            else:
                safe += 1
        return {"total": total, "safe": safe, "lost": lost, "at_risk": at_risk}

    def live_stats(self) -> dict[str, Any]:
        if self.sim is None:
            self.reset()
        assert self.sim is not None
        snap = self.sim.stats()
        housing = self.housing_snapshot()
        return {
            **snap,
            "mode": self.mode.value,
            "k": self.k,
            "resources_used": len(self.deployments),
            "deployments": list(self.deployments),
            "show_risk": self.show_risk,
            "show_deployments": self.show_deployments,
            "wind_speed": self.wind_speed,
            "wind_direction_deg": self.wind_direction_deg,
            "moisture": self.moisture,
            "p_veg": self.p_veg,
            "status": self.status,
            "last_ga_fitness": self.last_ga_fitness,
            "burned_percent": self.burned_percent(),
            "housing": housing,
            "show_onboarding": self.show_onboarding,
            "onboarding_index": self.onboarding_index,
            "active_teach": None
            if self.active_teach is None
            else {
                "kind": self.active_teach.kind,
                "title": self.active_teach.title,
                "body": self.active_teach.body,
                "step": self.active_teach.step,
            },
            "last_preset_id": self.last_preset_id,
            "teach_enabled": self.teach_enabled,
        }

    # ----------------------------------------------------------------- compare
    def run_mode_once(
        self,
        mode: InterventionMode | str,
        *,
        seed_offset: int = 0,
    ) -> CompareStats:
        """Fresh sim + deploy + run-until-done for one mode; returns CompareStats."""
        mode_e = InterventionMode(mode)
        sc = self._apply_overrides()
        t0 = time.perf_counter()
        barriers: list[tuple[int, int]] = []
        fitness: float | None = None

        if mode_e is InterventionMode.NONE:
            sim = simulation_from_scenario(sc)
        elif mode_e is InterventionMode.RANDOM:
            rng = np.random.default_rng(self.random_seed + seed_offset)
            barriers = random_chromosome(
                int(sc["grid_w"]),
                int(sc["grid_h"]),
                self.k,
                rng,
                forbidden=[tuple(c) for c in sc["ignition_cells"]],
                size=self.k,
            )
            sim = simulation_from_scenario(sc, barrier_cells=barriers)
        else:
            ga_cfg = GAConfig(
                k=self.k,
                pop_size=self.ga_pop_size,
                generations=self.ga_generations,
                ca_seed=int(sc["seed"]),
            )
            result = evolve(sc, seed=self.ga_seed + seed_offset, config=ga_cfg,
                            priority_cells=self.priority_cells)
            barriers = list(result.best_chromosome)
            fitness = float(result.best_fitness)
            sim = simulation_from_scenario(sc, barrier_cells=barriers)

        summary = sim.run_until_extinguished()
        runtime = time.perf_counter() - t0
        ct = _containment_time(summary["history"])
        return CompareStats(
            mode=mode_e.value,
            burned_fraction=float(summary["burned_fraction"]),
            protected_fraction=float(summary["containment_fraction"]),
            resources_used=len(barriers),
            containment_time=ct,
            runtime_seconds=float(runtime),
            barriers=barriers,
            fitness=fitness,
        )

    def compare_all(self) -> dict[str, CompareStats]:
        """Run none / random / GA once each; store and return compare table."""
        # Clear overlays so a stale teach banner cannot hide the new table.
        self.running = False
        self.dismiss_teach()
        out: dict[str, CompareStats] = {}
        for mode in (
            InterventionMode.NONE,
            InterventionMode.RANDOM,
            InterventionMode.GA,
        ):
            out[mode.value] = self.run_mode_once(mode)
        self.compare = out
        self.status = "compared"
        deltas = self.compare_deltas()
        winner = deltas.get("best_mode", "ga")
        saved = float(deltas.get("ga_vs_none_burned_pp", 0.0))
        # Allow a fresh compare teach even if an earlier one was seen.
        self.seen_teach_kinds.discard("compare_done")
        self._emit_teach(
            "compare_done",
            "Compare complete",
            (
                f"Best burned % so far: {winner}. GA saved about {saved:.1f} "
                "percentage points vs no barriers on this seed. Read the "
                "compare table and delta callouts on the right."
            ),
        )
        return out

    def compare_table(self) -> list[dict[str, Any]]:
        order = ("none", "random", "ga")
        return [self.compare[m].as_dict() for m in order if m in self.compare]

    def compare_deltas(self) -> dict[str, Any]:
        """Big A/B callouts: burned % points saved vs none / vs random."""
        if not self.compare or "none" not in self.compare:
            return {}
        none_b = float(self.compare["none"].burned_fraction)
        random_b = (
            float(self.compare["random"].burned_fraction)
            if "random" in self.compare
            else none_b
        )
        ga_b = (
            float(self.compare["ga"].burned_fraction)
            if "ga" in self.compare
            else none_b
        )
        # Positive = fewer acres burned than the baseline (good).
        random_vs_none = (none_b - random_b) * 100.0
        ga_vs_none = (none_b - ga_b) * 100.0
        ga_vs_random = (random_b - ga_b) * 100.0
        ranking = sorted(
            (
                ("none", none_b),
                ("random", random_b),
                ("ga", ga_b),
            ),
            key=lambda item: item[1],
        )
        return {
            "none_burned_pct": none_b * 100.0,
            "random_burned_pct": random_b * 100.0,
            "ga_burned_pct": ga_b * 100.0,
            "random_vs_none_burned_pp": random_vs_none,
            "ga_vs_none_burned_pp": ga_vs_none,
            "ga_vs_random_burned_pp": ga_vs_random,
            "best_mode": ranking[0][0],
            "worst_mode": ranking[-1][0],
        }
