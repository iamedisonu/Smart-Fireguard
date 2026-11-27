"""Default simulation and GA settings (grid size, K, pop, gens, wind, etc.)."""

from __future__ import annotations

# --- CA grid / burn defaults ---
DEFAULT_GRID_W = 32
DEFAULT_GRID_H = 32
DEFAULT_FUEL_FRACTION = 0.85
DEFAULT_P_H = 0.45
DEFAULT_P_VEG = 0.0
DEFAULT_P_DEN = 0.0
DEFAULT_P_SLOPE = 1.0  # flat terrain MVP
DEFAULT_MOISTURE = 0.0  # 0 = dry, 1 = saturated
DEFAULT_C1 = 0.045
DEFAULT_C2 = 0.131
DEFAULT_WIND_SPEED = 0.0
DEFAULT_WIND_DIRECTION_DEG = 0.0  # direction fire is blown toward; 0=+x, 90=+y
DEFAULT_MAX_STEPS = 40
DEFAULT_SEED = 42
DEFAULT_BURN_RESIDENCE = 1  # BURNING → BURNED after this many steps

# --- GA defaults (Stage 5) ---
DEFAULT_K_BARRIERS = 8
DEFAULT_POP_SIZE = 30
DEFAULT_GENERATIONS = 40
DEFAULT_TOURNAMENT_SIZE = 3
DEFAULT_CROSSOVER_RATE = 0.8
DEFAULT_MUTATION_RATE = 0.15
DEFAULT_ELITISM = 2
DEFAULT_PRIORITY_WEIGHT = 1.0  # fitness += weight * (priority cells burned / n)
DEFAULT_OVER_BUDGET_PENALTY = 1.0  # fitness += penalty * max(0, n_barriers - K)
