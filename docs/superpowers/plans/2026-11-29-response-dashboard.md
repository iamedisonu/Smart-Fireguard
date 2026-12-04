# Response dashboard implementation plan

**Goal:** Deliver a working local fire-response demonstration UI.

**Architecture:** Pure Python planning logic owns assets, forecasts and road
routes. An SVG renderer and Streamlit view consume it. Optional scenario terrain
is applied consistently by CA construction, including GA evaluations.

**Tech stack:** Existing NumPy, Streamlit, Python standard library, pytest.

**Spec:** ../specs/2026-11-29-response-dashboard-design.md

## Constraints

Free local tools only. Preserve GA and existing simulation behavior. Synthetic
values and model ticks must be labeled. No commits without the owner's message.

## Review focus

- Forecasting must preserve live state and RNG.
- Fire, ocean or forecast hazard can disconnect a road: return no route.
- Changing wind or stepping invalidates forecast and route results.
- Burned assets must not outrank threatened but protectable assets.
- No real-world distance, travel time or safety certification is implied.

## Tasks

- [x] Add optional nonburnable and explicit fuel terrain to CA scenario creation;
  forbid ocean placements in GA. Test ocean persistence and old scenarios.
- [x] Add `response/planning.py`: coastal assets, `ResponseSession`, ensemble
  `forecast`, `rank_assets`, and `shortest_route`. Test reproducibility, no live
  mutations, ranking, unreachable goals and hazard avoidance.
- [x] Add SVG map renderer and Streamlit dashboard: wind, forecast horizon,
  stepping, asset selection, values, priority explanations, road closures,
  GA firebreak planning, clear/reset and simulation-lab navigation.
- [x] Run all pytest tests, type check changed files and compile Python. Verify
  initial, wind-change, stepping, route closure, GA and mobile browser workflows;
  inspect the rendered layout and server logs. Refresh Graphify after changes.
