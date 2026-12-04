# One FireGuard application

Owner direction: one clear interface for this project. Consolidate onto the
coastal incident map, with one ResponseSession holding scenario, fire state,
selected strategy, budget, closures and comparison results.

- Remove workspace navigation and the separate lab renderer.
- Keep assets, prices, forecasts and routes on the main map.
- Integrate weather presets and play/pause/step/reset controls.
- Offer no firebreaks, random firebreaks and GA firebreaks in one containment
  form. Apply the selected strategy from the initial ignition state.
- Compare all three strategies on the same scenario, weather, seed and budget
  in a collapsible section on the same page. Comparisons never replace the live
  map or its selected strategy.
- Restart replays the applied layout. Changing weather/preset clears the plan
  and comparison so results never describe different conditions.
- Preserve the original scenario files and offline experiments as model/test
  fixtures; retire their separate interactive screen and Pygame launch flag.
- Update current usage docs and replace navigation tests with single-screen
  strategy, forecast, routing, playback and comparison checks.

Validation: focused regression tests, full pytest, mypy, Python compilation,
real browser workflows including mobile, server-log inspection and Graphify
refresh. Local only; no commits, pushes or deployment.
