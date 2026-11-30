# FireGuard model scope

The interface displays a synthetic cellular-automaton fire model and six demo
assets. The map, roads, asset values, occupancy and criticality are illustrative.
They are not live observations or verified property records.

The spread layer summarizes six independently seeded continuations of the
current model state. Asset counts show how many runs reached each unburned asset
within the selected model-step horizon. Those counts are not calibrated
real-world probabilities. Burning/burned assets display their current state.

Model steps have no validated conversion to minutes. Arrival statistics, when
inspected in model data, are conditional means among runs reaching the asset.
The fuel-ignited fraction uses starting fuel as its denominator, excluding ocean,
empty terrain and deployed barriers; it is not a fraction of total map area.

Route distances follow the curved road geometry, using an explicit synthetic
scale (initially 100 feet per grid cell), displayed in feet or miles. The scale
is adjustable and is not a surveyed geographic measurement. Paths exclude current fire, burned cells,
a one-cell buffer, reported model closures and cells meeting the chosen
model-run exclusion threshold. They are not safety-verified routes or travel-time
estimates. Priority is a synthetic score using modeled reach and demo asset
attributes, not validated dispatch guidance.

The six hydrants are synthetic locations with unverified water supply. Route
availability indicates model access only. A simulated crew follows the same
road geometry, reassesses closures and hazards, and stops when no model route
exists. Movement is measured per model step, not real-world response time.

Buildings can be relocated on land. Relocation rebuilds their access connections,
fuel and priority locations, clears firebreaks and crew movement, and restarts
the model. Weather presets retain the edited building layout.

The fire origin and crew origin can also be placed on the map. Crew origins and
arbitrary destinations snap to the existing road geometry. Origin changes reset
the incident and clear prior containment and crew plans. Weather presets retain
the edited origins. The selected start/end route and its remaining distance use
the same distance calculation as crew movement.

Original Stage 7 experiment fixtures and saved results remain separate from the
coastal demonstration. Real-world prediction accuracy has not been established.

The Data dialog also contains a separate historical FireCube/scikit-learn evaluation. Its limited-sample model did not beat the reference baseline and is explicitly excluded from response guidance. Those regional hazard scores do not calibrate the editable street simulation.
