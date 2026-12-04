# FireGuard model scope

The interface displays a synthetic cellular-automaton fire model and six demo
assets. The map, roads, asset values, occupancy and criticality are illustrative.
They are not live observations or verified property records.

The spread layer summarizes six independently seeded continuations of the
current model state. Asset counts show how many runs reached each unburned asset
within the fixed 16-step model horizon. Those counts are not calibrated
real-world probabilities. Burning/burned assets display their current state.

Model steps have no validated conversion to minutes. Arrival statistics, when
inspected in model data, are conditional means among runs reaching the asset.
The fuel-ignited fraction uses starting fuel as its denominator, excluding
empty terrain and deployed barriers; it is not a fraction of total map area.

Route distances follow the curved road geometry, using an explicit synthetic
scale (initially 100 feet per grid cell), displayed in feet or miles. The scale
is adjustable and is not a surveyed geographic measurement. Paths exclude current fire, burned cells,
a one-cell buffer, reported model closures and cells meeting the chosen
model-run exclusion threshold. They are not safety-verified routes or travel-time
estimates. Priority is a synthetic score using modeled reach and demo asset
attributes, not validated dispatch guidance.

Trucks carry onboard water; there are no hydrants. Route
availability indicates model access only. A simulated crew follows the same
road geometry, reassesses closures and hazards, and stops when no model route
exists. Movement is measured per model step, not real-world response time.

Map editing (moving buildings, fire start, crew start) is switched off in the
dashboard; the session API (`move_asset`, `place_fire`, `place_staging`) still
supports it and is covered by unit tests. Clicking a building selects it.

Original Stage 7 experiment fixtures and saved results remain separate from the
coastal demonstration. Real-world prediction accuracy has not been established.

The Data dialog also contains a separate historical FireCube/scikit-learn evaluation. Its limited-sample model did not beat the reference baseline and is explicitly excluded from response guidance. Those regional hazard scores do not calibrate the editable street simulation.


Watered ground marks cells where a crew extinguished an active flame. An active stream belongs to a
numbered truck and only appears for a real water application at that truck's
position. All trucks animate along their own road paths; spray and newly wetted
ground wait until arrival. Pausing hides active spray, and Reset clears the water
history. Empty tanks and moving trucks cannot apply water; repeating an unchanged
wetting operation does not consume another unit.


Each truck starts at its own station along East access. Destinations and firefighting are chosen
by the response planner; building clicks select locations. Assigned routes appear after Play. Crew
end and the separate AI dispatch switch have been removed. Play engages the automatic response; Pause holds it and Reset clears it. The manual Step action is removed.


Asset cards show each demo property value prominently and retain the forecast
counts underneath. Wind is shown in mph (the CA wind input is in m/s). Observed
fire-front advance is shown in feet per model update, using cumulative reached
cells so extinguishing does not create a negative speed. No conversion of the
fire clock to real minutes or mph is claimed.

The fork markers are calculated from the actual A*/Dijkstra routes of crews
still traveling together. They show upcoming branch/stop nodes, update when
routes change, and disappear when no common route remains. Assignment uses
forecast exposure and arrival lead time, occupants, critical service and asset
value. The GA continues to optimize firebreak placement; these markers do not
claim a separate GA fleet-scheduling optimizer.
