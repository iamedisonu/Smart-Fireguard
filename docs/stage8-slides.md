# Smart Fireguard — Presentation (6–8 minutes)

## 1. Smart Fireguard

Where could a fire spread next, and which assets can a crew reach in time?

An interactive wildfire simulation by Edison.

## 2. How the model makes decisions

Cellular automata spread fire across neighboring fuel cells using wind and moisture.

Six simulated futures estimate which assets the fire could reach.

The planner weighs exposure, arrival time, people, critical services and property value.

## 3. Three trucks leave one station

Play assigns destinations and reveals the crew routes. Crews share roads until their routes diverge.

## 4. Roads, water and time

A* searches connected, open roads for the quickest arrival; slower access roads cost more. Dijkstra gives the same routes about 2x slower and remains the reference for the all-destination hose search.

Each truck starts with 64 simulated water units. Crews only spray burning cells within hose reach; there are no hydrants, so an empty tank ends that truck's work.

Wind is shown in mph. Fire advance is measured in feet per model update.

## 5. What changed with three trucks?

End-of-run asset counts for the current shared station and tank settings.

Wind toward homes: 6 / 5 / 3 assets burning or burned.

August 2, 2021 FireCube weather: 6 / 5 / 3 assets burning or burned.

Each row compares zero, one and three trucks in that order. One seed per scenario, six illustrative assets, up to 80 updates.

## 6. Where the genetic algorithm helps

The genetic algorithm searches for firebreak placements within an eight-cell budget.

Across three seeds in the original windy experiment, the average burned fraction was 36.9% without firebreaks, 17.8% with random placement and 11.1% with optimized placement.

These historical trials evaluate firebreaks separately from the truck experiment.

## 7. What FireCube contributes

Historical daily weather comes from the Attica and Evia subset of FireCube 1.0, summers 2017–2021.

Measured wind drives the simulated wind. Humidity, rain and temperature feed approximate moisture and ignition rules.

The separate regional random forest scored 0.001295 average precision against a 0.001337 reference on the 2021 test set. It is excluded from dispatch.

Source: FireCube 1.0, DOI 10.5281/zenodo.6475592, CC BY 4.0.

## 8. Live demonstration

Select a FireCube day in Settings. Press Play and follow the three destinations.

Pause and inspect a road distance. Close a road and look for a detour or a blocked route.

Switch between Random and Optimize and replay the incident. Why? compares the GA layout with the random one under the same initial conditions.

## 9. What the results support

The demo shows how routing, crew coordination and firebreak placement change outcomes in a synthetic town.

Real response use would require calibrated fire timing, real road and water conditions, and independent validation against observed incidents.
