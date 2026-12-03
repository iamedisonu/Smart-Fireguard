# FireGuard AI - Presentation (5-7 minutes)

## 1. The problem
Limited firefighting resources; explore where containment and road access matter.
One interactive educational dashboard. Edison - December 2026.

## 2. One system, distinct algorithms
CA simulates spread. GA searches firebreak placements (the primary algorithm).
A* and Dijkstra support crew routing. Random forest evaluates regional hazard
separately. Streamlit replaces the old Pygame interface.

## 3. Interactive response map
Move buildings; set fire and crew origins/destinations; close roads. Buildings
show demo values. Hydrants, wind, forecast reach and road distances remain visible.
Faster trucks animate along road bends; blocked roads cause detours or stops.

## 4. Why the shortcut is valid
A* minimizes distance or modeled travel cost; Dijkstra verifies optimal cost.
Connectors can beat the longer main-road route. Every segment must exist and
remain open. Faster movement does not accelerate the fire's model clock.
Crews may enter the forecast path only if they arrive two steps before the fire.

## 5. GA results
36 original synthetic trials; three seeds; K=8, population=8, generations=6.
Burned fraction: windy none .369, random .178 +/-.048, GA .111 +/-.020.
Dense: none .583, random .532 +/-.098, GA .397 +/-.075.
Small n; coastal demo and real-data ML are separate evaluations.

## 6. FireCube: real data, honest outcome
Official Greek FireCube 1.0 subset (CC BY 4.0), Attica/Evia summers 2017-2021.
Train 2017-2019; validate 2020; test 2021. Regional burned-footprint hazard target,
not fire-front prediction. AP .001295 vs reference .001337, AUC .4734: below
reference. Excluded from response guidance. DOI: 10.5281/zenodo.6475592.

## 7. Demo and verification
180 unit tests passed; type checking and compilation passed. Show a selected
route, dispatch, pause, close a road, and move an asset. Show the GA comparison
and the separate FireCube result. Backup video accompanies the submission.

## 8. Limits and next steps
Synthetic street map, assumed scale, no real ETA or verified safety. Permanent
modeled wetness and unlimited supply simplify suppression. Need calibrated fire,
real roads/weather, resource limits, broader data and expert validation.
Educational algorithm demonstration; not an emergency decision system.
