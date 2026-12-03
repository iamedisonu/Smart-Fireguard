# FireGuard AI - Final Project Report

**AI-Based Wildfire Spread Prediction and Intelligent Containment**  
**Student:** Edison | **Updated:** December 2, 2026  
**Primary course algorithm:** Genetic Algorithm - Local Search and Optimization

## Purpose and implementation

FireGuard is a local educational simulation for exploring how fire, infrastructure,
containment and crew routing interact. One Streamlit dashboard replaces the old
Pygame interface. It displays synthetic buildings and values, hydrants, roads,
wind, fire, forecast reach and the crew's actual route. Users can move buildings,
choose fire and crew origins/destinations, close roads, advance the simulation,
and compare containment strategies. No operational accuracy is claimed.

The system uses Python, NumPy, Pandas, scikit-learn and Streamlit. The optional
legacy Pygame renderer is not needed to launch the application.

## Algorithms and their roles

- **Cellular Automata (CA):** synchronous eight-neighbor spread, shaped by fuel,
  moisture and wind. States are empty, fuel, burning, burned and barrier. Six
  independently seeded continuations show how often each cell is reached within
  the selected horizon. These frequencies are not calibrated probabilities.
- **Genetic Algorithm (GA):** searches a bounded set of firebreak cells using
  tournament selection, crossover, mutation, repair and elitism. Fitness runs the
  CA and penalizes burned fuel, optional priority-cell hits and budget overruns.
  The GA remains the primary containment optimizer; it does not optimize a real
  fleet schedule. Dashboard defaults use K=8, population=8 and six generations.
- **A* / Dijkstra:** supporting road searches. A* uses an admissible straight-line
  lower bound; Dijkstra supplies the exact-cost reference and the all-destination
  search for reachable hose positions. Shortest minimizes geometric length;
  fastest minimizes length divided by the modeled road speed factor. Main roads
  use factor 1.0, connectors 0.8 and building access 0.4.
- **Random forest:** a separate historical FireCube hazard baseline, evaluated
  on later years. It is excluded from dashboard routing and guidance.

## Road and vehicle behavior

Drawing and navigation share the same curved, connected road geometry. Search
checks edge footprints against current hazards and closures on every request;
only static geometry is cached. Crew movement consumes road travel cost and
follows the intermediate road points. A closure causes a valid detour or a
Blocked state; disconnected segments are never joined as a shortcut.

Crews defend structures ahead of the fire, as real engine companies do, but
never drive into its path late. A cell the forecast marks as likely to burn
stays open to the crew only when the crew's road travel time, plus a two-step
safety margin, comes before the fire's mean modeled arrival there. Cells around
active flames are always closed. Before this rule, the most threatened asset
could never be reached because its own cell was in the forecast.

The default pace is 800 modeled feet per step, selectable as 400/800/1200.
The selected demo scale defaults to 100 feet per cell; route distances display
feet or miles. No mph, real ETA or physical time conversion is inferred. Smooth
animation follows the traversed bends. Playback controls, repeated redraws and
preview selection do not independently move or water the crew. Pausing holds
model state; changing a preview does not silently replace an active mission.

The fire approach search now performs one reachable-road Dijkstra search rather
than repeating it for each candidate. A local default-scenario measurement fell
from approximately 1.57 seconds to 0.004 seconds. This is a local timing sample,
not a general performance guarantee.

## Real dataset: FireCube

FireCube 1.0, by Ioannis Prapas, Spyros Kondylatos and Ioannis Papoutsis, is the
official source (DOI 10.5281/zenodo.6475592, CC BY 4.0). The approximately 6.2 MiB
NetCDF subset covers Attica/Evia summer observations from 2017-2021. Source byte
ranges, coordinates, units and the derived SHA-256 are recorded in the included
provenance file. The complete parent-file checksum was not recomputed.

Temperature, relative humidity, wind components, precipitation and NDVI from day
t score the final burned footprint of fires assigned a start date of t+1. This
is regional hazard, not tomorrow's fire-front location. Training uses 2017-2019,
validation 2020 and held-out testing 2021. Only training negatives are sampled;
validation and test retain observed prevalence. Source humidity units/ranges
are ambiguous and preserved, not silently converted.

Held-out test: 666,193 rows, 891 positives; average precision 0.001295 versus
reference prevalence 0.001337; ROC AUC 0.4734. Validation has only two positive
cells. The model did not beat the reference and is marked guidance_ready=false.
These measurements demonstrate a working data pipeline, not useful prediction.
See reports/firecube/summary.json and docs/firecube-provenance.md for detail.

## Containment experiment results

Original Stage 7 experiments use four synthetic environments, seeds 0/1/2 and
three strategies (none/random/GA): 36 trials, K=8, population=8, six generations.
These are separate from the editable coastal map and from FireCube evaluation.

| Environment | None | Random | GA |
| --- | ---: | ---: | ---: |
| Windy, burned fraction | 0.369 | 0.178 +/- 0.048 | 0.111 +/- 0.020 |
| Dense, burned fraction | 0.583 | 0.532 +/- 0.098 | 0.397 +/- 0.075 |
| Calm / wet | about 0.002 / 0.001 | similar | similar |

Values are means and sample standard deviations over three seeds. Windy trials
all extinguished with GA and random; mean containment steps were 21.7 and 28.3.
In dense trials only one of three extinguished for either strategy, so their
containment-step means are conditional. GA used five barriers on average in the
windy/dense cases versus eight for random. Small sample size and a bounded GA
budget limit conclusions. Source: reports/stage7_summary.csv and stage7_meta.json.

## Verification and reproducibility

December 2 checks: **180 unit tests passed** in 82.46 seconds. They include CA,
GA, scenario integrity, route costs, A*/Dijkstra agreement, connected shortcuts,
closures, speed, repeated redraw invariance, watering and batch-step consistency.
Type checking passed the six response/UI modules plus the portable launcher;
compileall passed. Browser acceptance results are recorded separately in the
submission validation record; test counts do not imply real-world validation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
```

Optional FireCube extraction/training requires requirements-firecube.txt. The
submission includes the small subset, provenance and measured results; it does
not require downloading the full FireCube file. See README.md for browser checks.

## Limitations and next steps

All roads, buildings, prices, hydrants and street-scale conditions are synthetic.
The CA has no validated spatial/time calibration, terrain slope defaults to flat,
and neither fire arrival nor route safety is validated. There is no live GIS,
weather, traffic, fleet, road capacity, tank/refill, pressure or hydraulic model.
Watering permanently raises modeled moisture and uses an unlimited abstract
supply; this simplifies suppression and must not be interpreted as real behavior.
The one-cell hazard buffer and hose radius are model rules, not safety standards.
Ocean cells are nonburnable in this demo; that does not establish a universal
real-world dispatch rule. GA optimizes modeled firebreaks, not guaranteed safe
containment. The current FireCube baseline is not reliable enough for guidance.

Future work requires broader data, corrected source-unit validation, stronger
held-out baselines, calibrated spread and suppression, real road data and expert
validation. FireGuard is suitable for demonstrating and comparing algorithms,
not for emergency decisions.

## References

- FireCube official dataset: https://doi.org/10.5281/zenodo.6475592
- FireCube research: https://doi.org/10.1029/2022GL099368
- Alexandridis et al. (2008), CA wildfire model: https://doi.org/10.1016/j.amc.2008.06.046
- Freire and DaCamara (2019): https://doi.org/10.5194/nhess-19-169-2019

NIROPS growth-curve PNGs and optional UCI weather hints were early qualitative
companions, not training labels or measured perimeter validation for this system.
