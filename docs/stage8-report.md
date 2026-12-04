# FireGuard AI - Final Project Report

**AI-Based Wildfire Spread Prediction and Intelligent Containment**  
**Student:** Edison | **Updated:** December 3, 2026  
**Primary course algorithm:** Genetic Algorithm - Local Search and Optimization

## Purpose and implementation

FireGuard is a local educational simulation for exploring how fire, infrastructure,
containment and crew routing interact. One Streamlit dashboard replaces the old
Pygame interface. It displays synthetic buildings and values, roads,
wind, fire, forecast reach and the crew's actual route. Users can pick weather,
close roads, play the simulation, and switch between Random and Optimize. No operational accuracy is claimed.

The system uses Python, NumPy, Pandas, scikit-learn and Streamlit. The optional
legacy Pygame renderer is not needed to launch the application.

## Algorithms and their roles

- **Cellular Automata (CA):** synchronous eight-neighbor spread, shaped by fuel,
  moisture and wind. States are empty, fuel, burning, burned and barrier. Six
  independently seeded continuations show how often each cell is reached within
  a fixed 16-step horizon. These frequencies are not calibrated probabilities.
- **Genetic Algorithm (GA):** searches a bounded set of firebreak cells using
  tournament selection, crossover, mutation, repair and elitism. Fitness runs the
  CA and penalizes burned fuel, optional priority-cell hits and budget overruns.
  The GA remains the primary containment optimizer; it does not optimize a real
  fleet schedule. Dashboard defaults use K=12, population=6 and four generations (18 CA steps per evaluation).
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

## AI crew dispatch, water and real weather

Up to **three trucks** respond (Settings → Fire trucks; the dashboard starts with
three). Each truck starts at its own station along East access. Each carries a 64-unit tank. Each watering pulse uses one unit; an empty
tank puts nothing out. There are no hydrants. A pulse only changes burning cells within hose reach. An early arrival at an unburned building leaves the ground and tank unchanged.

**Play** enables AI dispatch and starts the fleet automatically; no separate
Fight fire or AI dispatch click is required. Pause stops the response, and Play
resumes it. After Reset, Play assigns fresh missions. The selected firebreak
layout stays in place.

With **AI dispatch** on, every truck plans its own job from one shared forecast:

- **Defend:** otherwise defend the reachable threatened building with the highest
  `value score / (1 + ETA / horizon)`: valuable, threatened and close first.
- **Initial attack:** with two or more trucks, the truck closest to the fire goes
  straight to it while it is small, unless another truck is already on it.
- **Attack:** otherwise attack the fire's head (the burning cell furthest
  downwind, where it spreads fastest) from the road point cheapest to reach, or
  the flames heading for the most valuable building.

The trucks coordinate: no two defend the same building, and trucks on the fire
work different stretches of it (positions closer than one hose width apart
are penalized). The hose reaches 3 cells (300 modeled feet) from the road, a
hose lay plus stream. A truck only sprays when flames are within reach of its
hose, so water is not wasted. Burned ground has no fuel left, so trucks may
drive across it (as real crews use "the black"); only active flames and the
cells next to them are closed.

Routes keep the two-step safety rule above. A truck replans when idle, low on
water, or when its target starts burning. Every choice is logged in plain words
("Step 12: Defending Ridge school: value 2.1, fire in about 6 steps, crew
arrives in 3") and shown in the dashboard's **Why?** panel, next to a table
explaining each firebreak cell (downwind, flank or upwind of the fire, distance
to the nearest building) and the GA's fitness by generation. The same panel
explains the None and Random layouts, so the control groups can be compared.

**Real weather.** `firecube_weather.py` averages each FireCube day over the
Attica/Evia window (308 days) into a small JSON file. A day sets the CA's wind
speed and direction from the measured 10 m u/v wind (m/s, as the Alexandridis
wind term expects), fuel moisture from humidity and rain, and base spread
probability from temperature. The moisture and temperature mappings are stated
assumptions, not calibrations. The town map stays synthetic; only the weather is
real. Days are listed largest real fire first (2021-08-02, Varympompi).

**Current presentation runs.** With the shared station, 64-unit tanks and the same initial seed, the Wind toward homes scenario ended with 6 of 6 assets burning or burned with no crew, 5 with one truck and 3 with three trucks. Using the FireCube weather from August 2, 2021 produced the same three counts. Each run used the synthetic town and stopped when the fire and fleet finished, with an 80-update cap. These are counts at the end of each simulation. They do not measure historical property damage.

**Historical comparison: 16-unit tanks, separate starting stations, and 0.75 outer-soak moisture.** These measurements used preventive soaking and separate stations. The current model only wets actively burning cells.

**Measured effect** (`python -m fireguard.experiments.dispatch`, 80 steps, same
fire seed in every run; buildings lost (value) · share of fuel burned;
reports/dispatch_summary.csv):

| Conditions | No crew | 1 AI truck | 3 AI trucks |
| --- | ---: | ---: | ---: |
| Wind toward homes | 6 ($44.7M) · 98% | 2 ($9.0M) · 70% | 0 ($0.0M) · 33% |
| Calm conditions | 5 ($39.9M) · 85% | 0 ($0.0M) · 24% | 0 ($0.0M) · 4% |
| Dense dry fuel | 6 ($44.7M) · 99% | 2 ($9.0M) · 71% | 0 ($0.0M) · 23% |
| Wind toward ocean | 6 ($44.7M) · 91% | 0 ($0.0M) · 25% | 0 ($0.0M) · 3% |
| FireCube 2021-08-02 | 6 ($44.7M) · 100% | 2 ($9.0M) · 72% | 0 ($0.0M) · 23% |
| FireCube 2021-08-15 | 5 ($40.5M) · 98% | 1 ($4.2M) · 40% | 0 ($0.0M) · 14% |
| FireCube 2017-08-12 | 6 ($44.7M) · 98% | 1 ($4.2M) · 66% | 0 ($0.0M) · 25% |
| FireCube 2019-07-03 | 6 ($44.7M) · 97% | 1 ($4.2M) · 57% | 0 ($0.0M) · 18% |
| FireCube 2018-07-22 | 6 ($44.7M) · 99% | 1 ($4.2M) · 54% | 0 ($0.0M) · 27% |

One seed per condition on one synthetic town; these show the planner works as
designed, not real-world effectiveness. Over three fire seeds per condition (21
runs), three trucks lost 1 building in total and burned 19% of fuel on average;
with a 200 ft hose the same runs burned 47%, so hose reach was kept at 300 ft.
Holding trucks back to defend buildings only at the last moment burned slightly
less forest (18%) but lost 21 buildings, so it was rejected.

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

December 3 checks: **211 unit tests passed** in 163.79 seconds. They include CA,
GA, scenario integrity, route costs, A*/Dijkstra agreement, connected shortcuts,
closures, speed, repeated redraw invariance, watering, water use,
AI dispatch, three-truck coordination, real-weather mapping
and plan explanations. All five browser scripts (response, motion, priority,
auto response, water sync) passed against a fresh local server. compileall
passed; mypy was not installed in this environment, so type checking was not
rerun. Browser acceptance results are recorded separately in the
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
traffic, fleet, road capacity, pressure or hydraulic model; the FireCube weather
is a daily regional mean, not live street-level weather. The tank and refill are
abstract units. Watering permanently raises modeled moisture; this simplifies
suppression and must not be interpreted as real behavior.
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
