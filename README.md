# FireGuard AI

AI-Based Wildfire Spread Prediction and Intelligent Containment Using Genetic Algorithms.

## How it works

Fire spreads cell by cell on a 2D map, shaped by things like fuel and wind. A genetic algorithm tries different firebreak layouts and keeps the ones that leave less burned area. In the Streamlit app you can run the same scenario with random barriers (Random) or the GA’s plan (Optimize) and compare them in the Why? panel.

The browser interface uses Streamlit; Pygame is optional legacy code. A separate scikit-learn baseline uses a provenance-checked subset of the official FireCube dataset to estimate regional wildfire hazard. Its historical evaluation is separate from the editable synthetic street simulation; see [dataset scope](docs/firecube-provenance.md).

The limited-sample FireCube baseline currently falls below its reference performance and is excluded from response guidance.


Up to three fire trucks respond from their stations along East access, each with its
own onboard water tank (no hydrants). **Random** gives trucks random jobs and
random firebreaks; **Optimize** uses priority dispatch and GA firebreaks: the
closest truck attacks the fire while it is small, the others defend the reachable
threatened building with the best value for the time, or attack the head of the
fire, where it spreads fastest. A **Why?** panel explains every crew choice and
every firebreak cell.
Settings can load a real FireCube weather day (measured wind, humidity, rain,
heat). `python -m fireguard.experiments.dispatch` measures AI dispatch against no
crew and writes `reports/dispatch_summary.csv`.

Play starts the automatic fleet response: trucks choose jobs, fight fire, protect
threatened buildings, and use their onboard water. Pause stops the whole response. The crew start moves the whole fleet; destinations are
chosen automatically.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Open http://127.0.0.1:8765. Python 3.10 or newer is required. The app uses one
browser dashboard; Pygame is not required. To run the optional FireCube pipeline,
install `requirements-firecube.txt` as well; see [provenance](docs/firecube-provenance.md).

Trucks drive the quickest-arrival road route found by A* (it returns the same
routes as Dijkstra about twice as fast on this map). Settings only change the
conditions: weather, fleet size, vehicle pace (default 1,200 modeled feet per
step), closures, map scale and forecast display.
Shortcuts follow connected road geometry and current closures. Distances use
feet/miles at the selected demo scale; steps are not real minutes or mph.

## Verification

```bash
python -m pytest -q
python -m compileall -q src run.py
# Browser checks require the free Playwright package and Chromium:
python tests/browser_response.py
python tests/browser_auto_response.py
python tests/browser_water_sync.py
python tests/browser_priority.py
python tests/browser_motion.py
python tests/browser_firecube.py
```

The browser scripts use `FIREGUARD_URL` when set, otherwise port 8765.
The FireCube result view requires the locally generated `reports/firecube/`
artifacts. A source-only clone reports missing results instead of fabricating them.

See [final report](docs/stage8-report.md) for measured results and limitations.
