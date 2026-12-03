# FireGuard AI

AI-Based Wildfire Spread Prediction and Intelligent Containment Using Genetic Algorithms.

## How it works

Fire spreads cell by cell on a 2D map, shaped by things like fuel and wind. A genetic algorithm tries different firebreak layouts and keeps the ones that leave less burned area. In the Streamlit app you can run the same scenario with no barriers, random barriers, or the GA’s plan and compare them side by side.

The browser interface uses Streamlit; Pygame is optional legacy code. A separate scikit-learn baseline uses a provenance-checked subset of the official FireCube dataset to estimate regional wildfire hazard. Its historical evaluation is separate from the editable synthetic street simulation; see [dataset scope](docs/firecube-provenance.md).

The limited-sample FireCube baseline currently falls below its reference performance and is excluded from response guidance.


Up to three fire trucks respond, each from its own station, with a water tank
they refill at hydrants. With **AI dispatch** on the closest truck attacks the
fire while it is small, the others defend buildings, and each truck picks its own
jobs: refill at the hydrant cheapest to reach and on the way
onward, defend the reachable threatened building with the best value for the
time, or attack the head of the fire, where it spreads fastest. A **Why?**
panel explains every crew choice and every firebreak cell (None, Random or GA).
Settings can load a real FireCube weather day (measured wind, humidity, rain,
heat). `python -m fireguard.experiments.dispatch` measures AI dispatch against no
crew and writes `reports/dispatch_summary.csv`.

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

The truck defaults to 800 modeled feet per step. Settings offer A* or Dijkstra,
shortest-distance or fastest modeled travel cost, and three vehicle paces.
Shortcuts follow connected road geometry and current closures. Distances use
feet/miles at the selected demo scale; steps are not real minutes or mph.

## Verification

```bash
python -m pytest -q
python -m compileall -q src run.py
# Browser checks require the free Playwright package and Chromium:
python tests/browser_response.py
python tests/browser_motion.py
python tests/browser_firecube.py
```

The browser scripts use `FIREGUARD_URL` when set, otherwise port 8765.
The FireCube result view requires the locally generated `reports/firecube/`
artifacts. A source-only clone reports missing results instead of fabricating them.

See [final report](docs/stage8-report.md) for measured results and limitations.
