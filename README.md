# FireGuard AI

AI-Based Wildfire Spread Prediction and Intelligent Containment Using Genetic Algorithms.

## How it works

Fire spreads cell by cell on a 2D map, shaped by things like fuel and wind. A genetic algorithm tries different firebreak layouts and keeps the ones that leave less burned area. In the Streamlit app you can run the same scenario with random barriers (Random) or the GA’s plan (Optimize) and compare them in the Why? panel.

The browser interface uses Streamlit; Pygame is optional legacy code. A separate scikit-learn baseline uses a provenance-checked subset of the official FireCube dataset to estimate regional wildfire hazard. Its historical evaluation is separate from the editable synthetic street simulation; see [dataset scope](docs/firecube-provenance.md).

The limited-sample FireCube baseline currently falls below its reference performance and is excluded from response guidance.


Up to three fire trucks respond from their stations along East access, each with its
own onboard water tank. Both modes respond to active fire near priority assets,
using exposure, people, critical services and asset value to choose where help is needed.
Random takes a randomly selected connected road route without minimizing distance.
Optimize uses A* for the shortest route on the same road network, plus GA firebreaks.
Buildings have stable numbered labels. Why? explains each assignment.
Historical FireCube evaluation is available through Data. `python -m fireguard.experiments.dispatch` measures AI dispatch against no
crew and writes `reports/dispatch_summary.csv`.
`python -m fireguard.experiments.strategy --seeds 10` compares Random and Optimize
over many fire seeds (about an hour) and writes `reports/strategy_summary.csv`.
Saved multi-seed results predate the current routing comparison. Rerun the
experiment before quoting current strategy performance.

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

Random and Optimize share the full road network and the same response objective.
Their routing differs through random road exploration versus A* shortest distance.
The dashboard uses three trucks at 400 modeled feet per update.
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
