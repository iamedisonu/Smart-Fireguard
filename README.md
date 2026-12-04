# Smart Fireguard

I built Smart Fireguard to explore how three firefighter vehicles can reach active fires and protect homes and infrastructure in a simulated town.

## How it works

- **Fire spread:** Cellular Automata update a grid using wind, fuel moisture, and a base spread chance. Several simulated continuations show where fire may spread next.
- **Asset protection:** Both modes consider fire exposure, urgency, people, critical services, and asset value when choosing where to help.
- **Random:** Vehicles follow randomly chosen connected road paths toward active fire, without a shortest-path algorithm.
- **Optimize:** Vehicles use A* to find the shortest available road route to their selected target. A shorter trip does not guarantee the lowest damage across an entire changing fire.

Play runs dispatch, driving, and firefighting automatically. You can change the wind and fire conditions, place the ignition point, and place each truck's starting location separately. Distances use feet and miles.

Buildings show flames while burning, charred walls after rescue, and rubble after destruction. The dashboard shows total asset value, destroyed value, estimated repairs, and estimated total loss. Damage stays recorded after a fire is extinguished.

## What I used and why

I used the **A* search algorithm** in Optimize mode to find the shortest available road route to each selected fire target. I chose A* because it uses a distance estimate to guide the search toward the target. Random mode provides a comparison by choosing connected routes without a shortest-path algorithm.

| Tool | Purpose |
|---|---|
| Python | Simulation, routing, and response logic in one codebase. |
| NumPy | Efficient grid updates and numerical calculations. |
| Pandas | Preparing and analyzing environmental data. |
| Streamlit | A single-page browser interface with interactive controls. Pygame is optional legacy code. |
| Scikit-learn | A separate Random Forest experiment using historical FireCube observations. |

A Genetic Algorithm remains available in the offline firebreak experiments. Firebreaks are turned off in the dashboard so the two modes compare vehicle routing.

## Data and estimates

The optional ML pipeline uses a provenance-checked subset of **FireCube 1.0**, a historical dataset from Greece. Its limited baseline performed below the reference and is **not used for dispatch guidance**. See [dataset details](docs/firecube-provenance.md).

The street map, asset values, and vehicle behavior are synthetic. Repair estimates use the fraction of the modeled burn cycle reached before suppression, rounded to $1,000. Total estimated loss adds destroyed value and repairs once. These are demo estimates, not real repair quotes; model updates are not real minutes.

## Run locally

Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Open http://127.0.0.1:8765. The optional FireCube pipeline also needs `requirements-firecube.txt`.

## Check the project

```bash
python -m pytest -q
python -m compileall -q src run.py
# Browser checks need Playwright and Chromium, with the app running:
python tests/browser_fire_controls.py
python tests/browser_containment.py
python tests/browser_asset_damage.py
```

Browser checks accept `FIREGUARD_URL` to use another local address. Older browser scripts target the retired Data dialog. Generated datasets, reports, and local environment files stay out of Git.
