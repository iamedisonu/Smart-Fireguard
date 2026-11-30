# FireGuard AI

AI-Based Wildfire Spread Prediction and Intelligent Containment Using Genetic Algorithms.

## How it works

Fire spreads cell by cell on a 2D map, shaped by things like fuel and wind. A genetic algorithm tries different firebreak layouts and keeps the ones that leave less burned area. In the Streamlit app you can run the same scenario with no barriers, random barriers, or the GA’s plan and compare them side by side.

The browser interface uses Streamlit; Pygame is optional legacy code. A separate scikit-learn baseline uses a provenance-checked subset of the official FireCube dataset to estimate regional wildfire hazard. Its historical evaluation is separate from the editable synthetic street simulation; see [dataset scope](docs/firecube-provenance.md).

The limited-sample FireCube baseline currently falls below its reference performance and is excluded from response guidance.
