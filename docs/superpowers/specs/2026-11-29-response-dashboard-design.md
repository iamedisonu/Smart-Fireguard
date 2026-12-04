# FireGuard response dashboard

Superseded by the owner's one-dashboard direction in
`../plans/2026-11-29-unified-dashboard.md`. The separate simulation screen is retired.

Build a local, map-centered demonstration of the user's smart fire guider: show
future spread, homes and infrastructure with estimated dollar values, ranked
protection priorities, road access and ocean terrain. Retain the GA as the
firebreak optimizer and keep the existing simulation comparison available.

Use Streamlit and the existing Python simulation rather than introduce a second
web stack. A new browser frontend would offer more map interaction but require a
server/API and new dependencies; Pygame does not suit the requested dashboard.
The implementation choice is to extend the existing local browser interface.

The main map uses a coastal synthetic scenario. Ocean cells cannot burn. Roads
are an access overlay, not guaranteed firebreaks. Asset names, values, occupancy,
roads and crew staging are illustrative and visible as such. Model ticks are
never presented as real minutes. Forecasts come from independently seeded CA
rollouts from a copy of the current state. They must not advance the live fire.

Priority ordering combines future exposure, arrival urgency, occupants and
critical service importance; dollar value is a secondary factor. Already burning
or lost assets are separated from protectable assets. BFS finds the shortest
four-neighbor road path after blocking current fire, burned areas, a one-cell
buffer and forecast cells above the selected exposure threshold. No path means
unavailable, never a straight-line fallback. Ocean-facing priority is explained
from the scenario's nonburnable terrain, not a universal dispatch rule.

Use a slate and blue incident-map palette, amber assets, orange current fire,
translucent forecast cells and cyan access routes. Native accessible controls
surround an SVG map with a readable legend. Selected asset details explain the
ranking and route limits. Existing edits remain intact. Local only; no commits,
pushes, deployment or infrastructure access.
