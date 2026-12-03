"""A restrained schematic of model data, without decorative terrain claims."""
from __future__ import annotations

from html import escape
import math

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.response.roads import Point, route_length, distance_label
from fireguard.response.planning import Forecast, ResponseSession, route_hazards


def incident_svg(session: ResponseSession, prediction: Forecast, *, selected: str,
                 route: list[Point] | None, show_forecast: bool = True,
                 threshold: float = 0.5, editing: bool = False, destination: Point | None = None) -> str:
    sx, sy = 20, 16
    w, h = session.sim.width * sx, session.sim.height * sy
    grid = session.sim.grid

    def point(cell: Point) -> tuple[float, float]:
        return ((cell[0] + .5) * sx, (cell[1] + .5) * sy)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" data-revision="{session.revision}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="border-radius:8px;font-family:Arial,sans-serif" role="img" aria-label="Synthetic fire model map"><rect width="{w}" height="{h}" fill="#edf1e8"/><rect width="{5*sx}" height="{h}" fill="#d9eaf0"/><path d="M{5*sx} 0V{h}" stroke="#a9c6ce" fill="none"/><text x="45" y="{h/2}" transform="rotate(-90 45 {h/2})" fill="#718e99" font-size="14">Ocean</text>']
    paths: dict[str, list[str]] = {}
    colors = {CellState.EMPTY: '#f7f8f4', CellState.BURNED: '#9a9890',
              CellState.BURNING: '#e76e46', CellState.BARRIER: '#218b98'}
    for state, color in colors.items():
        cells = np.argwhere(grid == state)
        d = ''.join(f'M{x*sx} {y*sy}h{sx}v{sy}h{-sx}z' for y,x in cells if x >= 5)
        if d:
            parts.append(f'<path d="{d}" fill="{color}"/>')
    if show_forecast:
        for y,x in np.argwhere((prediction.probability > 0) & (grid == CellState.FUEL)):
            opacity = f'{.12 + .36*float(prediction.probability[y,x]):.2f}'
            paths.setdefault(opacity, []).append(f'M{x*sx} {y*sy}h{sx}v{sy}h{-sx}z')
        for opacity, patches in paths.items():
            parts.append(f'<path d="{"".join(patches)}" fill="#e7af53" opacity="{opacity}"/>')
    # Watered layer above forecast so hose work stays visible on the map.
    if session.watered_cells:
        wet = ''.join(f'M{x*sx} {y*sy}h{sx}v{sy}h{-sx}z'
                      for x, y in session.watered_cells if x >= 5)
        if wet:
            parts.append(
                f'<path d="{wet}" fill="#2f9ac0" fill-opacity=".72" stroke="#145f78" '
                f'stroke-width="0.8"><title>Crew-watered cells</title></path>'
            )
    for road in session.mapped_roads():
        coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in road.points)
        closed = road.name in session.closures
        dash = 'stroke-dasharray="7 5"' if closed else ''
        color = '#c9604c' if closed else '#a5b2af'
        parts.append(f'<polyline data-road="{escape(road.name)}" points="{coords}" fill="none" stroke="#ffffff" stroke-width="5" stroke-linejoin="round"/><polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{3 if closed else 2}" stroke-linejoin="round" {dash}><title>{escape(road.name)}{" · closed" if closed else ""}</title></polyline>')
    hazards = route_hazards(session.sim,prediction,threshold=threshold)
    for hydrant in session.hydrants:
        x,y = point(hydrant.cell)
        blocked = hydrant.cell in hazards
        color = '#bd5c42' if blocked else '#357a9b'
        parts.append(f'<g data-hydrant="{hydrant.id}" role="button" tabindex="0" aria-label="{hydrant.id} demo hydrant" style="cursor:pointer"><title>{hydrant.id} · demo hydrant · supply unverified</title><circle cx="{x}" cy="{y}" r="11" fill="#ffffff" stroke="{color}" stroke-width="1.5"/><path d="M{x-6} {y}h12M{x} {y-6}v12" stroke="{color}" stroke-width="3"/><text x="{x+14}" y="{y+4}" fill="{color}" font-size="10">{hydrant.id}</text></g>')
    if route:
        coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in route)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="#ffffff" stroke-width="7" stroke-linejoin="round"/><polyline points="{coords}" fill="none" stroke="#167b98" stroke-width="4" stroke-linejoin="round"/>')
        mx,my = point(route[len(route)//2])
        label = distance_label(route_length(route)*session.feet_per_cell)
        parts.append(f'<g data-route-distance="true"><rect x="{mx-43}" y="{my-27}" width="86" height="23" rx="5" fill="#ffffff" stroke="#167b98"/><text x="{mx}" y="{my-11}" text-anchor="middle" fill="#176b80" font-size="12" font-weight="700">{label}</text></g>')
    if session.crew_path and session.crew_target is not None:
        coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in session.crew_path)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="#ffffff" stroke-width="7"/><polyline points="{coords}" fill="none" stroke="#6553a1" stroke-width="4" stroke-dasharray="8 5"><title>Simulated crew route</title></polyline>')
    burning = np.argwhere(grid == CellState.BURNING)
    if len(burning):
        by,bx = burning[0]
        x,y = point((int(bx),int(by)))
        parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#fff0c6"/><text x="{x-6}" y="{max(45,y-17)}" fill="#b64b31" font-size="14" font-weight="700">Fire</text>')
    for asset in session.assets:
        x,y = point(asset.cell)
        state = grid[asset.cell[1],asset.cell[0]]
        status = 'Burning' if state == CellState.BURNING else 'Burned' if state == CellState.BURNED else ''
        active = asset.id == selected
        color = '#d96b46' if status == 'Burning' else '#8b8982' if status else '#176b80'
        if active:
            parts.append(f'<circle cx="{x}" cy="{y}" r="20" fill="#ffffff" fill-opacity=".8" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<g data-asset="{asset.id}" data-x="{asset.cell[0]}" data-y="{asset.cell[1]}" role="button" tabindex="0" aria-label="{escape(asset.name)}" style="cursor:{"grab" if editing else "pointer"};touch-action:none"><title>{escape(asset.name)}{" · drag to relocate" if editing else ""}</title>')
        shape = (f'<path d="M{x-10} {y-1}L{x} {y-10}L{x+10} {y-1}V{y+9}H{x-10}Z"' if 'homes' in asset.kind else
                 f'<rect x="{x-10}" y="{y-10}" width="20" height="20" rx="3"')
        parts.append(f'{shape} fill="{color if active or status else "#ffffff"}" stroke="{color}" stroke-width="1.5"/><text x="{x}" y="{y+4}" text-anchor="middle" fill="{"#ffffff" if active or status else color}" font-size="11" font-weight="700">{asset.id}</text>')
        name = escape(asset.name + (f' · {status}' if status else ''))
        parts.append(f'<text x="{x}" y="{y+32}" text-anchor="middle" fill="{color if active or status else "#526565"}" font-size="{14 if active else 12}" font-weight="{700 if active else 400}">{name}</text>')
        parts.append('</g>')
    x,y = point(session.staging)
    parts.append(f'<circle cx="{x}" cy="{y}" r="8" fill="#167b98" stroke="#ffffff" stroke-width="2"/><text x="{x-14}" y="{y+30}" text-anchor="end" fill="#526565" font-size="12">Crew start</text>')
    if destination is not None:
        ex,ey = point(destination)
        parts.append(f'<g data-destination="true"><circle cx="{ex}" cy="{ey}" r="13" fill="#ffffff" stroke="#167b98" stroke-width="2"/><path d="M{ex-5} {ey-5}l10 10m0-10l-10 10" stroke="#167b98" stroke-width="2"/><text x="{ex}" y="{ey+27}" text-anchor="middle" fill="#176b80" font-size="12">Crew end</text></g>')
    cx,cy = point(session.crew_position)
    if session.crew_status == 'Blocked':
        color = '#bd5c42'
    elif session.crew_status in ('Watering', 'Watered'):
        color = '#2f7f9c'
    else:
        color = '#6553a1'
    hose = ''
    if session.crew_status == 'Watering':
        reach = (session.water_radius + 0.5) * sx
        hose = (
            f'<circle cx="{cx}" cy="{cy}" r="{reach}" fill="#5ec4e6" fill-opacity=".18" '
            f'stroke="#1f7a96" stroke-width="2" stroke-dasharray="4 3"/>'
            f'<path d="M{cx+10} {cy} Q{cx+28} {cy-14} {cx+36} {cy-4} '
            f'Q{cx+28} {cy+10} {cx+10} {cy}" fill="#6eb8d4" fill-opacity=".7"/>'
            f'<rect x="{cx+18}" y="{cy-36}" width="92" height="22" rx="5" fill="#ffffff" stroke="#1f7a96"/>'
            f'<text x="{cx+64}" y="{cy-21}" text-anchor="middle" fill="#145f78" '
            f'font-size="12" font-weight="700">Watering</text>'
        )
    parts.append(
        f'<g data-crew="true" data-status="{escape(session.crew_status)}" data-cx="{cx}" data-cy="{cy}">'
        f'<title>Simulated crew · {escape(session.crew_status)}'
        f'{f" · {len(session.watered_cells)} cells watered" if session.watered_cells else ""}'
        f'</title><circle cx="{cx}" cy="{cy}" r="17" fill="#ffffff" fill-opacity=".8"/>'
        f'{hose}'
        f'<g data-truck-body="true"><rect x="{cx-12}" y="{cy-7}" width="24" height="14" rx="3" fill="{color}"/>'
        f'<rect x="{cx+3}" y="{cy-5}" width="6" height="6" fill="#ffffff"/>'
        f'<circle cx="{cx-6}" cy="{cy+8}" r="3" fill="#34434b"/>'
        f'<circle cx="{cx+7}" cy="{cy+8}" r="3" fill="#34434b"/></g></g>'
    )
    for crew in session.crews[1:]:
        # Extra trucks: route, station and body; truck 1 above keeps the animation hooks.
        if crew.path and len(crew.path) > 1:
            coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in crew.path)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="#6553a1" stroke-width="3" stroke-dasharray="4 5" stroke-opacity=".7"/>')
        sx2,sy2 = point(crew.station)
        parts.append(f'<circle cx="{sx2}" cy="{sy2}" r="6" fill="#167b98" stroke="#ffffff" stroke-width="2"/>')
        tx,ty = point(crew.position)
        tint = '#bd5c42' if crew.status in ('Blocked','Out of water') else '#2f7f9c' if crew.status.startswith('Water') else '#6553a1'
        spray = (f'<circle cx="{tx}" cy="{ty}" r="{(session.water_radius+.5)*sx}" fill="#5ec4e6" fill-opacity=".18" stroke="#1f7a96" stroke-dasharray="4 3"/>'
                 if crew.status == 'Watering' else '')
        parts.append(f'<g data-truck="{escape(crew.id)}" data-status="{escape(crew.status)}"><title>{escape(crew.id)} · {escape(crew.status)} · water {crew.water}/{session.tank_capacity}</title>{spray}'
                     f'<rect x="{tx-11}" y="{ty-6}" width="22" height="13" rx="3" fill="{tint}" stroke="#ffffff" stroke-width="1.5"/>'
                     f'<text x="{tx}" y="{ty+4}" text-anchor="middle" fill="#ffffff" font-size="10" font-weight="700">{crew.id[-1]}</text></g>')
    parts.append(f'<path d="M130 {h-37}v7h100v-7" fill="none" stroke="#637c83" stroke-width="2"/><text x="130" y="{h-12}" fill="#637c83" font-size="11">{distance_label(5*session.feet_per_cell)} · demo scale</text>')
    parts.append(
        '<rect x="124" y="12" width="520" height="28" rx="5" fill="#ffffff" fill-opacity=".88"/>'
        '<circle cx="140" cy="26" r="4" fill="#e76e46"/><text x="150" y="30" fill="#526565" font-size="12">Fire</text>'
        '<circle cx="199" cy="26" r="4" fill="#e7af53"/><text x="209" y="30" fill="#526565" font-size="12">Model spread</text>'
        '<path d="M310 26h17" stroke="#167b98" stroke-width="3"/><text x="333" y="30" fill="#526565" font-size="12">Route</text>'
        '<path d="M390 26h14" stroke="#6553a1" stroke-width="4"/><text x="410" y="30" fill="#526565" font-size="12">Crew</text>'
        '<rect x="458" y="22" width="10" height="10" fill="#4f9fbf" fill-opacity=".7"/>'
        '<text x="472" y="30" fill="#526565" font-size="12">Watered</text>'
        '<text x="540" y="30" fill="#357a9b" font-size="14">✚</text>'
        '<text x="556" y="30" fill="#526565" font-size="12">Hydrant</text>'
    )
    angle = math.radians(session.sim.params.wind_direction_deg)
    cx,cy = w-94,54
    if session.sim.params.wind_speed:
        dx,dy = math.cos(angle)*22,math.sin(angle)*22
        parts.append(f'<path d="M{cx-dx} {cy-dy}L{cx+dx} {cy+dy}M{cx+dx-10*math.cos(angle-.5)} {cy+dy-10*math.sin(angle-.5)}L{cx+dx} {cy+dy}L{cx+dx-10*math.cos(angle+.5)} {cy+dy-10*math.sin(angle+.5)}" stroke="#637c83" stroke-width="2" fill="none"/><text x="{cx}" y="90" text-anchor="middle" fill="#637c83" font-size="12">Wind toward</text>')
    else:
        parts.append(f'<text x="{cx}" y="65" text-anchor="middle" fill="#637c83" font-size="12">Calm</text>')
    parts.append(f'<path d="M{w-25} 44V20L{w-29} 28M{w-25} 20L{w-21} 28" stroke="#637c83" fill="none"/><text x="{w-25}" y="14" text-anchor="middle" fill="#637c83" font-size="11">N</text></svg>')
    return ''.join(parts)
