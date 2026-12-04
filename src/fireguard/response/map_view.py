"""A restrained schematic of model data, without decorative terrain claims."""
from __future__ import annotations

from html import escape
import math

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.response.roads import Point, route_length, distance_label, random_route_candidates
from fireguard.response.planning import Forecast, ResponseSession, rank_assets, route_hazards


def incident_svg(session: ResponseSession, prediction: Forecast, *, selected: str,
                 route: list[Point] | None, show_forecast: bool = True,
                 threshold: float = 0.5, editing: bool = False) -> str:
    sx, sy = 20, 16
    w, h = session.sim.width * sx, session.sim.height * sy
    grid = session.sim.grid

    def point(cell: Point) -> tuple[float, float]:
        return ((cell[0] + .5) * sx, (cell[1] + .5) * sy)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" data-revision="{session.revision}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="border-radius:8px;font-family:Arial,sans-serif" role="img" aria-label="Synthetic fire model map"><defs><pattern id="fb-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="{"#0d9488" if session.strategy == "ga" else "#475569"}" fill-opacity=".35"/><line x1="0" y1="0" x2="0" y2="6" stroke="{"#2dd4bf" if session.strategy == "ga" else "#94a3b8"}" stroke-width="2.2"/></pattern></defs><rect width="{w}" height="{h}" fill="#14181f"/>']
    paths: dict[str, list[str]] = {}
    colors = {CellState.BURNED: '#2a2f38',
              CellState.BURNING: '#ff5a36',
              CellState.BARRIER: 'url(#fb-hatch)'}
    for state, color in colors.items():
        cells = np.argwhere(grid == state)
        d = ''.join(f'M{x*sx} {y*sy}h{sx}v{sy}h{-sx}z' for y,x in cells)
        if d:
            if state == CellState.BARRIER:
                stroke = '#2dd4bf' if session.strategy == 'ga' else '#64748b'
                parts.append(f'<path d="{d}" fill="url(#fb-hatch)" stroke="{stroke}" stroke-width="1.2"><title>Firebreak barrier (blocks fire spread)</title></path>')
            else:
                parts.append(f'<path d="{d}" fill="{color}"/>')
    if show_forecast:
        for y,x in np.argwhere((prediction.probability > 0) & (grid == CellState.FUEL)):
            opacity = f'{.12 + .36*float(prediction.probability[y,x]):.2f}'
            paths.setdefault(opacity, []).append(f'M{x*sx} {y*sy}h{sx}v{sy}h{-sx}z')
        for opacity, patches in paths.items():
            parts.append(f'<path d="{"".join(patches)}" fill="#e7af53" opacity="{opacity}"/>')
    # Past wet ground is a static stain, separate from a truck's active stream.
    arrivals = {crew.id: crew.fresh_wet_cells for crew in session.crews
                if crew.spray_tick == session.motion_tick and crew.spray_origin == crew.position
                and len(crew.travelled)>1}
    recent = set().union(*arrivals.values()) if arrivals else set()
    for owner,wet_cells in [('history',session.watered_cells-recent),*arrivals.items()]:
        wet = ''.join(f'M{x*sx} {y*sy}h{sx}v{sy}h{-sx}z' for x,y in sorted(wet_cells))
        if wet:
            marker = 'data-wet-history="true"' if owner=='history' else f'data-wet-arrival="{escape(owner)}"'
            if owner != 'history':
                parts.append(f'<path data-fire-before-arrival="{escape(owner)}" d="{wet}" fill="#e76e46" visibility="hidden"/>')
            parts.append(f'<path {marker} d="{wet}" fill="#2f9ac0" fill-opacity=".20">'
                         '<title>Crew-watered cells · previously wetted ground</title></path>')
    for road in session.mapped_roads():
        coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in road.points)
        closed = road.name in session.closures
        dash = 'stroke-dasharray="7 5"' if closed else ''
        color = '#ef4444' if closed else '#636e7e'
        parts.append(f'<polyline data-road="{escape(road.name)}" points="{coords}" fill="none" stroke="#1e232d" stroke-width="5.5" stroke-linejoin="round" stroke-linecap="round"/><polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" {dash}><title>{escape(road.name)}{" · closed" if closed else ""}</title></polyline>')
    if route and not session.auto_dispatch:
        coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in route)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="#14181f" stroke-width="8" stroke-linejoin="round" stroke-linecap="round"/><polyline points="{coords}" fill="none" stroke="#e04f4f" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>')
        mx,my = point(route[len(route)//2])
        label = distance_label(route_length(route)*session.feet_per_cell)
        parts.append(f'<g data-route-distance="true"><rect x="{mx-43}" y="{my-27}" width="86" height="23" rx="5" fill="#1c212b" stroke="#e04f4f"/><text x="{mx}" y="{my-11}" text-anchor="middle" fill="#fca5a5" font-size="12" font-weight="700">{label}</text></g>')
    random_mode = session.auto_dispatch and session.route_algorithm == 'random'
    if random_mode:
        blocked = route_hazards(session.sim, prediction, threshold=threshold, tight=True)
        blocked.update(tuple(c) for c in session.scenario['nonburnable_cells'])
        roads = session.navigation_roads()
        for route_index, crew in enumerate(session.crews):
            if crew.path and crew.target is not None and len(crew.path) > 1:
                route_color = ('#38bdf8', '#facc15', '#f472b6')[route_index % 3]
                chosen = tuple(crew.path)
                for alt in random_route_candidates(roads, crew.position, crew.target, blocked, session.closures, count=4):
                    if tuple(alt) == chosen:
                        continue
                    alt_coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in alt)
                    parts.append(
                        f'<polyline data-random-possibility="{escape(crew.id)}" points="{alt_coords}" fill="none" '
                        f'stroke="{route_color}" stroke-width="2.5" stroke-opacity="0.55" '
                        f'stroke-dasharray="4 6" stroke-linejoin="round" stroke-linecap="round">'
                        f'<title>{escape(crew.id)} random route possibility</title></polyline>'
                    )
    for route_index,crew in enumerate(session.crews):
        if crew.path and crew.target is not None:
            coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in crew.path)
            route_color = ('#38bdf8','#facc15','#f472b6')[route_index % 3]
            halo_w = '10.5' if random_mode else '9'
            line_w = '7' if random_mode else '5.5'
            parts.append(f'<polyline points="{coords}" fill="none" stroke="#0b0f17" stroke-width="{halo_w}" stroke-linejoin="round" stroke-linecap="round"/>')
            parts.append(f'<polyline data-crew-route="{escape(crew.id)}" points="{coords}" fill="none" '
                         f'stroke="{route_color}" stroke-width="{line_w}" stroke-opacity="0.98" stroke-linejoin="round" stroke-linecap="round">'
                         f'<title>{escape(crew.id)} route</title></polyline>')
            tx, ty = point(crew.target)
            parts.append(f'<circle cx="{tx}" cy="{ty}" r="7" fill="#0b0f17" stroke="{route_color}" stroke-width="2.5"/>'
                         f'<text x="{tx}" y="{ty+3.5}" text-anchor="middle" fill="{route_color}" font-size="9" font-weight="700">{route_index+1}</text>')
    assignments = {crew.id:crew.destination for crew in session.crews}
    for split in session.split_plan():
        jx,jy = point(split.point)
        mx,my = min(jx+18,w-12),max(jy-18,48)
        details = ' | '.join(', '.join(f'{name} → {assignments[name]}' for name in group) for group in split.groups)
        search = 'A*' if session.route_algorithm=='astar' else 'Random'
        parts.append(f'<g data-route-split="true" data-x="{split.point[0]}" data-y="{split.point[1]}">'
                     f'<title>{search} route split · {escape(details)}</title>'
                     f'<path d="M{jx} {jy}L{mx} {my}" stroke="#94a3b8" stroke-width="1.5"/>'
                     f'<circle cx="{mx}" cy="{my}" r="8" fill="#1c212b" stroke="#94a3b8" stroke-width="2"/>'
                     f'<path d="M{mx} {my+4}v-4m0 0l-4-4m4 4l4-4" stroke="#94a3b8" stroke-width="1.5" fill="none"/></g>')
    burning = np.argwhere(grid == CellState.BURNING)
    if len(burning):
        by,bx = burning[0]
        x,y = point((int(bx),int(by)))
        parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#fff0c6"/><text x="{x-6}" y="{max(45,y-17)}" fill="#fb923c" font-size="14" font-weight="700">Fire</text>')
    ranked_all = rank_assets(session.assets, session.sim, prediction)
    ranks = {r.asset.id: i + 1 for i, r in enumerate(ranked_all)}
    threatened_ids = {r.asset.id for r in ranked_all if r.status == 'Threatened' and r.score > 0}
    for asset in session.assets:
        x,y = point(asset.cell)
        state = grid[asset.cell[1],asset.cell[0]]
        status = 'Burning' if state == CellState.BURNING else 'Burned' if state == CellState.BURNED else ''
        active = asset.id == selected
        color = '#ff5a36' if status == 'Burning' else '#64748b' if status else '#e04f4f' if active else '#cbd5e1'
        if active:
            parts.append(f'<circle cx="{x}" cy="{y}" r="20" fill="#9e1b1b" fill-opacity=".35" stroke="#e04f4f" stroke-width="2"/>')
        parts.append(f'<g data-asset="{asset.id}" data-x="{asset.cell[0]}" data-y="{asset.cell[1]}" role="button" tabindex="0" aria-label="{escape(asset.label)}" style="cursor:{"grab" if editing else "pointer"};touch-action:none"><title>#{ranks[asset.id]} · {escape(asset.label)}{" · drag to relocate" if editing else ""}</title>')
        shape = (f'<path d="M{x-10} {y-1}L{x} {y-10}L{x+10} {y-1}V{y+9}H{x-10}Z"' if 'homes' in asset.kind else
                 f'<rect x="{x-10}" y="{y-10}" width="20" height="20" rx="3"')
        fill = '#9e1b1b' if active else color if status else '#1c212b'
        text_fill = '#ffffff' if active or status else '#f1f5f9'
        parts.append(f'{shape} fill="{fill}" stroke="{color}" stroke-width="1.5"/><text x="{x}" y="{y+4}" text-anchor="middle" fill="{text_fill}" font-size="11" font-weight="700">{ord(asset.id)-64}</text>')
        if status:
            parts.append(f'<text x="{x}" y="{y+24}" text-anchor="middle" fill="{color}" font-size="10">{status}</text>')
        parts.append('</g>')
    for idx, station in enumerate(dict.fromkeys(c.station for c in session.crews)):
        x, y = point(station)
        parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="#9e1b1b" stroke="#ffffff" stroke-width="2"/>')
        if idx == 0:
            parts.append(f'<text x="{x-14}" y="{y+26}" text-anchor="end" fill="#cbd5e1" font-size="11">Crew start</text>')
    for index,crew in enumerate(session.crews):
        cx,cy = point(crew.position)
        color = '#f8fafc'
        marker = 'data-crew="true"' if not index else f'data-truck="{escape(crew.id)}"'
        parts.append(f'<g {marker} data-vehicle="{escape(crew.id)}" data-status="{escape(crew.status)}" '
                     f'data-water="{crew.water}" data-cx="{cx}" data-cy="{cy}">'
                     f'<title>{escape(crew.id)} · {escape(crew.status)} · water {crew.water}/{session.tank_capacity}</title>')
        spraying = (session.running and crew.water>0 and crew.status in ('Arrived','Watering','Watered')
                    and crew.spray_tick==session.motion_tick and crew.spray_origin==crew.position
                    and crew.spray_target is not None)
        if spraying and crew.spray_target is not None:
            tx,ty = point(crew.spray_target)
            parts.append(f'<g data-active-spray="{escape(crew.id)}" data-origin-x="{cx}" data-origin-y="{cy}" '
                         f'data-target-x="{crew.spray_target[0]}" data-target-y="{crew.spray_target[1]}">'
                         f'<path d="M{cx} {cy}Q{(cx+tx)/2} {(cy+ty)/2-4} {tx} {ty}" '
                         'fill="none" stroke="#38bdf8" stroke-width="5" stroke-linecap="round" stroke-opacity=".85"/>'
                         f'<circle cx="{tx}" cy="{ty}" r="4" fill="#7dd3fc"/>'
                         f'<text x="{cx+18}" y="{cy-17}" fill="#7dd3fc" font-size="11">Spraying</text></g>')
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="17" fill="#14181f" fill-opacity=".85"/>'
                     f'<g data-truck-body="true"><rect x="{cx-12}" y="{cy-7}" width="24" height="14" rx="3" fill="{color}"/>'
                     f'<text x="{cx-3}" y="{cy+4}" text-anchor="middle" fill="#0f172a" font-size="10" font-weight="700">{index+1}</text>'
                     f'<rect x="{cx+4}" y="{cy-5}" width="6" height="6" fill="#ffffff"/>'
                     f'<circle cx="{cx-6}" cy="{cy+8}" r="3" fill="#e2e8f0"/>'
                     f'<circle cx="{cx+7}" cy="{cy+8}" r="3" fill="#e2e8f0"/></g>')
        together = [c for c in session.crews if c.position==crew.position]
        if len(together)>1 and crew is together[-1] and all(c.travelled==crew.travelled for c in together):
            parts.append(f'<g data-crew-cluster="{len(together)}"><rect x="{cx-74}" y="{cy-34}" width="76" height="22" rx="6" '
                         f'fill="#1c212b" stroke="#94a3b8"/><text x="{cx-36}" y="{cy-19}" text-anchor="middle" '
                         f'fill="#e2e8f0" font-size="12">{len(together)} trucks</text></g>')
        parts.append('</g>')
    parts.append(f'<path d="M24 {h-37}v7h100v-7" fill="none" stroke="#94a3b8" stroke-width="2"/><text x="24" y="{h-12}" fill="#94a3b8" font-size="11">{distance_label(5*session.feet_per_cell)} · demo scale</text>')
    parts.append(
        '<rect x="16" y="12" width="606" height="28" rx="5" fill="#1c212b" fill-opacity=".92"/>'
        '<circle cx="32" cy="26" r="4" fill="#ff5a36"/><text x="42" y="30" fill="#e2e8f0" font-size="12">Fire</text>'
        '<circle cx="91" cy="26" r="4" fill="#f59e0b"/><text x="101" y="30" fill="#e2e8f0" font-size="12">Forecast spread</text>'
        '<rect x="206" y="21" width="10" height="10" fill="url(#fb-hatch)" stroke="#2dd4bf" stroke-width="1"/><text x="221" y="30" fill="#e2e8f0" font-size="12">Firebreak</text>'
        '<path d="M292 26h17" stroke="#e04f4f" stroke-width="4"/><text x="315" y="30" fill="#e2e8f0" font-size="12">Route</text>'
        '<path d="M372 26h14" stroke="#94a3b8" stroke-width="4"/><text x="392" y="30" fill="#e2e8f0" font-size="12">Crew</text>'
        '<rect x="440" y="22" width="10" height="10" fill="#38bdf8" fill-opacity=".7"/>'
        '<text x="454" y="30" fill="#e2e8f0" font-size="12">Watered ground</text>'
        '<circle cx="574" cy="26" r="6" fill="#1c212b" stroke="#94a3b8"/>'
        '<path d="M574 30v-4m0 0l-3-3m3 3l3-3" stroke="#94a3b8" fill="none"/>'
        '<text x="586" y="30" fill="#e2e8f0" font-size="12">Split</text>'
    )
    angle = math.radians(session.sim.params.wind_direction_deg)
    cx,cy = w-94,54
    if session.sim.params.wind_speed:
        dx,dy = math.cos(angle)*22,math.sin(angle)*22
        parts.append(f'<path d="M{cx-dx} {cy-dy}L{cx+dx} {cy+dy}M{cx+dx-10*math.cos(angle-.5)} {cy+dy-10*math.sin(angle-.5)}L{cx+dx} {cy+dy}L{cx+dx-10*math.cos(angle+.5)} {cy+dy-10*math.sin(angle+.5)}" stroke="#cbd5e1" stroke-width="2" fill="none"/><text x="{cx}" y="90" text-anchor="middle" fill="#cbd5e1" font-size="12">Wind {session.wind_mph:.1f} mph</text>')
    else:
        parts.append(f'<text x="{cx}" y="65" text-anchor="middle" fill="#cbd5e1" font-size="12">Calm</text>')
    parts.append(f'<path d="M{w-25} 44V20L{w-29} 28M{w-25} 20L{w-21} 28" stroke="#cbd5e1" fill="none"/><text x="{w-25}" y="14" text-anchor="middle" fill="#cbd5e1" font-size="11">N</text></svg>')
    return ''.join(parts)
