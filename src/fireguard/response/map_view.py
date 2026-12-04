"""A restrained schematic of model data, without decorative terrain claims."""
from __future__ import annotations

from html import escape
import math

import numpy as np

from fireguard.ca.grid import CellState
from fireguard.response.roads import Point, route_length, distance_label
from fireguard.response.planning import Forecast, ResponseSession, rank_assets


def _asset_symbol(kind: str, damage: str) -> str:
    """Building silhouettes reflect actual fire history, independent of selection."""
    if damage == 'Destroyed':
        return ('<g data-building-ruins="true">'
                '<ellipse cy="9" rx="17" ry="5" fill="#080b10"/>'
                '<path d="M-14 9L-10 2L-5 6L-2-1L3 5L8 1L14 9Z" fill="#454b55" stroke="#a0a7b2" stroke-width="1.4"/>'
                '<path d="M-10 8V-3L-6 0V5M4 7V-4L9 0V6M-14 11H14" fill="none" stroke="#858d9a" stroke-width="2"/>'
                '<path d="M-5 7L-1 4M3 9L7 6" stroke="#181c24" stroke-width="2"/>'
                '</g>')
    shape = ('<path d="M-10-1L0-10L10-1V9H-10Z"' if 'homes' in kind else
             '<rect x="-10" y="-10" width="20" height="20" rx="3"')
    fill = '#30221d' if damage in ('Burning','Damaged') else '#1c212b'
    stroke = '#ff784b' if damage == 'Burning' else '#fbbf24' if damage == 'Damaged' else '#cbd5e1'
    body = f'{shape} data-standing-building="true" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/>'
    if damage in ('Burning','Damaged'):
        body += ('<path data-building-scarring="true" d="M-6-4L-3 0L-5 3L-1 8M6-1L3 2L5 5" '
                 'fill="none" stroke="#0b0e14" stroke-width="2.4"/>')
    if damage == 'Burning':
        body += ('<g data-building-flames="true" pointer-events="none">'
                 '<circle cx="3" cy="-22" r="5" fill="#858b95" opacity=".5"/>'
                 '<circle cx="10" cy="-28" r="4" fill="#858b95" opacity=".3"/>'
                 '<path d="M5 1C-2-3 6-9 5-17C13-12 10-9 14-12C19-4 15 2 10 3Z" fill="#ff5a36"/>'
                 '<path d="M8 0C5-3 10-6 10-10C15-4 14 0 11 1Z" fill="#ffd166"/>'
                 '</g>')
    return body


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
    for route_index,crew in enumerate(session.crews):
        if crew.path and crew.target is not None:
            coords = ' '.join(f'{point(c)[0]},{point(c)[1]}' for c in crew.path)
            route_color = ('#38bdf8','#facc15','#f472b6')[route_index % 3]
            parts.append(f'<polyline points="{coords}" fill="none" stroke="#0b0f17" stroke-width="9" stroke-linejoin="round" stroke-linecap="round"/>')
            parts.append(f'<polyline data-crew-route="{escape(crew.id)}" points="{coords}" fill="none" '
                         f'stroke="{route_color}" stroke-width="5.5" stroke-opacity="0.98" stroke-linejoin="round" stroke-linecap="round">'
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
        damage = session.asset_damage(asset)
        repairs = session.asset_repair_estimate(asset)
        estimated_loss = asset.value if damage == 'Destroyed' else repairs
        status = damage if damage != 'Unburned' else ''
        active = asset.id == selected
        color = '#ff5a36' if status == 'Burning' else '#fbbf24' if status == 'Damaged' else '#fca5a5' if status == 'Destroyed' else '#cbd5e1'
        if active:
            parts.append(f'<circle cx="{x}" cy="{y}" r="20" fill="none" stroke="#f8fafc" stroke-opacity=".8" stroke-width="1.5"/>')
        parts.append(f'<g data-asset="{asset.id}" data-value="{asset.value}" data-damage="{damage}" data-estimated-repairs="{repairs}" data-estimated-loss="{estimated_loss}" data-x="{asset.cell[0]}" data-y="{asset.cell[1]}" role="button" tabindex="0" aria-label="{escape(asset.label)}" style="cursor:{"grab" if editing else "pointer"};touch-action:none"><title>#{ranks[asset.id]} · {escape(asset.label)} · {escape(asset.kind)} · ${asset.value:,} · {damage} · Estimated repairs ${repairs:,} · Estimated loss ${estimated_loss:,}{" · drag to relocate" if editing else ""}</title>')
        parts.append(f'<g transform="translate({x} {y})">{_asset_symbol(asset.kind,damage)}</g>')
        label_y = y-11 if damage == 'Destroyed' else y+4
        parts.append(f'<text x="{x}" y="{label_y}" text-anchor="middle" fill="#ffffff" stroke="#14181f" stroke-width="2" paint-order="stroke" font-size="11" font-weight="700">{ord(asset.id)-64}</text>')
        parts.append(f'<text x="{x}" y="{y+24}" text-anchor="middle" fill="#e2e8f0" stroke="#14181f" stroke-width="3" paint-order="stroke" font-size="11">${asset.value/1_000_000:.1f}M</text>')
        if status:
            status_text = f'Damaged · ~${repairs/1_000_000:.1f}M' if damage == 'Damaged' else status
            parts.append(f'<text x="{x}" y="{y+37}" text-anchor="middle" fill="{color}" font-size="10">{status_text}</text>')
        parts.append('</g>')
    for idx, station in enumerate(dict.fromkeys(c.station for c in session.crews)):
        x, y = point(station)
        parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="#9e1b1b" stroke="#ffffff" stroke-width="2"/>')
        if idx == 0:
            parts.append(f'<text x="{x-14}" y="{y-24}" text-anchor="end" fill="#cbd5e1" font-size="11">Crew start</text>')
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
    legend = [
        ('Fire','<circle cx="5" cy="0" r="4" fill="#ff5a36"/>',60),
        ('Forecast spread','<circle cx="5" cy="0" r="4" fill="#f59e0b"/>',140),
    ]
    if session.barriers:
        legend.append(('Firebreak','<rect y="-5" width="10" height="10" fill="url(#fb-hatch)" stroke="#2dd4bf"/>',86))
    legend.extend([
        ('Route','<path d="M0 0h12" stroke="#e04f4f" stroke-width="4"/>',76),
        ('Crew','<path d="M0 0h12" stroke="#94a3b8" stroke-width="4"/>',70),
        ('Watered ground','<rect y="-5" width="10" height="10" fill="#38bdf8" fill-opacity=".7"/>',130),
        ('Split','<circle cx="5" cy="0" r="6" fill="#1c212b" stroke="#94a3b8"/><path d="M5 4V0m0 0L2-3m3 3l3-3" stroke="#94a3b8" fill="none"/>',60),
    ])
    parts.append(f'<rect x="16" y="12" width="{sum(item[2] for item in legend)+16}" height="28" rx="5" fill="#1c212b" fill-opacity=".92"/>')
    x = 28
    for label,icon,width in legend:
        parts.append(f'<g transform="translate({x} 26)">{icon}<text x="18" y="4" fill="#e2e8f0" font-size="12">{label}</text></g>')
        x += width
    angle = math.radians(session.sim.params.wind_direction_deg)
    cx,cy = w-94,54
    if session.sim.params.wind_speed:
        dx,dy = math.cos(angle)*22,math.sin(angle)*22
        parts.append(f'<path d="M{cx-dx} {cy-dy}L{cx+dx} {cy+dy}M{cx+dx-10*math.cos(angle-.5)} {cy+dy-10*math.sin(angle-.5)}L{cx+dx} {cy+dy}L{cx+dx-10*math.cos(angle+.5)} {cy+dy-10*math.sin(angle+.5)}" stroke="#cbd5e1" stroke-width="2" fill="none"/><text x="{cx}" y="90" text-anchor="middle" fill="#cbd5e1" font-size="12">Wind {session.wind_mph:.1f} mph</text>')
    else:
        parts.append(f'<text x="{cx}" y="65" text-anchor="middle" fill="#cbd5e1" font-size="12">Calm</text>')
    parts.append(f'<path d="M{w-25} 44V20L{w-29} 28M{w-25} 20L{w-21} 28" stroke="#cbd5e1" fill="none"/><text x="{w-25}" y="14" text-anchor="middle" fill="#cbd5e1" font-size="11">N</text></svg>')
    return ''.join(parts)
