"""Controlled real-component arrivals for the browser water regression."""
import numpy as np
import streamlit as st

from fireguard.ca.grid import CellState
from fireguard.response.map_view import incident_svg
from fireguard.response.planning import ResponseSession, Forecast
from fireguard.response.roads import demo_roads, cell_at, route_edges
from fireguard.ui.incident_map import incident_map

if 'session' not in st.session_state:
    s = ResponseSession(fleet_size=3)
    for crew,road in zip(s.crews,(demo_roads()[0],demo_roads()[6],demo_roads()[2])):
        crew.station = crew.position = road.points[0]
    s.staging = s.crews[0].station
    st.session_state['session'] = s
s = st.session_state['session']
if st.button('Apply water'):
    s.motion_tick += 1
    s.sim.grid[:,5:] = CellState.FUEL
    s.sim.moisture_map.fill(0)
    for s.active,road in enumerate((demo_roads()[0],demo_roads()[6],demo_roads()[2])):
        s.crew_position = road.points[1]
        s.crew.travelled = list(road.points[:2])
        s.crew_target = s.crew_position
        s.crew_status = 'Arrived'
        x,y = cell_at(s.crew_position)
        s.sim.grid[y,x+1] = CellState.BURNING
        s.apply_watering()
    s.active = 0
    s.running = True
st.button('Redraw')
if st.button('Pause'):
    s.running = False
if st.button('Move without water'):
    s.motion_tick += 1
    for crew,road in zip(s.crews,(demo_roads()[0],demo_roads()[6],demo_roads()[2])):
        crew.travelled = list(road.points[1:3])
        crew.position = road.points[2]
        crew.status = 'Moving'
        crew.spray_origin = None
        crew.spray_tick = -1
        crew.fresh_wet_cells.clear()
    s.running = True
if st.button('Reset'):
    s.restart()
pred = Forecast(np.zeros(s.sim.grid.shape),np.full(s.sim.grid.shape,np.nan),16,6)
svg = incident_svg(s,pred,selected='A',route=None)
incident_map(svg,mode='Inspect',nodes=list(s.roads),revision=s.revision,on_event=lambda:None,
             motion={'id':s.motion_tick,'running':s.running,'vehicles':[
                 {'id':c.id,'path':c.travelled,'costs':[e.travel_cost for e in route_edges(s.mapped_roads(),c.travelled)]}
                 for c in s.crews]})
