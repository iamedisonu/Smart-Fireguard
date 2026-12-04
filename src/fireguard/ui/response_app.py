"""A compact map and asset view, with explicit synthetic/model provenance."""
from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from fireguard.ca.grid import CellState
from fireguard.response.map_view import incident_svg
from fireguard.response.planning import Forecast, ResponseSession, STRATEGIES, forecast, rank_assets

from fireguard.data.firecube_weather import compass
from fireguard.response.roads import route_length, route_edges, route_cost
from fireguard.ui.incident_map import incident_map

SAMPLES = 3
FORECAST_HORIZON = 10
WIND_DIRECTIONS = {'East →':0.0, 'Southeast ↘':45.0, 'South ↓':90.0, 'Southwest ↙':135.0,
                   'West ←':180.0, 'Northwest ↖':225.0, 'North ↑':270.0, 'Northeast ↗':315.0}


def _session() -> ResponseSession:
    if not isinstance(st.session_state.get('response_session'),ResponseSession):
        st.session_state['response_session'] = ResponseSession(fleet_size=3,budget=0)
    return st.session_state['response_session']


def _sync_strategy_controls() -> None:
    session = _session()
    st.session_state['response_strategy'] = next(k for k,v in STRATEGIES.items() if v == session.strategy)


def _apply_strategy() -> None:
    label = st.session_state.get('response_strategy')
    if label not in STRATEGIES:
        _sync_strategy_controls()
        return
    _session().running = False
    st.session_state['response_pending_strategy'] = STRATEGIES[label]


def _apply_conditions() -> None:
    session = _session()
    strategy = session.strategy
    session.scenario['p_h'] = float(st.session_state['response_spread'])/100
    session.reset(wind_direction=WIND_DIRECTIONS[st.session_state['response_wind_direction']],
                  wind_speed=float(st.session_state['response_wind_mph'])/2.2369362920544,
                  moisture=float(st.session_state['response_moisture'])/100)
    session.apply_strategy(strategy,0)
    session.weather_day = None
    session.scenario_name = 'Custom conditions'
    _sync_strategy_controls()


def _select_asset(asset_id: str) -> None:
    st.session_state['response_selected_asset'] = asset_id
    st.session_state.pop('response_custom_target',None)
    st.session_state.pop('response_preview_fire',None)


def _prediction(session: ResponseSession, horizon: int) -> Forecast:
    session.navigation_horizon,session.navigation_samples = horizon,SAMPLES
    signature = (session.revision,session.sim.step_index,session.motion_tick,horizon)
    prediction = session.get_forecast(horizon=horizon,samples=SAMPLES)
    st.session_state['response_prediction'] = (signature,prediction)
    return prediction


def _assessment(session: ResponseSession, prediction: Forecast) -> pd.DataFrame:
    rows = []
    for risk in rank_assets(session.assets, session.sim, prediction):
        reached = risk.status in ('Burning', 'Lost')
        route = session.route(risk.asset.cell, prediction, threshold=session.route_threshold)
        rows.append({'Asset':risk.asset.label, 'Demo value ($)':risk.asset.value,
                     'Model state':'Burned' if risk.status == 'Lost' else risk.status,
                     f'Reached runs (of {prediction.samples})':None if reached else round(risk.probability*prediction.samples),
                     'Mean arrival (model steps, reached runs)':risk.arrival if risk.status == 'Threatened' else None,
                     'Model route distance (ft)':round(route_length(route)*session.feet_per_cell) if route else None,
                     'Roads used':' → '.join(dict.fromkeys(e.road for e in route_edges(session.mapped_roads(),route))) if route else None,
                     'Modeled travel cost (ft equivalent)':round(route_cost(session.mapped_roads(),route)*session.feet_per_cell) if route else None})
    return pd.DataFrame(rows)


@st.dialog('Model data', width='large', on_dismiss='rerun')
def _data_dialog() -> None:
    session = _session()
    prediction = _prediction(session, FORECAST_HORIZON)
    session.refresh_routes(prediction, threshold=session.route_threshold)
    table = _assessment(session, prediction)
    scenario_tab,science_tab = st.tabs(['Scenario','FireCube ML'])
    with scenario_tab:
        st.caption(f'Synthetic map, asset values and occupancy. {prediction.samples} model runs; no real-time scale or calibrated real-world probability. Routes are not safety-verified.')
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            'Demo value ($)':st.column_config.NumberColumn(format='dollar')})
        st.caption('Priority is a demo score using modeled exposure and synthetic asset attributes. Fuel ignited is the share of starting fuel currently burning or burned.')
        payload = {'scenario':session.scenario, 'scenario_name':session.scenario_name,
                   'tick':session.sim.step_index, 'simulation_step':session.motion_tick, 'strategy':session.strategy, 'budget':session.budget,
                   'demo_scale_feet_per_cell':session.feet_per_cell,
                   'routing':{'algorithm':session.route_algorithm,'objective':'unoptimized' if session.route_algorithm == 'random' else session.route_metric,
                              'vehicle_feet_per_model_step':session.vehicle_feet_per_step,
                              'road_speed_factors':{r.name:r.speed_factor for r in session.mapped_roads()}},
                   'assets':[{**asdict(a),'id':str(ord(a.id)-64),'name':a.label} for a in session.assets],
                   'crew':{'distance_miles':sum(c.distance_ft for c in session.crews)/5280,'start':session.staging,'position':session.crew_position,'destination':session.crew_destination,'target':session.crew_target,'status':session.crew_status,
                           'watered_cells':sorted(session.watered_cells),'extinguished':session.extinguished,
                           'water':session.water,'tank_capacity':session.tank_capacity,'ai_dispatch':session.auto_dispatch,
                           'mission':session.mission_reason,'protected_assets':sorted(session.protected_assets),
                           'fleet':[{'id':c.id,'station':c.station,'position':c.position,'status':c.status,
                                     'destination':c.destination,'water':c.water,'distance_miles':c.distance_ft/5280} for c in session.crews]},
                   'weather_day':session.weather_day,
                   'roads':[{'name':r.name,'points':r.points} for r in session.mapped_roads()], 'forecast_horizon':prediction.horizon,
                   'forecast_samples':prediction.samples, 'road_closures':sorted(session.closures),
                   'fire_front_advance_ft_per_update':session.fire_advance_ft,
                   'fire_growth_acres_per_update':session.fire_growth_acres,
                   'wind_mph':session.wind_mph,
                   'dispatch_splits':[asdict(split) for split in session.split_plan()],
                   'route_exclusion_runs':round(session.route_threshold*SAMPLES),
                   'assessment':json.loads(table.to_json(orient='records')),
                   'proposed_firebreaks':session.barriers, 'comparison':session.comparison,
                   'scientific_data':{'firecube':_firecube_report(),'applied_to_street_simulation':False},
                   'notice':'Synthetic training data. Model steps have no real-world time scale. Values and occupancy are illustrative. Routes are not safety-verified.'}
        st.download_button('Export JSON', json.dumps(payload,indent=2,allow_nan=False),
                           file_name='fireguard-assessment.json',mime='application/json',on_click='ignore')
    with science_tab:
        _show_firecube_report()


def render_dashboard() -> None:
    session = _session()
    if 'response_completed_strategy' in st.session_state:
        st.session_state['response_strategy'] = st.session_state.pop('response_completed_strategy')
    if st.session_state.get('response_map_mode') not in ('Inspect','Buildings','Fire start','Crew start'):
        st.session_state['response_map_mode'] = 'Inspect'
    st.session_state.pop('response_custom_target',None)
    st.session_state.pop('response_preview_fire',None)
    st.session_state.pop('response_auto',None)
    pending = st.session_state.get('response_pending_strategy')
    if pending is None and 'response_strategy' in st.session_state:
        # Condition changes reset to Random; never leave the toggle showing Optimize.
        _sync_strategy_controls()
    show,threshold = True,2/SAMPLES
    session.vehicle_feet_per_step = 480
    session.route_threshold = threshold
    brand,direction,speed,moisture,spread = st.columns([2.4,1.8,1.4,1.4,1.4],vertical_alignment='center')
    with brand:
        st.title('Smart Fireguard')
        st.caption('Simulation · synthetic map and values')
    st.session_state.setdefault('response_wind_direction',min(WIND_DIRECTIONS,key=lambda k:abs((WIND_DIRECTIONS[k]-session.sim.params.wind_direction_deg+180)%360-180)))
    st.session_state.setdefault('response_wind_mph',round(session.wind_mph,1))
    st.session_state.setdefault('response_moisture',round(session.scenario['moisture']*100))
    st.session_state.setdefault('response_spread',round(session.scenario['p_h']*100))
    controls_disabled = pending is not None or session.running
    with direction:
        st.selectbox('Wind toward',list(WIND_DIRECTIONS),key='response_wind_direction',on_change=_apply_conditions,disabled=controls_disabled)
    with speed:
        st.number_input('Wind (mph)',0.0,80.0,step=1.0,key='response_wind_mph',on_change=_apply_conditions,disabled=controls_disabled)
    with moisture:
        st.number_input('Fuel moisture (%)',0,100,step=5,key='response_moisture',on_change=_apply_conditions,disabled=controls_disabled)
    with spread:
        st.number_input('Base spread (%)',1,100,step=5,key='response_spread',on_change=_apply_conditions,disabled=controls_disabled)
    transport,strategy,map_mode = st.columns([2.0,3.2,2.9],vertical_alignment='bottom')
    active_fire = bool(np.any(session.sim.grid == CellState.BURNING))
    with transport:
        with st.container(horizontal=True,gap='xsmall'):
            if st.button('Pause' if session.running else 'Play',key='response_play',
                         icon=':material/pause:' if session.running else ':material/play_arrow:',type='primary',disabled=pending is not None or not active_fire or st.session_state.get('response_map_mode','Inspect')!='Inspect'):
                if session.running:
                    session.toggle_playback()
                else:
                    session.start_response()
                st.rerun()
            if st.button('Reset',key='response_reset',icon=':material/restart_alt:',disabled=pending is not None):
                session.restart()
                st.rerun()
    with strategy:
        names = {'Random firebreaks':'Random','GA firebreaks':'Optimize'}
        st.segmented_control('Strategy',list(STRATEGIES),format_func=lambda s:names[s],
                             default=None if 'response_strategy' in st.session_state else 'Random firebreaks',
                             key='response_strategy',required=True,on_change=_apply_strategy,width='stretch',disabled=pending is not None,
                             help='Both modes attack active fire near priority assets. Random takes unoptimized random road routes. Optimize uses A* shortest road routes.')
    with map_mode:
        st.segmented_control(
            'Map click', ['Inspect', 'Fire start', 'Crew start'],
            key='response_map_mode', required=True, width='stretch',
            disabled=pending is not None or session.running,
            help='Inspect assets, or click anywhere on the map to place the fire start or move where the trucks start.',
        )
        if st.session_state.get('response_map_mode') == 'Crew start':
            st.segmented_control('Place truck', [1,2,3], default=None if 'response_place_truck' in st.session_state else 1, key='response_place_truck',
                                 format_func=lambda n:f'Truck {n}',required=True,width='stretch')
    horizon = FORECAST_HORIZON
    if pending is not None:
        with st.spinner('Updating routes…'):
            session.apply_strategy(pending,0)
        st.session_state.pop('response_pending_strategy',None)
        st.session_state['response_completed_strategy'] = next(k for k,v in STRATEGIES.items() if v==session.strategy)
        st.rerun()
    if session.running:
        _live_dashboard(session,horizon,show,threshold)
    else:
        _draw_dashboard(session,horizon,show,threshold)


@st.fragment(run_every=timedelta(seconds=0.7))
def _live_dashboard(session:ResponseSession,horizon:int,show:bool,threshold:float) -> None:
    was_running = session.running
    session.tick_due()
    _draw_dashboard(session,horizon,show,threshold)
    if was_running and not session.running:
        st.rerun()


def _draw_dashboard(session:ResponseSession,horizon:int,show:bool,threshold:float) -> None:
    prediction = _prediction(session,horizon)
    valid = {a.id for a in session.assets}
    if st.session_state.get('response_selected_asset') not in valid:
        st.session_state['response_selected_asset'] = rank_assets(session.assets,session.sim,prediction)[0].asset.id
    route_sig = (session.revision, session.motion_tick, tuple(sorted(session.closures)),
                 session.route_algorithm, session.route_metric, session.vehicle_feet_per_step, threshold)
    if st.session_state.get('response_route_sig') != route_sig:
        session.refresh_routes(prediction,threshold=threshold)
        st.session_state['response_route_sig'] = route_sig
        prediction = _prediction(session,horizon)
    ranked = rank_assets(session.assets,session.sim,prediction)
    selected = st.session_state['response_selected_asset']
    asset = next(a for a in session.assets if a.id == selected)
    target_name = asset.label
    route = session.crew_path if session.auto_dispatch else None
    map_col,assets = st.columns([5.2,1.1],gap='small')
    with map_col:
        state = 'Fire out' if not np.any(session.sim.grid == CellState.BURNING) else 'Playing' if session.running else 'Paused'
        status_col = st.container()
        top_threat = next((r for r in ranked if r.status in ('Threatened','Burning') and r.score > 0), None)
        wind_direction = compass(session.sim.params.wind_direction_deg) if session.sim.params.wind_speed else 'calm'
        priority_note = (f' · Priority #1: {top_threat.asset.label} ({round(top_threat.probability*prediction.samples)}/{prediction.samples} runs)'
                         if top_threat else '')
        status_col.caption(f'{state} · step {session.motion_tick} · Wind {session.wind_mph:.1f} mph {wind_direction}{priority_note}')
        if session.weather_day:
            temperature_f = session.weather_day['temperature_c']*9/5+32
            status_col.caption(f"FireCube {session.weather_day['date']} · {temperature_f:.0f} °F")
        mode = st.session_state.get('response_map_mode', 'Inspect')
        incident_map(incident_svg(session,prediction,selected=selected,route=route,
                                 show_forecast=show,threshold=threshold,editing=False),
                     mode=mode,nodes=list({p for r in session.mapped_roads() for p in r.points}),
                     revision=session.revision,on_event=_map_event,
                     motion={'id':session.motion_tick,'running':session.running,
                             'vehicles':[{'id':crew.id,'path':crew.travelled,
                                          'costs':[e.travel_cost for e in route_edges(session.mapped_roads(),crew.travelled)]}
                                         for crew in session.crews]})
    with assets:
        with st.container(border=True,gap='xsmall'):
            st.markdown('**Dispatch**')
            damage = session.damage_summary()
            st.markdown(f'**Total asset value: ${damage["total_value"]:,}**')
            st.caption(f'Destroyed value: ${damage["destroyed_value"]:,}')
            st.caption(f'Repairs (estimate): ${damage["partial_damage_estimate"]:,}')
            st.markdown(f'**:red[Total loss (estimate): ${damage["estimated_total_loss"]:,}]**')
            st.caption('Demo estimates',help='Total asset value adds up all assets on the map. Total loss adds destroyed value and repair costs. Repair costs increase with fire damage in the simulation. These are demo estimates, not real repair quotes.')
            total_miles = sum(c.distance_ft for c in session.crews)/5280
            st.markdown(f'**{total_miles:.3f} mi traveled**')
            for crew in session.crews:
                remaining_miles = route_length(crew.path or [])*session.feet_per_cell/5280
                remaining_text = (f' · {remaining_miles:.3f} mi left' if crew.path else ' · no route') if session.auto_dispatch and state != 'Fire out' else ''
                st.caption(f'{crew.id} · {crew.distance_ft/5280:.3f} mi traveled{remaining_text}')

            spread = ('out' if not np.any(session.sim.grid==CellState.BURNING) else
                      '—' if session.fire_advance_ft is None else f'{session.fire_advance_ft:,.0f} ft/step')
            st.caption(f'Wind {session.wind_mph:.1f} mph {wind_direction} · Fire {spread}')
            st.caption(':material/water_drop: Water ' + ' · '.join(f'{i+1}:{max(c.water,0)}' for i,c in enumerate(session.crews))
                       + f' /{session.tank_capacity}')
            if session.auto_dispatch and session.crew.mission_reason:
                algo = 'A*' if session.route_algorithm == 'astar' else 'Random'
                obj = 'Fastest' if session.route_metric == 'travel' else 'Shortest'
                mode_tag = f'AI ({algo} · {obj})' if session.strategy == 'ga' else 'Random'
                jobs = ' · '.join(f'{c.id} → {c.destination or c.status}' for c in session.crews)
                per_step = session.vehicle_feet_per_step / session.feet_per_cell
                roads = session.mapped_roads()
                assignments = []
                for index, crew in enumerate(session.crews, 1):
                    destination = crew.destination or crew.status
                    short = 'Fire' if destination == 'Active fire' else next((a.label for a in session.assets if a.name == destination),destination)
                    assignments.append(f'{index}→{short}')
                st.caption(f'{mode_tag} · ' + ' · '.join(assignments), help=jobs)
            elif not session.auto_dispatch:
                st.caption(f'Selected · {target_name} · ${asset.value:,}')
            if route or (session.auto_dispatch and session.crew_status == 'Blocked'):
                with st.container(horizontal=True,gap='xsmall'):
                    if route:
                        st.badge(f'{route_length(route)*session.feet_per_cell/5280:.3f} mi remaining',icon=':material/route:',color='red')
                    elif session.auto_dispatch and session.crew_status == 'Blocked':
                        st.badge('No model route',icon=':material/block:',color='orange')
            for crew in session.crews:
                remaining = ''
                if crew.path and len(crew.path) > 1:
                    remaining = f'{route_length(crew.path)*session.feet_per_cell/5280:.3f} mi'
                line = f'{crew.id} · {crew.status}'
                if remaining and crew.status in ('Moving', 'Rerouted'):
                    line += f' · {remaining} left'
                elif crew.status == 'Watering':
                    line += ' · Spraying'
                st.caption(line)
            if session.extinguished:
                st.caption(f'Fleet extinguished: {session.extinguished} fire cells')


def _map_event() -> None:
    event = st.session_state['incident_map'].event
    if not event:
        return
    session = _session()
    if event.get('kind') == 'select':
        if any(a.id == event.get('id') for a in session.assets):
            _select_asset(event['id'])
    elif event.get('kind') in ('move','Fire start','Crew start') and event.get('revision') == session.revision:
        cell = event.get('cell',[])
        if len(cell)!=2 or any(type(v) is not int for v in cell):
            return
        try:
            mode = st.session_state.get('response_map_mode','Inspect')
            if event['kind']=='move' and mode=='Buildings':
                session.move_asset(event['id'],tuple(cell))
                _select_asset(event['id'])
            elif event['kind']=='Fire start' and mode=='Fire start':
                session.place_fire(tuple(cell))
            elif event['kind']=='Crew start' and mode=='Crew start':
                truck = int(st.session_state.get('response_place_truck') or 1)
                session.place_crew_start(truck-1,tuple(cell))
                if truck < 3:
                    st.session_state['response_place_truck'] = truck+1
            else:
                return
        except ValueError as error:
            st.toast(str(error),icon=':material/block:')
            return
        if event['kind']!='move' and (event['kind']!='Crew start' or truck == 3):
            st.session_state['response_map_mode'] = 'Inspect'
        st.toast('Map updated · simulation reset',icon=':material/check:')


def _firecube_report() -> dict | None:
    path = Path(__file__).resolve().parents[3]/'reports/firecube/summary.json'
    return json.loads(path.read_text()) if path.is_file() else None


def _show_firecube_report() -> None:
    report = _firecube_report()
    if report is None:
        st.caption('Official FireCube subset pipeline · no trained baseline report available yet')
        st.link_button('Official FireCube release','https://zenodo.org/records/6475592')
        return
    st.subheader('FireCube · historical risk baseline')
    st.badge(report.get('evaluation_status','Experimental; not validated'),
             icon=':material/science:',color='orange')
    st.caption('Observed data from Greece · daily, nominal 1 km grid · Attica / Evia summer subset · CC BY 4.0')
    st.caption('Random forest · train 2017–2019 · validation 2020 · held-out test 2021')
    st.caption(report['target'])
    rows = []
    for split in ('validation','test'):
        m = report['metrics'][split]
        rows.append({'Split':split.title(),'Observations':m['rows'],'Positive cells':m.get('positive_cells',m.get('ignitions')),
                     'Average precision':m['average_precision'],'Reference prevalence':m['prevalence'],
                     'ROC AUC':m['roc_auc'],'Precision':m['precision'],'Recall':m['recall']})
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',column_config={
        name:st.column_config.NumberColumn(format='%.6g') for name in
        ('Average precision','Reference prevalence','ROC AUC','Precision','Recall')})
    predictions_path = Path(__file__).resolve().parents[3]/'reports/firecube/heldout-day-predictions.csv'
    if predictions_path.is_file() and hashlib.sha256(predictions_path.read_bytes()).hexdigest()==report.get('heldout_predictions_sha256'):
        import altair as alt
        predictions = pd.read_csv(predictions_path)
        st.caption(f"Held-out next-day scores · {report['heldout_day']} · source longitude / latitude")
        chart = alt.Chart(predictions).mark_circle(size=12).encode(
            x=alt.X('longitude:Q',scale=alt.Scale(zero=False),title='Longitude'),
            y=alt.Y('latitude:Q',scale=alt.Scale(zero=False),title='Latitude'),
            color=alt.Color('risk_score_uncalibrated:Q',title='Uncalibrated score',scale=alt.Scale(scheme='blues')),
            tooltip=['longitude:Q','latitude:Q','risk_score_uncalibrated:Q']).properties(height=230)
        st.altair_chart(chart,width='stretch',alt='Uncalibrated held-out FireCube risk scores at their source coordinates')
    st.caption('Limited geographic and seasonal sample. Model scores are uncalibrated. These measured results do not validate the synthetic street map, routes, crew movement or property-level fire spread.')
    st.caption('Source: Ioannis Prapas, Spyros Kondylatos and Ioannis Papoutsis · DOI '+report['source_doi'])
    st.link_button('Official FireCube release','https://zenodo.org/records/6475592')
    st.download_button('Download model report',json.dumps(report,indent=2),file_name='firecube-baseline-report.json',mime='application/json')
