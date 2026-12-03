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
from fireguard.response.planning import Forecast, ResponseSession, SCENARIOS, STRATEGIES, forecast, rank_assets

from fireguard.data.firecube_weather import compass, day_label, load_daily_weather, ranked_days, weather_to_ca
from fireguard.response.roads import Point, route_length, distance_label, route_edges, route_cost
from fireguard.ui.incident_map import incident_map

DIRECTIONS = {'East →': 0, 'Southeast ↘': 45, 'South ↓': 90, 'Southwest ↙': 135,
              'West ←': 180, 'Northwest ↖': 225, 'North ↑': 270, 'Northeast ↗': 315}
SAMPLES = 6


def _session() -> ResponseSession:
    if not isinstance(st.session_state.get('response_session'),ResponseSession):
        st.session_state['response_session'] = ResponseSession(fleet_size=int(st.session_state.get('response_fleet') or 3))
    return st.session_state['response_session']


def _sync_strategy_controls() -> None:
    session = _session()
    st.session_state['response_strategy'] = next(k for k,v in STRATEGIES.items() if v == session.strategy)
    st.session_state['response_budget'] = session.budget


def _change_scenario() -> None:
    session = _session()
    name = st.session_state['incident_scenario']
    if name not in SCENARIOS and name != 'Custom conditions':
        st.session_state['incident_scenario'] = session.scenario_name
        return
    if name == 'Custom conditions':
        return
    from fireguard.response.planning import coastal_scenario
    draft = coastal_scenario()
    draft.update(SCENARIOS[name])
    st.session_state['response_wind'] = next(k for k,v in DIRECTIONS.items() if v == draft['wind_direction_deg'])
    st.session_state['response_speed'] = draft['wind_speed']
    st.session_state['response_moisture'] = draft['moisture']


def _apply_weather() -> None:
    session = _session()
    name = st.session_state.get('incident_scenario')
    if name in SCENARIOS:
        session.set_scenario(name)
    session.budget = int(st.session_state['response_budget'])
    session.feet_per_cell = float(st.session_state.get('response_scale',100))
    session.reset(wind_direction=DIRECTIONS[st.session_state['response_wind']],
                  wind_speed=st.session_state['response_speed'],
                  moisture=st.session_state['response_moisture'])
    from fireguard.response.planning import coastal_scenario
    expected = coastal_scenario()
    expected.update(SCENARIOS.get(str(name),{}))
    custom = any(session.scenario[k] != expected[k] for k in ('wind_direction_deg','wind_speed','moisture'))
    session.scenario_name = 'Custom conditions' if custom or name not in SCENARIOS else name
    st.session_state['incident_scenario'] = session.scenario_name
    _sync_strategy_controls()


def _apply_weather_day() -> None:
    date = st.session_state.get('response_weather_day')
    day = next((d for d in load_daily_weather() if d['date'] == date), None)
    if day is None:
        return
    session = _session()
    session.apply_weather_day(day)
    ca = weather_to_ca(day)
    # Show the nearest slider positions; the session keeps the exact real values.
    st.session_state['response_wind'] = min(DIRECTIONS, key=lambda k: abs((DIRECTIONS[k]-ca['wind_direction_deg']+180) % 360 - 180))
    st.session_state['response_speed'] = min(12.0, round(ca['wind_speed']*2)/2)
    st.session_state['response_moisture'] = round(ca['moisture']/.02)*.02
    st.session_state['incident_scenario'] = 'Custom conditions'
    _sync_strategy_controls()


def _toggle_auto() -> None:
    session = _session()
    session.auto_dispatch = bool(st.session_state.get('response_auto'))
    if not session.auto_dispatch:
        session.mission_reason = ''
        return
    prediction = session.get_forecast(horizon=session.navigation_horizon, samples=session.navigation_samples)
    for session.active in range(len(session.crews)):
        session.auto_step(prediction, threshold=session.route_threshold)
    session.active = 0
    if session.fleet_busy() and not session.running:
        session.toggle_playback()


def _set_fleet() -> None:
    _session().set_fleet_size(int(st.session_state.get('response_fleet') or 3))


def _apply_strategy() -> None:
    label = st.session_state.get('response_strategy')
    if label not in STRATEGIES:
        _sync_strategy_controls()
        return
    _session().running = False
    st.session_state['response_pending_strategy'] = STRATEGIES[label]


def _select_asset(asset_id: str) -> None:
    st.session_state['response_selected_asset'] = asset_id
    st.session_state.pop('response_selected_hydrant',None)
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
        route = session.route(risk.asset.cell, prediction, threshold=st.session_state.get('route_runs',3)/SAMPLES)
        rows.append({'Asset':risk.asset.name, 'Demo value ($)':risk.asset.value,
                     'Model state':'Burned' if risk.status == 'Lost' else risk.status,
                     'Reached runs (of 6)':None if reached else round(risk.probability*prediction.samples),
                     'Mean arrival (model steps, reached runs)':risk.arrival if risk.status == 'Threatened' else None,
                     'Model route distance (ft)':round(route_length(route)*session.feet_per_cell) if route else None,
                     'Roads used':' → '.join(dict.fromkeys(e.road for e in route_edges(session.mapped_roads(),route))) if route else None,
                     'Modeled travel cost (ft equivalent)':round(route_cost(session.mapped_roads(),route)*session.feet_per_cell) if route else None})
    return pd.DataFrame(rows)


@st.dialog('Model data', width='large', on_dismiss='rerun')
def _data_dialog() -> None:
    session = _session()
    prediction = _prediction(session, int(st.session_state.get('response_horizon',16)))
    table = _assessment(session, prediction)
    scenario_tab,science_tab = st.tabs(['Scenario','FireCube ML'])
    with scenario_tab:
        st.caption('Synthetic map, asset values and occupancy. Six model runs; no real-time scale or calibrated real-world probability. Routes are not safety-verified.')
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            'Demo value ($)':st.column_config.NumberColumn(format='dollar')})
        st.caption('Priority is a demo score using modeled exposure and synthetic asset attributes. Fuel ignited is the share of starting fuel currently burning or burned.')
        payload = {'scenario':session.scenario, 'scenario_name':session.scenario_name,
                   'tick':session.sim.step_index, 'simulation_step':session.motion_tick, 'strategy':session.strategy, 'budget':session.budget,
                   'demo_scale_feet_per_cell':session.feet_per_cell,
                   'routing':{'algorithm':session.route_algorithm,'objective':session.route_metric,
                              'vehicle_feet_per_model_step':session.vehicle_feet_per_step,
                              'road_speed_factors':{r.name:r.speed_factor for r in session.mapped_roads()}},
                   'assets':[asdict(a) for a in session.assets],
                   'hydrants':[asdict(h) for h in session.hydrants],
                   'crew':{'start':session.staging,'position':session.crew_position,'destination':session.crew_destination,'target':session.crew_target,'status':session.crew_status,
                           'watered_cells':sorted(session.watered_cells),'extinguished':session.extinguished,
                           'water':session.water,'tank_capacity':session.tank_capacity,'ai_dispatch':session.auto_dispatch,
                           'mission':session.mission_reason,'protected_assets':sorted(session.protected_assets),
                           'fleet':[{'id':c.id,'station':c.station,'position':c.position,'status':c.status,
                                     'destination':c.destination,'water':c.water} for c in session.crews]},
                   'weather_day':session.weather_day,
                   'roads':[{'name':r.name,'points':r.points} for r in session.mapped_roads()], 'forecast_horizon':prediction.horizon,
                   'forecast_samples':prediction.samples, 'road_closures':sorted(session.closures),
                   'route_exclusion_runs':st.session_state.get('route_runs',3),
                   'assessment':json.loads(table.to_json(orient='records')),
                   'proposed_firebreaks':session.barriers, 'comparison':session.comparison,
                   'scientific_data':{'firecube':_firecube_report(),'applied_to_street_simulation':False},
                   'notice':'Synthetic training data. Model steps have no real-world time scale. Values and occupancy are illustrative. Routes are not safety-verified.'}
        st.download_button('Export JSON', json.dumps(payload,indent=2,allow_nan=False),
                           file_name='fireguard-assessment.json',mime='application/json',on_click='ignore')
    with science_tab:
        _show_firecube_report()


@st.dialog('Strategy comparison', width='large', on_dismiss='rerun')
def _comparison_dialog() -> None:
    session = _session()
    st.caption(f'Same initial fire and conditions · budget {session.budget} cells · synthetic model data')
    if st.button('Run comparison',key='compare_strategies',type='primary'):
        with st.spinner('Comparing layouts…'):
            session.compare_strategies()
    if session.comparison:
        frame = pd.DataFrame(session.comparison)
        st.dataframe(frame[['Strategy','Fuel ignited (%)','Assets reached','Demo value reached ($)','Firebreak cells']],
                     hide_index=True,width='stretch',column_config={
                         'Demo value reached ($)':st.column_config.NumberColumn(format='dollar')})
        st.bar_chart(frame.set_index('Strategy')['Fuel ignited (%)'],horizontal=True,color='#c7803d',height=160)


def _settings() -> tuple[bool,float]:
    session = _session()
    with st.popover('Settings',icon=':material/tune:',disabled=st.session_state.get('response_pending_strategy') is not None):
        options = list(SCENARIOS) + ['Custom conditions']
        st.selectbox('Conditions',options,index=None if 'incident_scenario' in st.session_state else 0,
                     key='incident_scenario',on_change=_change_scenario,required=True,persist_state='session')
        days = ranked_days(load_daily_weather())
        if days:
            labels = {d['date']: day_label(d) for d in days}
            st.selectbox('Real weather day (FireCube)',list(labels),format_func=lambda d: labels[d],index=None,
                         placeholder='Pick a real day from the dataset',key='response_weather_day',
                         on_change=_apply_weather_day,persist_state='session',
                         help='Real daily wind, humidity, temperature and rain from FireCube (Attica / Evia, 2017–2021), applied to the synthetic town. Real fire days are listed first.')
        with st.form('response_conditions',border=False):
            st.selectbox('Wind toward',list(DIRECTIONS),index=None if 'response_wind' in st.session_state else 0,
                         key='response_wind',required=True,persist_state='session')
            st.slider('Wind strength (model units)',0.0,12.0,None if 'response_speed' in st.session_state else 6.0,.5,key='response_speed',persist_state='session')
            st.slider('Fuel moisture',0.0,1.0,None if 'response_moisture' in st.session_state else .08,.02,key='response_moisture',persist_state='session')
            st.number_input('Firebreak budget (cells)',0,20,None if 'response_budget' in st.session_state else session.budget,key='response_budget',required=True,persist_state='session')
            st.number_input('Demo map scale (feet / cell)',10,1000,100,10,key='response_scale',required=True,persist_state='session')
            st.form_submit_button('Apply & reset',on_click=_apply_weather,width='stretch')
        st.divider()
        st.segmented_control('Fire trucks',[1,2,3],default=3,key='response_fleet',required=True,
                             on_change=_set_fleet,persist_state='session',
                             help='Truck 1 starts at the crew start; trucks 2 and 3 at their own stations. '
                                  'Manual buttons drive truck 1; AI dispatch drives every truck.')
        st.segmented_control('Route search',['astar','dijkstra'],default='astar',format_func=lambda v:'A*' if v=='astar' else 'Dijkstra',key='route_algorithm',required=True,persist_state='session')
        st.segmented_control('Route objective',['travel','distance'],default='travel',format_func=lambda v:'Fastest' if v=='travel' else 'Shortest',key='route_metric',required=True,persist_state='session')
        st.select_slider('Vehicle pace (ft / model step)',options=[400,800,1200],value=800,key='vehicle_pace',persist_state='session')
        session.route_algorithm = st.session_state.get('route_algorithm') or 'astar'
        session.route_metric = st.session_state.get('route_metric') or 'travel'
        session.vehicle_feet_per_step = float(st.session_state.get('vehicle_pace') or 800)
        show = st.toggle('Show projected spread',value=True,key='response_show_forecast',persist_state='session')
        runs = st.select_slider('Block route cells reached in',options=list(range(1,SAMPLES+1)),value=3,
                                format_func=lambda n:f'{n}/{SAMPLES} model runs',key='route_runs',persist_state='session')
        road_names = list(dict.fromkeys(r.name for r in session.mapped_roads()))
        existing = st.session_state.get('response_closures') or []
        if any(name not in road_names for name in existing):
            st.session_state['response_closures'] = [name for name in existing if name in road_names]
        session.closures = set(st.multiselect('Closed roads',road_names,key='response_closures',persist_state='session'))
    return show,runs/SAMPLES


def render_dashboard() -> None:
    session = _session()
    if 'response_completed_strategy' in st.session_state:
        st.session_state['response_strategy'] = st.session_state.pop('response_completed_strategy')
    if st.session_state.get('response_map_mode') is None:
        st.session_state['response_map_mode'] = 'Inspect'
    pending = st.session_state.get('response_pending_strategy')
    brand,settings,compare,data = st.columns([5,1.1,1.1,.9],vertical_alignment='center')
    with brand:
        st.title('FireGuard AI')
        st.caption('Simulation · synthetic map and values')
    with settings:
        show,threshold = _settings()
        session.route_threshold = threshold
    with compare:
        if st.button('Compare',icon=':material/compare_arrows:',width='stretch',disabled=pending is not None):
            session.running = False
            _comparison_dialog()
    with data:
        if st.button('Data',icon=':material/table_chart:',width='stretch',disabled=pending is not None):
            session.running = False
            _data_dialog()
    transport,strategy,lookahead = st.columns([2.3,3,2.8],vertical_alignment='bottom')
    crew_busy = session.crew_status in ('Moving', 'Rerouted', 'Watering')
    active_fire = bool(np.any(session.sim.grid == CellState.BURNING)) or crew_busy
    with transport:
        with st.container(horizontal=True,gap='xsmall'):
            if st.button('Pause' if session.running else 'Play',key='response_play',
                         icon=':material/pause:' if session.running else ':material/play_arrow:',type='primary',disabled=pending is not None or not active_fire or st.session_state.get('response_map_mode','Inspect')!='Inspect'):
                session.toggle_playback()
                st.rerun()
            if st.button('Step',key='response_step',icon=':material/skip_next:',disabled=pending is not None or not active_fire or st.session_state.get('response_map_mode','Inspect')!='Inspect'):
                session.running = False
                session.advance()
                st.rerun()
            if st.button('Reset',key='response_reset',icon=':material/restart_alt:',disabled=pending is not None):
                session.restart()
                st.rerun()
    with strategy:
        names = {'No firebreaks':'None','Random firebreaks':'Random','GA firebreaks':'Optimize'}
        st.segmented_control('Firebreaks',list(STRATEGIES),format_func=lambda s:names[s],
                             default=None if 'response_strategy' in st.session_state else 'No firebreaks',
                             key='response_strategy',required=True,on_change=_apply_strategy,width='stretch',disabled=pending is not None)
    with lookahead:
        horizon = st.segmented_control('Look ahead',[8,16,24],default=16,key='response_horizon',required=True,
                                        format_func=lambda n:f'+{n} steps',width='stretch',disabled=pending is not None)
    horizon = int(horizon or 16)
    if pending is not None:
        with st.spinner('Calculating firebreak layout…'):
            session.apply_strategy(pending,session.budget)
        st.session_state.pop('response_pending_strategy',None)
        # Keep the displayed strategy synchronized after a completed calculation.
        st.session_state['response_completed_strategy'] = next(k for k,v in STRATEGIES.items() if v==session.strategy)
        st.rerun()
    if session.running:
        _live_dashboard(session,horizon,show,threshold)
    else:
        _draw_dashboard(session,horizon,show,threshold)


@st.fragment(run_every=timedelta(seconds=1))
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
    session.update_crew(prediction,threshold=threshold)
    prediction = _prediction(session,horizon)
    ranked = rank_assets(session.assets,session.sim,prediction)
    selected = st.session_state['response_selected_asset']
    asset = next(a for a in session.assets if a.id == selected)
    water = next((h for h in session.hydrants if h.id == st.session_state.get('response_selected_hydrant')),None)
    target: Point = water.cell if water else asset.cell
    target_name = f'{water.id} hydrant' if water else asset.name
    custom_target = st.session_state.get('response_custom_target')
    if custom_target is not None:
        target = tuple(custom_target)
        target_name = 'Map destination'
    fight_route = bool(st.session_state.get('response_preview_fire')) and session.crew_target is not None
    if fight_route and session.crew_target is not None:
        target,target_name = session.crew_target,'Active fire'
    if session.auto_dispatch and session.crew_target is not None:
        # Show the job the AI chose, not the asset last clicked.
        target,target_name = session.crew_target,session.crew_destination
        fight_route = session.crew_destination == 'Active fire'
    route = session.route(
        target, prediction, threshold=threshold, approach_fire=fight_route,
    )
    map_col,assets = st.columns([3.2,1],gap='medium')
    with map_col:
        state = 'Playing' if session.running else 'Paused' if np.any(session.sim.grid == CellState.BURNING) else 'Fire out'
        status_col,why_col,edit_col = st.columns([2.4,.8,1],vertical_alignment='center')
        with why_col:
            _why_panel(session)
        status_col.caption(f'{state} · step {session.motion_tick} · {len(session.barriers)} firebreak cells · demo scale {session.feet_per_cell:g} ft/cell')
        if session.weather_day:
            ca = weather_to_ca(session.weather_day)
            status_col.caption(f"Real weather · FireCube {session.weather_day['date']} · {session.weather_day['temperature_c']:.0f} °C · "
                               f"humidity {session.weather_day['humidity']:.2f} · wind {ca['wind_speed']:.1f} m/s toward {compass(ca['wind_direction_deg'])}")
        with edit_col.popover('Edit map',icon=':material/edit_location_alt:'):
            for action in ('Inspect','Buildings','Fire start','Crew start','Crew end'):
                st.button(action,key=f'map_mode_{action}',width='stretch',
                          type='primary' if st.session_state.get('response_map_mode','Inspect')==action else 'secondary',
                          on_click=_set_map_mode,args=(action,))
        mode = st.session_state.get('response_map_mode','Inspect')
        incident_map(incident_svg(session,prediction,selected=selected,route=route,
                                 show_forecast=show,threshold=threshold,editing=mode=='Buildings',
                                 destination=target if custom_target is not None else None),
                     mode=mode,nodes=list({p for r in session.mapped_roads() for p in r.points}),
                     revision=session.revision,on_event=_map_event,
                     motion={'id':f'{session.revision}:{session.motion_tick}',
                             'path':session.crew_travelled,'position':session.crew_position,
                             'costs':[e.travel_cost for e in route_edges(session.mapped_roads(),session.crew_travelled)]})
    with assets:
        with st.container(gap='xsmall'):
            st.subheader('Assets')
            st.caption(f'Demo values · reached / {prediction.samples} model runs')
            for risk in ranked:
                a = risk.asset
                status = 'Burned' if risk.status == 'Lost' else 'Burning' if risk.status == 'Burning' else f'{round(risk.probability*prediction.samples)}/{prediction.samples}'
                with st.container(gap=None):
                    st.button(f'{a.id} · {a.name} · {status}',key=f'asset_{a.id}',width='stretch',
                              type='primary' if a.id == selected else 'secondary',on_click=_select_asset,args=(a.id,))
                    st.caption(f'{a.kind} · ${a.value/1_000_000:.1f}M')
            fighting = session.crew_destination == 'Active fire'
            with st.container(horizontal=True,gap='small'):
                st.toggle('AI dispatch',value=session.auto_dispatch,key='response_auto',on_change=_toggle_auto,
                          help='The crew picks its own jobs: defend the most valuable building it can reach before the fire, '
                               'refill at the best hydrant, and attack the flames heading toward value.')
                st.caption(':material/water_drop: Water ' + ' · '.join(str(max(c.water, 0)) for c in session.crews)
                           + f' /{session.tank_capacity}')
            if session.auto_dispatch and session.decisions:
                latest = session.decisions[-1].split(': ', 1)[1]
                # One line keeps the page on one screen; the full reason is on hover and in Why?.
                st.caption(f'AI · {latest.split(": ")[0] if len(session.crews) == 1 else ": ".join(latest.split(": ")[:2])}',
                           help=latest)
            else:  # with AI on, its line above already names the job
                st.caption(
                    f'Crew → {target_name} · model route'
                    + (' · firefighting' if fighting else '')
                )
            with st.container(horizontal=True,gap='xsmall'):
                if route is None:
                    st.badge('No model route',icon=':material/block:',color='orange')
                else:
                    st.badge(distance_label(route_length(route)*session.feet_per_cell),icon=':material/route:',color='blue')
                with st.popover('Hydrants', icon=':material/water_drop:'):
                    st.caption('Demo hydrants · supply unverified')
                    for hydrant in session.hydrants:
                        access = session.route(hydrant.cell, prediction, threshold=threshold)
                        if st.button(
                            f'{hydrant.id} · {"Route available" if access else "Blocked"}',
                            key=f'hydrant_{hydrant.id}',
                            width='stretch',
                        ):
                            st.session_state['response_selected_hydrant'] = hydrant.id
                            st.session_state.pop('response_custom_target', None)
                            st.session_state.pop('response_preview_fire', None)
                            st.rerun()
            fire_target = session.fire_approach_target(prediction, threshold=threshold)
            remaining = ''
            if session.crew_path and len(session.crew_path) > 1:
                remaining = distance_label(
                    route_length(session.crew_path) * session.feet_per_cell
                )
            status = f'Simulated crew · {session.crew_status}'
            if remaining and session.crew_status in ('Moving','Rerouted'):
                status += f' · {remaining} left'
            elif session.extinguished:
                status += f' · {session.extinguished} flames out'
            st.caption(status)
            # Ordinary destination: selected hydrant, else selected asset.
            # (Map pin from Edit→Crew end uses custom_target when not fighting.)
            send_dest = water.cell if water else asset.cell
            send_name = f'{water.id} hydrant' if water else asset.name
            if custom_target is not None and not fight_route:
                send_dest, send_name = tuple(custom_target), 'Map destination'
            send_route = session.route(send_dest, prediction, threshold=threshold)
            if send_name.endswith('hydrant'):
                send_label = f'Send → {send_name}'
            elif send_name == 'Map destination':
                send_label = 'Send → map pin'
            else:
                send_label = f'Send → {send_name.split()[0]}'
            fight_label = (
                'Keep fighting'
                if fighting and session.crew_status in ('Moving', 'Rerouted', 'Watering')
                else 'Fight fire'
            )
            with st.container(horizontal=True, gap='xsmall'):
                if st.button(
                    send_label,
                    icon=':material/fire_truck:',
                    disabled=send_route is None,
                    key='send_crew',
                ):
                    st.session_state.pop('response_custom_target', None)
                    if water is None:
                        st.session_state.pop('response_selected_hydrant', None)
                    _dispatch_crew(send_dest, send_name, prediction, threshold)
                    st.rerun()
                if st.button(
                    fight_label,
                    icon=':material/local_fire_department:',
                    disabled=fire_target is None,
                    key='send_crew_fire',
                    type='primary',
                ):
                    _dispatch_to_fire(prediction, threshold)
                    st.rerun()



def _why_panel(session: ResponseSession) -> None:
    """The reasoning behind the firebreak plan and the crew's jobs, for a live demo."""
    key = (session.strategy, tuple(map(tuple, session.barriers)), session.budget,
           json.dumps({k: session.scenario[k] for k in ('wind_speed', 'wind_direction_deg', 'moisture', 'p_h', 'ignition_cells')}),
           tuple(a.cell for a in session.assets))
    cached = st.session_state.get('response_why')
    if not cached or cached[0] != key:
        cached = (key, session.explain_layout())
        st.session_state['response_why'] = cached
    why = cached[1]
    with st.popover('Why?', icon=':material/psychology:', help='The reasoning behind the firebreak plan and each crew decision'):
        plan_tab, crew_tab = st.tabs(['Firebreak plan', 'Crew decisions'])
        with plan_tab:
            st.markdown(why['summary'])
            st.markdown(_table(why['scores']))
            if why['history']:
                st.caption('GA fitness by generation (lower is better)')
                import altair as alt
                history = pd.DataFrame(why['history']).reset_index(names='Generation').melt(
                    'Generation', var_name='Series', value_name='Fitness')
                st.altair_chart(alt.Chart(history).mark_line(point=True).encode(
                    x=alt.X('Generation:O'), y=alt.Y('Fitness:Q', scale=alt.Scale(zero=False)),
                    color=alt.Color('Series:N', title=None)).properties(height=170), width='stretch')
            if why['cells']:
                st.markdown(_table(why['cells']))
        with crew_tab:
            if session.auto_dispatch:
                st.caption('AI dispatch ranks threatened buildings by model probability × urgency × consequence '
                           '(people, critical service, value), drives the fastest safe road route (A*), and only '
                           'enters the fire\'s projected path if it gets there 2 steps first.')
            else:
                st.caption('Turn on AI dispatch to let the crew choose its own jobs and explain each one here.')
            for entry in reversed(session.decisions):
                st.markdown(f'- {entry}')


def _table(rows: list[dict]) -> str:
    """A small Markdown table (keeps the default view free of data grids)."""
    head = list(rows[0])
    lines = ['| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head)]
    lines += ['| ' + ' | '.join(str(r[k]) for k in head) + ' |' for r in rows]
    return '\n'.join(lines)


def _set_map_mode(mode: str) -> None:
    _session().running = False
    st.session_state['response_map_mode'] = mode


def _dispatch_crew(target, name: str, prediction: Forecast, threshold: float) -> None:
    session = _session()
    st.session_state['response_map_mode'] = 'Inspect'
    if name!='Active fire':
        st.session_state.pop('response_preview_fire',None)
    session.send_crew(target, name, prediction, threshold=threshold)
    if session.crew_status in ('Moving', 'Watering') and not session.running:
        session.toggle_playback()


def _dispatch_to_fire(prediction: Forecast, threshold: float) -> None:
    session = _session()
    approach = session.fire_approach_target(prediction, threshold=threshold)
    if approach is None:
        st.toast('No reachable road within modeled hose range', icon=':material/block:')
        return
    target, name = approach
    st.session_state.pop('response_selected_hydrant', None)
    st.session_state['response_custom_target'] = target
    st.session_state['response_preview_fire'] = True
    _dispatch_crew(target, name, prediction, threshold)


def _map_event() -> None:
    event = st.session_state['incident_map'].event
    if not event:
        return
    session = _session()
    if event.get('kind') == 'select':
        if any(h.id == event.get('id') for h in session.hydrants):
            st.session_state['response_selected_hydrant'] = event['id']
            st.session_state.pop('response_custom_target',None)
            st.session_state.pop('response_preview_fire',None)
        elif any(a.id == event.get('id') for a in session.assets):
            _select_asset(event['id'])
    elif event.get('kind') in ('move','Fire start','Crew start','Crew end') and event.get('revision') == session.revision:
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
                session.place_staging(tuple(cell))
            elif event['kind']=='Crew end' and mode=='Crew end':
                st.session_state.pop('response_preview_fire',None)
                x,y = cell
                if not (5<=x<session.sim.width and 0<=y<session.sim.height):
                    raise ValueError('Destination must stay on land')
                import math
                nodes = {p for road in session.mapped_roads() for p in road.points}
                st.session_state['response_custom_target'] = min(nodes,key=lambda p:math.dist(p,cell))
            else:
                return
        except ValueError as error:
            st.toast(str(error),icon=':material/block:')
            return
        _sync_strategy_controls()
        if event['kind']!='move':
            st.session_state['response_map_mode'] = 'Inspect'
        st.toast('Destination set' if event['kind']=='Crew end' else 'Map updated · simulation reset',icon=':material/check:')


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
