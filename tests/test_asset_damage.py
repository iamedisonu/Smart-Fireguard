"""Dollar accounting must retain fires extinguished before complete destruction."""
import numpy as np
from dataclasses import replace
import xml.etree.ElementTree as ET
import pytest
from fireguard.ca.grid import CellState
from fireguard.response.planning import ResponseSession,rank_assets
from fireguard.response.map_view import incident_svg


def test_extinguished_building_remains_damaged_and_value_is_counted_once():
    s=ResponseSession(budget=0)
    asset=s.assets[0];x,y=asset.cell
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[y,x]=CellState.BURNING
    s.crew.position=(x+2,y);s.crew.status='Watering'
    assert s.apply_watering()==1
    assert s.sim.grid[y,x]==CellState.FUEL
    assert s.asset_damage(asset)=='Damaged'
    first=s.damage_summary()
    assert first['affected_value']==asset.value and first['destroyed_value']==0
    assert first['damaged_value']==asset.value and first['affected_assets']==1
    s.apply_watering()
    assert s.damage_summary()==first
    svg=incident_svg(s,s.get_forecast(horizon=1,samples=1),selected=asset.id,route=None)
    assert 'Damaged' in svg and '$12.5M' in svg
    assert s.damage_summary()==first
    s.restart()
    assert s.damage_summary()['affected_value']==0


def test_burned_ground_is_not_financial_loss_and_destroyed_assets_count_once():
    s=ResponseSession(budget=0)
    s.sim.grid[0,0]=CellState.BURNED
    assert s.damage_summary()['affected_value']==0
    a,b=s.assets[:2]
    s.sim.grid[a.cell[1],a.cell[0]]=CellState.BURNED
    s.sim.grid[b.cell[1],b.cell[0]]=CellState.BURNING
    summary=s.damage_summary()
    assert summary['destroyed_value']==a.value
    assert summary['affected_value']==a.value+b.value
    assert summary['total_value']==sum(asset.value for asset in s.assets)
    assert summary['destroyed_assets']==1 and summary['affected_assets']==2


def test_burning_assets_remain_rescue_priorities_for_both_modes():
    for mode in ('random','ga'):
        s=ResponseSession(budget=0)
        s.apply_strategy(mode,0)
        a=s.assets[0];s.sim.grid[a.cell[1],a.cell[0]]=CellState.BURNING
        ranking=rank_assets(s.assets,s.sim,s.get_forecast(horizon=1,samples=1))
        risk=next(r for r in ranking if r.asset.id==a.id)
        assert risk.status=='Burning' and risk.score>0


def test_asset_priority_focus_changes_attack_target_for_both_modes():
    for algorithm in ('random','astar'):
        s=ResponseSession(budget=0)
        s.sim.grid.fill(CellState.FUEL)
        s.sim.grid[16,14]=CellState.BURNING
        s.sim.grid[16,31]=CellState.BURNING
        s.crew.position=(22,16)
        s.route_algorithm=algorithm
        pred=s.get_forecast(horizon=1,samples=1)
        target=s.fire_approach_target(pred,toward=(31,16))
        assert target is not None and target[0][0]>22


def test_play_finishes_immediately_when_initial_hose_pulse_puts_fire_out():
    s=ResponseSession(budget=0,fleet_size=3)
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[16,22]=CellState.BURNING
    s.crew.position=(24,16)
    s.start_response()
    assert not np.any(s.sim.grid==CellState.BURNING)
    assert not s.running and not s.fleet_busy()
    assert s.crew.status=='Standing by' and s.crew.spray_tick==-1
    assert s.damage_summary()['affected_value']==s.assets[0].value


def test_chasing_after_suppression_keeps_the_asset_priority():
    s=ResponseSession(budget=0)
    s.assets=(replace(s.assets[0],cell=(14,16),value=1_000_000,occupants=0,criticality=1),
              replace(s.assets[1],cell=(31,16),value=20_000_000,occupants=0,criticality=1))
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[16,14]=s.sim.grid[16,31]=CellState.BURNING
    s.crew.position=(22,16);s.crew.destination='Active fire';s.crew.status='Watered'
    s.route_algorithm='astar'
    pred=s.get_forecast(horizon=1,samples=1)
    s._refresh_watering_status(pred)
    assert s.crew.target is not None and s.crew.target[0]>22


def test_distant_asset_priority_does_not_abandon_a_nearby_flank():
    s=ResponseSession(budget=0)
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[16,14]=s.sim.grid[16,31]=CellState.BURNING
    s.crew.position=(22,16);s.route_algorithm='astar'
    target=s.fire_approach_target(s.get_forecast(horizon=1,samples=1),toward=(44,16))
    assert target is not None and target[0][0]<22


def test_home_visually_burns_collapses_and_stays_ruined_until_reset():
    s=ResponseSession(budget=0)
    asset=s.assets[0];x,y=asset.cell
    def marker():
        root=ET.fromstring(incident_svg(s,s.get_forecast(horizon=1,samples=1),selected=asset.id,route=None))
        return next(e for e in root.iter() if e.get('data-asset')==asset.id)
    assert any(e.get('data-standing-building')=='true' for e in marker().iter())
    s.sim.moisture_map.fill(1)
    s.sim.grid[y,x]=CellState.BURNING
    s.sim._burn_age[y,x]=1
    assert any(e.get('data-building-flames')=='true' for e in marker().iter())
    s.advance(s.sim.params.burn_residence)
    for _ in range(2):
        symbol=marker()
        assert symbol.get('data-damage')=='Destroyed'
        assert any(e.get('data-building-ruins')=='true' for e in symbol.iter())
        assert not any(e.get('data-standing-building') for e in symbol.iter())
        assert s.damage_summary()['destroyed_value']==asset.value
    s.restart()
    assert any(e.get('data-standing-building')=='true' for e in marker().iter())
    assert not any(e.get('data-building-ruins') for e in marker().iter())


@pytest.mark.parametrize('age,expected',[(1,4_167_000),(2,8_333_000)])
def test_repair_estimate_retains_burn_severity_after_suppression(age,expected):
    s=ResponseSession(budget=0)
    asset=s.assets[0];x,y=asset.cell
    s.sim.grid.fill(CellState.FUEL)
    s.sim.grid[y,x]=CellState.BURNING;s.sim._burn_age[y,x]=age
    s.crew.position=(x+2,y);s.crew.status='Watering'
    assert s.apply_watering()==1
    assert s.asset_repair_estimate(asset)==expected
    summary=s.damage_summary()
    assert summary['partial_damage_estimate']==expected
    assert summary['estimated_total_loss']==expected
    assert summary['destroyed_value']==0 and summary['affected_value']==asset.value
    for _ in range(3):
        s.apply_watering()
        incident_svg(s,s.get_forecast(horizon=1,samples=1),selected=asset.id,route=None)
        assert s.damage_summary()==summary
    s.restart()
    assert s.damage_summary()['estimated_total_loss']==0


def test_total_loss_switches_from_repairs_to_full_value_without_double_counting():
    s=ResponseSession(budget=0)
    a,b=s.assets[:2]
    s.sim.grid.fill(CellState.FUEL);s.sim.moisture_map.fill(1)
    s.sim.grid[a.cell[1],a.cell[0]]=CellState.BURNING
    s.sim._burn_age[a.cell[1],a.cell[0]]=1
    s.advance()
    partial=s.damage_summary()['estimated_total_loss']
    s.advance()
    assert s.asset_damage(a)=='Destroyed' and s.asset_repair_estimate(a)==0
    result=s.damage_summary()
    assert result['partial_damage_estimate']==0
    assert result['estimated_total_loss']==a.value and partial<a.value
    s.sim.grid[b.cell[1],b.cell[0]]=CellState.BURNING
    result=s.damage_summary()
    assert result['estimated_total_loss']==a.value+s.asset_repair_estimate(b)
    assert result['estimated_total_loss']<=result['affected_value']<=result['total_value']
