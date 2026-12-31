"""Regression cases for local APS/PTWA pre-experiment screening."""
import numpy as np
import pandas as pd
import pytest
from src.core.spray_evolution import (POWDER_LIBRARY as lib,TORCH_PRESETS as guns,simulate_particle_evolution as sim,compute_mechanistic_priors as priors)
from src.core.spray_screen import screen,reference_rows
from src.core.optimize import candidates
from src.core.data.doctor import examine

def baseline(**kw):
    args=dict(torch_key='DAPJet',arc_current_A=630,ar_flow_slpm=42,h2_flow_slpm=12,spray_distance_mm=115)
    return sim(lib["8YSZ"],**(args|kw))

def test_refs_and_geometry():
    from src.core.spray_evolution import match_powder
    assert match_powder("08Mn2Si") is None and match_powder("不锈钢") is None
    assert match_powder("Fe-0.8C-1.4Mn").key == "Fe08C_PTWA"
    frame = pd.DataFrame(dict(arc_current_A=[500]*5, spray_distance_mm=[115]*5,
                              torch_key=["9MB","F4_MB","PTWA_Gun","unknown","F4_MB"],
                              材料名称=["8YSZ"]*4 + ["08Mn2Si"]))
    calc,info = priors(frame)
    assert info["invalid_rows"] == 3
    assert calc["sim_impact_velocity_m_s"].nunique() == 2
    assert len(lib)>=34 and sum(p.wire_capable for p in lib.values())>=21
    assert len(guns)>=16 and guns["AxialIII"]["modes"]==("axial",)
    assert lib['Cu'].latent_heat_J_kg==pytest.approx(13100/.063546)
    assert lib['Y2O3'].latent_heat_J_kg==pytest.approx(83300/.22581)
    assert all(x.get("source") for x in guns.values() if x.get("proxy"))
    with pytest.raises(ValueError):baseline(d10_um=65,d50_um=31)
    with pytest.raises(ValueError):baseline(torch_key='AxialIII')
    with pytest.raises(ValueError):sim(lib['8YSZ'],torch_key='PTWA_Gun',feeding_mode='wire_arc')
    with pytest.raises(ValueError):baseline(torch_key='unknown')

def test_exit_and_front():
    s=baseline()
    assert s["plasma"]["exit_mass_balance_err"]<1e-6
    assert s["plasma"]["exit_enthalpy_balance_err"]<1e-6
    assert s['z_mm'][s["idx_impact"]]==115
    for t in s['trajectories'].values():
        radius=t['core_ratio']*t['diameter_um']/2
        dt=np.diff(t["time_ms"])
        valid=dt>1e-6
        assert np.allclose(np.diff(radius)[valid]/dt[valid],t['v_front_um_ms'][1:][valid],atol=1e-5)
    assert s['impacts']['d90']['pre_impact_class'].startswith('部分熔化')
    assert not s['impacts']['d90']['deposition_possible']

def test_resolution():
    with pytest.raises(ValueError):baseline(axial_nodes=0)
    a,b=baseline(),baseline(axial_nodes=481)
    assert len(b['z_mm']) == 481 and np.all(np.diff(b['z_mm'])>0)
    assert b['z_mm'][b['idx_impact']] == 115
    assert a['metadata']['config_hash']!=b['metadata']['config_hash']

def test_no_forced_solution():
    s=baseline(arc_current_A=220,ar_flow_slpm=85,h2_flow_slpm=0,powder_feed_g_min=90)
    assert s['coating_tendency']['recommended_distance_window_mm'] is None
    assert baseline(carrier_gas_slpm=10,dpv_T_min_C=2100,dpv_fov_mm=1)['virtual_dpv']['dpv_temp_C'] is None
    s=baseline(d10_um=3,d50_um=5,d90_um=8)
    assert not s['trajectories']['d10']['hits_substrate']
    assert not s['impacts']['d10']['is_bonded']
    assert s['coating_tendency']['recommended_distance_window_mm'] is None

def test_dual_and_power_screen():
    a=baseline(dual_arc=(350,140,400,160))
    assert a["plasma"]["gross_power_kW"]==113.
    assert not a["invariants"]["all_passed"]
    assert a["coating_tendency"]["recommended_distance_window_mm"] is None
    b=sim(lib["AISI1010"],torch_key='FSI_PTWA',feeding_mode="wire_arc",wire_diameter_mm=2.)
    args={"丝径_mm":2.,"输入电功率_kW":25,"电功率依据":"输入电压","Ar_L_min":45,"H2_L_min":8}
    assert any(r['检查项']=='单丝直径' and r['级别']=='拦截' for r in screen(b,args))
    assert len(reference_rows(b))>=4
    assert baseline(powder_feed_g_min=5)['metadata']['config_hash']!=baseline(powder_feed_g_min=90)['metadata']['config_hash']

def test_misleading_optimization():
    assert candidates({'nozzle_exit_mm':(6.,7.),'nozzle_throat_mm':(8.,9.)},None,32,42).empty
    assert candidates({'Ar_flow_slpm':(20.,21.),'H2_flow_slpm':(18.,19.)},None,32,42).empty

def test_sources_and_priors():
    f=pd.DataFrame(dict(source_id=['s1','s2'],extraction_method=['table']*2,torch_architecture=['dual_anode']*2,x=[1.,2.],y=[3.,5.]))
    rpt=examine(f,{'x':'feature','y':'target','source_id':'source'},literature=True)
    assert not [i for i in rpt.must if i.code=='E-DOC-080']
    f=pd.DataFrame(dict(anode1_current_A=[200,300,200,200],anode2_current_A=[300,200,300,300],
                        anode1_voltage_V=[80]*4,anode2_voltage_V=[100]*4,nozzle_exit_mm=[8,8,13,8],
                        Ar_flow_slpm=[50]*4,H2_flow_slpm=[5]*4,powder_type=['8YSZ','8YSZ','8YSZ','unknown']))
    df,info=priors(f)
    assert info['invalid_rows']==1
    k='sim_impact_velocity_m_s'
    assert len(set(df[k].iloc[:3]))==3 and np.isnan(df[k].iloc[-1])
