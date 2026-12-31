"""Regression checks for V4.2.1. All process conditions below are synthetic test cases."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from src.core.dual_stage import FIELDS
from src.core.spray_evolution import (simulate_particle_evolution as sim,POWDER_LIBRARY as lib,
                                    compute_mechanistic_priors,match_powder,MECHANISTIC_PRIOR_COLS)
from src.core.spray_screen import screen
from src.core.optimize import _physical_input_feasible
from src.core.predict import LoadedModel

BASE=dict(torch_key="DAPJet",feeding_mode="internal",ar_flow_slpm=42.,h2_flow_slpm=12.,spray_distance_mm=115.)
ARC=(240.,70.,390.,80.)
REV=ARC[2:]+ARC[:2]
PARAMS=dict(eta1=.55,eta2=.68,spacing_mm=8.,throat1_mm=5.,throat2_mm=6.,length2_mm=22.,wall_K=850.,wall_h=5000.)
ARGS=dict(输入电功率_kW=48.,电功率依据="双弧输入",Ar_L_min=42.,H2_L_min=12.,丝径_mm=1.6)


def two(arc=ARC,**kw):
    return sim(lib["8YSZ"],**BASE,dual_arc=arc,stage_inputs={**PARAMS,**kw})


def test_split_conservation_and_resolution():
    p=two()["plasma"]
    b=p["stage_balance"]
    assert b["electrical1_W"]==16800. and b["electrical2_W"]==31200.
    assert b["into_stage2_W"]==pytest.approx(b["gas1_W"]-b["wall1_W"])
    assert b["exit_W"]==pytest.approx(b["into_stage2_W"]+b["gas2_W"]-b["wall2_W"])
    assert b["balance_error"]<1.e-10 and b["refinement_error"]<=.001
    assert b["dwell1_us"]>0 and b["dwell2_us"]>0
    assert abs((p["exit_thermal_kW"]+p["exit_kinetic_kW"])*1.e3/b["exit_W"]-1)<.01


def test_swap_order_and_adiabatic_limit():
    gas=lambda arc,**kw:two(arc,eta1=.6,eta2=.6,**kw)["plasma"]["gas_budget_W"]
    assert gas(ARC,wall_h=0.)==gas(REV,wall_h=0.)==28800.
    assert gas(ARC)>gas(REV)
    assert gas(ARC)>gas(ARC,spacing_mm=13.)


@pytest.mark.parametrize("bad",[dict(eta2=1.1),dict(throat2_mm=4.),dict(spacing_mm=0.),dict(wall_h=-1.),dict(length2_mm=np.nan)])
def test_invalid_two_stage(bad):
    with pytest.raises(ValueError):
        two(**bad)


def test_guard_band_and_energy_terms():
    r=sim(lib["8YSZ"],**BASE,arc_current_A=630.)
    assert "d90" in r["coating_tendency"]["uncertain_channels"]
    assert r["impacts"]["d90"]["unresolved"]
    assert not r["impacts"]["d90"]["deposition_possible"]
    assert any(c["检查项"]=="临界撞击" and c["级别"]=="拦截" for c in screen(r,ARGS))
    for tr in r["trajectories"].values():
        np.testing.assert_allclose(tr["q_net_MW_m2"],tr["q_surf_MW_m2"]+tr["q_chem_MW_m2"]-tr["q_evap_MW_m2"],atol=1e-8)
        assert np.all((tr["melt_fraction"]>=0)&(tr["melt_fraction"]<=1))
        assert np.all(tr["core_ratio"]+tr["crust_ratio"]<=1.000001)


def test_wire_absorbed_power_budget():
    r=sim(lib["AISI1010"],torch_key="PTWA_Gun",feeding_mode="wire_arc",wire_tip_power_W=5.)
    w=r["wire_info"]
    assert w["allocated_tip_W"]==5. and w["tip_energy_shortfall"] and not w["droplets_supported"]
    assert not r["virtual_dpv"]["valid"] and r["virtual_dpv"]["dpv_temp_C"] is None
    assert all(not r["impacts"][k]["is_bonded"] for k in ("d10","d50","d90"))
    assert any(c["检查项"]=="丝端能量" and c["级别"]=="拦截" for c in screen(r,ARGS))
    p=r["plasma"]
    assert abs((p["gas_budget_W"]+5.)/1000.-p["effective_power_kW"])<.0051


def test_priors_separate_stages_and_reject_incomplete_rows():
    cfg={FIELDS[k]:v for k,v in PARAMS.items()}
    base=dict(anode1_current_A=240.,anode2_current_A=390.,anode1_voltage_V=70.,anode2_voltage_V=80.,
              arc_current_A=630.,Ar_flow_slpm=42.,H2_flow_slpm=12.,spray_distance_mm=115.,powder_type="8YSZ",**cfg)
    a=pd.DataFrame([base,{**base,"anode_spacing_mm":13.},{**base,"anode1_current_A":1200.},
                    {**base,"anode2_voltage_V":np.nan},{**base,"channel_wall_K":np.nan}])
    v,meta=compute_mechanistic_priors(a)
    vals=v[list(MECHANISTIC_PRIOR_COLS)]
    assert meta["invalid_rows"]==3 and not vals.iloc[:2].isna().any().any() and vals.iloc[2:].isna().all().all()
    assert not np.allclose(vals.iloc[0],vals.iloc[1])
    assert compute_mechanistic_priors(a.iloc[:0])[0].empty


def test_predict_policy_scale_and_invalid_domain():
    class Model:
        def predict(self,X):
            return np.array([-.24,-.26,6.,2.])
    class Domain:
        def assess(self,X):
            return pd.DataFrame({"status":["域内"]*len(X),"range_cols":[""]*len(X)})
    lm=LoadedModel.__new__(LoadedModel)
    lm.manifest=dict(domain="dapjet-thermal-spray",task="regression",target="porosity_pct",target_hard_bounds=[0,100],
        grade="B",target_train_std=1.,feature_contract=dict(features=["anode1_current_A","anode2_current_A"],
        numeric=["anode1_current_A","anode2_current_A"],categorical=[]))
    lm.objs={"final":Model(),"domain":Domain()}
    lm.cvplus=None
    x=pd.DataFrame(dict(anode1_current_A=[300,300,651,300],anode2_current_A=[300,300,651,300]),index=[4,4,4,4])
    out=lm.predict(x)["table"]
    assert out["shown"].tolist()==[True,False,False,True]
    assert out.prediction.iloc[0]==0 and out.prediction.iloc[1:3].isna().all()
    del lm.manifest["target_train_std"]
    assert not lm.predict(x)["table"]["shown"].iloc[0]
    lm.manifest["grade"]="D"
    assert lm.predict(x)["table"].prediction.isna().all()


def test_geometric_controls_and_names():
    assert match_powder("YSZ-3mol%") is None and match_powder("8YSZ (8mol% Y2O3)") is None
    assert match_powder("Ni20Cr-80%WC") is None and match_powder("8YSZ").key=="8YSZ"
    v=pd.DataFrame(dict(r_t1=[2,2],r_t2=[2.4,3],r_e1=[2.8,2.8],r_e2=[3,2.7]))
    assert _physical_input_feasible(v).tolist()==[True,False]
    assert _physical_input_feasible(pd.DataFrame(dict(anode1_current_A=[650,651],anode2_current_A=[650,651]))).tolist()==[True,False]


def test_source_offsets_cannot_hide_within_source_failure(tmp_path):
    from src.core.pipeline import run,RunConfig
    rng=np.random.default_rng(919)
    x,z=rng.normal(size=(2,160))
    y=5*x-2*z+rng.normal(size=160)*1.4
    x+=np.repeat([0,5,12,18],40)
    y+=np.repeat([0,45,50,105],40)
    f=pd.DataFrame(dict(x=x,z=z,y=y,source_id=np.repeat(list("ABCD"),40),batch_id=np.arange(160)//4))
    res=run(RunConfig(data=f,targets=["y"],features=["x","z"],workspace=str(tmp_path),mode="L3",
        only_models=["ridge"],nested=True,master_seed=712,stability=False,loo_reference=False,tune=False))
    out=res["results"]["y"]
    assert out["cross_source"]["metrics"]["R2"]>.8
    assert len(out["cross_source"]["weak_sources"])==4
    assert all(row["shared_groups"]==0 for row in out["cross_source"]["per_source"])
    assert out["grade"]["grade"]=="C"
