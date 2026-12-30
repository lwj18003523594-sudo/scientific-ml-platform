# -*- coding: utf-8 -*-
"""验收数据（data/acceptance/，全部为合成数据）：K6（B）、K7（C；E11 需真实 32 行硅 APS 数据，不在此，见 Q-013）、A 的全流程、D 的体检。"""
import numpy as np
import pandas as pd
import pytest

from src.core.data import doctor as DOC
from src.core.pipeline import RunConfig, run
from tests.conftest import acc

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def run_c(tmp_path_factory, fast_policy):
    pol = dict(fast_policy)
    pol["selection.loo_reference_max_n"] = 60
    ws = str(tmp_path_factory.mktemp("c"))
    return run(RunConfig(data=str(acc("C_通用_32行_APS")), workspace=ws, master_seed=11, stability=False,
                         policy_overrides=pol))


def test_k7_mean_baseline_loo_exact(run_c):
    lt = run_c["results"]["particle_temperature_C"]["loo_reference"]["baseline_RMSE"]
    lv = run_c["results"]["particle_velocity_m_s"]["loo_reference"]["baseline_RMSE"]
    assert round(lt, 2) == 142.85
    assert round(lv, 2) == 26.10


def test_c_linear_beats_trees(run_c):
    for t in ("particle_temperature_C", "particle_velocity_m_s"):
        d = run_c["results"][t]["decision"]
        assert d["final"].split("+")[0] not in ("rf", "xgb", "et", "lgbm", "hgb", "catboost"), d


@pytest.fixture(scope="module")
def run_b(tmp_path_factory):
    ws = str(tmp_path_factory.mktemp("b"))
    return run(RunConfig(data=str(acc("B_双阳极")), domain="dapjet", workspace=ws, master_seed=3, stability=False))


def test_k6_b_poor_result_lowest_tier_not_released(run_b):
    for t, r in run_b["results"].items():
        assert r["tier"] == "T0" and r["grade"]["grade"] == "D", t
        assert r.get("blocked")
        assert any(g["gate"] == "R1" and g["level"] == "hard" for g in r["gates"])
        assert "批次" in r["grade"]["climb"][0]
    ch = run_b["chain_cv"]
    r2 = [m["R2"] for s in ("stage1", "stage2", "stage3") for m in ch["metrics"][s].values()]
    assert len(r2) >= 15, r2                              # 全链诊断必须真的算出来（不能空着蒙混过关）
    assert np.median(r2) < 0.2, r2                        # README：分组 R² 普遍为负
    # 不得出现「漂亮的」R²：依赖喷枪结构外推的二、三级不得 > 0.5。
    # 一级 arc_voltage_V 由批次内变化的 H2 / Ar 决定（生成脚本第 49 行），跨批次可泛化，
    # V2.1 + ML-CORE-01 实测 0.78，不属于泄漏；见 OPEN_QUESTIONS Q-009。
    r2_down = [m["R2"] for s in ("stage2", "stage3") for m in ch["metrics"][s].values()]
    assert r2_down and max(r2_down) < 0.5, r2_down


def test_d_doctor_catches_injected_errors():
    from src.core.data.roles import infer_roles
    from src.core.domain_config import load_domain
    dom = load_domain("dapjet")
    df = pd.read_excel(acc("D_脏数据"), sheet_name="Experiments")
    roles = infer_roles(df, dom.roles_hint())
    rep = DOC.examine(df, roles, bounds=dom.bounds, guard=dom.guard(), require_batch=True, units=dom.units)
    found = {(i.column, r) for i in rep.issues for r in i.rows}
    # Excel 行号（含表头）→ DataFrame 行号 = 行号 − 2
    expect = {("particle_temperature_C", 3), ("spray_distance_mm", 7), ("anode1_current_A", 15),
              ("batch_id", 23), ("bond_strength_MPa", 27)}
    cols_rows = {(c, r) for c, r in found}
    missing = [e for e in expect if e not in cols_rows]
    assert not missing, missing
    codes = {i.code for i in rep.issues}
    assert "E-DOC-031" in codes                           # 硬约束（负孔隙率 / 出口小于喉部等）
    assert "E-DOC-060" in codes                           # 重复录入


def test_a_full_pipeline_runs_and_finds_true_drivers(tmp_path, fast_policy):
    res = run(RunConfig(data=str(acc("A_双阳极")), domain="dapjet", workspace=str(tmp_path), master_seed=5,
                        stability=False, targets=["particle_temperature_C", "porosity_pct"],
                        policy_overrides=fast_policy))
    r = res["results"]["particle_temperature_C"]
    assert r["tier"] == "T1" and r["n"] == 48 and r["G"] == 12       # 144 行重复 → 48 个样品
    assert not r.get("blocked")
    irrelevant = {"secondary_laval_length_mm", "powder_injection_angle_deg", "traverse_speed_mm_s"}
    top3 = [x["feature"] for x in r["importance"][:3]]
    assert not (set(top3) & irrelevant), top3
    assert r["card"]["headline"]
    assert res["chain_cv"]["metrics"]["stage1"]
