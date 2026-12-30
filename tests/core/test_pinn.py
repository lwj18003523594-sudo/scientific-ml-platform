# -*- coding: utf-8 -*-
"""V3.3 PINN：物理声明的汇总与校验、规划器上场条件、模型本身（单调 / 方程 / 可复现 / 模型包往返）。"""
import importlib.util
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.core import pinn_physics as PPH

HAS_TORCH = importlib.util.find_spec("torch") is not None
FEATS = ["arc_current_A", "spray_distance_mm", "Ar_flow_slpm"]


def _write(tmp_path, monkeypatch, rules, **extra):
    p = tmp_path / "physics.yaml"
    p.write_text(yaml.safe_dump({"rules": rules, **extra}, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("MLP_PINN_PHYSICS", str(p))
    return p


def test_disabled_rules_do_not_count(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, [{"id": "A", "target": "T", "kind": "monotone", "x": "arc_current_A", "dir": "正",
                                    "enabled": False}])
    ph = PPH.resolve("T", FEATS)
    assert ph["n_pde_rules"] == 0
    assert ph["ignored"][0]["id"] == "A" and "未启用" in ph["ignored"][0]["why"]


def test_enabled_rules_validated(tmp_path, monkeypatch):
    rules = [
        {"id": "M", "target": "T", "kind": "monotone", "x": "arc_current_A", "dir": "正", "enabled": True},
        {"id": "C", "target": "T", "kind": "curvature", "x": "spray_distance_mm", "shape": "凹", "enabled": True},
        {"id": "E", "target": "T", "kind": "equation", "expr": "D(y, spray_distance_mm) + k * y", "scale": 1.0,
         "constants": {"k": {"min": 0.0, "max": 1.0, "init": 0.1}}, "enabled": True},
        {"id": "X", "target": "T", "kind": "monotone", "x": "not_a_column", "dir": "正", "enabled": True},
        {"id": "BAD", "target": "T", "kind": "equation", "expr": "__import__('os').system('x')", "scale": 1,
         "enabled": True},
        {"id": "NOSCALE", "target": "T", "kind": "equation", "expr": "D(y, arc_current_A)", "enabled": True},
        {"id": "OTHER", "target": "V", "kind": "monotone", "x": "arc_current_A", "dir": "正", "enabled": True},
        {"id": "BC", "target": "T", "kind": "boundary", "at": {"spray_distance_mm": 0}, "min": 0, "enabled": True},
    ]
    _write(tmp_path, monkeypatch, rules, training={"epochs": 300, "hidden": [16], "bogus": 1})
    ph = PPH.resolve("T", FEATS)
    assert [r["id"] for r in ph["rules"]] == ["M", "C", "E", "BC"]
    assert ph["n_pde_rules"] == 3 and ph["n_bc_rules"] == 1
    why = {i["id"]: i["why"] for i in ph["ignored"]}
    assert set(why) == {"X", "BAD", "NOSCALE"}
    assert "不允许的函数调用" in why["BAD"] and "scale" in why["NOSCALE"]
    assert ph["training"] == {"epochs": 300, "hidden": [16]}           # 白名单外的键被丢弃
    assert ph["file_sha256"]
    log = PPH.for_log_target(ph)
    assert [r["id"] for r in log["rules"]] == ["M"]                     # 对数目标只保留单调项


def test_platform_rules_merged(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, [])
    guard = SimpleNamespace(version="g1", constraints=[SimpleNamespace(
        id="JET-04", kind="bound", var="V", min=0.0, max=1500.0, evidence_level="engineering_rule", basis="")])
    rules = [{"id": "MON-1", "x": "arc_current_A", "dir": 1, "evidence_level": "first_principles", "enforce": True},
             {"id": "MON-2", "x": "Ar_flow_slpm", "dir": 1, "evidence_level": "empirical_hypothesis", "enforce": False}]
    ph = PPH.resolve("V", FEATS, guard, rules)
    assert [(r["id"], r["kind"]) for r in ph["rules"]] == [("MON-1", "monotone"), ("JET-04", "bound")]
    assert ph["n_pde_rules"] == 1 and ph["guard_version"] == "g1"


def test_shipped_physics_file_is_all_disabled(monkeypatch):
    """平台规则：物理规律须研究者确认后才约束模型——随平台发布的 physics.yaml 不得默认启用任何条目。"""
    monkeypatch.delenv("MLP_PINN_PHYSICS", raising=False)
    cfg = yaml.safe_load(PPH.physics_file().read_text(encoding="utf-8"))
    assert cfg["rules"] and not any(r.get("enabled") for r in cfg["rules"])
    for t in ("particle_temperature_C", "particle_velocity_m_s"):
        assert PPH.resolve(t, FEATS + ["H2_flow_slpm"])["n_pde_rules"] == 0


def test_user_confirmed_rule_ids_enable_pinn_without_mutating_yaml(monkeypatch):
    """验证专家界面确认勾选的规则 ID 可按次激活 PINN 方程项，且不改写磁盘上的 physics.yaml。"""
    monkeypatch.delenv("MLP_PINN_PHYSICS", raising=False)
    all_feats = FEATS + ["H2_flow_slpm", "powder_d50_um"]
    cands = PPH.list_candidate_rules(targets=["particle_temperature_C", "melting_fraction_pct"], features=all_feats)
    ids = {c["id"] for c in cands if c["applicable"]}
    assert {"APS-T-I", "APS-T-H2", "APS-MF-I", "APS-MF-D50"} <= ids

    ph = PPH.resolve("particle_temperature_C", all_feats, enabled_ids=["APS-T-I", "APS-T-H2"])
    assert ph["n_pde_rules"] == 2
    assert ph["user_enabled_ids"] == ["APS-T-H2", "APS-T-I"]
    assert all("研究者确认" in r["source"] for r in ph["rules"])

    # 磁盘文件依然保持全部 enabled: false
    cfg = yaml.safe_load(PPH.physics_file().read_text(encoding="utf-8"))
    assert not any(r.get("enabled") for r in cfg["rules"])


@pytest.mark.skipif(not HAS_TORCH, reason="需要 torch")
def test_planner_admits_pinn_only_with_physics():
    import pandas as pd
    from src.core.policy import load_policy
    from src.core.selection.planner import data_profile, plan_candidates
    from src.core.selection.tournament import TaskData
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(32, 3)), columns=FEATS)
    td = TaskData("regression", "T", X, rng.normal(size=32), np.arange(32), FEATS, [], None)
    pol = load_policy()
    for n, expect in ((0, False), (2, True)):
        prof = {**data_profile(td), "n_pinn_rules": n}
        pl = plan_candidates(td, "T3", pol, profile=prof)
        e = [x for x in pl.entries if x["key"] == "pinn"][0]
        assert e["in"] is expect, e
        if not expect:
            assert "没有已启用的物理方程项" in e["why_out"]


def _phys(rules, feats=("a", "b", "c")):
    return {"target": "y", "features": list(feats), "rules": rules, "weights": {"pde": 5.0, "bc": 1.0}}


@pytest.mark.skipif(not HAS_TORCH, reason="需要 torch")
def test_monotone_rule_is_obeyed_off_sample():
    from src.model_zoo.plugins.pinn_model import PINNRegressor
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, size=(25, 3))
    y = 3 * X[:, 0] + np.sin(6 * X[:, 2]) + 0.6 * rng.normal(size=25)
    G = rng.uniform(-0.1, 1.1, size=(400, 3))

    def share(m):
        d = (m.predict(G + [0, 1e-3, 0]) - m.predict(G - [0, 1e-3, 0])) / 2e-3
        return float(np.mean(d >= -1e-3 * y.std() / X[:, 1].std()))
    free = PINNRegressor(random_state=3).fit(X, y)
    phys = PINNRegressor(physics=_phys([{"id": "M1", "kind": "monotone", "x": "b", "dir": 1}]), random_state=3).fit(X, y)
    assert share(phys) >= 0.85 and share(phys) > share(free) + 0.1
    assert set(phys.loss_history_) == {"total", "data", "pde"} and len(phys.loss_history_["total"]) == phys.epochs
    rep = phys.physics_report_[0]
    assert rep["id"] == "M1" and rep["n_points"] == 1024 and rep["satisfied_share"] >= 0.85
    assert [L["key"] for L in phys.architecture_["losses"]] == ["pde", "data"]


@pytest.mark.skipif(not HAS_TORCH, reason="需要 torch")
def test_equation_constant_is_learned():
    from src.model_zoo.plugins.pinn_model import PINNRegressor
    rng = np.random.default_rng(1)
    z, q = rng.uniform(40, 160, size=24), rng.uniform(0, 1, size=24)
    y = 50 + 200 * np.exp(-0.02 * z) + rng.normal(size=24)
    rule = {"id": "E1", "kind": "equation", "expr": "D(y, z) + k * (y - 50)", "relation": "=", "scale": 1.0,
            "constants": {"k": {"min": 0.001, "max": 0.1, "init": 0.05}}}
    m = PINNRegressor(physics=_phys([rule], ("z", "q")), epochs=1500, random_state=0).fit(np.c_[z, q], y)
    assert 0.015 < m.constants_["k"] < 0.03                              # 真值 0.02
    assert isinstance(m.constants_["k"], float)


@pytest.mark.skipif(not HAS_TORCH, reason="需要 torch")
def test_reproducible_and_package_roundtrip(tmp_path):
    from src.core import packages as P
    from src.model_zoo.plugins.pinn_model import PINNRegressor
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 3))
    y = X[:, 0] - 0.5 * X[:, 1]
    ph = _phys([{"id": "M1", "kind": "monotone", "x": "a", "dir": 1}, {"id": "B", "kind": "bound", "min": -10.0}])
    a = PINNRegressor(physics=ph, epochs=200, random_state=5).fit(X, y)
    b = PINNRegressor(physics=ph, epochs=200, random_state=5).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))                     # 同种子逐位一致
    assert ph["rules"][0] == {"id": "M1", "kind": "monotone", "x": "a", "dir": 1}   # 超参未被改动
    assert b"torch" not in pickle.dumps(a)                                 # 模型包里没有 torch 对象
    info = P.write_package(tmp_path / "p.mlpkg", objects={"m": a}, manifest={}, workspace=tmp_path)
    _, objs = P.load_package(info.path, workspace=tmp_path)
    assert np.array_equal(objs["m"].predict(X), a.predict(X))
