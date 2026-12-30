# -*- coding: utf-8 -*-
"""A2、A7、A8、A14、A15、A17、E6、E7、D8：选模协议。"""
import numpy as np
import pandas as pd
import pytest

from src import model_zoo as zoo
from src.core.pipeline import RunConfig, run
from src.core.policy import load_policy
from src.core.seeds import derive
from src.core.selection.nested import nested_cv
from src.core.selection.planner import data_profile, plan_candidates
from src.core.selection.tournament import Candidate, TaskData, decide, evaluate
from src.core.split import make_split_table, plan_split
from src.core import models as M
from tests import synth

P = load_policy()


def _td(df, target="y", group="batch_id"):
    feats = [c for c in df.columns if c not in (target, group)]
    num, cat = M.split_types(df, feats)
    return TaskData("regression", target, M.prepare_X(df, num, cat), df[target].to_numpy(float),
                    df[group].astype(str).to_numpy(), num, cat)


def _table(td, seed=3):
    plan = plan_split(td.groups, P, td.task, lambda *a: derive(seed, *a))
    return make_split_table(td.groups, plan, td.y)


def test_a2_condition_effect_grouped_r2_low_random_inflated(ws):
    df = synth.condition_effect()
    td = _td(df)
    tab = _table(td)
    r = evaluate(Candidate("rf", zoo.get("rf")), td, tab, lambda *a: derive(1, *a))
    assert r.metrics["R2"] < 0.1
    # 随机划分的虚高对照（同一模型、按行随机分折）
    from sklearn.model_selection import KFold
    oof = np.empty(td.n)
    for tr, va in KFold(5, shuffle=True, random_state=0).split(td.X):
        est, _ = M.build(zoo.get("rf"), "regression", td.num, td.cat, 0)
        est.fit(td.X.iloc[tr], td.y[tr])
        oof[va] = est.predict(td.X.iloc[va])
    from sklearn.metrics import r2_score
    assert r2_score(td.y, oof) > 0.5


def test_a8_linear_data_selects_ridge(ws, fast_policy):
    df = synth.linear(n=60, groups=60)
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=1, stability=False, tune=False,
                        policy_overrides=fast_policy))
    d = res["results"]["y"]["decision"]
    assert d["champion"] == "ridge"


def test_a8_near_identical_same_tier_gives_dual_recommendation():
    rng = np.random.default_rng(0)
    from src.core.selection.tournament import EvalResult
    plan = plan_split(pd.Series([f"g{i}" for i in range(40)]), P, seed_fn=lambda *a: derive(2, *a))
    base = rng.uniform(1, 2, 25)
    a = EvalResult("rf", "rf", fold_losses=list(base), metrics={"RMSE": 1.500}, tier=3, family="树集成")
    b = EvalResult("et", "et", fold_losses=list(base + rng.normal(0, 0.001, 25)), metrics={"RMSE": 1.501},
                   tier=3, family="树集成")
    c = EvalResult("xgb", "xgb", fold_losses=list(base + 1.0), metrics={"RMSE": 2.5}, tier=4, family="树集成")
    dec = decide({"rf": a, "et": b, "xgb": c}, plan, 40)
    assert sorted(dec.dual) == ["et", "rf"]
    assert "xgb" not in dec.tie_set


def test_a7_pure_noise_nested_r2_low_and_r3_release(ws, fast_policy):
    df = synth.pure_noise(n=60)
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=2, nested=True, stability=False,
                        tune=False, policy_overrides=fast_policy))
    r = res["results"]["y"]
    assert r["nested"]["metrics"]["R2"] <= 0.05
    r3 = next(g for g in r["gates"] if g["gate"] == "R3")
    assert r3["level"] == "release"
    assert r["grade"]["grade"] == "D"


def test_a14_one_true_feature_importance(ws, fast_policy):
    df = synth.one_feature()
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=3, stability=False, tune=False,
                        policy_overrides=fast_policy))
    imp = res["results"]["y"]["importance"]
    assert imp[0]["feature"] == "x2"
    # 指标为 RMSE 上升量；换算为相对目标标准差的比例后，其余特征 < 0.02
    sd = df["y"].std()
    assert all(abs(r["importance"]) / sd < 0.02 for r in imp[1:])


def test_a17_same_run_twice_bitwise_identical(ws, fast_policy, tmp_path):
    df = synth.linear(n=40, groups=40)
    kw = dict(data=df, targets=["y"], master_seed=9, stability=False, tune=False, policy_overrides=fast_policy)
    r1 = run(RunConfig(workspace=str(tmp_path / "a"), **kw))
    r2 = run(RunConfig(workspace=str(tmp_path / "b"), **kw))
    o1 = pd.read_csv(f"{r1['run_dir']}/oof_y.csv")
    o2 = pd.read_csv(f"{r2['run_dir']}/oof_y.csv")
    assert (o1["oof"].to_numpy() == o2["oof"].to_numpy()).all()


def _plan_for(df):
    td = _td(df)
    prof = data_profile(td)
    return plan_candidates(td, plan_split(td.groups, P).tier, P, profile=prof)


def test_e6_planner_rules():
    col = _plan_for(synth.collinear())
    reasons = {e["key"]: e["reason"] for e in col.entries}
    assert "共线性" in reasons.get("pls", "") and "共线性" in reasons.get("ard", "")
    cat = _plan_for(synth.categorical_heavy())
    assert "CatBoost" in {e["key"]: e["reason"] for e in cat.entries}.get("catboost", "")
    mis = _plan_for(synth.missing_heavy())
    r = {e["key"]: e["reason"] for e in mis.entries}
    assert "缺失" in r.get("hgb", "") and "缺失" in r.get("xgb", "")
    for pl in (col, cat, mis):
        keys = {e["key"] for e in pl.entries}
        assert {"ridge", "rf", "xgb", "tabicl"} <= keys          # 必选基线始终在场（未安装时记录原因）


def test_ensemble_row_is_not_marked_manual_and_stays_out_of_contest():
    """并列集成不参加冠军评选，但它不是人工指定的模型：排行榜「人工指定」只标 L3 手动模型（规范第 5 节）。"""
    from src.core.selection.tournament import EvalResult, decide, leaderboard
    fl = [1.0, 1.1, 0.9, 1.0]
    res = {"ridge": EvalResult("ridge", "ridge", fold_losses=fl, metrics={"RMSE": 1.0}, tier=1, family="线性"),
           "svr": EvalResult("svr", "svr", fold_losses=[x + 0.5 for x in fl], metrics={"RMSE": 1.5}, tier=2,
                             family="核方法", manual=True),
           "ensemble": EvalResult("ensemble", "ensemble", fold_losses=[x - 0.5 for x in fl], metrics={"RMSE": 0.5},
                                  tier=1, family="集成", in_contest=False)}
    plan = type("P", (), {"kind": "group_kfold", "n_splits": 4, "n_repeats": 1, "test_frac": 0.25})()
    dec = decide(res, plan, 40)
    assert dec.champion == "ridge" and "ensemble" not in dec.ranking and "svr" not in dec.ranking
    lb = leaderboard(res, EvalResult("baseline", "baseline", metrics={"RMSE": 2.0}), dec, {}).set_index("cid")
    assert lb.loc["ensemble", "人工指定"] is False or not lb.loc["ensemble", "人工指定"]
    assert bool(lb.loc["svr", "人工指定"]) is True


def test_e7_ensemble_adopted_only_when_nested_helps():
    """两个误差独立、水平相当的模型 → 嵌套中集成更好；单冠军已足够时 → 不采用。"""
    rng = np.random.default_rng(5)
    n = 120
    X = rng.normal(0, 1, (n, 2))
    # y 同时含线性部分与阶跃部分：岭回归擅长前者，树模型擅长后者，两者误差近似独立
    y = 2 * X[:, 0] + 3 * (X[:, 1] > 0) + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "y": y, "batch_id": [f"b{i}" for i in range(n)]})
    td = _td(df)
    tab = _table(td, 4)
    cands = [Candidate("ridge", zoo.get("ridge")), Candidate("rf", zoo.get("rf"))]
    out = nested_cv(cands, td, tab, P, lambda *a: derive(4, *a), tie_mult=10.0,
                    ens_cfg={"max_members": 3, "min_families": 2})
    assert out["ensemble"]["used_in_folds"] > 0
    assert out["ensemble"]["adopt"] is True
    lin = synth.linear(n=60, groups=60, noise=0.1)
    td2 = _td(lin)
    out2 = nested_cv(cands, td2, _table(td2, 5), P, lambda *a: derive(5, *a), tie_mult=1.0,
                     ens_cfg={"max_members": 3, "min_families": 2})
    assert out2["ensemble"]["adopt"] is False


def test_decide_prevents_variance_paradox_and_tier_leapfrog():
    """回归测试：更差且方差更大的模型不得借膨胀的标准误反超同档/更优的已落选模型。"""
    from src.core.selection.tournament import EvalResult
    plan = type("P", (), {"kind": "group_kfold", "n_folds": 5, "n_repeats": 5})()
    rng = np.random.default_rng(42)
    bl = 20.0 + rng.normal(0, 2.0, 25)
    # ridge (tier 1) 稳定落后 best 约 2.8，n_se > 1 → 落选
    fl_ridge = bl + 2.8 + rng.normal(0, 1.5, 25)
    # pls (tier 1) 损失更差（+3.0），但方差大到把 diff_se 拉大，旧规则会让 pls 混进 tie_set 并反超 ridge
    fl_pls = bl + 2.5 + np.r_[np.full(20, -1.0), np.full(5, 16.5)]
    # knn (tier 2) 灾难性离群折（RMSE 40+），旧规则中其巨大方差同样把 diff_se 拉到 > mean_diff
    fl_knn = bl + np.r_[np.full(20, 2.0), np.full(5, 70.0)]
    res = {
        "tabpfn": EvalResult("tabpfn", "tabpfn", oof=np.zeros((5, 50)), fold_losses=list(bl),
                             metrics={"RMSE": 24.5}, tier=5, family="基础模型"),
        "ridge": EvalResult("ridge", "ridge", oof=np.zeros((5, 50)), fold_losses=list(fl_ridge),
                            metrics={"RMSE": 26.3}, tier=1, family="线性"),
        "pls": EvalResult("pls", "pls", oof=np.zeros((5, 50)), fold_losses=list(fl_pls),
                          metrics={"RMSE": 27.4}, tier=1, family="线性"),
        "knn": EvalResult("knn", "knn", oof=np.zeros((5, 50)), fold_losses=list(fl_knn),
                          metrics={"RMSE": 40.6}, tier=2, family="近邻"),
    }
    dec = decide(res, plan, 580)
    assert "pls" not in dec.tie_set
    assert "knn" not in dec.tie_set
    assert dec.champion == "tabpfn"


def test_nested_inner_avoids_logo_explosion_when_outer_is_kfold():
    """外层为 5 折分组（G=24）时，内层 G_sub=19 应保持 5 折分组而非退化为 19 折 LOGO。"""
    from src.core.selection.nested import _inner_table
    rng = np.random.default_rng(0)
    n = 190
    df = pd.DataFrame({"x0": rng.normal(size=n), "y": rng.normal(size=n),
                       "batch_id": [f"b{i // 10}" for i in range(n)]})
    td = _td(df)
    itab = _inner_table(td, P, lambda *a: derive(1, *a), 0, outer_kind="group_kfold")
    assert itab.plan.kind == "group_kfold" and itab.plan.n_folds == 5 and itab.plan.n_repeats == 1


def test_svr_y_handles_large_scale_target_and_cross_family_ensemble(tmp_path):
    """目标标准化自适应 SVR+ 在高量纲非线性目标上不欠拟合、可签名打包，且跨家族并列集成优先去重。"""
    from src.core.packages import load_package, write_package
    from src.core.selection.nested import _ensemble_members
    from src.core.selection.tournament import Decision, EvalResult
    rng = np.random.default_rng(7)
    n = 80
    X = pd.DataFrame({"x0": rng.uniform(-2, 2, n), "x1": rng.uniform(-2, 2, n)})
    y = 2500.0 + 180.0 * np.sin(X["x0"].to_numpy()) + 90.0 * (X["x1"].to_numpy() ** 2) + rng.normal(0, 8, n)
    est, _ = M.build(zoo.get("svr_y"), "regression", ["x0", "x1"], [], 1)
    est.fit(X.iloc[:60], y[:60])
    pred = est.predict(X.iloc[60:])
    r2 = 1.0 - float(np.sum((y[60:] - pred) ** 2) / np.sum((y[60:] - y[60:].mean()) ** 2))
    assert r2 > 0.90, r2
    # 签名打包与受限反序列化白名单核验
    pkg_p = tmp_path / "svr_y.mlpkg"
    write_package(pkg_p, objects={"final": est}, manifest={"target": "y"}, workspace=tmp_path)
    _, objs = load_package(pkg_p, tmp_path)
    assert np.allclose(objs["final"].predict(X.iloc[60:]), pred)
    # 跨家族并列集成优先去重：et+tuned(树)、et(树)、tabicl(基础模型)、svr_y(核方法) → 选三个不同家族
    res = {
        "et+tuned": EvalResult("et+tuned", "et", metrics={"RMSE": 11.5}, tier=3, family="树集成"),
        "et": EvalResult("et", "et", metrics={"RMSE": 11.6}, tier=3, family="树集成"),
        "tabicl": EvalResult("tabicl", "tabicl", metrics={"RMSE": 11.7}, tier=5, family="表格基础模型"),
        "svr_y": EvalResult("svr_y", "svr_y", metrics={"RMSE": 11.8}, tier=2, family="核方法"),
    }
    dec = Decision("et+tuned", "svr_y", [], list(res), [], {}, {}, list(res))
    assert _ensemble_members(dec, res, max_members=3, min_families=2) == ["et+tuned", "tabicl", "svr_y"]
