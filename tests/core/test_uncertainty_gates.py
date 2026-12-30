# -*- coding: utf-8 -*-
"""A9、A11、A12、A13、A15、A16、A18、E8、E9、C9（底线）：区间、适用域、可靠门、账本。"""
import re
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import model_zoo as zoo
from src.core import gates as GT
from src.core import models as M
from src.core.domain import fit_domain
from src.core.ledger import Ledger
from src.core.narrative import numbers_in
from src.core.pipeline import RunConfig, run
from src.core.policy import load_policy
from src.core.uncertainty import build_cvplus, coverage
from tests import synth

P = load_policy()


def _cvplus(train, test, normalized, key="gp"):
    spec = zoo.get(key)
    X, y = train[["x"]], train["y"].to_numpy()
    folds = np.arange(len(X)) % 5
    models, oof, std = [], np.empty(len(X)), np.empty(len(X))
    for k in range(5):
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        est, _ = M.build(spec, "regression", ["x"], [], k)
        est.fit(X.iloc[tr], y[tr])
        models.append(est)
        oof[va] = est.predict(X.iloc[va])
        std[va] = M.predict_std(spec, est, X.iloc[va])
    fns = [(lambda Z, _e=e: M.predict_std(spec, _e, Z)) for e in models] if normalized else None
    cvp = build_cvplus(models, folds, y, oof, 0.10, std if normalized else None, fns)
    lo, hi, _ = cvp.interval(test[["x"]])
    return lo, hi


def test_a11_cvplus_coverage_and_normalized_width():
    """400 训练 / 4000 测试的异方差数据。单个 400 点训练集的实测覆盖率本身有约 ±0.02 的抽样波动，
    因此在 4 个独立构造的数据集上取平均来判断（降低蒙特卡洛噪声，不放宽阈值）。
    归一化区间需要能表达异方差的 σ̂：用 NGBoost（高斯过程 + 白噪声核的 σ̂ 近乎常数）。"""
    plain, norm, ratio, low_cov = [], [], [], []
    for seed in (6, 16, 26, 36):
        tr, te = synth.hetero(seed=seed)
        lo0, hi0 = _cvplus(tr, te, False, "gp")
        plain.append(coverage(lo0, hi0, te["y"])["coverage"])
        lo, hi = _cvplus(tr, te, False, "ngboost")
        lo2, hi2 = _cvplus(tr, te, True, "ngboost")
        norm.append(coverage(lo2, hi2, te["y"])["coverage"])
        low = (te["x"] < 0.3).to_numpy()
        ratio.append(np.mean((hi2 - lo2)[low]) / np.mean((hi - lo)[low]))
        low_cov.append(coverage(lo2[low], hi2[low], te["y"][low])["coverage"])
    assert 0.88 <= np.mean(plain) <= 0.92, plain        # 规范 A11：CV+ 覆盖率 0.88–0.92
    # 规范 A11 对归一化区间只要求「低噪声区宽度 < 0.8 倍且覆盖率仍达标」；
    # 「达标」按名义 90% 的下限 0.88 判定（偏保守的超覆盖不算失败，见 OPEN_QUESTIONS Q-010）
    assert np.mean(norm) >= 0.88, norm
    assert np.mean(ratio) < 0.8, ratio
    assert np.mean(low_cov) >= 0.88, low_cov


def test_a12_nested_gives_measured_coverage_else_untested(ws, fast_policy, tmp_path):
    df = synth.linear(n=40, groups=40)
    a = run(RunConfig(data=df, targets=["y"], workspace=str(tmp_path / "a"), master_seed=1, nested=True,
                      stability=False, tune=False, policy_overrides=fast_policy))
    b = run(RunConfig(data=df, targets=["y"], workspace=str(tmp_path / "b"), master_seed=1, nested=False,
                      stability=False, tune=False, policy_overrides=fast_policy))
    r4a = next(g for g in a["results"]["y"]["gates"] if g["gate"] == "R4")
    r4b = next(g for g in b["results"]["y"]["gates"] if g["gate"] == "R4")
    assert r4a["level"] in ("pass", "warn", "release") and r4a["details"]["n"] == 40
    assert r4b["level"] == "untested"


def test_a13_domain_in_out_newcat():
    df = synth.correlated()
    dom = fit_domain(df, ["a", "b"], ["cat"])
    test = pd.DataFrame({"a": [0.1, 1.0, 0.1], "b": [0.1, -1.0, 0.1], "cat": ["Al", "Al", "Fe"]})
    st = dom.assess(test)["status"].tolist()
    assert st == ["域内", "外推", "外推"]


def test_a9_five_batches_hard_block_with_report(ws):
    df = synth.few_batches(5)
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=1))
    r = res["results"]["y"]
    assert r["blocked"] and r["grade"]["grade"] == "D"
    assert any(g["gate"] == "R1" and g["level"] == "hard" for g in r["gates"])
    md = r["block_report"]["markdown"]
    for sec in ("1. 卡在哪道门", "2. 体检已确认的事实", "3. 补测建议", "4. 补齐后怎么重跑"):
        assert sec in md
    assert r["block_report"]["supplement"]["groups_needed"] == 1
    assert "leaderboard" not in r                                   # 无拟合结果 / 拟合图


def test_a10_ten_batches_candidates_tier_le2_or_foundation(ws, fast_policy):
    df = synth.few_batches(10)
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=1, stability=False,
                        policy_overrides=fast_policy))
    r = res["results"]["y"]
    assert "LOGO" in r["split"]
    for row in r["leaderboard"]:
        if row["cid"] in ("baseline", "ensemble"):
            continue
        spec = zoo.get(row["model"])
        assert spec.complexity_tier <= 2 or spec.is_foundation, row["model"]


def test_a15_physics_rules(ws, fast_policy):
    """empirical_hypothesis 被违背 → 冠军不变、只报告；first_principles 被过拟合树模型违背 → 移出并列集。"""
    from src.core.selection.tournament import EvalResult, decide
    from src.core.split import plan_split
    plan = plan_split(pd.Series([f"g{i}" for i in range(40)]), P, seed_fn=lambda *a: 1)
    rng = np.random.default_rng(0)
    fl = list(np.linspace(1, 2, 25))
    res = {"rf": EvalResult("rf", "rf", fold_losses=fl, metrics={"RMSE": 1.0}, tier=3),
           "ridge": EvalResult("ridge", "ridge", fold_losses=list(np.array(fl) + rng.normal(0, 0.01, 25)),
                               metrics={"RMSE": 1.0001}, tier=1)}
    d0 = decide(res, plan, 40)
    d1 = decide(res, plan, 40, physics_violators=set())          # empirical：不传 violators
    assert d0.champion == d1.champion == "ridge"
    res["et"] = EvalResult("et", "et", fold_losses=list(np.array(fl) + rng.normal(0, 0.01, 25)),
                           metrics={"RMSE": 0.9999}, tier=3)
    d2 = decide(res, plan, 40, physics_violators={"et"})
    assert "et" not in d2.tie_set and "et" in d2.removed_by_physics
    rr = [{"id": "MON-H", "evidence_level": "empirical_hypothesis", "verdicts": {"rf": "局部相反"}},
          {"id": "MON-F", "evidence_level": "first_principles", "verdicts": {"et": "局部相反", "rf": "支持"}}]
    g = GT.r8(rr, None, P)
    assert g.level == "warn" and "MON-H" in g.details["reported_only"]


def test_a16_leak_hits_and_whitelist(ws, fast_policy, tmp_path):
    conv, exact = synth.leak()
    r = run(RunConfig(data=conv, targets=["y"], workspace=str(tmp_path / "a"), master_seed=1, stability=False,
                      tune=False, policy_overrides=fast_policy))["results"]["y"]
    g = next(x for x in r["gates"] if x["gate"] == "R2")
    assert "y_K" in g["details"]["corr_hits"] and "y_K" in g["details"]["dropped"]
    r2 = run(RunConfig(data=exact, targets=["y"], workspace=str(tmp_path / "b"), master_seed=1, stability=False,
                       tune=False, policy_overrides=fast_policy))["results"]["y"]
    g2 = next(x for x in r2["gates"] if x["gate"] == "R2")
    assert g2["level"] == "release"
    wl = {"f1": "y = f1 + f2：同一组基础变量按公式派生（物理白名单）", "f2": "同上"}
    r3 = run(RunConfig(data=exact, targets=["y"], workspace=str(tmp_path / "c"), master_seed=1, stability=False,
                       tune=False, policy_overrides=fast_policy, mode="L3", whitelist=wl))
    g3 = next(x for x in r3["results"]["y"]["gates"] if x["gate"] == "R2")
    assert g3["level"] == "warn"
    led = Ledger(f"{tmp_path / 'c'}/ledger/ledger.sqlite")
    ev = [e for e in led.events(r3["run_id"], "decision") if "whitelist_applied" in e["payload"]]
    assert ev


def test_a18_append_only_triggers(tmp_path):
    led = Ledger(tmp_path / "l.sqlite")
    led.event("r1", "x", {"a": 1})
    led.add_override("r1", "y", "R3", "x" * 25)
    for sql in ("UPDATE events SET type='y'", "DELETE FROM events", "UPDATE overrides SET reason='z'",
                "DELETE FROM overrides", "DELETE FROM runs", "UPDATE gates SET level='pass'"):
        with pytest.raises(sqlite3.DatabaseError):
            led.conn.execute(sql) if "runs" not in sql and "gates" not in sql else _seed_and(led, sql)


def _seed_and(led, sql):
    led.add_run(id="r1", project_id="p", dataset_id="d", mode="L2", policy_version="v", domain_config_sha256="",
                code_commit="", env_lock_sha256="", master_seed=1, parent_run_id=None, protocol="v3", manifest="{}")
    from src.core.gates import GateResult
    led.add_gate("r1", "y", GateResult("R1", "pass"))
    led.conn.execute(sql)


def test_e9_grades_and_override_rules():
    def G(**lv):
        return [GT.GateResult(k, v) for k, v in lv.items()]
    a = GT.grade(G(R1="pass", R2="pass", R3="pass", R4="pass", R5="pass", R6="pass", R7="untested", R8="untested"),
                 "T3", True, 0.3, 0.5, None, [], P)
    b = GT.grade(G(R1="pass", R3="pass", R4="untested"), "T3", False, None, 0.5, None, [], P)
    c = GT.grade(G(R1="warn", R3="pass"), "T1", True, 0.1, 0.5, None, [], P)
    d = GT.grade(G(R1="pass", R3="release"), "T3", True, 0.1, 0.05, None, [], P)
    assert [x["grade"] for x in (a, b, c, d)] == ["A", "B", "C", "D"]
    ov = GT.grade(G(R1="pass", R3="release", R4="pass"), "T3", True, 0.1, 0.5, None, ["R3"], P)
    assert ov["label"] == "B（研究者覆盖）"
    rel = GT.GateResult("R3", "release")
    for mode in ("L1", "L2"):
        with pytest.raises(GT.OverrideDenied):
            GT.check_override(mode, rel, "这是一段足够长的放行理由，至少二十个字以上啊啊")
    with pytest.raises(GT.OverrideDenied):
        GT.check_override("L3", rel, "太短")
    with pytest.raises(GT.OverrideDenied):
        GT.check_override("L3", GT.GateResult("R1", "hard"), "这是一段足够长的放行理由，至少二十个字以上啊啊")
    assert GT.check_override("L3", rel, "这是一段足够长的放行理由，至少二十个字以上啊啊")


def test_e8_every_number_in_card_and_selection_is_in_ledger(ws, fast_policy):
    import json
    df = synth.linear(n=40, groups=40)
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=1, stability=False, tune=False,
                        policy_overrides=fast_policy))
    led = Ledger(f"{ws}/ledger/ledger.sqlite")
    facts = json.loads(led.events(res["run_id"], "facts")[0]["payload"])
    texts = {v["text"] for v in facts.values()}
    r = res["results"]["y"]
    body = " ".join(r["card"]["lines"]) + r["selection_text"]
    nums = numbers_in(body)
    allowed_template_consts = {"1", "90"}
    missing = [n for n in nums if n not in texts and n not in allowed_template_consts]
    assert not missing, missing


def test_c9_demo_cannot_enter_formal_project(ws):
    df = synth.linear(n=40, groups=40)
    with pytest.raises(PermissionError):
        run(RunConfig(data=df, targets=["y"], workspace=ws, is_demo=True, project_kind="formal"))


def test_r6_dual_narrative_categorical_top_features_and_climb_tip():
    from src.core.narrative import Facts, conclusion_card, lint, selection_text
    from src.core.selection.tournament import Decision, EvalResult
    res = {
        "knn": EvalResult("knn", "knn", metrics={"RMSE": 12.8}, tier=2, family="近邻"),
        "et": EvalResult("et", "et", metrics={"RMSE": 11.8}, tier=3, family="树集成"),
        "ridge": EvalResult("ridge", "ridge", metrics={"RMSE": 15.0}, tier=1, family="线性"),
    }
    dec = Decision(
        best="et", champion="knn", dual=["knn", "et"], tie_set=["et", "knn"],
        removed_by_physics=[],
        diffs={"et": {"mean_diff": 0.0, "se": 0.0, "tied": True, "n_se": 0.0},
               "knn": {"mean_diff": 1.0, "se": 1.2, "tied": True, "n_se": 0.83},
               "ridge": {"mean_diff": 3.2, "se": 1.0, "tied": False, "n_se": 3.2}},
        significance={}, ranking=["et", "knn", "ridge"],
    )
    facts = Facts()
    txt = selection_text(dec, res, {"knn": "K 近邻", "et": "极端随机树", "ridge": "岭回归"},
                         "regression", " μm", facts, None, "y")
    assert "两者复杂度相同" not in txt
    assert "未选极端随机树" not in txt
    assert not lint(txt)
    card = conclusion_card({
        "target": "y", "label": "y", "unit": " μm",
        "grade": {"grade": "B", "label": "B", "text": "可以使用，但必须注明局限"},
        "n_batches": 24, "n_samples": 580, "rmse": 11.8,
        "top_features": [("powder_type", None), ("arc_current_A", 1)],
        "selection": txt, "demo": False,
    }, facts)
    joined = " ".join(card["lines"])
    assert "powder_type（类别特征，不同类别间存在差异）" in joined
    assert not lint(joined)
    # 嵌套验证已完成时不再提示「可执行嵌套验证」
    tips_done = GT.how_to_climb("B", "T2", 24, P, nested_done=True)
    tips_todo = GT.how_to_climb("B", "T2", 24, P, nested_done=False)
    assert not any("嵌套验证" in t for t in tips_done)
    assert any("嵌套验证" in t for t in tips_todo)
