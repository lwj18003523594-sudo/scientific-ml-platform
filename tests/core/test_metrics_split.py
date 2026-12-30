# -*- coding: utf-8 -*-
"""A1、A2、A3、A9、A10、K1、D2、D7、D13：指标、统一划分、分级表、种子派生。"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, balanced_accuracy_score

from src.core.metrics import brier, clf_metrics, reg_metrics
from src.core.policy import load_policy, tier_for
from src.core.seeds import SeedLog, derive
from src.core.split import LeakageError, assert_disjoint, make_split_table, plan_split
from tests import synth

P = load_policy()


def test_a1_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=50), rng.normal(size=50)
    m = reg_metrics(y, p)
    assert abs(m["RMSE"] - mean_squared_error(y, p) ** 0.5) <= 1e-9 * abs(m["RMSE"])
    assert abs(m["R2"] - r2_score(y, p)) <= 1e-9 * max(1, abs(m["R2"]))
    assert abs(m["MAE"] - mean_absolute_error(y, p)) <= 1e-9 * m["MAE"]
    yc = rng.integers(0, 3, 60)
    P3 = rng.dirichlet([1, 1, 1], 60)
    cm = clf_metrics(yc, P3)
    assert abs(cm["Balanced_Accuracy"] - balanced_accuracy_score(yc, P3.argmax(1))) < 1e-12
    onehot = np.eye(3)[yc]
    assert abs(cm["Brier"] - np.mean(((P3 - onehot) ** 2).sum(1))) < 1e-12


@pytest.mark.parametrize("G,N,tier", [(5, 20, "T0"), (6, 9, "T0"), (6, 30, "T1"), (14, 40, "T1"),
                                       (15, 40, "T2"), (29, 60, "T2"), (30, 60, "T3"), (50, 100, "T4")])
def test_d7_single_tier_table(G, N, tier):
    assert tier_for(G, N, P) == tier


def test_a10_ten_batches_use_logo():
    df = synth.few_batches(10)
    plan = plan_split(df["batch_id"], P)
    assert plan.tier == "T1" and plan.kind == "logo" and plan.n_folds == 10


def test_t2_logo_or_repeated():
    g20 = pd.Series([f"B{i % 20}" for i in range(60)])
    g25 = pd.Series([f"B{i % 25}" for i in range(75)])
    assert plan_split(g20, P).kind == "logo"
    p25 = plan_split(g25, P, seed_fn=lambda *a: derive(7, *a))
    assert p25.kind == "group_kfold" and p25.n_folds == 5 and p25.n_repeats == 5


def test_k1_group_kfold_never_leaks_and_is_balanced():
    g = pd.Series(np.repeat([f"B{i:02d}" for i in range(37)], np.arange(1, 38) % 5 + 1))
    plan = plan_split(g, P, seed_fn=lambda *a: derive(11, *a))
    tab = make_split_table(g, plan)
    tab.assert_no_leak()
    for r in range(tab.folds.shape[0]):
        sizes = np.bincount(tab.folds[r])
        assert sizes.max() - sizes.min() <= 5
    # 不同重复的划分不同
    assert not np.array_equal(tab.folds[0], tab.folds[1])


def test_a3_defective_splitter_is_hard_blocked():
    g = np.array(["A", "A", "B", "B", "C", "C"])
    tr, va = np.array([0, 2, 4]), np.array([1, 3, 5])          # 故意让同批次跨折
    with pytest.raises(LeakageError):
        assert_disjoint(g, tr, va)


def test_d13_seed_derivation_deterministic_and_distinct():
    a, b = derive(123, "model", "xgb", 0, 1), derive(123, "model", "xgb", 0, 1)
    assert a == b
    assert derive(123, "model", "xgb", 0, 2) != a
    assert derive(124, "model", "xgb", 0, 1) != a
    log = SeedLog(5)
    log("split", 0)
    assert "split/0" in log.to_dict()["derived"]


def test_d2_same_rules_for_all_workspaces():
    """D2：通用与喷涂两类数据走同一个 plan_split（不存在第二套划分代码）。"""
    import src.core.split as S
    import inspect
    src = inspect.getsource(S)
    assert "LeaveOneOut" not in src and "KFold(" not in src.replace("StratifiedGroupKFold(", "")
