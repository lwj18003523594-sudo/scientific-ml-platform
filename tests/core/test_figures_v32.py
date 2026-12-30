# -*- coding: utf-8 -*-
"""V3.2 两段式出图：01_过程图（训练过程 + 按模型类型的思考过程图）与 02_结果图新增 ⑬ 预测场。

单元测试用手工构造的上下文（不跑流水线，几秒内完成）；最后一项用一次小运行检查结果包的目录结构。
每张图都检查：数字核对全部通过、四段图注齐全、600 dpi、图幅为 89 / 120 / 183 mm、CSV 行数与元数据一致。
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import paper_v3 as PV
from src import process_figures as PF
from src.core import models as M

CFG = PF.load_cfg()


def _pipe(model, num, scale=False):
    return Pipeline([("pre", M.preprocessor(SimpleNamespace(scale=scale), num, [])), ("model", model)])


def _data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"arc_current_A": rng.uniform(300, 620, n), "spray_distance_mm": rng.uniform(50, 150, n),
                      "H2_flow_slpm": rng.uniform(2, 12, n)})
    y = 2000 + 1.2 * X["arc_current_A"] - 3.0 * X["spray_distance_mm"] + 15 * X["H2_flow_slpm"] + rng.normal(0, 20, n)
    return X, y.to_numpy(float)


def _ctx(tmp_path, est, key, X, y, folds=None, fold_of=None, oof=None, n_groups=None, importance=None):
    num = list(X.columns)
    est.fit(X, y)
    o = pd.DataFrame({"row": np.arange(len(y)), "group": np.arange(len(y)).astype(str), "actual": y,
                      "oof": oof if oof is not None else est.predict(X)})
    r = {"task": "regression", "G": n_groups or len(y), "split": "5 折分组交叉验证 × 1 次重复",
         "importance": importance or [{"feature": c} for c in num], "decision": {"final": key}, "labels": {key: key}}
    ctx = PF.Ctx(t="particle_temperature_C", r=r, task="regression", run_dir=Path(tmp_path), man={"seeds": {"master_seed": 1}},
                 lang="zh", names=PV.Names("zh"), oof=o, X=X, num=num, cat=[], final=est, fold_of=fold_of,
                 objs={"domain": None, "cvplus_fold_models": folds}, x_note="测试")
    ctx.members = [PF.Member(key, key, key, est, folds)]
    return ctx


def _fw(tmp_path):
    return PV.FigureWriter(Path(tmp_path), "nature", {"run_id": "r"}, False, [], lang="zh", names=PV.Names("zh"))


def _check(md, tmp_path):
    assert all(a["ok"] for a in md["annotations"]), md["annotations"]
    s8 = md["s8"]
    assert s8["passed"] and s8["png_dpi_ok"] and s8["width_ok"] and s8["caption_complete"], s8
    assert set(md["caption_parts"]) == {"method", "result", "interp", "note"}
    csv = pd.read_csv(Path(tmp_path) / f"{md['figure_id']}.csv")
    assert len(csv) == md["csv_rows"] == md["n_points"]
    for ext in ("png", "svg", "pdf", "json"):
        assert (Path(tmp_path) / f"{md['figure_id']}.{ext}").exists()
    assert "<text" in (Path(tmp_path) / f"{md['figure_id']}.svg").read_text(encoding="utf-8")   # SVG 文字可编辑
    return csv


def _folds(est_factory, X, y, K=5):
    fold_of = np.arange(len(y)) % K
    folds, oof = [], np.empty(len(y))
    for k in range(K):
        tr, va = fold_of != k, fold_of == k
        e = est_factory().fit(X[tr], y[tr])
        folds.append(e)
        oof[va] = e.predict(X[va])
    return folds, fold_of, oof


# ---------------------------------------------------------------- 树
def test_decision_tree_figure_marks_feature_and_threshold(tmp_path):
    from sklearn.tree import DecisionTreeRegressor
    X, y = _data()
    est = _pipe(DecisionTreeRegressor(max_depth=4, random_state=0), list(X.columns))
    ctx = _ctx(tmp_path, est, "dt", X, y)
    md = PF.fig_tree(_fw(tmp_path), ctx, CFG, ctx.members[0], False)
    csv = _check(md, tmp_path)
    tr = est.named_steps["model"].tree_
    root = csv[csv["node_id"] == 0].iloc[0]
    assert root["feature"] == X.columns[tr.feature[0]] and np.isclose(root["threshold"], tr.threshold[0])
    assert md["kind"] == "M1 决策树结构" and csv["collapsed"].any()          # 超过 3 层折叠


def test_tree_threshold_back_to_original_units_when_scaled(tmp_path):
    from sklearn.tree import DecisionTreeRegressor
    X, y = _data()
    est = _pipe(DecisionTreeRegressor(max_depth=2, random_state=0), list(X.columns), scale=True)
    ctx = _ctx(tmp_path, est, "dt", X, y)
    csv = _check(PF.fig_tree(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    root = csv.iloc[0]
    assert X[root["feature"]].min() <= root["threshold"] <= X[root["feature"]].max()


def test_forest_representative_tree_importance_and_shap(tmp_path):
    from sklearn.ensemble import RandomForestRegressor
    X, y = _data()
    est = _pipe(RandomForestRegressor(n_estimators=30, min_samples_leaf=2, random_state=0), list(X.columns))
    ctx = _ctx(tmp_path, est, "rf", X, y)
    m = ctx.members[0]
    rep = _check(PF.fig_tree(_fw(tmp_path), ctx, CFG, m, False), tmp_path)
    assert rep["selection_rule"].iloc[0] == "min_rmse_to_forest"
    imp = _check(PF.fig_native_importance(_fw(tmp_path), ctx, CFG, m, False), tmp_path)
    assert np.isclose(imp["importance"].sum(), 1.0) or len(imp) < 3
    bee = _check(PF.fig_shap_beeswarm(_fw(tmp_path), ctx, CFG, m, False), tmp_path)
    per_row = bee.groupby("row").agg(b=("base_value", "first"), s=("row_shap_sum", "first"), o=("model_output", "first"))
    assert np.allclose(per_row["b"] + per_row["s"], per_row["o"], rtol=1e-6)                 # SHAP 可加性
    wf = _check(PF.fig_shap_waterfall(_fw(tmp_path), ctx, CFG, m, False), tmp_path)
    assert np.isclose(wf["base_value"].iloc[0] + wf["shap"].sum(), wf["model_output"].iloc[0], rtol=1e-6)


def test_xgb_loss_curve_reproduces_oof(tmp_path):
    from xgboost import XGBRegressor
    X, y = _data(60)
    num = list(X.columns)
    fac = lambda: _pipe(XGBRegressor(n_estimators=60, max_depth=3, learning_rate=0.1, random_state=0, n_jobs=1), num)  # noqa: E731
    folds, fold_of, oof = _folds(fac, X, y)
    ctx = _ctx(tmp_path, fac(), "xgb", X, y, folds, fold_of, oof)
    csv = _check(PF.fig_loss(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    assert set(csv["split"]) == {"train", "val"} and csv["iteration"].max() == 60
    tree = _check(PF.fig_tree(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    assert tree["op"].iloc[0] == "<"                                   # XGBoost 的分裂为严格小于


def test_loss_curve_refuses_fold_models_that_do_not_match_oof(tmp_path):
    from sklearn.ensemble import RandomForestRegressor
    X, y = _data()
    num = list(X.columns)
    fac = lambda: _pipe(RandomForestRegressor(n_estimators=20, random_state=0), num)  # noqa: E731
    folds, fold_of, oof = _folds(fac, X, y)
    ctx = _ctx(tmp_path, fac(), "rf", X, y, folds, fold_of, oof + 5.0)  # 折外预测被改动
    with pytest.raises(PV.FigureDataError):
        PF.fig_loss(_fw(tmp_path), ctx, CFG, ctx.members[0], False)


def test_non_iterative_model_skips_loss_curve_with_reason(tmp_path):
    from sklearn.linear_model import RidgeCV
    X, y = _data()
    num = list(X.columns)
    folds, fold_of, oof = _folds(lambda: _pipe(RidgeCV(), num, True), X, y)
    ctx = _ctx(tmp_path, _pipe(RidgeCV(), num, True), "ridge", X, y, folds, fold_of, oof)
    with pytest.raises(PF.Skip, match="非迭代"):
        PF.fig_loss(_fw(tmp_path), ctx, CFG, ctx.members[0], False)


def test_pinn_loss_components(tmp_path):
    from sklearn.linear_model import Ridge
    X, y = _data()
    est = _pipe(Ridge(), list(X.columns), True)
    ctx = _ctx(tmp_path, est, "pinn", X, y)
    est.named_steps["model"].loss_history_ = {"total": [3.0, 2.0, 1.2], "pde": [1.5, 1.0, 0.5],
                                              "bc": [1.0, 0.6, 0.4], "data": [0.5, 0.4, 0.3]}
    csv = _check(PF.fig_loss(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    assert set(csv["component"]) == {"total", "pde", "bc", "data"}


# ---------------------------------------------------------------- 线性 / SVM / GP / KNN
def test_linear_coefficients_reproduce_predictions(tmp_path):
    from sklearn.linear_model import RidgeCV
    X, y = _data()
    est = _pipe(RidgeCV(alphas=np.logspace(-3, 3, 13)), list(X.columns), True)
    ctx = _ctx(tmp_path, est, "ridge", X, y)
    csv = _check(PF.fig_coefficients(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    sc = est.named_steps["pre"].named_transformers_["num"].named_steps["scale"]
    Z = (X[list(csv["feature"])].to_numpy() - sc.mean_[[list(X.columns).index(f) for f in csv["feature"]]]) / \
        sc.scale_[[list(X.columns).index(f) for f in csv["feature"]]]
    assert np.allclose(Z @ csv["coef"].to_numpy() + csv["intercept"].iloc[0], est.predict(X))
    assert csv.loc[csv["feature"] == "spray_distance_mm", "coef"].iloc[0] < 0               # 方向与生成公式一致


def test_svm_boundary_marks_support_vectors(tmp_path):
    from sklearn.svm import SVR
    X, y = _data()
    est = _pipe(SVR(C=300.0, epsilon=5.0), list(X.columns), True)
    ctx = _ctx(tmp_path, est, "svr", X, y)
    csv = _check(PF.fig_svm(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    assert csv.loc[csv["layer"] == "sample", "support_vector"].astype(bool).sum() == len(est.named_steps["model"].support_)


def test_gp_band(tmp_path):
    from src.model_zoo.builtin import gp_reg
    X, y = _data(30)
    est = _pipe(gp_reg(0), list(X.columns), True)
    ctx = _ctx(tmp_path, est, "gp", X, y)
    csv = _check(PF.fig_gp(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    prof = csv[csv["layer"] == "profile"]
    assert (prof["upper"] > prof["mean"]).all() and np.allclose(prof["upper"] - prof["mean"],
                                                                  CFG["gp_band_z"] * prof["sd"])


def test_knn_prediction_recomputed_from_neighbours(tmp_path):
    from sklearn.neighbors import KNeighborsRegressor
    X, y = _data()
    est = _pipe(KNeighborsRegressor(n_neighbors=5, weights="distance"), list(X.columns), True)
    ctx = _ctx(tmp_path, est, "knn", X, y)
    csv = _check(PF.fig_knn(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    assert (csv["layer"] == "neighbor").sum() == 5


def test_model_kind_dispatch():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    assert PF.model_kind(_pipe(RandomForestRegressor(), ["a"])) == "forest"
    assert PF.model_kind(_pipe(RidgeCV(), ["a"])) == "linear"
    assert PF.model_kind(_pipe(SVR(), ["a"])) == "svm"
    assert PF.model_kind(_pipe(KNeighborsRegressor(), ["a"])) == "knn"
    assert "M4 SHAP 蜂群图" in PF.THINKING["boost"] and PF.THINKING["linear"] == ["M8 线性模型系数"]


# ---------------------------------------------------------------- 通用图与跳过规则
def test_learning_curve_skipped_for_32_rows_with_reason(tmp_path):
    from sklearn.linear_model import RidgeCV
    X, y = _data(32)
    ctx = _ctx(tmp_path, _pipe(RidgeCV(), list(X.columns), True), "ridge", X, y, n_groups=32)
    with pytest.raises(PF.Skip, match="N = 32"):
        PF.fig_learning_curve(_fw(tmp_path), ctx, CFG)


def test_learning_and_validation_curves_when_data_suffice(tmp_path):
    from sklearn.linear_model import RidgeCV
    X, y = _data(80)
    num = list(X.columns)
    fac = lambda: _pipe(RidgeCV(alphas=np.logspace(-3, 3, 13)), num, True)  # noqa: E731
    folds, fold_of, oof = _folds(fac, X, y)
    ctx = _ctx(tmp_path, fac(), "ridge", X, y, folds, fold_of, oof, n_groups=80)
    lc = _check(PF.fig_learning_curve(_fw(tmp_path), ctx, CFG), tmp_path)
    assert sorted(lc["fraction"].unique()) == sorted(CFG["learning_curve_fractions"])
    vc = _check(PF.fig_validation_curve(_fw(tmp_path), ctx, CFG, ctx.members[0], False), tmp_path)
    assert vc["value"].nunique() == 7                                   # ridge 的有界调参空间 7 个 α


def test_pdp(tmp_path):
    from sklearn.linear_model import RidgeCV
    X, y = _data()
    ctx = _ctx(tmp_path, _pipe(RidgeCV(), list(X.columns), True), "ridge", X, y)
    csv = _check(PF.fig_pdp(_fw(tmp_path), ctx, CFG), tmp_path)
    assert set(csv["layer"]) == {"pd", "ice", "data"}


def test_pinn_architecture_from_design(tmp_path):
    design = PF.load_pinn_design(PF.ROOT / "config" / "pinn" / "example_jet_field.yaml")
    md = PF.draw_pinn_architecture(_fw(tmp_path), design)
    csv = _check(md, tmp_path)
    assert ((csv["element"] == "node") & (csv["layer"] == "input")).sum() == 3
    assert (csv["element"] == "loss").sum() == 3
    assert (Path(tmp_path) / "p5_pinn_architecture.tex").read_text(encoding="utf-8").count(r"\node") >= 10


def test_caption_wording_check_flags_forbidden_words(tmp_path):
    fw = _fw(tmp_path)
    fig, ax = fw.new()
    ax.plot([0, 1], [0, 1])
    md = fw.save(fig, ax, "x", "x", pd.DataFrame({"a": [0, 1]}), "", 2,
                 parts=PV.caption4(fw.T, "方法", "结果显著更好", "解读", "说明"))
    assert md["s8"]["caption_wording_ok"] is False and md["s8"]["passed"] is False


def test_figure_log_markdown_lists_reasons():
    log = PF.FigureLog()
    log.skip(PF.PART1, "y", "P4 学习曲线", "数据量不足：样品数 N = 32")
    assert "N = 32" in log.markdown() and "01_过程图" in log.markdown()


def test_field_prefers_continuous_axes_and_names_pretty_unit(tmp_path):
    from sklearn.linear_model import RidgeCV
    rng = np.random.default_rng(1)
    n = 40
    X = pd.DataFrame({
        "arc_current_A": rng.choice([500.0, 600.0, 700.0], size=n),   # 仅 3 个离散档
        "plume_x_mm": rng.uniform(-10, 10, n),                         # 连续轴
        "plume_y_mm": rng.uniform(-8, 8, n),                           # 连续轴
    })
    y = 200 + 0.2 * X["arc_current_A"] - 5 * X["plume_x_mm"] + 3 * X["plume_y_mm"] + rng.normal(0, 2, n)
    est = _pipe(RidgeCV(), list(X.columns), True)
    ctx = _ctx(tmp_path, est, "ridge", X, y.to_numpy(float),
               importance=[{"feature": "arc_current_A"}, {"feature": "plume_x_mm"}, {"feature": "plume_y_mm"}])
    md = PF.fig_field(_fw(tmp_path), ctx, CFG)
    csv = _check(md, tmp_path)
    assert set([csv["x1_feature"].iloc[0], csv["x2_feature"].iloc[0]]) == {"plume_x_mm", "plume_y_mm"}
    # 单位排版与前缀清理、标签折行不把星号孤立到新行
    names = PV.Names("zh")
    assert names.unit("target_particle_diameter_um") == "μm"
    assert not names.name("target_particle_diameter_um").lower().startswith("target")
    wrapped = PV._wrap_label("偏最小二乘 PLS 回归模型（线性） *")
    assert all(line.strip() != "*" for line in wrapped.splitlines())


# ---------------------------------------------------------------- 结果包目录（一次小运行）
@pytest.mark.slow
def test_result_package_has_two_parts(tmp_path, tiny_policy):
    from src.core.pipeline import RunConfig, run
    from tests import synth
    df = synth.linear(n=40, groups=40, noise=1.0)
    ws = str(tmp_path / "ws")
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=2, policy_overrides=tiny_policy, tune=False,
                        is_demo=True))
    rp = PV.build_result_package(res["run_dir"], "nature", workspace=ws)
    d = Path(rp["dir"])
    assert (d / "01_过程图").is_dir() and (d / "02_结果图").is_dir() and not (d / "figures").exists()
    assert (d / "出图日志.md").exists() and (d / "01_过程图" / "图注.md").exists() and (d / "02_结果图" / "图注.md").exists()
    assert rp["process_figures"] and not rp["process_errors"], rp["process_errors"]
    for m in rp["figures"] + rp["process_figures"]:
        part = "02_结果图" if m in rp["figures"] else "01_过程图"
        assert (d / part / f"{m['figure_id']}.png").exists()
        assert m["s8"]["passed"], (m["figure_id"], m["s8"])
    import zipfile
    names = zipfile.ZipFile(rp["zip"]).namelist()
    assert any(n.startswith("01_过程图/") for n in names) and any(n.startswith("02_结果图/") for n in names)
