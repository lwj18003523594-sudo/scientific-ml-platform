# -*- coding: utf-8 -*-
"""A4、A5、A6、E2、E3、E4、E5、D9：层级、聚合、单位、量纲、安全表达式、数据医生、合并规则。"""
import numpy as np
import pandas as pd
import pytest

from src.core.data import doctor as DOC
from src.core.data.hierarchy import aggregate_replicates, check_sample_batch
from src.core.data.roles import infer_roles
from src.core.data.store import DatasetStore
from src.core.data.units import DimensionError, convert, infer_dims, parse_dims, parse_numeric_text
from src.physics_guard.expr import ExprError
from tests import synth


def test_a4_replicate_aggregation_mean_sd_n():
    df = pd.DataFrame({"sample_id": ["s1", "s1", "s1", "s2", "s2"], "batch_id": ["b1"] * 3 + ["b2"] * 2,
                       "x": [1.0, 1.0, 1.0, 2.0, 2.0], "y": [1.0, 2.0, 3.0, 10.0, 14.0]})
    agg = aggregate_replicates(df, "sample_id", ["x", "y"], [], ["batch_id"], ["y"])
    f = agg.frame.set_index("sample_id")
    assert agg.n_samples == 2
    assert f.loc["s1", "y"] == 2.0 and f.loc["s2", "y"] == 12.0
    assert abs(f.loc["s1", "y__sd"] - 1.0) < 1e-12 and abs(f.loc["s2", "y__sd"] - np.std([10, 14], ddof=1)) < 1e-12
    assert f.loc["s1", "y__n"] == 3 and f.loc["s2", "y__n"] == 2
    assert agg.sigma_cols == {"y": "y__sd"}


def test_a4_sample_in_two_batches_is_detected():
    df = pd.DataFrame({"sample_id": ["s1", "s1", "s2"], "batch_id": ["b1", "b2", "b2"], "y": [1, 2, 3]})
    c = check_sample_batch(df, "sample_id", "batch_id")
    assert c and c[0]["sample"] == "s1" and c[0]["batches"] == ["b1", "b2"]


def test_a5_conversions_whitelist_only():
    assert np.allclose(convert([0.0, 100.0], "°C", "K"), [273.15, 373.15])
    assert np.allclose(convert([1.5], "kW", "W"), [1500.0])
    with pytest.raises(ValueError):
        convert([1.0], "psi", "Pa")


def test_a5_reynolds_number_dimension_ok_and_bad_expression_rejected():
    dims = {"rho": parse_dims("kg/m3"), "v": parse_dims("m/s"), "L": parse_dims("m"), "mu": parse_dims("Pa·s"),
            "P1": parse_dims("W"), "standoff": parse_dims("mm")}
    assert infer_dims("rho * v * L / mu", dims) == parse_dims("-")
    with pytest.raises(DimensionError):
        infer_dims("P1 + standoff", dims)
    with pytest.raises(DimensionError):
        infer_dims("log(standoff)", dims)


@pytest.mark.parametrize("expr", ["__import__('os')", "x.__class__", "x[0]", "(lambda: 1)()", "open('f')"])
def test_a6_unsafe_expressions_rejected(expr):
    with pytest.raises((ExprError, DimensionError)):
        infer_dims(expr, {"x": parse_dims("-")})


def test_text_number_parsing():
    assert parse_numeric_text("约 200") == (200.0, "approx", None)
    assert parse_numeric_text("200±5") == (200.0, "pm", 5.0)
    v, kind, lim = parse_numeric_text("<0.1")
    assert np.isnan(v) and kind == "censored_low" and lim == 0.1
    assert parse_numeric_text("１２３")[0] == 123.0
    assert parse_numeric_text("2,588.6")[0] == 2588.6
    assert parse_numeric_text("N/A")[1] == "na"


def test_e2_dirty_table_every_problem_found_and_fix_versions(tmp_path):
    df = synth.dirty_table()
    roles = {"batch_id": "batch", "material": "feature", "power_kW": "feature", "thickness_mm": "feature",
             "hardness_HV": "target", "impurity_pct": "feature"}
    rep = DOC.examine(df, roles)
    checks = {i.check for i in rep.issues}
    codes = {i.code for i in rep.issues}
    assert "E-DOC-010" in codes                          # <0.1 删失
    assert "E-DOC-012" in codes                          # 约 200 / 全角数字
    assert "E-DOC-041" in codes                          # 合并单元格造成的缺批次号
    assert "E-DOC-050" in codes                          # Al / al / 铝
    assert "E-DOC-060" in codes                          # 重复行
    assert "E-DOC-022" in codes                          # 表头 mm 但取值 0–1
    fixed, changes, q = DOC.apply_fixes(df, rep)
    # <0.1 被标为删失而非 0.1
    assert fixed.loc[5, "impurity_pct__censored"] == True and np.isnan(fixed.loc[5, "impurity_pct"])  # noqa: E712
    assert fixed.loc[2, "hardness_HV"] == 200.0 and fixed.loc[7, "hardness_HV"] == 560.0
    store = DatasetStore(tmp_path)
    a = store.put(df)
    b = store.put(fixed, parent_id=a.id, changes=changes)
    assert a.id != b.id and store.record(b.id).parent_id == a.id


def test_e3_kelvin_or_9000_in_celsius_column_is_must():
    rng = np.random.default_rng(1)
    t = rng.normal(2200, 40, 30)
    t[4] = t[4] + 273.15
    t[9] = 9000
    df = pd.DataFrame({"particle_temperature_C": t, "x": rng.normal(size=30)})
    rep = DOC.examine(df, {"particle_temperature_C": "target", "x": "feature"},
                      bounds={"particle_temperature_C": {"min": 1000, "max": 3500}})
    rows = {r for i in rep.must for r in i.rows if i.column == "particle_temperature_C"}
    assert {4, 9} <= rows


def test_e4_source_shift_is_reported():
    df = synth.two_sources()
    roles = {"current_A": "feature", "distance_mm": "feature", "particle_temperature_C": "target",
             "source_id": "source"}
    rep = DOC.examine(df, roles)
    assert any(i.code == "E-DOC-070" for i in rep.issues)


def test_e5_merge_rules():
    a, b = pd.DataFrame({"x": [1]}), pd.DataFrame({"x": [2]})
    with pytest.raises(ValueError, match="口径"):
        DOC.merge_datasets({"torchA": a, "torchB": b}, {"torchA": {"torch": "A"}, "torchB": {"torch": "B"}})
    with pytest.raises(ValueError, match="仿真"):
        DOC.merge_datasets({"exp": a, "cfd": b}, {"exp": {"data_origin": "experimental"},
                                                   "cfd": {"data_origin": "cfd"}}, context_column="src")
    m = DOC.merge_datasets({"torchA": a, "torchB": b}, {"torchA": {"torch": "A"}, "torchB": {"torch": "B"}},
                           context_column="torch")
    assert list(m["torch"]) == ["torchA", "torchB"]


def test_double_entry_compare():
    a = pd.DataFrame({"id": [1, 2], "v": [1.0, 2.0]})
    b = pd.DataFrame({"id": [1, 2], "v": [1.0, 2.5]})
    diff = DOC.compare_double_entry(a, b, key="id")
    assert len(diff) == 1 and diff.iloc[0]["列"] == "v"


def test_roles_inference_names():
    df = pd.DataFrame({"experiment_id": ["a", "b", "c"], "batch_id": ["1", "1", "2"], "sample_id": ["s", "t", "u"],
                       "current_A": [1, 2, 3], "particle_temperature_C": [1.0, 2.0, 3.0], "y_std": [0.1, 0.1, 0.1]})
    r = infer_roles(df)
    assert r["batch_id"] == "batch" and r["sample_id"] == "sample" and r["experiment_id"] == "experiment"
    assert r["particle_temperature_C"] == "target" and r["current_A"] == "feature"


def test_dataset_store_is_readonly_and_parquet(tmp_path):
    import os
    store = DatasetStore(tmp_path)
    rec = store.put(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
    assert rec.path.endswith(".parquet")
    assert not os.access(rec.path, os.W_OK)
    assert store.load(rec.id)["a"].tolist() == [1, 2]


def test_kelvin_check_no_false_positive_on_multimaterial_batches_and_aggregates():
    rng = np.random.default_rng(7)
    # 两种粉末温度差 ~270°C（真实物理差异），按 batch_id 分组不应误报为开尔文
    t_ni = rng.normal(2350, 25, 60)
    t_al = rng.normal(2630, 35, 60)
    df = pd.DataFrame({
        "batch_id": [f"B{i // 10}" for i in range(120)],
        "powder_type": ["NiCrAlY"] * 60 + ["Al2O3"] * 60,
        "particle_temperature_C": np.r_[t_ni, t_al],
    })
    roles = {"batch_id": "batch", "powder_type": "feature", "particle_temperature_C": "target"}
    rep = DOC.examine(df, roles)
    assert not any(i.code == "E-DOC-020" for i in rep.issues)
    # 真正注入两行 +273.15 K 错误：检出且按列聚合为一条 Issue
    df2 = df.copy()
    df2.loc[3, "particle_temperature_C"] += 273.15
    df2.loc[75, "particle_temperature_C"] += 273.15
    rep2 = DOC.examine(df2, roles)
    k_issues = [i for i in rep2.issues if i.code == "E-DOC-020"]
    assert len(k_issues) == 1 and {3, 75} <= set(k_issues[0].rows)


def test_roles_inference_thermal_spray_targets_and_unselected_ignored(tmp_path, fast_policy):
    from src.core.pipeline import RunConfig, run
    rng = np.random.default_rng(4)
    n = 30
    df = pd.DataFrame({
        "batch_id": [f"b{i}" for i in range(n)],
        "powder_feed_g_min": rng.uniform(20, 40, n),
        "Ar_flow_slpm": rng.uniform(30, 50, n),
        "particle_velocity_m_s": rng.normal(200, 15, n),
        "particle_diameter_um": rng.normal(45, 5, n),
        "particle_flow_rate_s": rng.normal(100, 10, n),
        "coating_thickness_um": rng.normal(250, 20, n),
    })
    r = infer_roles(df)
    assert r["powder_feed_g_min"] == "feature" and r["Ar_flow_slpm"] == "feature"
    assert r["particle_diameter_um"] == "target" and r["particle_flow_rate_s"] == "target"
    assert r["coating_thickness_um"] == "target"
    # 仅选一个 target 时，其余推断出的 target 应置为 ignore 而非降级为 feature
    res = run(RunConfig(data=df, targets=["particle_velocity_m_s"], workspace=str(tmp_path / "ws"),
                        master_seed=1, stability=False, tune=False, nested=False,
                        policy_overrides=fast_policy))
    roles_out = res["manifest"]["roles"]
    assert roles_out["particle_diameter_um"] == "ignore"
    assert roles_out["particle_flow_rate_s"] == "ignore"
    assert roles_out["coating_thickness_um"] == "ignore"
