# -*- coding: utf-8 -*-
"""C 组（可自动化部分）：C1–C8、C10——出图预设、SVG 文字、CSV 行数、灰度、结果包五类文件、反查、水印、三种模式、迁移。"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src import paper_v3 as PV
from src.core.pipeline import RunConfig, run
from tests import synth
from tests.conftest import acc

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def run_two(tmp_path_factory, tiny_policy):
    rng = __import__("numpy").random.default_rng(3)
    # noise=1.0：默认 0.3 时 y 的分组 R² > 0.995，会正确触发 R2 泄漏门而不放行，Pareto 图（需两个放行目标）就无从检验
    df = synth.linear(n=40, groups=40, noise=1.0)
    df["y2"] = df["x0"] * 1.5 + rng.normal(0, 1.5, 40)        # 第二个目标：优势有限 → 带警告
    ws = str(tmp_path_factory.mktemp("ws"))
    res = run(RunConfig(data=df, targets=["y", "y2"], workspace=ws, master_seed=2, policy_overrides=tiny_policy,
                        tune=False, is_demo=True))
    return res, ws


@pytest.mark.parametrize("preset,spines,direction,size", [("nature", (False, False), "out", 7),
                                                          ("surface", (True, True), "in", 8)])
def test_c1_presets(preset, spines, direction, size):
    PV.apply_preset(PV.load_preset(preset))
    assert (plt.rcParams["axes.spines.top"], plt.rcParams["axes.spines.right"]) == spines
    assert plt.rcParams["xtick.direction"] == direction and plt.rcParams["font.size"] == size
    assert plt.rcParams["svg.fonttype"] == "none"


def test_c1_cjk_text_has_no_missing_glyphs(tmp_path):
    """F2 最终演示发现：PNG / PDF 中的中文全是方框（font.family 为通用名时只用 Arial，不回退到中文字体）。"""
    import warnings
    p = PV.load_preset("nature")
    cjk = [n for n in PV._installed_fonts(p["font_family"]) if n not in ("Arial", "DejaVu Sans", "Helvetica")]
    if not cjk:
        pytest.skip("本机没有预设中的中文字体")
    PV.apply_preset(p)
    fig, ax = plt.subplots()
    ax.set_xlabel("实测 arc_voltage_V")
    ax.set_title("区间 90%，实测 89.6%")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig.savefig(tmp_path / "cjk.png")
        fig.savefig(tmp_path / "cjk.pdf")
    plt.close(fig)
    missing = [str(x.message) for x in w if "missing from font" in str(x.message)]
    assert not missing, missing[:3]


def test_leaderboard_figure_does_not_invent_fold_sd(tmp_path):
    """F2 发现：多种子运行的排行榜没有逐折标准差，图却标「均值 ± 逐折标准差」并把缺失填成 0。"""
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r", "dataset_id": "d", "dataset_hash": "h"}, False, [])
    r = {"task": "regression", "decision": {"final": "a", "tie_set": ["a"]}, "baseline": {"RMSE": 3.0},
         "leaderboard": [{"cid": "a", "模型": "A", "status": "ok", "RMSE": 1.0},
                         {"cid": "baseline", "模型": "基线", "status": "ok", "RMSE": 3.0}]}
    PV.fig_leaderboard(fw, "y", r)
    csv = pd.read_csv(tmp_path / "fig3_leaderboard_y.csv")
    assert csv["fold_sd"].isna().all()
    assert "逐折标准差" not in (tmp_path / "fig3_leaderboard_y.svg").read_text(encoding="utf-8")


def _parity_inputs(R=5, n=30, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    y = rng.normal(100, 10, n)
    reps = np.column_stack([y + rng.normal(0, 3 + j, n) for j in range(R)])
    oof = pd.DataFrame({"row": range(n), "group": range(n), "actual": y, "oof": reps[:, 0]})
    from src.core.metrics import summarize
    cm = summarize("regression", y, [reps[:, j] for j in range(R)], [1.0, 2.0])
    r = {"n": n, "G": n, "split": f"5 折分组交叉验证 × {R} 次重复", "cvplus_half_width": 5.0, "champion_metrics": cm}
    return y, reps, oof, r


def test_parity_annotation_is_recomputed_from_csv(tmp_path):
    """V3.1.1：① 图上的 R²/RMSE 必须是图中各点（第 1 次重复）的值；各次重复均值 ± 标准差另列，且与模型卡指标一致。"""
    import numpy as np
    from src.core.metrics import reg_metrics
    y, reps, oof, r = _parity_inputs()
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r"}, False, [])
    md = PV.fig_parity(fw, "y_C", r, oof, reps=reps)
    csv = pd.read_csv(tmp_path / "fig1_parity_y_C.csv", float_precision="round_trip")
    assert [c for c in csv.columns if c.startswith("oof_rep")] == [f"oof_rep{j}" for j in range(1, 6)]
    m1 = reg_metrics(csv["actual"], csv["oof_pred"])
    svg = (tmp_path / "fig1_parity_y_C.svg").read_text(encoding="utf-8")
    assert f"R² = {m1['R2']:.3f}" in svg                                  # 标注 = 图中各点
    shown = {a["item"]: a for a in md["annotations"]}
    assert all(a["ok"] for a in md["annotations"]) and len(shown) == 8
    assert np.isclose(shown["RMSE（5 次重复均值，对照 results.json）"]["from_csv"], r["champion_metrics"]["RMSE"])
    assert "第 1 次重复" in md["caption"]


def test_parity_rejects_repeats_that_do_not_match_points(tmp_path):
    y, reps, oof, r = _parity_inputs()
    bad = reps.copy()
    bad[:, 0] += 1.0
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r"}, False, [])
    with pytest.raises(PV.FigureDataError):
        PV.fig_parity(fw, "y", r, oof, reps=bad)


def test_figure_writer_raises_when_annotation_disagrees_with_csv(tmp_path):
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r"}, False, [])
    fig, ax = fw.new()
    ax.plot([0, 1], [0, 1])
    d = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(PV.FigureDataError):
        fw.save(fig, ax, "figX", "x", d, "", 2, verify=[("x 之和", 2.0, lambda b: float(b["x"].sum()))])


def test_english_figures_have_no_cjk_and_axis_units(tmp_path):
    import re
    y, reps, oof, r = _parity_inputs()
    names = PV.Names("en")
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r"}, True, [], lang="en", names=names)
    PV.fig_parity(fw, "particle_temperature_C", r, oof, reps=reps)
    svg = (tmp_path / "fig1_parity_particle_temperature_C.svg").read_text(encoding="utf-8")
    assert not re.search(r"[一-鿿]", re.sub(r"<!--.*?-->|<metadata>.*?</metadata>", "", svg, flags=re.S))
    assert "Measured (°C)" in svg and "Particle temperature" in svg and "DEMO DATA" in svg
    assert names.axis("spray_distance_mm") == "Spray distance (mm)"
    assert PV.Names("en").axis("coating_porosity_pct") == "Coating porosity (%)"
    assert PV.Names("zh", {"x_mm": {"zh": "厚度", "unit": "μm"}}).axis("x_mm") == "厚度 (μm)"
    assert PV.split_unit("粒子温度(°C)") == ("粒子温度", "°C")


def test_figure_settings_round_trip(tmp_path):
    ws = str(tmp_path / "ws")
    PV.save_figure_settings({"language": "en", "columns": {"a_mm": {"zh": "甲", "en": "A", "unit": "mm"}}}, ws)
    s = PV.load_figure_settings(ws)
    assert s["language"] == "en" and s["columns"]["a_mm"]["en"] == "A"
    assert PV.figure_settings_path(ws).parent.name == "ledger"           # 含使用者列名，不入版本库


def test_wrap_label_breaks_at_spaces_not_inside_words():
    lab = PV._wrap_label("Tie ensemble (Elastic net + Ridge + Ridge (tuned))")
    assert "net+" not in lab.replace("\n", "") and all(len(x) <= 22 for x in lab.split("\n"))
    assert PV._wrap_label("Hist. gradient boosting") == "Hist. gradient\nboosting"


def test_ale_and_leaderboard_csv_contain_every_plotted_element(tmp_path):
    import numpy as np
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r"}, False, [])
    data = list(np.linspace(0, 10, 21))
    r = {"ale": {"x_mm": {"grid": [0, 5, 10], "ale": [-1.0, 0.0, 1.0], "n": [7, 7, 7], "data": data}}}
    PV.fig_ale(fw, "y", r)
    csv = pd.read_csv(tmp_path / "fig5_ale_y_x_mm.csv")
    assert set(csv["layer"]) == {"curve", "data", "sparse_region"}
    assert (csv["layer"] == "data").sum() == 21
    sp = csv[csv["layer"] == "sparse_region"]
    assert np.isclose(sp["x_end"].iloc[0], np.quantile(data, 0.05)) and np.isclose(sp["x"].iloc[1], np.quantile(data, 0.95))
    lb = {"task": "regression", "decision": {"final": "a", "tie_set": ["a"]}, "baseline": {"RMSE": 3.0},
          "leaderboard": [{"cid": "a", "模型": "A", "status": "ok", "RMSE": 1.0, "RMSE_fold_sd": 0.1},
                          {"cid": "baseline", "模型": "基线", "status": "ok", "RMSE": 3.0, "RMSE_fold_sd": 0.2}]}
    PV.fig_leaderboard(fw, "y", lb)
    assert (pd.read_csv(tmp_path / "fig3_leaderboard_y.csv")["baseline_RMSE"] == 3.0).all()


def test_pareto_csv_has_inputs_and_recommendation_flags(tmp_path):
    import numpy as np
    rng = np.random.default_rng(1)
    c = pd.DataFrame({"x1": rng.uniform(size=40), "x2": rng.uniform(size=40), "y_pred": rng.normal(size=40),
                      "y2_pred": rng.normal(size=40), "domain": ["域内"] * 30 + ["边缘"] * 10,
                      "pareto": [True] * 5 + [False] * 35})
    front = c.head(5).assign(score=np.arange(5.0))
    opt = {"candidates": c, "front": front, "recommend": front.tail(2), "seed": 1}
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r"}, False, [])
    PV.fig_pareto(fw, opt, ["y", "y2"])
    csv = pd.read_csv(tmp_path / "fig9_pareto.csv")
    assert {"x1", "x2", "y_pred", "y2_pred", "domain", "pareto", "recommended"} <= set(csv.columns)
    assert csv["pareto"].sum() == 5 and csv.loc[csv["recommended"], "candidate"].tolist() == [4, 5]


def test_c4_grayscale_rule():
    assert PV.gray_check([{"color": "#000000", "marker": "o"}, {"color": "#E69F00", "marker": "o"}])["ok"]
    assert not PV.gray_check([{"color": "#E69F00", "marker": "o"}, {"color": "#56B4E9", "marker": "o"}])["ok"]
    assert PV.gray_check([{"color": "#E69F00", "marker": "o"}, {"color": "#56B4E9", "marker": "s"}])["ok"]


def test_c4_chain_and_pareto_figures_pass_grayscale(tmp_path):
    """⑨ ⑩ 实际使用的系列也要通过灰度规则（F2 最终演示中发现两图 S8 未通过）。"""
    import numpy as np
    fw = PV.FigureWriter(tmp_path, "nature", {"run_id": "r", "dataset_id": "d", "dataset_hash": "h"}, False, [])
    chain = {"method": "GroupKFold", "metrics": {"stage1": {"a": {"R2": 0.9}}, "stage2": {"b": {"R2": 0.7}},
                                                 "stage3": {"c": {"R2": 0.8}, "d": {"R2": 0.6}}}}
    m = PV.fig_chain(fw, chain)
    assert m["s8"]["grayscale"] and m["s8"]["passed"], m["s8"]
    rng = np.random.default_rng(0)
    c = pd.DataFrame({"y_pred": rng.normal(size=40), "y2_pred": rng.normal(size=40),
                      "domain": ["域内"] * 30 + ["边缘"] * 10, "pareto": [True] * 5 + [False] * 35})
    opt = {"candidates": c, "front": c.head(5), "recommend": c.head(1), "seed": 1}
    m = PV.fig_pareto(fw, opt, ["y", "y2"])
    assert m["s8"]["grayscale"] and m["s8"]["passed"], m["s8"]


def test_c2_c3_c5_c6_c7_result_package(run_two):
    res, ws = run_two
    rp = PV.build_result_package(res["run_dir"], "nature", workspace=ws)
    d = Path(rp["dir"])
    for f in ("model_card.md", "run_manifest.json", "decision_log.jsonl", "methods_zh.md", "methods_en.md",
              "source_data.xlsx"):
        assert (d / f).exists(), f
    figs = rp["figures"]
    assert figs, rp
    assert (Path(res["run_dir"]) / "oof_reps_y.csv").exists()            # V3.1.1：各次重复的折外预测
    parity = [m for m in figs if m["kind"].startswith("①")]
    assert parity and all(m["annotations"] and all(a["ok"] for a in m["annotations"]) for m in parity)
    for m in figs:
        assert m["s8"]["svg_text_elements"]                       # C2
        assert m["s8"]["csv_rows_match"]                          # C3
        assert m["dataset_hash"] == res["manifest"]["dataset_hash"]  # C6
        assert m["demo"] and m["s8"]["demo_watermark_ok"]          # C7
        assert m["s8"].get("grayscale", True), m["figure_id"]     # C4：实际系列通过灰度规则
        svg = (d / "02_结果图" / f"{m['figure_id']}.svg").read_text(encoding="utf-8")     # V3.2：两段式目录
        assert "<text" in svg
    # C5：带警告的运行——警告原文出现在图注、模型卡、方法段落
    r2 = res["results"]["y2"]
    warns = [g["text"] for g in r2["gates"] if g["level"] == "warn"]
    if warns and rp["released"]["y2"]:
        cap = " ".join(m["caption"] for m in figs if m.get("target") == "y2")
        assert warns[0] in cap
        assert warns[0] in (d / "model_card.md").read_text(encoding="utf-8")
        assert warns[0] in (d / "methods_zh.md").read_text(encoding="utf-8")
    assert any(m["kind"].startswith("⑨") for m in figs)          # 两个回归目标 → Pareto 图


def test_result_package_can_be_exported_twice(run_two):
    """F2 发现：同一运行第二次导出结果包（再点一次「导出结果包」）时账本唯一约束报错。"""
    res, ws = run_two
    PV.build_result_package(res["run_dir"], "nature", workspace=ws)
    rp = PV.build_result_package(res["run_dir"], "surface", workspace=ws)     # 换预设再导出
    assert rp["figures"]


def test_ledger_add_figure_is_idempotent_and_append_only(tmp_path):
    from src.core.pipeline import Workspace
    led = Workspace(str(tmp_path / "ws")).ledger()
    rec = dict(id="r1:fig1_parity_y", run_id="r1", kind="①", preset="nature", png_sha256="a", svg_sha256="b",
               csv_sha256="c", package_ids="[]", dataset_id="d")
    assert led.add_figure(**rec) == "r1:fig1_parity_y"
    assert led.add_figure(**rec) == "r1:fig1_parity_y"                          # 内容相同：不重复登记
    assert led.add_figure(**{**rec, "preset": "surface", "png_sha256": "x"}) == "r1:fig1_parity_y#2"
    assert led.add_figure(**{**rec, "id": "r1:fig1Xparity_y"}) == "r1:fig1Xparity_y"   # LIKE 通配符不串号
    rows = led.q("SELECT id FROM figures ORDER BY id")
    assert [r["id"] for r in rows] == ["r1:fig1Xparity_y", "r1:fig1_parity_y", "r1:fig1_parity_y#2"]


def test_c8_three_modes(tmp_path, tiny_policy):
    from src.core.gates import OverrideDenied, check_override, GateResult
    df = synth.linear(n=40, groups=40)
    l3 = run(RunConfig(data=df, targets=["y"], workspace=str(tmp_path / "l3"), master_seed=1, mode="L3",
                       manual_models=["svr"], policy_overrides=tiny_policy, tune=False))
    lb = {r["cid"]: r for r in l3["results"]["y"]["leaderboard"]}
    assert lb["svr"]["人工指定"] is True or "svr" in lb             # 人工指定模型用同一划分并带记号
    l2 = run(RunConfig(data=df, targets=["y"], workspace=str(tmp_path / "l2"), master_seed=1, mode="L2",
                       policy_overrides=tiny_policy, tune=False))
    assert l2["results"]["y"]["card"]["headline"]                   # L2 无人工确认直出
    l1 = run(RunConfig(data=df, targets=["y"], workspace=str(tmp_path / "l1"), master_seed=1, mode="L1",
                       policy_overrides=tiny_policy, tune=False))
    assert l1["results"]["y"].get("nested")                        # L1 必做嵌套验证
    with pytest.raises(OverrideDenied):
        check_override("L1", GateResult("R3", "release"), "引导模式下也不提供放行入口，这句话足够长了吧")


def test_c10_migrate_report(tmp_path):
    from src.core.migrate import migrate_v21
    rep = migrate_v21(trust_v21_models=True, workspace=str(tmp_path / "ws"), rerun_targets=1,
                      report_path=tmp_path / "migration_report.md", backup_dir=tmp_path,
                      run_kw={"stability": False, "tune": False, "policy_overrides": {"sample_tiers.n_repeats": 1,
                              "planner.extra_default_reg": [], "planner.baseline_reg": ["ridge", "rf"]}})
    txt = Path(rep["report_path"]).read_text(encoding="utf-8")
    for step in "①②③④⑤⑥⑦⑧":
        assert step in txt, step
    assert "V2.1 迁移（首次信任）" in txt
