# -*- coding: utf-8 -*-
"""V2.0 通用机器学习工作区回归（SYNTHETIC：scikit-learn 自带数据 + 构造场景，仅验证软件行为）

覆盖：
  1. 数据画像：类型识别、ID / 分组 / 常数列建议、任务识别（回归 / 二分类 / 多分类）；
  2. 建模前检查：目标泄漏、特征与目标重叠、小样本；
  3. 训练：多模型排行、最优模型、折外指标、分组交叉验证不跨组、类别特征独热编码；
  4. 预测：区间、置信度、超出训练范围标记、缺列报错；
  5. 优化：Pareto 掩码正确、固定特征生效；
  6. 导出：Excel 工作表、模型卡、论文图（PNG 600 dpi + SVG）；
  7. 项目保存 / 读取（临时目录，不写入 data/）；
  8. 界面：AppTest 切到「通用机器学习」载入示例数据、确认变量、训练，八个页面无异常，其他模式不受影响。
用法：python scripts/general_ml_test.py
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src import general_ml as gm

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


rng = np.random.default_rng(0)
n = 120
syn = pd.DataFrame({
    "sample_id": [f"S{i:03d}" for i in range(n)],
    "batch": np.repeat([f"B{i}" for i in range(8)], n // 8),
    "temp": rng.uniform(100, 300, n),
    "time": rng.uniform(1, 10, n),
    "material": rng.choice(["Al", "Cu", "Fe"], n),
    "const": 1.0,
})
syn["strength"] = 0.5 * syn["temp"] + 8 * syn["time"] + syn["material"].map({"Al": 0, "Cu": 30, "Fe": 60}) \
    + rng.normal(0, 5, n)
syn["grade"] = np.where(syn["strength"] > syn["strength"].median(), "high", "low")

# 1. 画像
prof = gm.profile(syn).set_index("列名")
check("1. 类型识别（数值 / 类别 / 常数）", prof.loc["temp", "kind"] == "numeric"
      and prof.loc["material", "kind"] == "categorical" and prof.loc["const", "kind"] == "constant")
check("1b. 角色建议（ID / 分组 / 忽略常数列）", prof.loc["sample_id", "建议角色"] == "id"
      and prof.loc["batch", "建议角色"] == "group" and prof.loc["const", "建议角色"] == "ignore")
check("1c. 任务识别", gm.infer_task(syn["strength"]) == gm.REG and gm.infer_task(syn["grade"]) == gm.CLF
      and gm.infer_task(gm.load_example("wine")["cultivar"]) == gm.CLF)

# 2. 检查
leak = syn.assign(strength_copy=syn["strength"] * 2 + 1)
msgs = gm.data_checks(leak, ["temp", "strength_copy"], ["strength"], None)
check("2. 目标泄漏提示", any("泄漏" in m for _, m in msgs), str(msgs))
check("2b. 特征与目标重叠报错", any(l == "error" for l, _ in gm.data_checks(syn, ["temp", "strength"], ["strength"], None)))
check("2c. 有效样本 < 10 报错", any(l == "error" for l, _ in gm.data_checks(syn.head(8), ["temp"], ["strength"], None)))

# 3. 训练
cfg = {"features": ["temp", "time", "material"], "targets": ["strength", "grade"], "group": "batch",
       "models": {gm.REG: ["ridge", "rf"], gm.CLF: ["logit", "rf"]}, "cv": {"strategy": "auto"}}
b = gm.train_project(syn, cfg)
s, g = b["targets"]["strength"], b["targets"]["grade"]
check("3. 两个目标都训练成功", "model" in s and "model" in g)
check("3b. 有分组列时自动按组划分", s["cv_kind"] == "group" and "8 组" in s["cv_desc"], s["cv_desc"])
check("3c. 类别特征参与建模（独热编码）", b["cat_features"] == ["material"]
      and s["importance"].set_index("feature").loc["material", "importance"] > 0.05)
check("3d. 线性关系下岭回归折外 R² > 0.9", s["leaderboard"].set_index("model").loc["ridge", "R2"] > 0.9,
      f"{s['leaderboard'].set_index('model').loc['ridge', 'R2']:.3f}")
check("3e. 排行榜按主指标降序、最优模型在首位", s["leaderboard"].iloc[0]["model"] == s["best"])
check("3f. 折外预测覆盖全部样本", s["oof"]["oof"].notna().all() and len(s["oof"]) == n)
check("3g. 分类给出类别概率", {"p_high", "p_low"} <= set(g["oof"].columns))
# 分组 CV 的每一折验证集不与训练集共享 batch
from sklearn.model_selection import GroupKFold
spl, _, kind = gm.make_cv(gm.REG, syn["strength"], syn["batch"])
leak_free = all(not set(syn["batch"].iloc[tr]) & set(syn["batch"].iloc[va]) for tr, va in spl.split(syn, syn["strength"], syn["batch"]))
check("3h. 分组划分无跨组泄漏", kind == "group" and leak_free)
check("3i. 小样本回归自动留一", gm.make_cv(gm.REG, pd.Series(range(20)), None)[2] == "loo")

# 4. 预测
new = pd.DataFrame({"temp": [200, 900], "time": [5, 5], "material": ["Cu", "Ti"]})
p = gm.predict(b, new)
check("4. 回归区间与分类置信度", {"strength（预测）", "strength 90%区间下限", "grade 置信度"} <= set(p.columns))
check("4b. 超出训练范围标记（数值越界 + 未见类别）",
      p["超出训练范围的特征"].iloc[0] == "" and "temp" in p["超出训练范围的特征"].iloc[1]
      and "material" in p["超出训练范围的特征"].iloc[1])
try:
    gm.predict(b, new.drop(columns=["time"]))
    check("4c. 缺少特征列时报错", False)
except ValueError as e:
    check("4c. 缺少特征列时报错", "time" in str(e))

# 5. 优化
S = np.array([[1, 1], [2, 0], [0, 2], [0.5, 0.5], [2, 2]])
check("5. Pareto 掩码", gm.pareto_mask(S).tolist() == [False, False, False, False, True])
res = gm.optimize(b, {"strength": ("max", None), "grade": ("class", "high")}, fixed={"material": "Fe"},
                  n_samples=800)
check("5b. 固定特征生效、最优在前", (res["material"] == "Fe").all() and bool(res["Pareto 最优"].iloc[0]))
check("5c. 最大化目标的推荐值高于数据中位数", res["strength（预测）"].iloc[0] > syn["strength"].median())
syn2 = syn.assign(level=rng.choice([1.0, 2.0, 3.0], n))
b_lv = gm.train_project(syn2, {"features": ["temp", "level"], "targets": ["strength"],
                               "models": {gm.REG: ["ridge"]}, "cv": {"strategy": "kfold"}})
res_lv = gm.optimize(b_lv, {"strength": ("max", None)}, n_samples=300, top=300)
check("5d. 档位类数值特征只取实际出现过的值", set(res_lv["level"]) <= {1.0, 2.0, 3.0}, str(sorted(set(res_lv["level"]))[:5]))

# 6. 导出 + 7. 项目
with tempfile.TemporaryDirectory(prefix="dap_general_") as tmp:
    tmp = Path(tmp)
    x = gm.export_workbook(b, syn, "测试")
    sheets = pd.ExcelFile(pd.io.common.BytesIO(x)).sheet_names
    check("6. Excel 工作表", {"说明", "结果汇总", "数据集", "T1_模型排行", "T2_折外预测", "训练范围"} <= set(sheets),
          str(sheets))
    card = gm.model_card(b, "测试")
    check("6b. 模型卡含方法 / 结果 / 使用限制", all(k in card for k in ("## 方法", "## 结果", "## 使用限制")))
    from src import general_figures as gf
    from PIL import Image
    paths = gf.export_figures(b, tmp / "run", lang="zh")
    names = [Path(q).name for q in paths]
    check("6c. 论文图：排行 / 实测–预测 / 混淆矩阵 / 重要性 / 综合图",
          all(any(k in nm for nm in names) for k in ("Leaderboard", "Parity", "Confusion", "Importance", "Fig_Summary")))
    summ = next(q for q in paths if Path(q).name == "Fig_Summary.png")
    check("6d. PNG 600 dpi + SVG", round(Image.open(summ).info["dpi"][0]) == 600
          and (tmp / "run" / "figures" / "Fig_Summary.svg").exists())
    d = gm.save_project(tmp, "测试/项目", syn, {"targets": ["strength"]}, b, "syn")
    df2, meta, b2 = gm.load_project(tmp, d.name)
    check("7. 项目保存与读取", d.name == "测试_项目" and len(df2) == n and b2 is not None
          and gm.list_projects(tmp) == ["测试_项目"])
    check("7b. 读取的模型可直接预测",
          np.allclose(gm.predict(b2, new)["strength（预测）"], p["strength（预测）"]))

# 8. 界面
from streamlit.testing.v1 import AppTest
from unittest.mock import patch

with tempfile.TemporaryDirectory(prefix="dap_general_ui_") as tmp:
    with patch.object(gm, "project_dir", lambda root, name: gm.__dict__["Path"](tmp) / "data" / "general" / name), \
            patch.object(gm, "list_projects", lambda root: []):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
        at.run()
        check("8. 默认仍为双阳极模式", at.session_state["research_mode"] == "dual_anode" and not at.exception)
        at.selectbox(key="research_mode").set_value("general").run()
        check("8b. 切到通用机器学习无异常", not at.exception, str(at.exception)[:300])
        at.radio(key="g_src_kind").set_value("示例数据").run()
        at.selectbox(key="g_example").set_value("糖尿病病情进展（回归，442 行）").run()
        at.button(key="g_load_example").click().run()
        check("8c. 载入示例数据", at.session_state["g_df"] is not None and len(at.session_state["g_df"]) == 442)
        at.button(key="g_save_roles").click().run()
        check("8d. 确认变量", (at.session_state["g_roles"] or {}).get("targets") == ["disease_progression"]
              and not at.exception, str(at.exception)[:300])
        at.multiselect(key="g_models_regression").set_value(["ridge", "rf"]).run()
        at.button(key="g_train").click().run()
        b_ui = at.session_state["g_bundle"]
        check("8e. 界面训练完成", b_ui is not None and not at.exception, str(at.exception)[:300])
        at.button(key="g_pred_one").click().run()
        at.button(key="g_opt_go").click().run()
        check("8f. 预测与优化页面无异常", not at.exception and at.session_state["g_pred"] is not None
              and at.session_state["g_opt"] is not None, str(at.exception)[:300])
        at.selectbox(key="research_mode").set_value("literature").run()
        check("8g. 切回其他模式不受影响", not at.exception, str(at.exception)[:300])

print(f"\n== 结果：{'全部通过' if not failures else f'{len(failures)} 项失败'} ==")
sys.exit(1 if failures else 0)
