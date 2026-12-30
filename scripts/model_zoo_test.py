# -*- coding: utf-8 -*-
"""V2.1 统一模型库回归（SYNTHETIC：构造数据，仅验证软件行为）

覆盖：
  1. 内置 10 个模型 + 插件（TabPFN、LightGBM）登记；插件无加载错误；
  2. 插件出错被隔离：放入一个会报错的插件，平台照常加载其他模型并报告错误；
  3. 每个**已安装**的模型：回归 / 分类各训练一次 → joblib 保存 → 在**新进程**加载 → 预测与保存前一致；
  4. TabPFN 封装：保存的文件不含网络权重（体积小），加载后预测一致；
  5. 适用范围检查（样本数 / 特征数 / 类别数上限）；
  6. 喷涂模板：学习器预设可引用模型库模型（et / tabpfn），C5 预设解析、方法描述、Stage 3 类型名；
  7. 通用工作区：默认候选含已安装的小样本专长模型；未安装模型被跳过而不是报错。
未安装的扩展模型（如 TabPFN）相关项目自动跳过并注明。
用法：python scripts/model_zoo_test.py
"""
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src import model_zoo as zoo  # noqa: E402
from src import general_ml as gm  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


keys = {s.key for s in zoo.all_specs()}
builtin = {"xgb", "rf", "et", "hgb", "ridge", "logit", "svr", "svc", "knn", "gp"}
check("1. 内置模型齐全", builtin <= keys, str(sorted(keys)))
check("1b. 插件模型已登记（TabPFN / LightGBM）", {"tabpfn", "lgbm"} <= keys)
check("1c. 插件无加载错误", not zoo.plugin_errors(), str(zoo.plugin_errors()))
check("1d. 每个模型都有说明与参考文献", all(s.note and s.reference for s in zoo.all_specs()))

# ---- 2. 插件出错隔离 ----
bad = ROOT / "src" / "model_zoo" / "plugins" / "zz_broken_plugin_for_test.py"
try:
    bad.write_text("raise RuntimeError('故意出错的插件')\n", encoding="utf-8")
    zoo._LOADED = False
    zoo._load_all()
    errs = zoo.plugin_errors()
    check("2. 出错插件被记录而不是让平台崩溃", "zz_broken_plugin_for_test" in errs, str(errs)[:120])
    check("2b. 其他模型照常可用", zoo.available("xgb") and "rf" in gm.MODEL_ZOO["regression"])
    check("2c. 模型库总表显示加载失败", any("加载失败" in r["状态"] for r in zoo.catalog_rows()))
finally:
    bad.unlink(missing_ok=True)
    zoo._PLUGIN_ERRORS.pop("zz_broken_plugin_for_test", None)

# ---- 3. 每个可用模型：训练 → 保存 → 新进程加载 → 预测一致 ----
rng = np.random.default_rng(0)
n = 80
X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.uniform(0, 5, n), "c": rng.choice(["p", "q"], n)})
y_reg = 2 * X["a"] + X["b"] ** 1.5 + (X["c"] == "q") * 1.5 + rng.normal(0, 0.2, n)
y_clf = (y_reg > np.median(y_reg)).astype(int).to_numpy()
Xt = X.head(6)
tmp = Path(tempfile.mkdtemp(prefix="dap_zoo_"))
expect = {}
for task, y in ((gm.REG, y_reg.to_numpy()), (gm.CLF, y_clf)):
    for key in list(gm.MODEL_ZOO[task]):
        pipe = gm.build_pipeline(task, key, ["a", "b"], ["c"], 0).fit(X, y)
        pred = pipe.predict(Xt)
        p = tmp / f"{task}_{key}.joblib"
        joblib.dump(pipe, p)
        expect[str(p)] = np.asarray(pred, dtype=float).tolist()
code = f"""
import sys, json, joblib, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, {str(ROOT)!r})
Xt = pd.read_json({(tmp / 'Xt.json').as_posix()!r})
exp = json.load(open({(tmp / 'expect.json').as_posix()!r}, encoding='utf-8'))
bad = []
for p, e in exp.items():
    got = np.asarray(joblib.load(p).predict(Xt), dtype=float)
    if not np.allclose(got, e, rtol=1e-4, atol=1e-4):
        bad.append(p)
print(json.dumps(bad))
"""
Xt.to_json(tmp / "Xt.json")
(tmp / "expect.json").write_text(json.dumps(expect), encoding="utf-8")
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=1200)
bad_models = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else ["<进程失败>"]
check(f"3. {len(expect)} 个（模型 × 任务）训练 → 保存 → 新进程加载 → 预测一致", not bad_models,
      (str(bad_models) + r.stderr[-300:])[:300])

# ---- 4. TabPFN 封装 ----
if zoo.available("tabpfn"):
    p = tmp / f"{gm.REG}_tabpfn.joblib"
    check("4. TabPFN 保存文件不含网络权重（< 1 MB）", p.stat().st_size < 1_000_000, f"{p.stat().st_size // 1024} KB")
    est = joblib.load(p).named_steps["model"]
    check("4b. 加载后按需重建（首次预测前未持有权重）", getattr(est, "model_", None) is None)
else:
    print("[SKIP] 4. TabPFN 未安装（运行 06_安装扩展模型_Windows.bat 后再测）")

# ---- 5. 适用范围 ----
gp = zoo.get("gp")
check("5. 样本数上限", zoo.fits_data(gp, 601, 5)[0] is False and zoo.fits_data(gp, 600, 5)[0])
tp = zoo.get("tabpfn")
check("5b. 类别数 / 特征数上限", zoo.fits_data(tp, 100, 5, 11)[0] is False and zoo.fits_data(tp, 100, 501)[0] is False)

# ---- 6. 喷涂模板集成 ----
from src.learners import registry as lreg, resolve_config, method_labels  # noqa: E402
check("6. 预设可引用模型库模型（et）", type(lreg.make_regressor("et", 0)).__name__ == "ExtraTreesRegressor")
pipe, kind = lreg.make_stage3("et", 0)
check("6b. Stage 3 使用模型库模型时类型名为英文名", kind == "ExtraTrees" and "imputer" in pipe.named_steps)
check("6c. C5 预设 = 全 TabPFN", set(resolve_config("C5").values()) == {"tabpfn"})
lab = method_labels({"learner_config": {"config": resolve_config("C5")}})
check("6d. C5 方法描述", lab["stage3"] == "TabPFN 表格基础模型" and "置换" in lab["fi_method"], str(lab)[:120])
check("6e. 原内置预设 C0–C4 不变", resolve_config("C0")["stage3"] == "auto_gp_rf"
      and resolve_config("C4") == {"stage1": "rf", "stage1_clf": "rf_clf", "stage15": "rf",
                                   "stage15_clf": "rf_clf", "stage2": "rf", "stage3": "gp"})
try:
    lreg.make_regressor("no_such_model")
    check("6f. 未知模型名给出可选列表", False)
except KeyError as e:
    check("6f. 未知模型名给出可选列表", "tabpfn" in str(e) and "xgb" in str(e))

# ---- 7. 通用工作区 ----
d_reg = gm.default_models(gm.REG)
check("7. 默认候选含已安装的小样本专长模型", ("tabpfn" in d_reg) == zoo.available("tabpfn"), str(d_reg))
df = pd.DataFrame({"x1": rng.normal(size=40), "x2": rng.normal(size=40)})
df["y"] = df["x1"] * 2 + rng.normal(0, 0.1, 40)
b = gm.train_project(df, {"features": ["x1", "x2"], "targets": ["y"],
                          "models": {gm.REG: ["ridge", "not_installed_model"]}, "cv": {"strategy": "kfold"}})
lb = b["targets"]["y"]["leaderboard"].set_index("model")
check("7b. 未安装 / 未知模型被跳过而不是报错", "跳过" in lb.loc["not_installed_model", "status"]
      and b["targets"]["y"]["best"] == "ridge")

print(f"\n== 结果：{'全部通过' if not failures else f'{len(failures)} 项失败'} ==")
sys.exit(1 if failures else 0)
