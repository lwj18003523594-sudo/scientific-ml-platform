# -*- coding: utf-8 -*-
"""V2.1 准确性审计（通用机器学习工作区）——用独立计算与「答案已知」的构造数据验证平台输出

科研平台的第一要求是结果可信。本测试不检查界面，只检查数字：
  A1. 回归指标与 scikit-learn 独立计算逐位一致（同一划分、同一模型）；
  A2. 分类指标（平衡准确率 / 准确率 / 宏 F1）与 scikit-learn 独立计算一致；
  A3. 重复测量防泄漏：同一输入条件的重复样本被自动分组，不跨训练 / 验证；
      对照：若随机划分，指标会虚高（证明分组确实在起作用）；
  A4. 90% 预测区间在独立的大样本测试集上实际覆盖率约 90%（校准正确）；
  A5. 适用域：训练样本本身绝大多数判为有数据支持；偏离数据分布的组合判为外推；
  A6. 优化推荐只来自有数据支持的区域；
  A7. 嵌套交叉验证：纯噪声数据上不会给出虚假的预测能力，且不高于普通排行榜最优分数；
  A8. 置换重要性：真实起作用的特征排第一，无关特征重要性接近 0；
  A9. 任务识别保守：计数类整数目标按回归处理并提示，二值 / 文本目标按分类；
  A10. 部分依赖方向与已知关系一致。
喷涂模板的数值正确性由 v132_check（136 个预测值与基线逐值一致）等既有测试保证。
用法：python scripts/accuracy_audit_test.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression, RidgeCV  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,  # noqa: E402
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402

from src import general_ml as gm  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# ---- A1 回归指标独立复算 ----
df = gm.load_example("diabetes")
feats = [c for c in df.columns if c != "disease_progression"]
b = gm.train_project(df, {"features": feats, "targets": ["disease_progression"],
                          "models": {gm.REG: ["ridge"]}, "cv": {"strategy": "kfold", "n_splits": 5}})
info = b["targets"]["disease_progression"]
X, y = df[feats].to_numpy(float), df["disease_progression"].to_numpy(float)
ref = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                      RidgeCV(alphas=np.logspace(-3, 3, 13))),
                        X, y, cv=KFold(5, shuffle=True, random_state=42))
r2, rmse, mae = r2_score(y, ref), mean_squared_error(y, ref) ** 0.5, mean_absolute_error(y, ref)
check("A1. 回归 R² / RMSE / MAE 与 scikit-learn 独立计算一致（误差 < 1e-9）",
      abs(info["metrics"]["R2"] - r2) < 1e-9 and abs(info["metrics"]["RMSE"] - rmse) < 1e-9
      and abs(info["metrics"]["MAE"] - mae) < 1e-9,
      f"平台 R²={info['metrics']['R2']:.6f}，独立={r2:.6f}")
check("A1b. 折外预测逐样本一致", np.allclose(info["oof"]["oof"].to_numpy(), ref, atol=1e-9))

# ---- A2 分类指标独立复算 ----
dc = gm.load_example("cancer")
fc = [c for c in dc.columns if c != "diagnosis"]
bc = gm.train_project(dc, {"features": fc, "targets": ["diagnosis"],
                           "models": {gm.CLF: ["logit"]}, "cv": {"strategy": "stratified", "n_splits": 5}})
ic = bc["targets"]["diagnosis"]
yc = LabelEncoder().fit_transform(dc["diagnosis"].astype(str))
refc = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")),
                         dc[fc].to_numpy(float), yc, cv=StratifiedKFold(5, shuffle=True, random_state=42))
check("A2. 分类平衡准确率 / 准确率 / 宏 F1 与独立计算一致",
      abs(ic["metrics"]["Balanced_Accuracy"] - balanced_accuracy_score(yc, refc)) < 1e-12
      and abs(ic["metrics"]["Accuracy"] - accuracy_score(yc, refc)) < 1e-12
      and abs(ic["metrics"]["F1_macro"] - f1_score(yc, refc, average="macro")) < 1e-12,
      f"平台 BA={ic['metrics']['Balanced_Accuracy']:.6f}，独立={balanced_accuracy_score(yc, refc):.6f}")

# ---- A3 重复测量防泄漏 ----
rng = np.random.default_rng(1)
cond = pd.DataFrame({"x1": rng.uniform(0, 1, 40), "x2": rng.uniform(0, 1, 40), "x3": rng.uniform(0, 1, 40)})
effect = rng.normal(0, 1.0, 40)                       # 条件特有、输入无法解释的偏差
rep = cond.loc[cond.index.repeat(5)].reset_index(drop=True)
rep["y"] = np.repeat(0.5 * cond["x1"].to_numpy() + effect, 5) + rng.normal(0, 0.05, len(rep))
bg = gm.train_project(rep, {"features": ["x1", "x2", "x3"], "targets": ["y"],
                            "models": {gm.REG: ["rf"]}, "cv": {"strategy": "auto"}})
bk = gm.train_project(rep, {"features": ["x1", "x2", "x3"], "targets": ["y"],
                            "models": {gm.REG: ["rf"]}, "cv": {"strategy": "kfold"}})
ig, ik = bg["targets"]["y"], bk["targets"]["y"]
check("A3. 重复测量被自动按相同输入条件分组", "按相同输入条件分组" in ig["cv_desc"], ig["cv_desc"])
check("A3b. 对照：随机划分会虚高（R² 明显高于分组评估）",
      ik["metrics"]["R2"] - ig["metrics"]["R2"] > 0.2,
      f"随机划分 R²={ik['metrics']['R2']:.3f} vs 分组 R²={ig['metrics']['R2']:.3f}")
check("A3c. 强制随机划分时给出未分组提示", "未分组" in ik.get("dup_note", ""), ik.get("dup_note", ""))
msgs = " ".join(m for _, m in gm.data_checks(rep, ["x1", "x2", "x3"], ["y"], None))
check("A3d. 建模前检查提示重复测量", "重复测量" in msgs)

# ---- A4 预测区间校准 ----
def sim(n, seed):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"x1": r.normal(size=n), "x2": r.normal(size=n)})
    d["y"] = 2 * d["x1"] - d["x2"] + r.normal(0, 1, n)
    return d


tr, te = sim(400, 2), sim(4000, 3)
bi = gm.train_project(tr, {"features": ["x1", "x2"], "targets": ["y"], "models": {gm.REG: ["ridge"]},
                           "cv": {"strategy": "kfold"}})
pi = gm.predict(bi, te)
cover = float(((te["y"] >= pi["y 90%区间下限"]) & (te["y"] <= pi["y 90%区间上限"])).mean())
check("A4. 90% 预测区间在独立测试集上的覆盖率在 86%–94%", 0.86 <= cover <= 0.94, f"实际覆盖率 {cover:.1%}")

# ---- A5 / A6 适用域 ----
r = np.random.default_rng(4)
x1 = r.uniform(0, 10, 300)
ad_df = pd.DataFrame({"x1": x1, "x2": x1 + r.normal(0, 0.3, 300)})   # x2 与 x1 强相关
ad_df["y"] = ad_df["x1"] + ad_df["x2"] + r.normal(0, 0.2, 300)
ba = gm.train_project(ad_df, {"features": ["x1", "x2"], "targets": ["y"], "models": {gm.REG: ["ridge"]},
                              "cv": {"strategy": "kfold"}})
ratio_train = gm.domain_distance(ba, ad_df)
probe = pd.DataFrame({"x1": [5.0, 9.5], "x2": [5.1, 0.5]})          # 第二个：各自在范围内，但组合远离数据
pr = gm.predict(ba, probe)
check("A5. 训练样本 ≥ 90% 判为有数据支持", float((ratio_train <= 1).mean()) >= 0.9,
      f"{float((ratio_train <= 1).mean()):.1%}")
check("A5b. 数据流形上的点有支持；偏离数据的组合判为外推（尽管每个特征都在范围内）",
      pr["数据支持度"].iloc[0] == "有数据支持" and pr["数据支持度"].iloc[1].startswith("外推")
      and pr["超出训练范围的特征"].iloc[1] == "", str(pr["数据支持度"].tolist()))
opt = gm.optimize(ba, {"y": ("max", None)}, n_samples=3000, top=20)
check("A6. 优化推荐全部来自有数据支持的区域", bool(opt["数据支持"].all()))
check("A6b. 最大化目标时推荐靠近数据上端（x1 > 8）", float(opt["x1"].iloc[0]) > 8, f"x1={opt['x1'].iloc[0]:.2f}")

# ---- A7 嵌套交叉验证：纯噪声 ----
r = np.random.default_rng(5)
noise = pd.DataFrame(r.normal(size=(60, 6)), columns=[f"f{i}" for i in range(6)])
noise["y"] = r.normal(size=60)
bn = gm.train_project(noise, {"features": [f"f{i}" for i in range(6)], "targets": ["y"],
                              "models": {gm.REG: ["ridge", "rf", "et", "knn", "svr"]},
                              "cv": {"strategy": "kfold"}, "nested": True})
inn = bn["targets"]["y"]
best_r2, nested_r2 = inn["metrics"]["R2"], inn["nested"]["metrics"]["R2"]
check("A7. 纯噪声数据：嵌套交叉验证不给出虚假的预测能力（R² < 0.05）", nested_r2 < 0.05, f"嵌套 R²={nested_r2:.3f}")
check("A7b. 嵌套估计不高于普通排行榜最优分数（揭示模型选择偏差）", nested_r2 <= best_r2 + 0.02,
      f"排行榜最优 {best_r2:.3f} / 嵌套 {nested_r2:.3f}")

# ---- A8 置换重要性 ----
r = np.random.default_rng(6)
im = pd.DataFrame(r.normal(size=(300, 4)), columns=["a", "b", "c", "d"])
im["y"] = 3 * im["a"] + r.normal(0, 0.5, 300)
bimp = gm.train_project(im, {"features": ["a", "b", "c", "d"], "targets": ["y"],
                             "models": {gm.REG: ["ridge"]}, "cv": {"strategy": "kfold"}})
imp = bimp["targets"]["y"]["importance"].set_index("feature")["importance"]
check("A8. 真实起作用的特征重要性排第一，无关特征 |重要性| < 0.02",
      imp.idxmax() == "a" and float(imp.drop("a").abs().max()) < 0.02, imp.round(3).to_dict())

# ---- A9 任务识别 ----
counts = pd.Series(np.random.default_rng(7).integers(0, 9, 200))
check("A9. 计数类整数目标按回归处理并提示可能是类别编码",
      gm.infer_task(counts) == gm.REG and gm.few_integer_levels(counts) == 9)
check("A9b. 二值与文本目标按分类", gm.infer_task(pd.Series([0, 1] * 20)) == gm.CLF
      and gm.infer_task(pd.Series(["Al", "Cu", "Fe"] * 10)) == gm.CLF)

# ---- A10 部分依赖方向 ----
pdp = gm.partial_dependence(bimp, "y", "a")
check("A10. 部分依赖随真实正相关特征单调上升", bool(np.all(np.diff(pdp["prediction"].to_numpy()) > 0)))

print(f"\n== 结果：{'全部通过' if not failures else f'{len(failures)} 项失败'} ==")
sys.exit(1 if failures else 0)
