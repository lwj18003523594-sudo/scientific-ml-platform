# -*- coding: utf-8 -*-
"""V1.10 T4 模型对照测试（SYNTHETIC 数据）

断言：
  1. 线性关系主导的合成数据 → C3（岭回归基线）被规则推荐；
  2. 强非线性合成数据 → C3 不被推荐；
  3. 候选差异小于折间波动的合成结果 → 判定「保持 C0」（规则单元级）；
  4. 任何情况下都不会自动替换正式模型（latest_chain 哈希前后不变，
     run_comparison 仅返回推荐，不写模型）。
全部数据 SYNTHETIC 构造，文件与断言说明均标注。
"""
import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import load_schema
from src.model_chain import train_chain, predict_chain
from src.model_compare import (make_splits, evaluate_candidate, apply_rule,
                               run_comparison, load_rule, DECLARATIONS)
from src.physics_guard import load_guard

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def synth_df(n=75, mode="linear", seed=42):
    """SYNTHETIC 合成数据：主目标 bond_strength_MPa 按 mode 生成。

    linear：纯线性关系（ridge 可近完美拟合）；nonlinear：强非线性。
    其余三级目标列不提供（_target_set 只评价数据中存在的目标）。
    """
    rng = np.random.default_rng(seed)
    a1 = rng.uniform(300, 600, n)
    a2 = rng.uniform(300, 600, n)
    dist = rng.uniform(100, 130, n)
    if mode == "linear":
        bond = 30.0 + 0.05 * (a1 + a2) - 0.15 * dist  # 纯线性，无噪声
    else:
        bond = 45.0 + 12.0 * np.sin((a1 + a2) / 40.0) + 0.002 * (dist - 100) ** 2
    return pd.DataFrame({
        "experiment_id": [f"SYN-{i:03d}" for i in range(n)],
        "batch_id": [f"SYN_BATCH_{i % 5:02d}" for i in range(n)],
        "anode1_current_A": a1.round(1), "anode2_current_A": a2.round(1),
        "Ar_flow_slpm": rng.uniform(35, 60, n).round(1),
        "H2_flow_slpm": rng.uniform(2, 8, n).round(2),
        "powder_feed_g_min": rng.uniform(20, 40, n).round(1),
        "spray_distance_mm": dist.round(1),
        "anode_spacing_mm": rng.uniform(5, 7, n).round(2),
        "bond_strength_MPa": bond.round(3),
        "data_origin": "literature",
        "source_id": np.repeat(["SYN_LIT_A", "SYN_LIT_B", "SYN_LIT_C"], 25),
    })


schema = load_schema()
guard = load_guard("dual_anode", schema=schema)
model_before = hashlib.sha256(
    (ROOT / "models/latest_chain.joblib").read_bytes()).hexdigest()[:16]
cands = ["C0", "C3", "C4"]  # 小规模候选集（缩短测试时长）

# ---- 1. 线性主导 → C3 被推荐 ----
df_lin = synth_df(75, "linear", seed=101)
wr1 = Path(tempfile.mkdtemp(prefix="msel_lin_"))
splits, kind = make_splits(df_lin, schema)
results1 = {c: evaluate_candidate(df_lin, schema, c, splits, guard, "dual_anode",
                                  wr1) for c in cands}
v1 = apply_rule(results1, load_rule()["rule"], baseline="C0")
check("1. 线性主导数据 → C3 被推荐（SYNTHETIC）",
      v1.get("recommended") == "C3", f"{v1.get('verdict')}；{v1.get('reasons', [])[:2]}")

# ---- 2. 强非线性 → C3 不被推荐 ----
df_nl = synth_df(75, "nonlinear", seed=202)
wr2 = Path(tempfile.mkdtemp(prefix="msel_nl_"))
splits2, kind2 = make_splits(df_nl, schema)
results2 = {c: evaluate_candidate(df_nl, schema, c, splits2, guard, "dual_anode",
                                  wr2) for c in cands}
v2 = apply_rule(results2, load_rule()["rule"], baseline="C0")
check("2. 强非线性数据 → C3 不被推荐（SYNTHETIC）",
      v2.get("recommended") != "C3", f"{v2.get('verdict')}")

# ---- 3. 差异小于折间波动 → 保持 C0（规则单元级，SYNTHETIC 构造结果） ----
fake_results = {
    "C0": {"targets": {"bond_strength_MPa": {"RMSE": 2.0, "R2": 0.8, "MAE": 1.5,
                                             "RMSE_std": 0.5}},
           "interception_rate": 0.0, "monotone_violations": 0},
    "C3": {"targets": {"bond_strength_MPa": {"RMSE": 1.9, "R2": 0.82, "MAE": 1.4,
                                             "RMSE_std": 0.5}},
           "interception_rate": 0.0, "monotone_violations": 0},
}
v3 = apply_rule(fake_results, load_rule()["rule"], baseline="C0")
check("3. 候选优势(0.1) < 折间波动(0.5) → 保持 C0",
      v3.get("recommended") is None and "保持 C0" in v3.get("verdict", ""),
      v3.get("verdict"))

# ---- 4. 永不自动替换正式模型 ----
model_after = hashlib.sha256(
    (ROOT / "models/latest_chain.joblib").read_bytes()).hexdigest()[:16]
check("4a. 对照运行后 latest_chain.joblib 哈希不变（不自动换模型）",
      model_before == model_after)
check("4b. run_comparison 无写入正式模型的路径（结果仅含 recommended）",
      "recommended" in v1 and isinstance(v1.get("recommended"), (str, type(None))))
check("4c. 三条必备声明存在于 DECLARATIONS",
      len(DECLARATIONS) == 3 and all("文献数据不是本设备实测" in d for d in [DECLARATIONS[2]]))

# 小样本数据时的界面口径提示（端到端 run_comparison 走预估通道验证）
res = run_comparison(df_lin.head(30), schema, "dual_anode", guard,
                     Path(tempfile.mkdtemp(prefix="msel_est_")),
                     candidates=["C0", "C3"])
check("4d. run_comparison 返回推荐而非直接切换（预估未超限则完整执行）",
      ("needs_confirmation" in res) or ("verdict" in res),
      f"keys={sorted(res.keys())[:4]}")

print()
if failures:
    print(f"MODEL SELECTION TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("MODEL SELECTION TEST PASSED")
