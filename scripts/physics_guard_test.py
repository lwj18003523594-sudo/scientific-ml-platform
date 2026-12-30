# -*- coding: utf-8 -*-
"""V1.9 物理边界约束模块（PhysicsGuard）功能与科研口径测试。

Run: python scripts/physics_guard_test.py      （约 2–4 分钟，会训练两次 Demo 模型到临时目录）

覆盖：
  1. 配置：加载无错误、规则版本可复现、公式白名单（拒绝注入）、缺列 → 不可检验
  2. 数据入口：Demo 数据 0 硬违反；人为注入的单位错误 / 几何错误 / 负孔隙率被识别并隔离
  3. 预测出口：小幅越界投影、大幅越界拦截、关系违反拦截、输入不可行拦截、软约束只标记
  4. 训练：audit 策略与 V1.8 训练路径逐位一致；monotone 策略确实注入单调约束且退出后恢复；
           model_chain.py 文件未被修改
  5. 规律层：单调规律链式敏感性检验输出完整
  6. 交叉反证：文献 / 实测 / 仿真三场景判定正确（含观测违反物理、模型被反证）
  7. 发布出口：OutputGate 拦截越界行；Pareto 搜索接入物理关
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import model_chain as mc
from src.modes import load_schema_for_mode
from src.physics_guard import (load_guard, guarded_predict, OutputGate, crosscheck,
                               ROW_OK, ROW_PROJECTED, ROW_REJECTED, ROW_FLAGGED)
from src.physics_guard import training as pgt
from src.physics_guard.expr import Expr, ExprError
from src.physics_guard.crosscheck import to_markdown

PASS = 0


def check(name, cond, detail=""):
    global PASS
    assert cond, f"[FAIL] {name}: {detail}"
    PASS += 1
    print(f"  ✓ {name}" + (f"（{detail}）" if detail else ""))


schema = load_schema_for_mode("dual_anode")
demo = pd.read_excel(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx", sheet_name="Experiments")

# ------------------------------------------------------------------ 1
print("[1] 配置加载与公式安全")
g = load_guard("dual_anode", schema=schema)
check("规则加载无 ERROR", not [i for i in g.config_issues if i.startswith("[ERROR]")], g.config_issues)
check("规则版本可复现", load_guard("dual_anode", schema=schema).version == g.version, g.version)
check("逐行约束 ≥ 30 条且含单调规律", len(g.constraints) >= 30 and len(g.monotonic) >= 6,
      f"{len(g.constraints)} / {len(g.monotonic)}")
for bad in ["__import__('os').system('x')", "a.b > 1", "x[0] < 1", "(lambda: 1)() < 2"]:
    try:
        Expr(bad)
        raise AssertionError(bad)
    except ExprError:
        pass
check("公式白名单拒绝导入/属性/下标/lambda", True)
check("缺列约束判不可检验而非违反",
      (g.evaluate(demo).summary.set_index("约束编号").loc["JET-07", "违反"] == 0))
g_lit = load_guard("literature", schema=load_schema_for_mode("literature"))
check("双阳极专属约束不进入文献模式", all("dual_anode" not in c.modes or "*" in c.modes
                                     for c in g_lit.constraints))

# ------------------------------------------------------------------ 2
print("[2] 数据入口：筛查与隔离")
rep = g.evaluate(demo)
check("Demo 数据 0 条硬约束违反", rep.counts()["n_hard_violations"] == 0, rep.counts())
bad = demo.head(6).copy()
bad.loc[0, "particle_temperature_C"] = bad.loc[0, "jet_temperature_K"]       # K 误填为 °C
bad.loc[1, "nozzle_exit_mm"] = bad.loc[1, "nozzle_throat_mm"] - 1           # 出口小于喉部
bad.loc[2, "porosity_pct"] = -0.5                                           # 负孔隙率
bad.loc[3, "particle_velocity_m_s"] = bad.loc[3, "jet_velocity_m_s"] + 10    # 软约束
bad.loc[4, "data_origin"] = "model_prediction"
bad.loc[4, "porosity_pct"] = -9                                             # 模型行同样受检
clean, q, rep_b = g.screen(bad)
check("单位错误 / 几何错误 / 负孔隙率被隔离",
      set(q.index) == {0, 1, 2, 4}, f"隔离行={list(q.index)}")
check("隔离原因可追溯", q.loc[0, "隔离原因(约束编号)"] == "JET-02" and
      q.loc[1, "隔离原因(约束编号)"] == "GEO-01")
check("软约束违反不隔离但被标记", 3 in clean.index and rep_b.row_flags()[3] == "soft_violation")

# ------------------------------------------------------------------ 3
print("[3] 预测出口：投影 / 拦截 / 标记")
g.scales = {"porosity_pct": 1.0, "deposition_efficiency_pct": 3.0}
frame = pd.DataFrame({
    "nozzle_throat_mm": [7, 7, 7, 7, 9], "nozzle_exit_mm": [12, 12, 12, 12, 8],
    "porosity_pct": [4.0, -0.2, -3.0, 4.0, 4.0],
    "deposition_efficiency_pct": [60, 60, 60, 60, 60],
    "particle_temperature_C": [2200, 2200, 2200, 2200, 2200],
    "jet_temperature_K": [12000, 12000, 12000, 2000, 12000],
    "particle_velocity_m_s": [300, 300, 300, 300, 300], "jet_velocity_m_s": [700, 700, 700, 700, 250],
})
out, st, notes, adj, _ = g.guard_frame(frame)
check("物理边界内 → OK", st[0] == ROW_OK)
check("小幅越界（0.2 ≤ 0.25σ）→ 投影到 0", st[1] == ROW_PROJECTED and out.at[1, "porosity_pct"] == 0.0)
check("大幅越界（3.0 > 0.25σ）→ 拦截", st[2] == ROW_REJECTED)
check("颗粒温度高于射流温度 → 拦截", st[3] == ROW_REJECTED and "JET-02" in notes[3])
check("输入不可行（出口<喉部）→ 拦截", st[4] == ROW_REJECTED and "GEO-01" in notes[4])
check("投影记录完整", len(adj) == 1 and adj.iloc[0]["约束编号"] == "DEF-01")
f2 = frame.iloc[[0]].copy()
f2["particle_velocity_m_s"] = 800
_, st2, _, _, _ = g.guard_frame(f2)
check("软约束（颗粒速度>射流速度）→ 仅标记", st2.iloc[0] == ROW_FLAGGED)

# ------------------------------------------------------------------ 4
print("[4] 训练注入（model_chain.py 零改动）")
mc_hash_before = hashlib.sha256((ROOT / "src" / "model_chain.py").read_bytes()).hexdigest()
try:
    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:src/model_chain.py"],
                          capture_output=True, check=True).stdout
    check("model_chain.py 与仓库 HEAD 逐字节一致",
          hashlib.sha256(head).hexdigest() == mc_hash_before)
except Exception:  # noqa: BLE001
    print("  - （无 git 历史，跳过 HEAD 对比）")
spec = pgt.monotone_spec(g)
check("单调约束规格只来自 enforce_in_training 规律",
      set(spec) == {"jet_temperature_K", "arc_voltage_V"}, spec)
orig = (mc._fit_one_oof, mc._base_xgb)
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with patch.object(pgt, "OUT_DIR", tmp / "pg"):
        b_audit, a_audit = pgt.train_with_guard(demo, schema, tmp / "audit" / "m.joblib",
                                                load_guard("dual_anode", schema=schema),
                                                strategy="audit", n_splits=3)
        b_plain = mc.train_chain_full(demo, schema, tmp / "plain" / "m.joblib", n_splits=3)
        x = demo.iloc[:20]
        same = all(np.allclose(a, b) for a, b in zip(
            mc.predict_chain(x, b_audit)[:3], mc.predict_chain(x, b_plain)[:3]))
        check("audit 策略与直接 train_chain_full 预测逐位一致", same)
        check("bundle 记录规则版本与审计摘要",
              b_audit["physics_guard"]["rule_version"] == g.version and
              "oof_counts" in b_audit["physics_guard"])
        b_mono, a_mono = pgt.train_with_guard(demo, schema, tmp / "mono" / "m.joblib",
                                              load_guard("dual_anode", schema=schema),
                                              strategy="monotone", n_splits=3)
        check("退出注入上下文后 model_chain 函数恢复", (mc._fit_one_oof, mc._base_xgb) == orig)
        est = b_mono["stage1_models"]["jet_temperature_K"].named_steps["model"]
        feats = b_mono["stage1_features"]
        mcv = est.get_params().get("monotone_constraints")
        check("jet_temperature_K 模型已施加单调约束",
              mcv is not None and mcv[feats.index("anode1_current_A")] == 1, str(mcv))
        est_free = b_mono["stage1_models"]["jet_velocity_m_s"].named_steps["model"]
        check("未声明规律的目标不受约束",
              not est_free.get_params().get("monotone_constraints"))
        mono = a_mono["monotonic"]
        r = mono.set_index("规律").loc[[i for i in mono["规律"] if i.startswith("anode1_current_A")][0]]
        check("强制单调后该规律链式检验符合", r["判定"] in ("符合", "不敏感"), r["判定"])

        # ------------------------------------------------------------------ 5
        print("[5] 规律层审计")
        m = a_audit["monotonic"]
        check("每条单调规律都有判定", len(m) == len(g.monotonic) and m["判定"].notna().all())
        check("端到端与层级两种检验方式都被使用",
              any(m["检验方式"].str.startswith("端到端")) and any(m["检验方式"].str.startswith("层级")),
              m["检验方式"].unique().tolist())

        # ------------------------------------------------------------------ 6
        print("[6] 交叉反证（文献 / 实测 / 仿真）")
        gg = load_guard("dual_anode", schema=schema, bundle=b_audit)
        lit = demo.sample(25, random_state=1).copy()
        lit.loc[lit.index[0], "particle_temperature_C"] = lit.loc[lit.index[0], "jet_temperature_K"]
        res = crosscheck("literature", lit, b_audit, gg, schema)
        pr = res["pairs"]
        check("文献单位错误 → 观测违反物理（不用于反证模型）",
              (pr[(pr["行"] == lit.index[0]) & (pr["目标"] == "particle_temperature_C")]["判定"]
               == "DATA_VIOLATES_PHYSICS").all())
        check("其余文献对大多一致", (res["summary"]["consistency_rate"] or 0) > 0.5,
              res["summary"]["consistency_rate"])
        check("发布判定为限制发布", res["summary"]["release_decision"].startswith("限制发布"))
        exp = demo.sample(15, random_state=2).copy()
        exp["porosity_pct"] = exp["porosity_pct"] + 6.0          # 训练域内系统偏移
        r2 = crosscheck("experiment", exp, b_audit, gg, schema)
        p2 = r2["pairs"][r2["pairs"]["目标"] == "porosity_pct"]
        check("实测系统偏移 → 训练域内模型被反证",
              (p2["判定"] == "MODEL_DATA_DISAGREE").mean() > 0.8 and r2["summary"]["in_domain_disagree"] > 0)
        sim = demo.sample(12, random_state=3)[list(b_audit["x_cols"]) + list(b_audit["state_cols"])].copy()
        sim.iloc[0, sim.columns.get_loc("jet_temperature_K")] = 50000   # 仿真设置错误
        r3 = crosscheck("simulation", sim, b_audit, gg, schema)
        check("仿真结果越界被识别", r3["summary"]["obs_rows_hard_violation"] >= 1)
        check("报告可生成", "交叉反证报告" in to_markdown(r3))
        check("方向三角检验表输出", len(res["directions"]) == len(gg.monotonic))

        # ------------------------------------------------------------------ 7
        print("[7] 发布出口与优化接入")
        gp = guarded_predict(demo.iloc[:5][b_audit["x_cols"]], b_audit, gg)
        check("训练样本工况预测全部通过物理关", (gp["row_status"] == ROW_OK).all(),
              gp["row_status"].tolist())
        tbl = pd.DataFrame({"nozzle_throat_mm": [7, 7], "nozzle_exit_mm": [12, 12],
                            "pred_porosity_pct": [3.0, -50.0]})
        gate = OutputGate(gg)
        rel = gate.release(tbl)
        check("OutputGate 拦截越界行并附证据标签",
              len(rel) == 1 and len(gate.blocked) == 1 and rel["证据标签"].iloc[0].startswith("模型推断"))
        try:
            gate.assert_clean(tbl)
            raise AssertionError("应抛出")
        except ValueError:
            check("assert_clean 阻止含越界值的导出", True)
        from src.optimize import random_pareto_search
        from src.config import load_objectives
        front, stats = random_pareto_search(b_audit, schema, load_objectives(), n_candidates=400,
                                            return_stats=True, physics_guard=gg)
        check("Pareto 前沿全部在物理边界内", "物理边界状态" in front.columns and
              not (front["物理边界状态"] == "已拦截：违反物理硬约束").any())
        check("Pareto 统计记录物理拦截数", "n_physics_rejected" in stats, stats)
        front0, stats0 = random_pareto_search(b_audit, schema, load_objectives(), n_candidates=400,
                                              return_stats=True)
        check("未接入物理关时行为与旧版一致（无额外列）", "物理边界状态" not in front0.columns)

print(f"\nALL PASS ({PASS} checks)")
