# -*- coding: utf-8 -*-
"""V1.10 T3 学习器注册与注入测试（SYNTHETIC 数据）

断言：
  1. C0（默认，注入包裹但零替换）训练 → 136… 本测试为 2 固定行 × 全链输出，
     与 outputs/v191_baseline_predictions.json（V1.9.1 基线）逐值相同；
  2. C1–C4 各训练一次、保存、在**新进程**中加载并预测成功；
  3. 注入退出后 model_chain 模块构造点恢复原状；
  4. src/model_chain.py 行尾归一化 sha256 不变（f925aa0c…）；
  5. rf 配置训练后，导出文本（Results_Summary 等）不出现「XGBoost 模型」字样，
     且方法描述与实际学习器一致；
  6. monotone 与非 xgb 学习器组合被拒绝（两个方向）。
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from src.config import load_schema
from src.data_utils import load_table
from src.model_chain import train_chain_full, predict_chain, _base_xgb, _base_xgb_clf, _fit_performance_model
from src import learners as L

MC_BASELINE_V19 = "f925aa0c052a1b555fd0a594041471080520fd38937e56f7f48d502be443a7b8"  # 修复前（存档）
MC_BASELINE = "51021b9c56370e13c8bb25c4f5969fcd6fb5e3b92ad038ae964664ee936693f3"  # V2.1 + ML-CORE-01（2026-11-16 用户批准合入；同 v191_invariants_check，SPEC_V3 §13.3）
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def norm_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _fixed_inputs():
    schema = load_schema()
    row_mid = {}
    for sec in ["structure_inputs", "process_inputs"]:
        for col, spec in schema[sec].items():
            row_mid[col] = (float(spec["min"]) + float(spec["max"])) / 2
    row_alt = dict(row_mid)
    row_alt.update({"anode_spacing_mm": 6.0, "nozzle_throat_mm": 8.0, "nozzle_exit_mm": 10.0,
                    "secondary_laval_length_mm": 30.0, "powder_injection_angle_deg": 60.0,
                    "anode1_current_A": 400.0, "anode2_current_A": 380.0, "Ar_flow_slpm": 50.0,
                    "H2_flow_slpm": 8.0, "powder_feed_g_min": 25.0, "spray_distance_mm": 100.0,
                    "traverse_speed_mm_s": 200.0})
    return pd.DataFrame([row_mid, row_alt])


def _predict2(bundle):
    X = _fixed_inputs()
    states, defects, perf, unc = predict_chain(X, bundle)
    return {"inputs": X.to_dict(orient="list"),
            "states": states.to_dict(orient="list"),
            "defects": defects.to_dict(orient="list"),
            "perf": perf.to_dict(orient="list"),
            "unc": unc.to_dict(orient="list")}


def _flat(d):
    return {f"{s}.{c}[{i}]": v for s, cols in d.items()
            for c, vals in cols.items() for i, v in enumerate(vals)}


DEMO = ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx"
df = load_table(DEMO)
schema = load_schema()

# ---- 4. model_chain.py 哈希不变（先断言，失败立即停） ----
h = norm_sha(ROOT / "src/model_chain.py")
check("4. model_chain.py 哈希不变（行尾归一化）", h == MC_BASELINE, h[:16])
if h != MC_BASELINE:
    print("红线被触碰，中止")
    sys.exit(1)

# ---- 1. C0 注入包裹训练 → 与 v191 基线逐值相同 ----
tmp = Path(tempfile.mkdtemp(prefix="learners_C0_"))
with L.inject_learners("C0"):
    b0 = train_chain_full(df, schema, tmp / "c0.joblib", n_splits=3)
L.record_learner_config(b0)
base = json.loads((ROOT / "outputs/v191_baseline_predictions.json").read_text(encoding="utf-8"))
base.pop("_meta", None)
diffs = []
f_new, f_base = _flat(_predict2(b0)), _flat(base)
for k in f_base:
    a, b_ = f_new.get(k), f_base[k]
    if a is None or b_ is None:
        if a is not b_ and not (a is None and b_ is None):
            diffs.append(k)
        continue
    if isinstance(a, (int, float)) and isinstance(b_, (int, float)):
        fa, fb = float(a), float(b_)
        if fa != fb and not (np.isnan(fa) and np.isnan(fb)):
            diffs.append(k)
    elif a != b_:
        diffs.append(k)
check("1. C0 注入训练 → 预测与 V1.9.1 基线逐值相同", not diffs,
      f"{len(diffs)} 处差异" + (f"：{diffs[:3]}" if diffs else ""))
check("1b. C0 记录 preset=C0 且 injected=False",
      b0.get("learner_config", {}).get("preset") == "C0"
      and b0["learner_config"]["injected"] is False)

# ---- 2. C1–C4 训练 + 保存 + 新进程加载预测 ----
ok_all = True
details = []
for preset in ("C1", "C2", "C3", "C4"):
    d = Path(tempfile.mkdtemp(prefix=f"learners_{preset}_"))
    try:
        with L.inject_learners(preset):
            b = train_chain_full(df, schema, d / "model.joblib", n_splits=3)
            L.record_learner_config(b)  # 必须在注入上下文内记录实际使用的学习器
        lc = b.get("learner_config", {})
        # 类名记录与配置一致
        est = lc.get("estimator_classes", {})
        expect_stage1 = {"C1": "RandomForestRegressor", "C2": "XGBRegressor",
                         "C3": "RidgeCV", "C4": "RandomForestRegressor"}[preset]
        expect_stage3 = {"C1": "RandomForestRegressor", "C2": "XGBRegressor",
                         "C3": "RidgeCV", "C4": "GaussianProcessRegressor"}[preset]
        ok_est = est.get("stage1") == expect_stage1 and est.get("stage3") == expect_stage3
        # 新进程加载 + 预测
        code = "\n".join([
            "import sys, json, joblib, pandas as pd",
            f"sys.path.insert(0, r'{ROOT}')",
            "from src.model_chain import predict_chain",
            "from src.config import load_schema",
            "b = joblib.load(r'" + str(d / 'model.joblib') + "')",
            "s = load_schema()",
            "row = {}",
            "for sec in ['structure_inputs', 'process_inputs']:",
            "    for c, sp in s[sec].items():",
            "        row[c] = (float(sp['min']) + float(sp['max'])) / 2",
            "X = pd.DataFrame([row])",
            "st, de, pe, un = predict_chain(X, b)",
            "print(json.dumps({'ok': True, 'n_state': len(st.columns), "
            "'n_perf': len(pe.columns), 'unc_cols': list(un.columns)}))",
        ])
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, encoding="utf-8", timeout=300)
        if r.returncode != 0:
            details.append(f"{preset} load-stderr: {r.stderr.strip()[-200:]}")
        loaded = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
        ok_load = loaded.get("ok") is True
        ok_all = ok_all and ok_est and ok_load
        details.append(f"{preset}(est={ok_est}, load={ok_load}, unc={loaded.get('unc_cols')})")
    except Exception as e:  # noqa: BLE001
        ok_all = False
        details.append(f"{preset}: {type(e).__name__}: {e}")
check("2. C1–C4 训练+保存+新进程加载预测（类名记录一致）", ok_all, "；".join(details))

# ---- 3. 注入退出后恢复原状 ----
check("3. 注入退出后 model_chain 构造点恢复原状",
      not getattr(_base_xgb, "_is_learner_injection", False)
      and not getattr(_base_xgb_clf, "_is_learner_injection", False)
      and not getattr(_fit_performance_model, "_is_learner_injection", False)
      and not getattr(_base_xgb, "_is_monotone_wrapper", False))

# ---- 5. rf 配置导出文本一致性 ----
try:
    from src.paper_output import PaperExporter
    d5 = Path(tempfile.mkdtemp(prefix="learners_text_"))
    with L.inject_learners("C1"):
        b1 = train_chain_full(df, schema, d5 / "model.joblib", n_splits=3)
        L.record_learner_config(b1)
    ex = PaperExporter(df, schema, b1, lang="zh", formats=("png",), demo=True,
                       prefix="LNR_", run_dir=d5 / "export", mode_id="dual_anode")
    summary = ex.write_results_summary()
    text = summary.read_text(encoding="utf-8")
    kind1 = ex._model_kind("stage1", list(b1["stage1_models"])[0])
    t3 = list(b1["stage3_models"])[0]
    kind3 = ex._model_kind("stage3", t3)
    check("5. rf 配置：导出文本无「XGBoost 模型」字样", "XGBoost 模型" not in text,
          f"summary={summary.name}")
    check("5b. 方法描述与实际学习器一致",
          kind1 == "RandomForest" and kind3 == "RandomForest"
          and "RandomForest" in text,
          f"stage1={kind1}, stage3={kind3}")
except Exception as e:  # noqa: BLE001
    check("5. rf 配置：导出文本一致性", False, f"{type(e).__name__}: {e}")

# ---- 6. monotone 与非 xgb 组合被拒绝（两方向） ----
from src.modes import load_schema_for_mode
from src.physics_guard import load_guard
from src.physics_guard.training import train_with_guard, inject_monotone, monotone_spec

guard = load_guard("dual_anode", schema=schema)
d6 = Path(tempfile.mkdtemp(prefix="learners_mono_"))
rejected_a = rejected_b = False
err_a = err_b = ""
try:  # 方向 a：inject_monotone 在外 + inject_learners(C1) 在内
    spec = monotone_spec(guard)
    with inject_monotone(spec), L.inject_learners("C1"):
        pass
except ValueError as e:
    rejected_a = "单调约束" in str(e) or "XGBoost" in str(e)
    err_a = str(e)[:60]
try:  # 方向 b：train_with_guard(strategy="monotone", learner_config="C1")
    train_with_guard(df, schema, d6 / "m.joblib", guard, strategy="monotone",
                     learner_config="C1", n_splits=None)
except ValueError as e:
    rejected_b = "单调约束" in str(e) or "XGBoost" in str(e)
    err_b = str(e)[:60]
check("6a. inject_monotone 外层 + 非xgb 注入内层 → 拒绝", rejected_a, err_a)
check("6b. train_with_guard(monotone, C1) → 拒绝", rejected_b, err_b)

# 收尾：恢复正式模型（若有被触碰）
print()
if failures:
    print(f"LEARNERS TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("LEARNERS TEST PASSED")
