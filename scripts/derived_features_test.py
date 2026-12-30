# -*- coding: utf-8 -*-
"""V1.10 T6 派生物理特征测试（SYNTHETIC 数据）

断言：
  1. 关闭时（默认）训练+预测与 V1.9.1 基线逐值相同；
  2. 开启派生特征训练 → bundle 记录 + stage 特征集含派生列；
  3. 开启的 bundle 在**新进程**中加载 → ensure_from_bundle → 预测与本进程逐值一致
     （训练/预测同一特征构造路径的核心验证，防中位数插补静默掩盖）；
  4. 未 ensure 的普通 predict 在新进程中列缺失被 _align 补 NaN——验证 ensure 的必要性
     （派生列值 ≠ 插补中位数值）；
  5. PhysicsGuard 对开启 bundle 的审计路径正常运行；
  6. model_chain.py 哈希不变。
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
from src.model_chain import train_chain_full, predict_chain
from src.features import (enable_derived, disable_derived, derived_enabled,
                          ensure_from_bundle)
from src import learners as L
from src.physics_guard import load_guard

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


def _flat(d):
    return {f"{s}.{c}[{i}]": v for s, cols in d.items()
            for c, vals in cols.items() for i, v in enumerate(vals)}


DERIVED = ["nozzle_area_ratio_sq", "H2_volume_fraction",
           "electrical_power_per_gas_mass_flow"]
df = load_table(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx")
schema = load_schema()

h = norm_sha(ROOT / "src/model_chain.py")
check("6. model_chain.py 哈希不变", h == MC_BASELINE, h[:16])
if h != MC_BASELINE:
    print("红线被触碰，中止")
    sys.exit(1)

# ---- 1. 关闭时（默认）与 V1.9.1 基线逐值相同 ----
tmp = Path(tempfile.mkdtemp(prefix="dv_off_"))
disable_derived()
check("0. 默认派生特征关闭", derived_enabled() == [])
b_off = train_chain_full(df, schema, tmp / "off.joblib", n_splits=3)
base = json.loads((ROOT / "outputs/v191_baseline_predictions.json").read_text(encoding="utf-8"))
base.pop("_meta", None)
X = _fixed_inputs()
st, de, pe, un = predict_chain(X, b_off)
mine = {"inputs": X.to_dict(orient="list"), "states": st.to_dict(orient="list"),
        "defects": de.to_dict(orient="list"), "perf": pe.to_dict(orient="list"),
        "unc": un.to_dict(orient="list")}
f_new, f_base = _flat(mine), _flat(base)
diffs = []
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
check("1. 关闭时训练+预测与 V1.9.1 基线逐值相同", not diffs,
      f"{len(diffs)} 处差异" + (f"：{diffs[:3]}" if diffs else ""))

# ---- 2. 开启派生特征训练（train_with_guard：正式入口与 bundle 记录点）----
tmp2 = Path(tempfile.mkdtemp(prefix="dv_on_"))
from src.physics_guard.training import train_with_guard
guard_dv = load_guard("dual_anode", schema=schema)
b_on, _audit_dv = train_with_guard(df, schema, tmp2 / "on.joblib", guard_dv,
                                   strategy="audit", screen=False,
                                   derived_features=DERIVED)
dv = b_on.get("derived_features") or {}
check("2a. bundle 记录派生特征", dv.get("enabled") == DERIVED, str(dv.get("enabled")))
feats1 = b_on.get("stage1_features") or []
present = [c for c in DERIVED if c in feats1]
check("2b. stage1 特征集含派生列（数据可计算的派生列）",
      len(present) >= 2 and all(c in feats1 for c in present),
      f"{present}/{len(feats1)} 列（demo 数据缺 arc_voltage_V 时电功率类派生列不可算）")

# ---- 3+4. 新进程：ensure 前后预测对比 ----
code = "\n".join([
    "import sys, json, joblib, pandas as pd",
    f"sys.path.insert(0, r'{ROOT}')",
    "from src.model_chain import predict_chain",
    "from src.config import load_schema",
    "from src.features import ensure_from_bundle, add_physics_features",
    "b = joblib.load(r'" + str(tmp2 / 'on.joblib') + "')",
    "s = load_schema()",
    "row = {}",
    "for sec in ['structure_inputs', 'process_inputs']:",
    "    for c, sp in s[sec].items():",
    "        row[c] = (float(sp['min']) + float(sp['max'])) / 2",
    "X = pd.DataFrame([row])",
    "# 未 ensure：派生列缺失（会被 _align 补 NaN → 插补掩盖风险）",
    "base_no = add_physics_features(X.reindex(columns=b['x_cols']))",
    "st1, de1, pe1, un1 = predict_chain(X, b)",
    "# ensure 后：派生列真实计算",
    "ensure_from_bundle(b)",
    "st2, de2, pe2, un2 = predict_chain(X, b)",
    "diff = (st1.fillna(-999) != st2.fillna(-999)).any().any() or \\",
    "       (pe1.fillna(-999) != pe2.fillna(-999)).any().any()",
    "out = {'ok': True, 'ensure_changes_result': bool(diff),",
    " 'derived_cols_present': all(c in base_no.columns for c in",
    "   (b.get('derived_features') or {}).get('enabled', []))}",
    "print(json.dumps(out))",
])
r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                   text=True, encoding="utf-8", timeout=300)
loaded = {}
if r.returncode == 0:
    loaded = json.loads(r.stdout.strip().splitlines()[-1])
else:
    check("3. 新进程 ensure 路径", False, f"stderr: {r.stderr.strip()[-200:]}")
check("3. 新进程加载开启 bundle → ensure 后预测成功",
      loaded.get("ok") is True and loaded.get("ensure_changes_result") is True,
      f"ensure 改变预测={loaded.get('ensure_changes_result')}（True=ensure 必要且生效）")
check("4. 未 ensure 时派生列缺失（验证插补掩盖风险真实存在，ensure 是必要防线）",
      loaded.get("derived_cols_present") is False)

# ---- 5. PhysicsGuard 审计路径对开启 bundle 正常运行 ----
guard = load_guard("dual_anode", schema=schema)
try:
    ensure_from_bundle(b_on)
    st2, de2, pe2, un2 = predict_chain(X, b_on)
    parts = [X.reset_index(drop=True), st2.reset_index(drop=True),
             de2.reset_index(drop=True), pe2.reset_index(drop=True)]
    frame = pd.concat(parts, axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
    _, status, notes, _, _ = guard.guard_frame(frame, source="model")
    ok_guard = len(status) == len(frame)
except Exception as e:  # noqa: BLE001
    ok_guard = False
    notes = str(e)
check("5. PhysicsGuard 对开启派生特征的预测帧正常运行", ok_guard,
      "" if ok_guard else str(notes)[:120])
ensure_from_bundle({})  # 清理状态
disable_derived()

print()
if failures:
    print(f"DERIVED FEATURES TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("DERIVED FEATURES TEST PASSED")
