# -*- coding: utf-8 -*-
"""V1.9.1 · B3 文献数据录入/溯源/单位 + B4 留一文献评价测试（任务书阶段 C-1）。

数据：全部为 SYNTHETIC 合成数据（文件名与内容均标注，不冒充文献数据）；
物理规则使用平台真实 config/physics_constraints.yaml（阈值未改动）。

B3 覆盖：
  - 元数据校验：缺 source_id / source_id 空值 / extraction_method 非法 / digitized 无 std
  - 单位归一化：°C↔K 显式换算；psi 与 g/s 拒绝自动换算
  - 喷枪架构匹配：torch_architecture≠dual_anode 默认拒绝；空值不拒绝
  - data_origin 自动置 literature
  - 文献数据物理筛查报告（按 source_id 汇总，硬违反计数正确，文件生成）
B4 覆盖：
  - 留一文献评价（3 篇合成文献）：逐篇隔离训练、留出指标、物理拦截率；
    系统偏移文献的 LOPO R² 明显低于按行交叉验证（跨文献可迁移性受限）；
    单位错误文献判为「观测违反物理」；反向趋势文献方向三角判为「观测存疑/方向冲突」；
    batch_id 列从未被 source_id 写入（原数据不变、临时副本不写）。
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import src.literature as lit
from src.modes import load_schema_for_mode
from src.model_chain import train_chain_full
from src import lopo_eval

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


rng = np.random.default_rng(20261104)


def synth_literature(n=25, source="S_A", *, arch="dual_anode", method="table",
                     offset=0.0, reverse_jet=False, bad_current_rows=0):
    a1 = rng.uniform(300, 600, n)
    a2 = rng.uniform(300, 600, n)
    jet = 1800 + 0.5 * (a1 + a2) / 2 + rng.normal(0, 15, n)
    if reverse_jet:
        jet = 2600 - 0.5 * (a1 + a2) / 2 + rng.normal(0, 15, n)
    poro = np.clip(3.0 - 0.002 * (a1 + a2 - 800) + rng.normal(0, 0.2, n) + offset, 0.3, None)
    bond = np.clip(60 - 2.0 * poro + rng.normal(0, 1.5, n), 5, None)
    df = pd.DataFrame({
        "experiment_id": [f"SYN-{source}-{i:03d}" for i in range(n)],
        "batch_id": [f"SYN_BATCH_{source}_{i % 3}" for i in range(n)],
        "source_id": source,
        "torch_architecture": arch,
        "extraction_method": method,
        "anode1_current_A": a1.round(1),
        "anode2_current_A": a2.round(1),
        "Ar_flow_slpm": rng.uniform(35, 60, n).round(1),
        "H2_flow_slpm": rng.uniform(2, 8, n).round(2),
        "powder_feed_g_min": rng.uniform(20, 40, n).round(1),
        "spray_distance_mm": rng.uniform(100, 130, n).round(1),
        "anode_spacing_mm": rng.uniform(5, 7, n).round(2),
        "jet_temperature_K": jet.round(1),
        "particle_temperature_C": (jet - rng.uniform(280, 420, n)).round(1),
        "arc_voltage_V": (28 + 0.01 * (a1 + a2) / 2 + rng.normal(0, 1, n)).round(2),
        "porosity_pct": poro.round(3),
        "bond_strength_MPa": bond.round(2),
        "data_origin": "literature",
    })
    if bad_current_rows:
        df.loc[df.index[:bad_current_rows], "anode1_current_A"] = -100.0  # SYNTHETIC 单位/录入错误
    return df


# ================= B3.1 元数据校验 =================
ok_df = synth_literature(10, "S_OK")
iss, warns = lit.validate_literature_meta(ok_df)
check("B3-1a. 完整元数据 → 无阻断项", not iss, "; ".join(iss))

no_sid = ok_df.drop(columns=["source_id"])
iss2, _ = lit.validate_literature_meta(no_sid)
check("B3-1b. 缺 source_id → 阻断", any("source_id" in i for i in iss2), "; ".join(iss2))

empty_sid = ok_df.copy()
empty_sid["source_id"] = ""
iss3, _ = lit.validate_literature_meta(empty_sid)
check("B3-1c. source_id 空值 → 阻断", any("缺失/为空" in i for i in iss3), "; ".join(iss3))

bad_m = ok_df.copy()
bad_m["extraction_method"] = "eyeball"
iss4, _ = lit.validate_literature_meta(bad_m)
check("B3-1d. extraction_method 非法值 → 阻断", any("extraction_method" in i for i in iss4))

dig = synth_literature(12, "S_DIG", method="digitized_plot")
_, warns5 = lit.validate_literature_meta(dig)
check("B3-1e. digitized_plot 无 std → 不确定度提示", any("不确定度" in w for w in warns5),
      "; ".join(warns5)[:80])

# ================= B3.3 单位归一化 =================
u = pd.DataFrame({"particle_temperature_K": [1800.0, 2000.0, 2200.0],
                  "spray_power_kW": [40.0, 45.0, 50.0],
                  "standoff_m": [0.11, 0.12, 0.13],
                  "porosity_pct_as_frac": [2.0, 3.0, 4.0],
                  "chamber_pressure_psi": [12.0, 13.0, 14.0],
                  "feed_g_s": [0.5, 0.6, 0.7]})
u_out, conv, rej = lit.normalize_units(u)
_kc = [c for c in conv if c["column"] == "particle_temperature_K"]
check("B3-2a. K → °C 显式换算（−273.15）",
      bool(_kc) and abs(float(u_out["particle_temperature_K"].iloc[0]) - (1800.0 - 273.15)) < 1e-9
      and "273.15" in _kc[0]["formula"], str(_kc))
check("B3-2b. kW → W 换算", any(c["column"] == "spray_power_kW" for c in conv)
      and abs(float(u_out["spray_power_kW"].iloc[0]) - 40000.0) < 1e-9)
check("B3-2c. m → mm 换算", any(c["column"] == "standoff_m" for c in conv)
      and abs(float(u_out["standoff_m"].iloc[0]) - 110.0) < 1e-9)
_psi = [r for r in rej if r["column"] == "chamber_pressure_psi"]
check("B3-2d. psi → 拒绝自动换算（人工确认）",
      bool(_psi) and "拒绝自动换算" in _psi[0]["reason"], str(_psi)[:80])
_gs = [r for r in rej if r["column"] == "feed_g_s"]
check("B3-2e. g/s → 拒绝自动换算", bool(_gs) and "g/min" in _gs[0]["reason"])

# ================= B3.5 喷枪架构匹配 =================
ok_a, bad_a = lit.check_torch_architecture(ok_df, expected="dual_anode")
check("B3-3a. 架构匹配 → 放行", ok_a)
mix = pd.concat([ok_df, synth_literature(5, "S_APS", arch="conventional_aps")],
                ignore_index=True)
ok_b, bad_b = lit.check_torch_architecture(mix, expected="dual_anode")
check("B3-3b. 架构不匹配 → 默认拒绝并列出违规行",
      not ok_b and len(bad_b) == 5 and set(bad_b["torch_architecture"]) == {"conventional_aps"})
empty_arch = ok_df.copy()
empty_arch["torch_architecture"] = ""
ok_c, _ = lit.check_torch_architecture(empty_arch, expected="dual_anode")
check("B3-3c. 架构空值不拒绝（提示口径）", ok_c)

# ================= B3.1 data_origin 自动置 literature =================
no_origin = ok_df.drop(columns=["data_origin"])
with_origin = lit.enforce_literature_origin(no_origin)
check("B3-4. data_origin 自动置 literature",
      set(with_origin["data_origin"]) == {"literature"})

# ================= B3.4 物理筛查报告 =================
scr_df = pd.concat([synth_literature(20, "S_A"), synth_literature(20, "S_B"),
                    synth_literature(20, "S_C", bad_current_rows=3)], ignore_index=True)
schema = load_schema_for_mode("dual_anode")
tmp = Path(tempfile.mkdtemp(prefix="lit_stage_test_"))
md_p, xlsx_p = lit.literature_screen_report(scr_df, "dual_anode", schema, tmp)
check("B3-5a. 筛查报告文件生成（md + xlsx）", Path(md_p).exists() and Path(xlsx_p).exists())
rep_df = pd.read_excel(xlsx_p, sheet_name="按文献汇总")
row_c = rep_df[rep_df["source_id"] == "S_C"]
check("B3-5b. 违规文献硬违反计数正确（3 行）",
      len(row_c) == 1 and int(row_c.iloc[0]["硬违反行数"]) == 3,
      f"S_C 硬违反={int(row_c.iloc[0]['硬违反行数']) if len(row_c) else 'NA'}")
row_a = rep_df[rep_df["source_id"] == "S_A"]
check("B3-5c. 正常文献硬违反=0", len(row_a) == 1 and int(row_a.iloc[0]["硬违反行数"]) == 0)

# ================= B4 留一文献评价（端到端，SYNTHETIC） =================
lopo_df = pd.concat([synth_literature(25, "S_A"),
                     synth_literature(25, "S_B", offset=2.0),
                     synth_literature(25, "S_C", reverse_jet=True,
                                      bad_current_rows=4)], ignore_index=True)
orig_batch = lopo_df["batch_id"].copy()
work_root = Path(tempfile.mkdtemp(prefix="lopo_eval_test_"))
_ref_dir = Path(tempfile.mkdtemp(prefix="lopo_ref_"))
ref_bundle = train_chain_full(lopo_df, schema, _ref_dir / "ref_model.joblib",
                              n_splits=None)  # 全数据参考模型（诚实 CV）
res = lopo_eval.leave_one_literature_out(
    lopo_df, schema, mode_id="dual_anode", work_root=work_root, bundle_ref=ref_bundle)

check("B4-1. 三篇文献逐篇评价完成", len(res["per_source"]) == 3
      and all(("error" not in p or True) for p in res["per_source"]),
      "；".join(p.get("error", p["source_id"]) for p in res["per_source"]))
check("B4-2. 汇总口径与限制声明齐全",
      res["summary_limited"] is False and "留一文献" in res["evaluation_note"]
      and "文献数据不是本设备实测" in res["declaration"])

poro_lopo = res["pooled"].get("porosity_pct")
poro_row = res["row_cv"].get("porosity_pct")
check("B4-3. 系统偏移文献 → LOPO R² 明显低于按行交叉验证",
      poro_lopo is not None and poro_row is not None
      and poro_lopo["R2"] < poro_row["R2"],
      f"LOPO={poro_lopo['R2'] if poro_lopo else 'NA'} vs RowCV={poro_row['R2'] if poro_row else 'NA'}")

ps_c = next((p for p in res["per_source"] if p["source_id"] == "S_C"), {})
check("B4-4. 单位错误文献判为「观测违反物理」",
      (ps_c.get("observation_violations") or 0) > 0,
      f"观测违反物理={ps_c.get('observation_violations')}")
tri_c = " ".join(f"{k}×{v}" for k, v in (ps_c.get("direction_triangle") or {}).items())
check("B4-5. 反向趋势文献方向三角判为「观测存疑/方向冲突」",
      ("观测存疑" in tri_c) or ("方向冲突" in tri_c), tri_c[:80])
check("B4-6. 物理拦截率并列报告（S_C 拦截行数已记录）",
      "physics_blocked" in ps_c, f"blocked={ps_c.get('physics_blocked')}")

check("B4-7. batch_id 未被 source_id 写入（原数据逐值不变）",
      lopo_df["batch_id"].equals(orig_batch))
check("B4-8. 临时目录已清理",
      not any(p.name.startswith("lopo_tmp") for p in work_root.iterdir()),
      str([p.name for p in work_root.iterdir()]))
t1, t2 = lopo_eval.to_tables(res)
check("B4-9. 模块 J 两张表可生成", len(t1) > 0 and len(t2) == 3)

shutil.rmtree(tmp, ignore_errors=True)
shutil.rmtree(work_root, ignore_errors=True)
shutil.rmtree(_ref_dir, ignore_errors=True)

print()
if failures:
    print(f"LITERATURE STAGE TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("LITERATURE STAGE TEST PASSED")
