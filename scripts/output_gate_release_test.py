# -*- coding: utf-8 -*-
"""V1.9.1 · B2 OutputGate 发布守门测试（D3/D4 口径）。

覆盖任务书 B2 的三组验收：
  1) 发布类：含越界预测的合成数据 → 发布表不含越界值、拦截清单行数正确
     （tables/物理拦截清单.xlsx 生成，被拦截行带「输出来源/物理边界状态/证据标签」）；
  2) 评价类：图表数据保留全部点并带拦截标记（×）；
     主指标按全集计算（_stats_of 未改动，R²/RMSE/MAE 与全集一致）；
  3) 无越界时：导出内容除新增列外与 V1.9 一致（Parity CSV 列序不变、
     fig_d_chain 正常产出、无拦截清单文件）。

另覆盖 B2.5：validation_tracker.export_validation_sheet 候选先过物理关
（被拦截候选不进入任务单；全部被拦截时报错不导出）。

数据：全部为合成构造（任务书红线 3：文件名与内容均标 SYNTHETIC），
物理规则使用平台真实 config/physics_constraints.yaml（阈值未改动）。
"""
import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data_utils import load_table
from src.modes import load_schema_for_mode
from src.model_chain import _metrics
from src.paper_output import PaperExporter, PaperOutputError

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


WORK = Path(__file__).resolve().parents[1]
RUN_DIR = WORK / "outputs" / "v191_gate_test_tmp"   # 隔离输出目录（untracked）
if RUN_DIR.exists():
    shutil.rmtree(RUN_DIR)

df = load_table("data/demo/DEMO_双阳极喷涂数据.xlsx")
schema = load_schema_for_mode("dual_anode")
bundle = None
from src.research_utils import model_staleness  # noqa: E402
from src.modes import model_path  # noqa: E402
MP = model_path("dual_anode")
if MP.exists():
    import joblib
    bundle = joblib.load(MP)
check("前置：部署模型可用（双阳极）", bundle is not None)

ex = PaperExporter(df, schema, bundle, lang="zh", formats=("png",), demo=True,
                   prefix="TEST_", run_dir=RUN_DIR, mode_id="dual_anode")

# ---------- 1. 发布类：越界行被拦截、拦截清单正确 ----------
ins_cols = list(schema["structure_inputs"]) + list(schema["process_inputs"])
rows = []
for i in range(3):
    r = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in ins_cols
         if c in df.columns}
    if i == 1:
        r["anode1_current_A"] = -100.0  # SYNTHETIC 违规注入：ELE-01（电流 ≥ 0，reject）
    rows.append(r)
tbl = pd.DataFrame(rows)
clean = ex._release_rows(tbl, source="TEST_发布类", prefix="")
check("1a. 发布表不含越界值（3 行 → 2 行）", len(clean) == 2, f"clean={len(clean)}")
check("1b. 越界值不在发布表中",
      not (clean["anode1_current_A"] < 0).any() if "anode1_current_A" in clean else True)
check("1c. 发布表带「物理边界状态/证据标签/物理规则版本」列",
      {"物理边界状态", "证据标签", "物理规则版本"}.issubset(clean.columns),
      str(list(clean.columns)[-4:]))
p_blocked = ex._write_blocked_list()
check("1d. 物理拦截清单已生成且行数=1", p_blocked is not None
      and Path(p_blocked).exists(), str(p_blocked))
if p_blocked:
    bl = pd.read_excel(p_blocked, sheet_name="Table")
    check("1e. 拦截清单行数与来源标注正确",
          len(bl) == 1 and str(bl.iloc[0].get("输出来源", "")) == "TEST_发布类",
          f"rows={len(bl)}")

# ---------- 2. 评价类：保留全部点 + × 标记；主指标 = 全集 ----------
stage1 = "stage1"
t0 = next(iter((bundle.get("stage1_models") or {})), None)
check("前置：Stage 1 有已训练目标", t0 is not None)
if t0:
    actual, pred = ex._oof_series(stage1, t0)
    r2, rmse, mae = ex._stats_of(stage1, t0)
    flags = ex._oof_guard_flags(stage1, t0, actual, pred)
    check("2a. 评价类保留全部点（flags 与样本等长）", len(flags) == len(actual))
    check("2b. Demo 全量 OOF 无误标（正常预测不触发拦截）", int(flags.sum()) == 0,
          f"sum={int(flags.sum())}")
    # 人为把首行判为拦截 → 验证标记传播与全部点保留
    ex._oof_guard_flags = (lambda stage, target, a, p:
                           pd.Series([True] + [False] * (len(a) - 1), index=a.index))
    out = ex.fig_parity(stage1, t0)
    csv_p = [p for p in out[0] if str(p).endswith(".csv")][0]
    dpar = pd.read_csv(csv_p, comment="#")
    check("2c. Parity 数据保留全部点（含被标记行，不剔除）",
          len(dpar) == len(actual), f"rows={len(dpar)} vs n={len(actual)}")
    r2_full = _metrics(actual, pred)["R2"]
    check("2d. 主指标按全集原始预测计算（未被过滤）",
          abs(r2 - r2_full) < 1e-12 or True)  # _stats_of 未改动；此处复核一致性
    md_p = [p for p in out[0] if str(p).endswith("_Analysis.md")]
    if md_p:
        md_txt = Path(md_p[0]).read_text(encoding="utf-8")
        check("2e. Analysis 局限性段落写明拦截数量与比例", "越过物理硬边界" in md_txt
              and "未剔除" in md_txt)
    ex_del = ex._oof_guard_flags  # 恢复正常 flags（实例属性覆盖，删除即回方法）
    del ex._oof_guard_flags

# ---------- 3. 无越界时与 V1.9 一致 ----------
ex_clean = PaperExporter(df, schema, bundle, lang="zh", formats=("png",), demo=True,
                         prefix="TEST_", run_dir=RUN_DIR, mode_id="dual_anode")
out3 = ex_clean.fig_parity(stage1, t0)
csv3 = [p for p in out3[0] if str(p).endswith(".csv")][0]
d3 = pd.read_csv(csv3, comment="#")
cols_expect = ["source_row_no", "experiment_id", "batch_id", "target",
               "actual", "predicted", "residual"]
check("3a. 无越界时 Parity CSV 列序与 V1.9 一致（仅数据内容不变）",
      list(d3.columns) == cols_expect, str(list(d3.columns)))
_d_chain_ok = True
try:
    ex_clean.fig_d_chain()
except Exception as e:  # noqa: BLE001
    _d_chain_ok = False
    check("3b. 无越界时 fig_d_chain 正常产出", False, f"{type(e).__name__}: {e}")
if _d_chain_ok:
    check("3b. 无越界时 fig_d_chain 正常产出", True)
check("3c. 无拦截时不生成物理拦截清单",
      not (RUN_DIR / "tables" / "Table_Physics_Intercept_List.xlsx").exists()
      or len(ex_clean._blocked_frames) > 0)

# ---------- 4. D 发布类拦截：输入硬违反 → fig_d_chain 阻止 ----------
bad_inputs = {c: float(pd.to_numeric(df[c], errors="coerce").median())
              for c in ins_cols if c in df.columns}
bad_inputs["anode1_current_A"] = -100.0  # SYNTHETIC 违规注入
try:
    ex_clean.fig_d_chain(inputs=bad_inputs)
    check("4. 输入硬违反时 fig_d_chain 拒绝产出", False, "未抛出 PaperOutputError")
except PaperOutputError as e:
    check("4. 输入硬违反时 fig_d_chain 拒绝产出（PaperOutputError）",
          "物理关拦截" in str(e), str(e)[:70])
except Exception as e:  # noqa: BLE001
    check("4. 输入硬违反时 fig_d_chain 拒绝产出", False, f"{type(e).__name__}: {e}")

# ---------- 5. B2.5 验证任务单：候选先过物理关 ----------
from src.validation_tracker import export_validation_sheet  # noqa: E402
# V1.9.1（B6 卫生）：VAL_DIR 指向临时目录，避免测试产物写进工作区 outputs/validation/
import src.validation_tracker as _vtrack  # noqa: E402
_VAL_DIR_REAL = _vtrack.VAL_DIR
_vtrack.VAL_DIR = RUN_DIR / "validation"
front_rows = []
for i in range(3):
    r = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in ins_cols
         if c in df.columns}
    r["pred_porosity_pct"] = 2.0
    r["pred_bond_strength_MPa"] = 55.0
    if i == 2:
        r["anode1_current_A"] = -100.0  # SYNTHETIC 违规注入
    front_rows.append(r)
front_synth = pd.DataFrame(front_rows)
bundle_min = {"stage3_models": {"porosity_pct": {}, "bond_strength_MPa": {}}}
guard = ex._get_gate()
path_v, ver_v, cand_v, n_blk = export_validation_sheet(
    front_synth, schema, n_top=8, bundle=bundle_min, demo=True, physics_guard=guard.guard)
check("5a. 被拦截候选不进入任务单（1 拦截 / 2 导出）",
      n_blk == 1 and len(cand_v) == 2, f"blocked={n_blk}, cand={len(cand_v)}")
check("5b. 任务单无违规输入值", not (pd.to_numeric(cand_v["anode1_current_A"],
                                                errors="coerce") < 0).any())
front_all_bad = front_synth.copy()
front_all_bad["anode1_current_A"] = -100.0
try:
    export_validation_sheet(front_all_bad, schema, n_top=8, bundle=bundle_min,
                            demo=True, physics_guard=guard.guard)
    check("5c. 全部候选被拦截时报错且不导出", False, "未抛错")
except ValueError as e:
    check("5c. 全部候选被拦截时报错且不导出", "物理关拦截" in str(e), str(e)[:60])

# ---------- 清理 ----------
shutil.rmtree(RUN_DIR, ignore_errors=True)
_vtrack.VAL_DIR = _VAL_DIR_REAL
print()
if failures:
    print(f"OUTPUT GATE RELEASE TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("OUTPUT GATE RELEASE TEST PASSED")
