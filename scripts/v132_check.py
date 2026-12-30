# -*- coding: utf-8 -*-
"""V1.3.2 功能回归检查（不修改模型逻辑，只做检查）—— V1.9.1 重构版

子命令：
  python scripts/v132_check.py snapshot   对当前 latest_chain.joblib 固定输入快照全链预测，
                                          写入基线（含模型版本/依赖/生成时间元数据）
  python scripts/v132_check.py compare    用当前 latest_chain.joblib 重算并与基线逐值对比
  python scripts/v132_check.py            默认：V1.3.2 功能检查（含训练）

V1.9.1（B8 批准后）变更：
  1) 回归基线指向 outputs/v191_baseline_predictions.json（快照模型 v20260927_090207）；
     旧 v132 基线归档于 outputs/archive/（不删除）。
  2) 本模块**导入时无任何副作用**：不训练、不写模型、不写文件——
     全部可执行逻辑（含训练）位于 main() / 子命令函数内，仅以脚本方式运行时执行。
  3) 默认功能检查的训练写入**临时目录**（不再触碰 models/latest_chain.joblib）；
     训练型检查请通过 run_all.py 的隔离沙箱副本运行（05_全量回归_Windows.bat）。
  4) compare / 默认检查对比时自动忽略基线文件中的 `_meta` 元数据节。

检查内容：
  1) 恢复默认参数全部位于当前训练数据支持域内（双阳极间距不再默认 10.5 外推）；
  2) 训练数据支持域模式下 Pareto 不产生越界候选点，且不新增外推标记列（论文输出结构不变）；
  3) 设备允许可行域模式下，越界候选全部标记"存在外推风险"；
  4) 预测一致性与基线逐值对比。
"""
import json
import platform
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import ROOT, load_schema, load_objectives
from src.model_chain import predict_chain
from src.optimize import random_pareto_search

DEMO = ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx"
MODEL = ROOT / "models" / "latest_chain.joblib"
# V1.9.1（B8）：基线升级为 v191；旧 v132 基线归档于 outputs/archive/（保留不删除）
BASE = ROOT / "outputs" / "v191_baseline_predictions.json"
BASE_LEGACY = ROOT / "outputs" / "archive" / "v132_baseline_predictions_archived_20261105.json"


def _baseline_load(path):
    """读取基线并剥离 _meta 元数据节（元数据只作溯源，不参与逐值对比）。"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data.pop("_meta", None)
    return data


def _baseline_meta(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("_meta", {})


def _deps_versions():
    import streamlit, sklearn, xgboost, plotly, shap  # noqa: E401
    return {"streamlit": streamlit.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "plotly": plotly.__version__, "shap": shap.__version__,
            "numpy": np.__version__}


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


def _predict_dict(bundle):
    X = _fixed_inputs()
    states, defects, perf, unc = predict_chain(X, bundle)
    return {"inputs": X.to_dict(orient="list"),
            "states": states.to_dict(orient="list"),
            "defects": defects.to_dict(orient="list"),
            "perf": perf.to_dict(orient="list"),
            "unc": unc.to_dict(orient="list")}


def _diffs(a, b, path="root"):
    out = []
    if isinstance(a, dict):
        if set(a) != set(b):
            return [f"{path}: keys differ"]
        for k in a:
            out += _diffs(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: length differ"]
        for i, (u, v) in enumerate(zip(a, b)):
            if isinstance(u, float) or isinstance(v, float):
                fu, fv = float(u), float(v)
                if fu != fv and not (np.isnan(fu) and np.isnan(fv)):
                    out.append(f"{path}[{i}]: {u} != {v}")
            elif u != v:
                out.append(f"{path}[{i}]: {u} != {v}")
    elif a != b:
        out.append(f"{path}: {a} != {b}")
    return out


# ---------------- 子命令（仅脚本方式运行时执行；导入无副作用） ----------------
def cmd_snapshot():
    """对当前 latest_chain.joblib 固定输入快照，写入基线（含溯源元数据）。"""
    import joblib
    from datetime import datetime
    bundle = joblib.load(MODEL)
    BASE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"_meta": {
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "model_version": str(bundle.get("model_version")),
        "dataset_hash": str(bundle.get("dataset_hash")),
        "python": platform.python_version(),
        "dependencies": _deps_versions(),
        "note": "由 v132_check snapshot 子命令生成；固定输入 2 行（schema 中点 + 固定工况）",
    }}
    payload.update(_predict_dict(bundle))
    with open(BASE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"BASELINE SAVED — model_version={bundle.get('model_version')} file={BASE.name}")
    return 0


def cmd_compare():
    """用当前 latest_chain.joblib 重算并与基线逐值对比。"""
    import joblib
    bundle = joblib.load(MODEL)
    base = _baseline_load(BASE)
    diffs = _diffs(base, _predict_dict(bundle))
    if diffs:
        print(f"[FAIL] 模型预测结果与基线不一致（{len(diffs)} 处），示例：")
        for d in diffs[:10]:
            print("   ", d)
        return 1
    meta = _baseline_meta(BASE)
    print("[PASS] 模型预测结果与基线完全一致（固定输入 2 行 × 全链三级输出逐值相等）")
    print(f"       基线模型 {meta.get('model_version')} 生成于 {meta.get('generated_at')}")
    return 0


def run_full_check():
    """默认：V1.3.2 功能检查。训练在本函数内进行，模型写入临时目录（不触碰部署模型）。"""
    import joblib
    from src.data_utils import load_table, compute_default_inputs  # noqa: E402
    from src.model_chain import train_chain_full  # noqa: E402

    failures = []

    def check(name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    schema = load_schema()
    obj_cfg = load_objectives()
    df = load_table(DEMO)

    # V1.9.1：训练写入临时目录，绝不触碰 models/latest_chain.joblib（部署模型保护）
    with tempfile.TemporaryDirectory(prefix="v132check_train_") as td:
        train_model_path = Path(td) / "check_model.joblib"
        print(f"== 训练（n_splits=3，用于取得训练域与 Pareto；模型写入临时目录 {Path(td).name}）==")
        bundle = train_chain_full(df, schema, train_model_path, n_splits=3)
        domain = bundle.get("training_domain") or {}
        schema_inputs = {**schema["structure_inputs"], **schema["process_inputs"]}
        opt_cols = [c for c, s in schema["process_inputs"].items() if s.get("optimizable")]

        # ---- 1. 默认参数：训练数据中位数优先，且全部落在训练数据支持域内 ----
        defaults = compute_default_inputs(schema, df)
        bad = [c for c in defaults if c in domain
               and not (domain[c]["min"] <= defaults[c] <= domain[c]["max"])]
        check("默认参数全部位于当前训练数据支持域内", not bad,
              f"越界: {bad}" if bad else f"{len(defaults)} 项全部在支持域内")
        v = defaults.get("anode_spacing_mm")
        dv = domain.get("anode_spacing_mm")
        check("双阳极间距默认值落在训练数据范围内（不再默认 10.5 中点外推）",
              v is not None and dv and dv["min"] <= v <= dv["max"] and abs(v - 10.5) > 1e-9,
              f"默认 {v:.2f}，训练域 {dv['min']:.1f}–{dv['max']:.1f}" if dv else "无训练域")

        # 无数据回退链
        d_nodata = compute_default_inputs(schema, None)
        check("无训练数据且无 default → 回退配置范围中点",
              all(abs(d_nodata[c] - (float(s["min"]) + float(s["max"])) / 2) < 1e-9
                  for c, s in schema_inputs.items()))
        schema_default = {"structure_inputs": {"anode_spacing_mm": {"min": 1.0, "max": 20.0,
                                                                   "default": 6.5}},
                          "process_inputs": {}}
        check("无训练数据但有 config.default → 使用 default",
              abs(compute_default_inputs(schema_default, None)["anode_spacing_mm"] - 6.5) < 1e-9)

        # ---- 2. 训练数据支持域模式（默认）：Pareto 不允许产生越界候选点 ----
        fixed = {c: domain[c]["median"] for c in schema["structure_inputs"] if c in domain}
        front_t, stats_t = random_pareto_search(bundle, schema, obj_cfg, fixed_values=fixed,
                                                n_candidates=1500, return_stats=True)
        if front_t.empty:
            check("训练支持域模式：Pareto 存在可行解", False, "无可行解（需检查约束）")
        else:
            n_out = 0
            for c in opt_cols:
                if c in domain:
                    n_out += int(((front_t[c] < domain[c]["min"] - 1e-9) |
                                  (front_t[c] > domain[c]["max"] + 1e-9)).sum())
            check("训练支持域模式：Pareto 可优化变量无越界候选点",
                  n_out == 0, f"Pareto 解 {len(front_t)} 个，越界点 {n_out} 个")
            check("训练支持域模式：不新增外推标记列（论文输出结构不变）",
                  "extrapolation_risk" not in front_t.columns)
            check("训练支持域模式：stats 记录搜索域", stats_t.get("search_domain") == "training")

        # ---- 3. 设备允许可行域模式：越界候选必须标记"存在外推风险" ----
        front_d, stats_d = random_pareto_search(bundle, schema, obj_cfg, fixed_values=fixed,
                                                n_candidates=1500, return_stats=True,
                                                search_domain="device")
        if front_d.empty:
            check("设备允许域模式：存在可行解", False, "无可行解（需检查约束）")
        else:
            check("设备允许域模式：输出含 extrapolation_risk 标记列",
                  "extrapolation_risk" in front_d.columns)
            if "extrapolation_risk" in front_d.columns:
                consist, n_risk = True, 0
                for _, r in front_d.iterrows():
                    is_out = any(c in domain
                                 and not (domain[c]["min"] - 1e-9 <= r[c] <= domain[c]["max"] + 1e-9)
                                 for c in opt_cols)
                    marked = r["extrapolation_risk"] == "存在外推风险"
                    n_risk += int(marked)
                    if is_out != marked:
                        consist = False
                check("设备允许域模式：外推标记与训练域判定逐行一致", consist,
                      f"Pareto 解 {len(front_d)} 个，标记外推 {n_risk} 个")
            check("设备允许域模式：stats 记录搜索域与外推方案数",
                  stats_d.get("search_domain") == "device" and "n_extrap" in stats_d)

        # ---- 4. 预测一致性（本检查训练的模型 vs 基线） ----
        if BASE.exists():
            base = _baseline_load(BASE)
            diffs = _diffs(base, _predict_dict(bundle))
            check("模型预测结果与基线完全一致", not diffs,
                  f"{len(diffs)} 处差异" if diffs else "固定输入 2 行 × 全链输出逐值相等")
        else:
            print(f"[SKIP] 未找到基线文件 {BASE.name}（先运行 snapshot 子命令）")

    print()
    if failures:
        print(f"V1.3.2 CHECK FAILED — {len(failures)} 项: {failures}")
        return 1
    print("V1.3.2 CHECK PASSED")
    return 0


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "snapshot":
        return cmd_snapshot()
    if argv and argv[0] == "compare":
        return cmd_compare()
    return run_full_check()


if __name__ == "__main__":
    sys.exit(main())
