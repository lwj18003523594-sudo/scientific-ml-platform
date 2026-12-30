import numpy as np
import pandas as pd
from .model_chain import predict_chain
from .research_utils import pareto_row_support, support_label

def _dominates(a, b, directions):
    better_or_equal = True
    strictly_better = False
    for i,d in enumerate(directions):
        if d == "minimize":
            if a[i] > b[i]: better_or_equal = False
            if a[i] < b[i]: strictly_better = True
        else:
            if a[i] < b[i]: better_or_equal = False
            if a[i] > b[i]: strictly_better = True
    return better_or_equal and strictly_better

def _pareto_mask_loop(values, directions):
    """V1.3 原始双循环实现（保留作等价性对照，测试用）。"""
    n = len(values)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if _dominates(values[j], values[i], directions):
                keep[i] = False
                break
    return keep


def pareto_mask(values, directions, chunk=512):
    """非支配筛选（V1.9 向量化，结果与 _pareto_mask_loop 逐位一致）。

    统一转换为「越小越好」：v = values * s（minimize→+1，maximize→-1）。
    j 支配 i ⇔ 不存在 v_j > v_i 且 存在 v_j < v_i；NaN 比较恒为 False，
    与原实现的 NaN 语义一致。原实现为 O(n²) Python 循环，5000 候选点需数十秒；
    分块向量化后内存上界 chunk×n×k。
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return np.ones(0, dtype=bool)
    sign = np.array([1.0 if d == "minimize" else -1.0 for d in directions])
    v = v * sign
    keep = np.ones(n, dtype=bool)
    with np.errstate(invalid="ignore"):
        for start in range(0, n, chunk):
            vi = v[start:start + chunk]                       # (c, k)
            gt = (v[None, :, :] > vi[:, None, :]).any(axis=2)  # (c, n): 某目标 j 更差
            lt = (v[None, :, :] < vi[:, None, :]).any(axis=2)  # (c, n): 某目标 j 更好
            dom = (~gt) & lt
            idx = np.arange(start, min(start + chunk, n))
            dom[np.arange(len(idx)), idx] = False             # 自身不支配自身
            keep[idx] = ~dom.any(axis=1)
    return keep

def random_pareto_search(bundle, schema, objective_cfg, fixed_values=None, n_candidates=2500, seed=42,
                         return_stats=False, return_all=False, search_domain="training",
                         physics_guard=None):
    from .features import ensure_from_bundle  # V1.10 T6（函数级导入，两分支共用）
    """多目标随机 Pareto 搜索（V1.3.2 增加优化搜索域选择，不改变模型与预测逻辑）。

    search_domain:
    - "training"（默认）：可优化变量只在当前训练数据支持域（bundle["training_domain"] 的
      min/max）内采样，不产生训练数据范围之外的候选点；训练域缺失的特征回退设备允许范围。
    - "device"：在设备允许可行域内采样（探索性，存在外推风险）；同时为每个候选点计算
      extrapolation_risk 标记列（“存在外推风险”/“无外推”），越界方案必须明确标记。

    fixed_values（如喷枪结构参数）为用户显式指定值，不参与采样、不被修改；
    其相对训练域的支持状态由界面“数据支持状态”列单独标注。

    physics_guard（V1.9，可选 PhysicsGuard）：候选点在工程约束筛选之前先过物理关——
    输入不可行或预测违反物理硬约束的候选被剔除（计入 stats["n_physics_rejected"]），
    小幅越界的预测值投影回边界并标注；为 None 时行为与 V1.8 完全一致。
    """
    rng = np.random.default_rng(seed)
    fixed_values = fixed_values or {}
    domain = bundle.get("training_domain") or {}
    rows = {}
    fallback_used = {}
    for section in ["structure_inputs","process_inputs"]:
        for col,spec in schema[section].items():
            if col in fixed_values:
                rows[col] = np.repeat(float(fixed_values[col]), n_candidates)
            elif spec.get("optimizable", False):
                if search_domain == "training" and col in domain:
                    lo, hi = float(domain[col]["min"]), float(domain[col]["max"])
                    if hi < lo:
                        lo, hi = float(spec["min"]), float(spec["max"])
                else:
                    lo, hi = float(spec["min"]), float(spec["max"])
                rows[col] = rng.uniform(lo, hi, n_candidates)
            else:
                # V1.9 修复：未指定的固定（不可优化）因子优先取训练数据中位数。
                # 旧实现取设备范围中点（如阳极间距 (1+20)/2=10.5 mm，而训练数据仅
                # 4–8 mm），导致「训练支持域」模式下全部候选点在该维度静默外推。
                if col in domain and "median" in domain[col]:
                    rows[col] = np.repeat(float(domain[col]["median"]), n_candidates)
                    fallback_used[col] = "training_median"
                else:
                    rows[col] = np.repeat((float(spec["min"])+float(spec["max"]))/2, n_candidates)
                    fallback_used[col] = "device_midpoint"

    X = pd.DataFrame(rows)
    if bundle.get("stage15_enabled"):
        ensure_from_bundle(bundle)
        states, defects, perf, unc, melt = predict_chain(X, bundle, return_uncertainty=True,
                                                         return_melting=True)
    else:
        ensure_from_bundle(bundle)
        states, defects, perf, unc = predict_chain(X, bundle, return_uncertainty=True)
        melt = None
    parts = [X, states.add_prefix("pred_"), defects.add_prefix("pred_"),
             perf.add_prefix("pred_"), unc]
    if melt is not None:
        # V1.4：熔融层预测进入候选表，使可选熔融状态约束（spec 27）可被过滤
        mp = pd.DataFrame(index=X.index)
        for t in melt["continuous"].columns:
            mp[f"pred_{t}"] = melt["continuous"][t].to_numpy()
        for t in melt["class"].columns:
            mp[f"pred_{t}"] = melt["class"][t].to_numpy()
        parts.append(mp)
    result = pd.concat(parts, axis=1)

    # V1.3.2：设备允许域（探索性）模式下，逐候选点标记外推风险
    if search_domain == "device" and domain:
        # V1.9：向量化（与逐行 pareto_row_support 的 extrap 判定等价：任一列越出 [min,max]）
        extrap = np.zeros(len(X), dtype=bool)
        for c, dom in domain.items():
            if c in X.columns:
                xv = pd.to_numeric(X[c], errors="coerce").to_numpy(float)
                with np.errstate(invalid="ignore"):
                    extrap |= (xv < dom["min"]) | (xv > dom["max"])
        result["extrapolation_risk"] = np.where(extrap, "存在外推风险", "无外推")

    # V1.9 物理关：先物理可行，再谈工程约束与 Pareto
    phys_stats = {}
    if physics_guard is not None:
        from .physics_guard import ROW_REJECTED, ROW_PROJECTED, ROW_STATUS_ZH
        ren = {c: c[5:] for c in result.columns
               if c.startswith("pred_") and c[5:] not in result.columns}
        frame = result.rename(columns=ren)
        frame = frame.loc[:, ~frame.columns.duplicated()]
        guarded, pstatus, pnotes, _adj, _rep = physics_guard.guard_frame(frame, source="model")
        for raw_c, plain in ren.items():
            if plain in guarded.columns and pd.api.types.is_numeric_dtype(result[raw_c]):
                result[raw_c] = guarded[plain].to_numpy()
        result["物理边界状态"] = pstatus.map(ROW_STATUS_ZH).to_numpy()
        result["物理审查说明"] = pnotes.to_numpy()
        keep = (pstatus != ROW_REJECTED).to_numpy()
        phys_stats = {"n_physics_rejected": int((~keep).sum()),
                      "n_physics_projected": int((pstatus == ROW_PROJECTED).sum()),
                      "physics_rule_version": physics_guard.version}
        result = result.loc[keep].reset_index(drop=True)

    # constraints
    feasible = pd.Series(True, index=result.index)
    for col,spec in objective_cfg.get("constraints",{}).items():
        pred_col = "pred_"+col if "pred_"+col in result.columns else col
        if pred_col not in result.columns:
            continue
        if "min" in spec:
            feasible &= result[pred_col] >= float(spec["min"])
        if "max" in spec:
            feasible &= result[pred_col] <= float(spec["max"])
    n_feasible = int(feasible.sum())
    result = result.loc[feasible].reset_index(drop=True)
    if result.empty:
        if return_all:
            return result, {"n_candidates": int(n_candidates), "n_feasible": n_feasible, "n_pareto": 0,
                            **phys_stats}, result
        if return_stats:
            return result, {"n_candidates": int(n_candidates), "n_feasible": n_feasible, "n_pareto": 0,
                            **phys_stats}
        return result

    obj_names_all = list(objective_cfg["objectives"].keys())
    # V1.4 防御：文献/裁剪链路下某些目标可能不存在（无对应模型），跳过缺失目标
    obj_names = [k for k in obj_names_all
                 if (f"pred_{k}" in result.columns) or (k in result.columns)]
    if not obj_names:
        empty_stats = {"n_candidates": int(n_candidates), "n_feasible": n_feasible,
                       "n_pareto": 0, "search_domain": search_domain, **phys_stats}
        if return_all:
            return result.iloc[0:0], empty_stats, result
        if return_stats:
            return result.iloc[0:0], empty_stats
        return result.iloc[0:0]
    dirs = [objective_cfg["objectives"][k] for k in obj_names]
    cols = [("pred_"+k if "pred_"+k in result.columns else k) for k in obj_names]
    values = result[cols].to_numpy(float)
    mask = pareto_mask(values, dirs)
    front = result.loc[mask].copy()

    # stable representative sort: first objective ascending/descending
    if len(front):
        first_dir = dirs[0]
        front = front.sort_values(cols[0], ascending=(first_dir=="minimize"))
    front = front.reset_index(drop=True)
    extra_stats = {"search_domain": search_domain, **phys_stats}
    if fallback_used:
        extra_stats["unfixed_factor_fallback"] = fallback_used
    if search_domain == "device" and "extrapolation_risk" in front.columns:
        extra_stats["n_extrap"] = int((front["extrapolation_risk"] == "存在外推风险").sum())
    if return_all:
        return front, {"n_candidates": int(n_candidates), "n_feasible": n_feasible,
                       "n_pareto": int(len(front)), **extra_stats}, result
    if return_stats:
        stats = {"n_candidates": int(n_candidates), "n_feasible": n_feasible,
                 "n_pareto": int(len(front)), **extra_stats}
        return front, stats
    return front
