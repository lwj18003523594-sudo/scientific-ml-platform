# -*- coding: utf-8 -*-
"""优化设计（规范第 10.2 节）：两类工作区共用一个 optimize()。

候选点一半在搜索范围内用带种子的 Sobol 序列生成，一半在已有实验点附近扰动；支持固定特征、
收窄范围；自动执行跨特征物理可行性过滤（喷嘴几何、电源总电流、氢氩安全比、分位粒径序）与输出物理硬边界筛查，
只在适用域「域内」且物理可行的候选中做非支配排序，输出 Pareto 前沿与推荐方案（预测值与区间）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import qmc


def pareto_mask(S: np.ndarray) -> np.ndarray:
    """S：越大越好的得分矩阵（n × k）。返回非支配点掩码。"""
    n = len(S)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(S >= S[i], axis=1) & np.any(S > S[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep


def _physical_input_feasible(df: pd.DataFrame) -> np.ndarray:
    """跨特征第一性原理与设备安全可行性掩码（仅当相关列同时存在时启用对应不等式）。"""
    ok = np.ones(len(df), dtype=bool)
    cols = set(df.columns)
    positive = {"nozzle_exit_mm", "nozzle_throat_mm", "r_t1", "r_t2", "r_e1", "r_e2",
                "arc_current_A", "anode1_current_A", "anode2_current_A", "power_kW",
                "spray_distance_mm", "powder_d10_um", "powder_d50_um", "powder_d90_um",
                "powder_feed_g_min", "wire_diameter_mm", "wire_feed_m_min"}
    flows = {"Ar_flow_slpm", "H2_flow_slpm", "N2_flow_slpm", "He_flow_slpm"}
    positive.update({"secondary_throat_mm","anode_spacing_mm","secondary_laval_length_mm",
                     "anode1_voltage_V","anode2_voltage_V","anode1_efficiency","anode2_efficiency","channel_wall_K"})
    flows.add("channel_htc_W_m2")
    df=df.copy()
    for name in (positive | flows) & cols:
        v = pd.to_numeric(df[name], errors="coerce").to_numpy(float, na_value=np.nan)
        df[name]=v
        ok &= np.isfinite(v) & ((v > 0) if name in positive else (v >= 0))
        if name in ("anode1_efficiency","anode2_efficiency"):
            ok &= v<=1.
    for first,second in [("nozzle_throat_mm","secondary_throat_mm"),("secondary_throat_mm","nozzle_exit_mm")]:
        if {first,second}<=cols:
            ok &= df[first].to_numpy()<=df[second].to_numpy()
    if {"nozzle_exit_mm", "nozzle_throat_mm"} <= cols:
        ok &= df["nozzle_exit_mm"].to_numpy(float) >= df["nozzle_throat_mm"].to_numpy(float)
    if {"anode1_current_A", "anode2_current_A"} <= cols or {"H2_flow_slpm", "Ar_flow_slpm"} <= cols:
        from .spray_screen import configured_limits
        limits = configured_limits()
        if limits is None:
            return np.zeros(len(df), dtype=bool)
        current_limit, gas_limit = limits
    if {"anode1_current_A", "anode2_current_A"} <= cols:
        ok &= (df["anode1_current_A"].to_numpy(float) + df["anode2_current_A"].to_numpy(float)) <= current_limit
    if {"powder_d10_um", "powder_d50_um"} <= cols:
        ok &= df["powder_d10_um"].to_numpy(float) <= df["powder_d50_um"].to_numpy(float)
    if {"powder_d50_um", "powder_d90_um"} <= cols:
        ok &= df["powder_d50_um"].to_numpy(float) <= df["powder_d90_um"].to_numpy(float)
    if {"H2_flow_slpm", "Ar_flow_slpm"} <= cols:
        gas_ok = df["H2_flow_slpm"].to_numpy(float) <= gas_limit * df["Ar_flow_slpm"].to_numpy(float)
        ok &= gas_ok  # 当前工程筛查策略，不代表通用设备安全限值
    if {"r_t1", "r_e1", "r_t2", "r_e2"} <= cols:
        rt1 = df["r_t1"].to_numpy(float)
        re1 = df["r_e1"].to_numpy(float)
        rt2 = df["r_t2"].to_numpy(float)
        re2 = df["r_e2"].to_numpy(float)
        ok &= (rt2 >= rt1 - 1e-9) & (re1 >= rt1 - 1e-9) & (re2 >= rt2 - 1e-9)
        # This is only a geometric ordering check. No compressible-flow solver is bundled.
        ok &= rt2 <= re1 + 1e-9
    return ok


def _sobol_sample(d: int, count: int, seed: int) -> np.ndarray:
    """以 2 的幂次采样 Sobol 序列并截取前 count 个点，保持平衡性质且消除 SciPy 警告。"""
    k = max(int(count), 1)
    m = (k - 1).bit_length()
    return qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(m)[:k]


def candidates(bounds: dict, existing: pd.DataFrame, n: int, seed: int, fixed: dict | None = None,
               rel_sigma: float = 0.05) -> pd.DataFrame:
    cols = list(bounds)
    if not cols or n <= 0:
        out = pd.DataFrame(index=range(max(n, 0)))
        for k, v in (fixed or {}).items():
            out[k] = v
        return out.loc[_physical_input_feasible(out)].reset_index(drop=True)
    lo = np.array([bounds[c][0] for c in cols], float)
    hi = np.array([bounds[c][1] for c in cols], float)
    if existing is not None and len(existing):
        E = existing.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
    else:
        E = np.zeros((0, len(cols)), float)
    n1 = (n // 2) if len(E) else n
    S = _sobol_sample(len(cols), max(n1, 1), seed)[:n1] if n1 > 0 else np.zeros((0, len(cols)), float)
    A = lo + S * (hi - lo)
    rng = np.random.default_rng(seed + 1)
    if len(E) and (n - n1) > 0:
        idx = rng.integers(0, len(E), n - n1)
        B = E[idx] + rng.normal(0, rel_sigma, (n - n1, len(cols))) * (hi - lo)
        B = np.clip(B, lo, hi)
        A = np.vstack([A, B]) if len(A) else B
    out = pd.DataFrame(A, columns=cols)
    for k, v in (fixed or {}).items():
        out[k] = v
    feas = _physical_input_feasible(out)
    out = out.loc[feas].reset_index(drop=True)
    return out


def optimize(models: dict, objectives: dict, bounds: dict, existing: pd.DataFrame, *, seed: int,
             n_candidates: int = 2000, fixed: dict | None = None, n_recommend: int = 3, constraints=None) -> dict:
    """models：{目标: LoadedModel}；objectives：{目标: "max" | "min" | ("target", 值)}。"""
    if not objectives:
        raise ValueError("objectives 不能为空")
    forbidden_pool: set[str] = set()
    for lm in models.values():
        dom_name = (getattr(lm, "manifest", None) or {}).get("domain")
        if dom_name:
            try:
                from .domain_config import load_domain
                forbidden_pool.update(load_domain(str(dom_name)).forbidden_targets)
            except Exception:  # noqa: BLE001
                pass
    for t, obj in objectives.items():
        if str(t) in forbidden_pool:
            raise ValueError(
                f"E-OPT-UNSAFE-001：指标 {t} 位于激波胞格敏感单点黑名单（do_not_use_as_objective），严禁作为优化目标。"
            )
        if t not in models:
            raise KeyError(f"优化目标 {t} 未提供对应 LoadedModel")
        if obj in ("max", "min"):
            continue
        if isinstance(obj, (tuple, list)) and len(obj) == 2 and obj[0] == "target":
            float(obj[1])
            continue
        raise ValueError(f"不支持的优化方向：{t} -> {obj!r}")
    if any(str((getattr(models[t],"manifest",None) or {}).get("grade","")).startswith("D") for t in objectives):
        empty=pd.DataFrame()
        return dict(candidates=empty,front=empty.copy(),recommend=empty.copy(),explore=empty.copy(),
                    seed=seed,n_inside=0,n_total=0,blocked="D 级模型未通过验证")
    C = candidates(bounds, existing, n_candidates, seed, fixed)
    if constraints is not None and len(C):
        C = C[constraints(C)].reset_index(drop=True)
    if not len(C):
        empty = C.copy()
        return {"candidates": empty, "front": empty.copy(), "recommend": empty.copy(), "explore": empty.copy(),
                "seed": seed, "n_inside": 0, "n_total": 0}
    preds, status = {}, None
    phys_bad = np.zeros(len(C), dtype=bool)
    for t, lm in models.items():
        pr = lm.predict(C)
        tab = pr["table"]
        preds[t] = tab
        st = tab["domain"].to_numpy()
        if "shown" in tab:
            phys_bad |= ~tab["shown"].to_numpy(bool)
        if "physics_status" in tab:
            phys_bad |= (tab["physics_status"].to_numpy() == "越出物理硬边界")
        status = st if status is None else np.where((status == "外推") | (st == "外推"), "外推",
                                                    np.where((status == "边缘") | (st == "边缘"), "边缘", "域内"))
    score = []
    for t, obj in objectives.items():
        p = preds[t]["prediction"].to_numpy(float)
        if obj == "max":
            score.append(p)
        elif obj == "min":
            score.append(-p)
        else:
            score.append(-np.abs(p - float(obj[1])))
    S = np.column_stack(score)
    finite_s = np.all(np.isfinite(S), axis=1)
    res = C.copy()
    for t in models:
        res[f"{t}_pred"] = preds[t]["prediction"].to_numpy()
        if "lower" in preds[t]:
            res[f"{t}_lower"], res[f"{t}_upper"] = preds[t]["lower"].to_numpy(), preds[t]["upper"].to_numpy()
    res["domain"] = status
    inside = (status == "域内") & (~phys_bad) & finite_s
    front = np.zeros(len(res), dtype=bool)
    if inside.any():
        m = pareto_mask(S[inside])
        front[np.where(inside)[0][m]] = True
    res["pareto"] = front
    fr = res[front].copy()
    # 推荐：前沿上按各目标得分标准化后的和排序，取前 n_recommend 个；单目标时不足 n_recommend 则由域内次优方案补齐
    if len(fr):
        mu = S[inside].mean(0)
        sd = np.where(S[inside].std(0) > 0, S[inside].std(0), 1.0)
        Z = (S[front] - mu) / sd
        fr["score"] = Z.sum(1)
        rec = fr.sort_values("score", ascending=False).head(n_recommend)
        if len(objectives) == 1 and len(rec) < n_recommend and int(inside.sum()) > len(rec):
            ins_df = res[inside].copy()
            ins_df["score"] = ((S[inside] - mu) / sd).sum(1)
            rec = ins_df.sort_values("score", ascending=False).head(n_recommend)
    else:
        rec = fr
    edge_mask = (status == "边缘") & (~phys_bad) & finite_s
    edge = res[edge_mask].copy()
    if len(edge):
        ref_mask = inside | edge_mask
        ref_S = S[ref_mask] if ref_mask.any() else S
        edge_S = S[edge_mask]
        edge = edge.assign(
            score=((edge_S - ref_S.mean(0)) / np.where(ref_S.std(0) > 0, ref_S.std(0), 1)).sum(1)
        ).sort_values("score", ascending=False).head(n_recommend)
    return {"candidates": res, "front": fr, "recommend": rec, "explore": edge, "seed": seed,
            "n_inside": int(inside.sum()), "n_total": int(len(res))}
