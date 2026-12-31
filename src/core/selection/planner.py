# -*- coding: utf-8 -*-
"""智能候选规划（规范第 5.0 节）。公开规则表（config/policy.yaml: planner），只决定「谁参赛」。

输出：候选名单、每个模型上场或未上场的一句话理由、数据画像特征、预估总耗时。
S4 能力硬过滤（第 5.1 节）也在这里：任务类型、min_groups、max_rows、max_features、max_classes、
可选依赖是否已安装、当前样本档是否允许、实验插件默认关闭。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ... import model_zoo as zoo
from ..policy import tier_at_least
from .tournament import Candidate


@dataclass
class Plan:
    profile: dict
    candidates: list
    entries: list = field(default_factory=list)     # [{key, variant, in, reason}]
    est_seconds: float = 0.0
    rmax: float | None = None

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.entries)


def data_profile(td, n_sources: int = 0, monotone_fp: dict | None = None, replicate_sd: float | None = None,
                 hardware: dict | None = None) -> dict:
    X = td.X
    N, p = len(X), X.shape[1]
    num = td.num
    prof = {"N": int(N), "G": int(len(set(td.groups.tolist()))), "p": int(p), "task": td.task,
            "cat_share": float(len(td.cat) / max(p, 1)), "missing_rate": float(X.isna().mean().mean()) if p else 0.0,
            "n_sources": int(n_sources), "n_monotone_fp": len(monotone_fp or {}),
            "hardware": hardware or {"gpu": False}}
    hi_card = [c for c in td.cat if X[c].nunique() > 10]
    prof["high_cardinality"] = hi_card
    if td.task == "regression":
        y = np.asarray(td.y, float)
        from scipy.stats import skew
        sk_v = float(skew(y)) if len(y) > 2 and np.std(y) > 0 else 0.0
        prof["target_skew"] = sk_v if np.isfinite(sk_v) else 0.0
        prof["target_positive"] = bool((y > 0).all())
    if num:
        A = X[num].apply(pd.to_numeric, errors="coerce")
        A = A.fillna(A.median())
        sd = A.std(ddof=0).replace(0, np.nan)
        Z = ((A - A.mean()) / sd).dropna(axis=1)
        if Z.shape[1] >= 2:
            try:
                sv = np.linalg.svd(Z.to_numpy(float), compute_uv=False)
                prof["condition_number"] = float(sv[0] / max(sv[-1], 1e-12))
            except np.linalg.LinAlgError:
                prof["condition_number"] = float("inf")
            try:
                C = np.corrcoef(Z.to_numpy(float), rowvar=False)
                inv = np.linalg.pinv(C)
                prof["max_vif"] = float(np.max(np.diag(inv)))
            except np.linalg.LinAlgError:
                prof["max_vif"] = float("inf")
        else:
            prof["condition_number"], prof["max_vif"] = 1.0, 1.0
    else:
        prof["condition_number"], prof["max_vif"] = 1.0, 1.0
    if replicate_sd is not None and np.isfinite(replicate_sd) and td.task == "regression":
        var_t = float(np.var(td.y, ddof=1)) if len(td.y) > 1 else 0.0
        prof["noise_sd"] = float(replicate_sd)
        prof["rmax"] = float(max(0.0, 1 - float(replicate_sd) ** 2 / var_t)) if var_t > 0 else None
    return prof


def linearity_gap(td, table, seed_fn) -> float | None:
    """线性程度：岭回归与随机森林的快速分组折外 R² 之差（仅用第一次重复）。"""
    if td.task != "regression":
        return None
    from .tournament import evaluate
    import copy
    one = copy.copy(table)
    one.folds = table.folds[:1]
    r = {}
    for key in ("ridge", "rf"):
        if not zoo.available(key):
            return None
        res = evaluate(Candidate(key, zoo.get(key)), td, one, lambda *a: seed_fn("planner", *a))
        if res.status != "ok":
            return None
        r[key] = res.metrics.get("R2")
    return float(r["ridge"] - r["rf"])


def plan_candidates(td, tier: str, policy, *, profile: dict, uses_uncertainty: bool = False,
                    manual: list | None = None, expert_experimental: bool = False,
                    experience_order: list | None = None) -> Plan:
    P = policy["planner"]
    st = policy["sample_tiers"]
    task = td.task
    entries, chosen = [], {}
    keys_in_zoo = {s.key: s for s in zoo.all_specs()}

    def add(key, reason, log=False):
        cid = key + ("+log" if log else "")
        if cid not in chosen:
            chosen[cid] = (key, reason, log)
        elif reason not in chosen[cid][1]:
            chosen[cid] = (key, chosen[cid][1] + "；" + reason, log)

    base = P["baseline_reg"] if task == "regression" else P["baseline_clf"]
    for k in base:
        add(k, "必选基线")
    if task == "regression" and profile["N"] <= int(P["gp_max_rows"]):
        add("gp", f"回归且样品数 ≤ {P['gp_max_rows']}，加入高斯过程（自带不确定度）")
    collinear = profile.get("condition_number", 1) > float(P["collinear_cond"]) or \
        profile.get("max_vif", 1) > float(P["collinear_vif"])
    if collinear:
        for k in P["collinear_add"]:
            add(k, f"共线性强（条件数 {profile.get('condition_number', 0):.3g}，最大 VIF {profile.get('max_vif', 0):.3g}）")
    wide = profile["p"] > float(P["wide_ratio"]) * profile["N"]
    if wide:
        for k in P["wide_add"]:
            add(k, "特征数超过样品数的 1/3，加入稀疏线性与 PLS")
    if profile["cat_share"] > float(P["categorical_share"]) or profile.get("high_cardinality"):
        for k in P["categorical_add"]:
            add(k, "类别特征占比高或含高基数类别，优先 CatBoost")
    if profile["missing_rate"] > float(P["missing_rate"]):
        for k in P["native_missing"]:
            add(k, f"缺失率 {profile['missing_rate'] * 100:.0f}% > {float(P['missing_rate']) * 100:.0f}%，优先原生处理缺失的模型")
    if uses_uncertainty:
        for k in P["uncertainty_models"]:
            add(k, "下游要用不确定度，保证该模型上场")
    if profile["N"] >= int(P["deep_min_rows"]) and profile["G"] >= int(P["deep_min_groups"]):
        for k in P["deep_models"]:
            add(k, f"样品 ≥ {P['deep_min_rows']} 且 G ≥ {P['deep_min_groups']}，加入深度表格模型")
    extra = P["extra_default_reg"] if task == "regression" else P["extra_default_clf"]
    for k in extra:
        add(k, "常规候选")
    for k in (P.get("physics_models", []) if task == "regression" else []):   # V3.3：PINN（有已启用的方程项才通过下方过滤）
        add(k, "物理信息模型：用已声明的物理规律约束神经网络")
    if profile["N"] >= int(P.get("large_rows", 100)):
        for k in P.get("large_add", []):
            add(k, f"样品数 ≥ {P.get('large_rows', 100)}，加入 LightGBM")
    if task == "regression" and profile.get("target_positive"):
        sk = float(profile.get("target_skew", 0) or 0.0)
        skew_hi = float(P["skew_log"])
        if sk > skew_hi:
            for key, (k, why, _) in list(chosen.items()):
                sp_ = keys_in_zoo.get(k)
                if sp_ is not None and sp_.slow:
                    continue                                 # 慢速基础模型不重复跑对数副本，控制总耗时
                add(k, f"目标为正且偏度 {sk:.2f} > {skew_hi:g}，增加对数目标变体", log=True)
        elif sk > 1.4:
            # 中度右偏正目标（如粒径、孔隙率、磨损率）：仅为快速主力家族补充对数目标变体，兼顾精度与速度
            for k in ("ridge", "svr_y", "et", "rf"):
                if k in chosen:
                    add(k, f"目标为正且右偏（偏度 {sk:.2f}），补充快速对数目标变体", log=True)
    for k in manual or []:
        add(k, "人工指定")

    # ---- S4 能力硬过滤 ----
    cands = []
    max_tier_t1 = int(st["t1_max_complexity"])
    wide_drop = set(P.get("wide_drop") or []) if wide else set()
    manual_set = set(manual or []) | set(profile.get("explicit_models", []))
    for cid, (key, reason, log) in chosen.items():
        spec = keys_in_zoo.get(key)
        entry = {"key": key, "cid": cid, "reason": reason, "in": False, "why_out": ""}
        if spec is None:
            entry["why_out"] = "模型库中没有该模型（插件未安装或加载失败）"
        elif task not in spec.tasks:
            entry["why_out"] = f"不支持{'回归' if task == 'regression' else '分类'}任务"
        elif key in wide_drop and key not in manual_set:
            entry["why_out"] = f"特征数 p = {profile['p']} 超过样品数的 1/3（宽表），按策略剔除高维距离退化敏感的 {key}"
        elif spec.experimental and not expert_experimental:
            entry["why_out"] = "实验插件，默认关闭（仅专家模式可开启）"
        elif spec.network:
            entry["why_out"] = "运行时需要联网，不允许进入正式池"
        elif not zoo.available(key):
            entry["why_out"] = zoo.status(key)[1]
        elif spec.is_foundation and not profile.get("hardware",{}).get("gpu") and key not in (manual or []) and key not in profile.get("explicit_models",[]):
            entry["why_out"] = "本机采用 CPU 推理，多折训练耗时较长。可在专家手动模式指定此基础模型。"
        elif "physics" in spec.capabilities and not profile.get("n_pinn_rules"):
            entry["why_out"] = ("该目标没有已启用的物理方程项（单调 / 凹凸 / 微分方程），PINN 会退化为普通神经网络，不上场；"
                                "在 config/pinn/physics.yaml 中声明并启用（enabled: true）后自动上场")
        elif profile["G"] < spec.min_groups:
            entry["why_out"] = f"批次数 {profile['G']} 低于该模型要求的 {spec.min_groups}"
        elif tier == "T1" and spec.complexity_tier > max_tier_t1 and not spec.is_foundation:
            entry["why_out"] = f"T1 档只允许复杂度档 ≤ {max_tier_t1} 与基础模型"
        else:
            ok, why = zoo.fits_data(spec, profile["N"], profile["p"], td.n_classes if task != "regression" else None)
            if not ok:
                entry["why_out"] = why
            else:
                entry["in"] = True
                cands.append(Candidate(key, spec, log_target=log, manual=reason == "人工指定", reason=reason))
        entries.append(entry)
    # 有 first_principles 单调约束时保证至少两个支持单调约束的模型上场
    if profile.get("n_monotone_fp", 0):
        mono = [c for c in cands if "monotone" in c.spec.capabilities]
        if len(mono) < int(P["monotone_min_models"]):
            entries.append({"key": "-", "cid": "-", "reason": "first_principles 单调约束",
                            "in": False, "why_out": "支持单调约束的已安装模型不足两个"})
    order = experience_order or []
    cands.sort(key=lambda c: (order.index(c.key) if c.key in order else len(order), c.spec.cost_hint, c.cid))
    est = float(sum(c.spec.cost_hint for c in cands)) * max(1.0, profile["N"] / 50.0) * 2.0
    return Plan(profile, cands, entries, est, profile.get("rmax"))
