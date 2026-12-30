# -*- coding: utf-8 -*-
"""交叉反证（cross-refutation）：物理先验 × 观测 × 模型 三方互检。

适用三类场景（kind）：
  literature  文献数据验证：用文献报道的工况与结果检验平台模型，同时用物理约束检验文献数据
  experiment  实际数据输出：新实验实测值回流时，检验实测值、对照模型预测（闭环验证）
  simulation  仿真建模结果预测试：CFD/数值模拟结果在用作训练或验证证据前，先过物理关并与
              模型、（若有）实验对照——仿真本身也是模型，证据等级低于实验

逐「行 × 目标」给出三方一致性判定：
  CONSISTENT              观测与模型都在物理边界内且二者一致（|z| ≤ z_tol）
  MODEL_DATA_DISAGREE     二者都物理可行但互不一致 → 训练域内：模型被反证；外推：预期内
  DATA_VIOLATES_PHYSICS   观测违反硬约束 → 观测可疑（单位/录入/仿真设置），不得用来反证模型
  MODEL_VIOLATES_PHYSICS  模型预测被物理关拦截 → 模型在此工况被物理反证
  BOTH_VIOLATE            观测与模型都违反
  UNTESTABLE              缺观测值 / 缺模型 / 缺可用不确定度
逐「单调规律」给出方向三角检验：物理方向 vs 观测 Spearman 符号 vs 模型敏感性符号。

不确定度口径：z = (观测 − 预测) / σ；σ 优先取 Stage 3 的预测标准差（含 L1 校准因子），
其余层级取全链分组 CV 的 RMSE（诚实的折外误差），并叠加用户可提供的观测不确定度列
<target>_std（如文献报道的误差棒）。
"""
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats as sps

from .engine import PhysicsGuard, ROW_REJECTED, normalize_source
from .spec import VIOLATE

KIND_SOURCE = {"literature": "literature", "experiment": "experimental", "simulation": "cfd"}
KIND_ZH = {"literature": "文献数据验证", "experiment": "实际数据输出验证",
           "simulation": "仿真建模结果预测试"}
VERDICT_ZH = {
    "CONSISTENT": "一致", "MODEL_DATA_DISAGREE": "模型与观测不一致",
    "DATA_VIOLATES_PHYSICS": "观测违反物理（观测可疑）",
    "MODEL_VIOLATES_PHYSICS": "模型违反物理（模型被反证）",
    "BOTH_VIOLATE": "观测与模型均违反物理", "UNTESTABLE": "不可检验",
}


def _cv_rmse(bundle):
    out = {}
    for stage, d in ((bundle.get("chain_cv") or {}).get("metrics") or {}).items():
        for t, m in (d or {}).items():
            if isinstance(m, dict) and m.get("RMSE") is not None:
                out[t] = float(m["RMSE"])
    return out


def crosscheck(kind, obs_df, bundle, guard: PhysicsGuard, schema, *, z_tol=2.0,
               calib_factors=None, targets=None):
    """执行一次交叉反证。返回 dict（各表为 DataFrame）。"""
    from . import guarded_predict
    from ..research_utils import classify_support

    if kind not in KIND_SOURCE:
        raise ValueError(f"kind 必须为 {list(KIND_SOURCE)}")
    source = KIND_SOURCE[kind]
    obs = obs_df.copy()
    if "data_origin" not in obs.columns:
        obs["data_origin"] = source
    guard.fit_scales(None, bundle)

    # ① 观测 vs 物理
    rep_obs = guard.evaluate(obs, source=source)
    obs_flags = rep_obs.row_flags()

    # ② 模型在观测工况下的预测（带物理关）
    in_cols = list(bundle.get("x_cols") or []) + list(bundle.get("material_cols") or [])
    have_inputs = [c for c in in_cols if c in obs.columns]
    if not have_inputs:
        raise ValueError("观测数据中没有任何模型输入列，无法生成对照预测")
    g = guarded_predict(obs.reindex(columns=in_cols), bundle, guard)
    pred = g["frame"]
    model_status = g["row_status"]

    # 训练域支持
    dom = bundle.get("training_domain") or {}
    support = []
    for i in obs.index:
        st = [classify_support(obs.at[i, c], dom[c]) for c in have_inputs
              if c in dom and pd.notna(pd.to_numeric(obs.at[i, c], errors="coerce"))]
        support.append("extrap" if "extrap" in st else ("edge" if "edge" in st else
                                                        ("good" if st else "unknown")))
    support = pd.Series(support, index=obs.index)

    # ③ 逐行 × 目标
    model_targets = (list(bundle.get("stage1_models") or []) +
                     [t for t, k in (bundle.get("stage15_kind") or {}).items() if k == "regression"] +
                     list(bundle.get("stage2_models") or []) + list(bundle.get("stage3_models") or []))
    targets = [t for t in (targets or model_targets) if t in obs.columns and t in pred.columns]
    rmse = _cv_rmse(bundle)
    unc = g["unc"]
    calib_factors = calib_factors or {}
    hard_ids = {c.id for c in rep_obs.constraints if c.severity == "hard"}
    recs = []
    for t in targets:
        o = pd.to_numeric(obs[t], errors="coerce")
        p = pd.to_numeric(pred[t], errors="coerce")
        sd_model = (unc[f"{t}_std"] * calib_factors.get(t, 1.0)
                    if f"{t}_std" in unc.columns else pd.Series(rmse.get(t, np.nan), index=obs.index))
        sd_obs = pd.to_numeric(obs[f"{t}_std"], errors="coerce") if f"{t}_std" in obs.columns \
            else pd.Series(0.0, index=obs.index)
        sigma = np.sqrt(sd_model.astype(float) ** 2 + sd_obs.fillna(0.0).astype(float) ** 2)
        # 观测在「与 t 相关的硬约束」上是否违反
        rel_cids = [c.id for c in rep_obs.constraints if t in c.variables and c.id in hard_ids]
        for i in obs.index:
            ov, pv, sg = o.at[i], p.at[i], sigma.at[i]
            obs_bad = any(rep_obs.status.at[i, cid] == VIOLATE for cid in rel_cids)
            mod_bad = model_status.at[i] == ROW_REJECTED
            z = (ov - pv) / sg if (pd.notna(ov) and pd.notna(pv) and sg and np.isfinite(sg)) else np.nan
            if pd.isna(ov) or pd.isna(pv):
                v = "UNTESTABLE"
            elif obs_bad and mod_bad:
                v = "BOTH_VIOLATE"
            elif obs_bad:
                v = "DATA_VIOLATES_PHYSICS"
            elif mod_bad:
                v = "MODEL_VIOLATES_PHYSICS"
            elif not np.isfinite(z):
                v = "UNTESTABLE"
            else:
                v = "CONSISTENT" if abs(z) <= z_tol else "MODEL_DATA_DISAGREE"
            recs.append({"行": i, "目标": t, "观测值": ov, "模型预测": pv, "σ": sg,
                         "z": None if pd.isna(z) else round(float(z), 3),
                         "训练域支持": support.at[i], "模型物理状态": model_status.at[i],
                         "判定": v, "判定(中文)": VERDICT_ZH[v],
                         "解读": _interpret(v, support.at[i], kind)})
    pairs = pd.DataFrame(recs)

    # ④ 单调规律方向三角检验
    sens = guard.audit_monotonic(bundle, obs.assign(data_origin=source), schema) \
        if len(obs) >= 8 else pd.DataFrame()
    tri = []
    for r in guard.monotonic:
        rho, n = None, 0
        if r.x in obs.columns and r.y in obs.columns:
            pair = obs[[r.x, r.y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) >= 8 and pair[r.x].nunique() > 1 and pair[r.y].nunique() > 1:
                rho = float(sps.spearmanr(pair[r.x], pair[r.y]).statistic)
                n = len(pair)
        s_obs = None if rho is None or abs(rho) <= 0.05 else int(np.sign(rho))
        m = sens[sens["规律编号"] == r.id] if len(sens) else pd.DataFrame()
        s_mod = None
        if len(m) and m.iloc[0]["判定"] in ("符合", "违反"):
            s_mod = r.dir if m.iloc[0]["判定"] == "符合" else -r.dir
        votes = {"物理": r.dir, "观测": s_obs, "模型": s_mod}
        known = {k: v for k, v in votes.items() if v is not None}
        if len(known) < 2:
            verdict = "不可检验（证据不足）"
        elif len(set(known.values())) == 1:
            verdict = "三方一致" if len(known) == 3 else "两方一致（第三方缺证据）"
        elif s_obs is not None and s_mod is not None and s_obs == s_mod != r.dir:
            verdict = "观测与模型一致但与物理方向相反：检查变化范围窄/共线性/规律适用窗口"
        elif s_obs == r.dir and s_mod is not None and s_mod != r.dir:
            verdict = "模型被反证：观测与物理一致，模型方向相反"
        elif s_mod == r.dir and s_obs is not None and s_obs != r.dir:
            verdict = "观测存疑：模型与物理一致，观测方向相反（检查数据/混杂因素）"
        else:
            verdict = "方向冲突（需补实验）"
        tri.append({"规律编号": r.id, "规律": r.describe(), "物理方向": "+" if r.dir > 0 else "−",
                    "观测ρ": None if rho is None else round(rho, 3), "观测n": n,
                    "模型敏感性": None if not len(m) else m.iloc[0]["判定"],
                    "三方判定": verdict})
    directions = pd.DataFrame(tri)

    counts = pairs["判定"].value_counts().to_dict() if len(pairs) else {}
    testable = sum(v for k, v in counts.items() if k != "UNTESTABLE")
    summary = {
        "kind": kind, "kind_zh": KIND_ZH[kind], "rule_version": guard.version,
        "model_version": bundle.get("model_version"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(len(obs)), "n_pairs": int(len(pairs)), "n_testable": int(testable),
        "counts": counts,
        "consistency_rate": round(counts.get("CONSISTENT", 0) / testable, 4) if testable else None,
        "obs_rows_hard_violation": int((obs_flags == "hard_violation").sum()),
        "model_rows_rejected": int((model_status == ROW_REJECTED).sum()),
        "in_domain_disagree": int(((pairs["判定"] == "MODEL_DATA_DISAGREE") &
                                   (pairs["训练域支持"] != "extrap")).sum()) if len(pairs) else 0,
    }
    summary["release_decision"] = _release_decision(summary)
    return {"summary": summary, "pairs": pairs, "directions": directions,
            "observation_violations": rep_obs.violations_long(),
            "observation_constraint_summary": rep_obs.summary,
            "model_notes": g["notes"], "model_adjustments": g["adjustments"]}


def _interpret(v, support, kind):
    if v == "MODEL_DATA_DISAGREE":
        return ("训练域内不一致：模型在该工况被观测反证，建议纳入训练集重训或检查批次差异"
                if support in ("good", "edge") else
                "外推工况不一致：属模型适用域之外的预期偏差，不构成对域内模型的反证")
    if v == "DATA_VIOLATES_PHYSICS":
        return {"literature": "文献数据违反物理约束：核对单位（°C/K、%/小数）与表格转录",
                "experiment": "实测值违反物理约束：检查传感器/记录/样品编号",
                "simulation": "仿真结果违反物理约束：检查边界条件、物性参数与网格收敛"}[kind]
    if v == "MODEL_VIOLATES_PHYSICS":
        return "模型预测越过物理硬边界：该工况下模型输出不得作为结论使用"
    if v == "BOTH_VIOLATE":
        return "观测与模型均违反物理约束：优先核对观测数据，再评估模型"
    if v == "CONSISTENT":
        return "三方相容（不构成对机理的独立证明）"
    return "缺少可比较的观测值、模型或不确定度"


def _release_decision(s):
    if s["n_testable"] == 0:
        return "无可检验对：不得据此发布任何验证结论"
    msgs = []
    if s["model_rows_rejected"]:
        msgs.append(f"{s['model_rows_rejected']} 个工况的模型预测被物理关拦截，不得发布")
    if s["obs_rows_hard_violation"]:
        msgs.append(f"{s['obs_rows_hard_violation']} 行观测违反物理硬约束，需复核后才能作为证据")
    if s["in_domain_disagree"]:
        msgs.append(f"{s['in_domain_disagree']} 个训练域内对照不一致（模型被反证），需补实验/重训")
    if not msgs:
        return "可发布：观测与模型均在物理边界内，且训练域内无反证"
    return "限制发布：" + "；".join(msgs)


def to_markdown(result):
    s = result["summary"]
    rate_txt = "—" if s["consistency_rate"] is None else f"{s['consistency_rate'] * 100:.0f}%"
    L = [f"# 交叉反证报告 · {s['kind_zh']}", "",
         f"- 生成时间：{s['generated_at']}　规则版本：{s['rule_version']}　模型：{s['model_version']}",
         f"- 观测行 {s['n_rows']}，可检验（行×目标）对 {s['n_testable']} / {s['n_pairs']}",
         f"- 一致率：{rate_txt}",
         f"- **发布判定：{s['release_decision']}**", "", "## 判定分布", ""]
    for k, v in s["counts"].items():
        L.append(f"- {VERDICT_ZH.get(k, k)}：{v}")
    if len(result["directions"]):
        L += ["", "## 单调规律方向三角检验（物理 × 观测 × 模型）", "",
              "| 规律 | 物理方向 | 观测ρ (n) | 模型敏感性 | 三方判定 |", "|---|---|---|---|---|"]
        for _, r in result["directions"].iterrows():
            rho = "—" if pd.isna(r["观测ρ"]) else f"{r['观测ρ']:+.2f} ({r['观测n']})"
            L.append(f"| {r['规律']} | {r['物理方向']} | {rho} | {r['模型敏感性'] or '—'} | {r['三方判定']} |")
    ov = result["observation_violations"]
    if len(ov):
        L += ["", "## 观测数据违反物理约束明细（前 30 条）", "",
              "| 行 | 约束 | 强度 | 越界量 | 依据 |", "|---|---|---|---|---|"]
        for _, r in ov.head(30).iterrows():
            L.append(f"| {r['行']} | {r['约束编号']} {r['名称']} | {r['强度']} | {r['越界量']:.4g} | {r['物理依据']} |")
    L += ["", "> 说明：三方一致只表示相容，不构成对物理机理的独立证明；"
              "仿真结果作为证据时等级低于实验。"]
    return "\n".join(L)
