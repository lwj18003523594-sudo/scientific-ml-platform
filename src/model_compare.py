# -*- coding: utf-8 -*-
"""模型对照模块（V1.10 · T4）——只出报告，不自动换模型。

评价口径（D3）：
- 主指标 = 全验证集**原始预测值**的 R²/RMSE/MAE（不剔除、不用投影值）；
- 并列报告物理关拦截率与单调规律违反条数；
- 所有候选使用**完全相同**的划分；
- 划分规则：有真实批次（batch 数 ≥ 4）→ GroupKFold 按批次分组；
  文献数据 → 按 source_id 逐篇留出（source_id 永不写入 batch_id）；
- 每折用 train_chain（单次全链训练，不嵌套全链交叉验证）。

规则（config/model_selection.yaml，运行前固定）：保持 C0，除非某候选在主评价
口径下对全部主目标 RMSE 优于 C0、优势大于折间标准差、且拦截率不高 / 单调违反
不多于 C0。满足也只是「推荐」，切换需研究者确认。

声明（必须写入报告）：小样本下候选间差异常在折间波动范围内；同时比较多个
模型存在选优偏差；文献数据不是本设备实测。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import ROOT
from .model_chain import train_chain, predict_chain
from .learners import inject_learners, record_learner_config
from .physics_guard.engine import ROW_REJECTED

MS_CONFIG = ROOT / "config" / "model_selection.yaml"

# 派生物理特征 / 学习器注入使用的候选名（C0–C4 / 自定义）


def load_rule():
    """读取对照规则（运行前固定；返回 dict）。"""
    data = yaml.safe_load(MS_CONFIG.read_text(encoding="utf-8")) or {}
    return {"rule": data.get("rule", {}),
            "candidates": (data.get("candidates") or {}).get("default",
                                                             ["C0", "C1", "C2", "C3", "C4"]),
            "limits": data.get("limits", {})}


def _target_set(df, schema):
    """主目标集合 = 数据中实际存在且有效值 ≥ 20 的三级性能目标（评价主口径）。"""
    pt = schema.get("performance_outputs") or {}
    perf_cols = list(pt.keys()) if isinstance(pt, dict) else list(pt)
    out = []
    for t in perf_cols:
        if t in df.columns and pd.to_numeric(df[t], errors="coerce").notna().sum() >= 20:
            out.append(t)
    return out


def make_splits(df, schema):
    """确定评价划分（所有候选共用）。

    返回 (splits, kind)：splits = [(val_index, train_index), ...]；
    kind = "group_cv"（按 batch_id 分组）或 "lopo"（按 source_id 逐篇留出）。
    """
    if "source_id" in df.columns and df["source_id"].notna().any():
        sid = df["source_id"].astype(str).str.strip()
        sources = [s for s in sorted(sid.unique()) if s and s.lower() != "nan"]
        if len(sources) >= 2:
            splits = []
            for s in sources:
                mask = sid == s
                splits.append((df.index[mask], df.index[~mask]))
            return splits, "lopo"
    if "batch_id" in df.columns and df["batch_id"].nunique() >= 4:
        from sklearn.model_selection import GroupKFold
        g = df["batch_id"].astype(str)
        n = min(5, int(g.nunique()))
        splits = []
        for _, va in GroupKFold(n_splits=n).split(df, groups=g):
            tr = df.index.drop(df.index[va])
            splits.append((df.index[va], tr))
        return splits, "group_cv"
    # 兜底：无批次无文献来源 → 5 折 KFold（不分组；小样本提示由界面给出）
    from sklearn.model_selection import KFold
    splits = []
    for _, va in KFold(n_splits=5, shuffle=True, random_state=42).split(df):
        tr = df.index.drop(df.index[va])
        splits.append((df.index[va], tr))
    return splits, "kfold"


def _per_split_metrics(actual, pred, unc_val, sigma):
    """全集原始预测的 R2/RMSE/MAE + σ 覆盖率。"""
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    m = actual.notna() & pd.notna(pred)
    a, p = actual[m].astype(float), pd.Series(pred, index=actual.index)[m].astype(float)
    out = {"R2": float(r2_score(a, p)), "RMSE": float(np.sqrt(mean_squared_error(a, p))),
           "MAE": float(mean_absolute_error(a, p))}
    if unc_val is not None:
        u = pd.Series(unc_val, index=actual.index)[m].astype(float)
        out["cov1"] = float(((a >= p - u) & (a <= p + u)).mean())
        out["cov2"] = float(((a >= p - 2 * u) & (a <= p + 2 * u)).mean())
    return out


def evaluate_candidate(df, schema, candidate, splits, guard, mode_id,
                       work_root, progress_cb=None, cancel_flag=None):
    """对一个候选在全部划分上评价。返回 {target: {RMSE, R2, MAE, std, ...}}。"""
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    perf_targets = _target_set(df, schema)
    per_target = {t: {"R2": [], "RMSE": [], "MAE": [], "cov1": [], "cov2": [],
                      "act": [], "pred": [], "unc": []} for t in perf_targets}
    blocked_n = 0
    total_rows = 0
    t_start = time.time()
    monotone_viol = 0
    for k, (va_idx, tr_idx) in enumerate(splits, start=1):
        if cancel_flag is not None and cancel_flag():
            return {"cancelled": True}
        if progress_cb:
            progress_cb(candidate, k, len(splits))
        fold_dir = work_root / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_df = df.loc[tr_idx]
        val_df = df.loc[va_idx]
        with inject_learners(candidate):
            b = train_chain(train_df, schema, fold_dir / "model.joblib")
            record_learner_config(b)
        # 单调规律违反条数（对训练折审计）
        try:
            mono = guard.audit_monotonic(b, train_df, schema)
            monotone_viol = max(monotone_viol, int((mono["判定"] == "违反").sum()))
        except Exception:  # noqa: BLE001
            pass
        x_cols = [c for c in (b.get("x_cols") or []) if c in val_df.columns]
        from .features import ensure_from_bundle
        ensure_from_bundle(b)
        states, defects, perf, unc = predict_chain(val_df[x_cols], b)
        # 物理关拦截率（对预测行；全集原始预测不剔除 —— D3）
        total_rows += len(val_df)
        try:
            parts = [val_df[x_cols].reset_index(drop=True),
                     states.reset_index(drop=True), defects.reset_index(drop=True),
                     perf.reset_index(drop=True)]
            frame = pd.concat(parts, axis=1)
            frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
            _, status, _, _, _ = guard.guard_frame(frame, source="model")
            blocked_n += int((status == ROW_REJECTED).sum())
        except Exception:  # noqa: BLE001
            pass
        for t in perf_targets:
            if t not in perf.columns:
                continue
            act = pd.to_numeric(val_df[t], errors="coerce")
            pv = perf[t].to_numpy()
            uv = unc[f"{t}_std"].to_numpy() if f"{t}_std" in unc.columns else None
            m = _per_split_metrics(act, pv, uv, None)
            per_target[t]["R2"].append(m["R2"])
            per_target[t]["RMSE"].append(m["RMSE"])
            per_target[t]["MAE"].append(m["MAE"])
            if "cov1" in m:
                per_target[t]["cov1"].append(m["cov1"])
                per_target[t]["cov2"].append(m["cov2"])
            per_target[t]["act"] += list(act.dropna().astype(float))
            per_target[t]["pred"] += list(pd.Series(pv, index=val_df.index)
                                          [act.notna()].astype(float))
            if uv is not None:
                per_target[t]["unc"] += list(pd.Series(uv, index=val_df.index)
                                             [act.notna()].astype(float))
        # 清理折模型
        import shutil
        shutil.rmtree(fold_dir, ignore_errors=True)
    out = {"candidate": candidate, "kind": None, "targets": {}, "elapsed_s": time.time() - t_start,
           "interception_rate": blocked_n / total_rows if total_rows else None,
           "monotone_violations": monotone_viol, "cancelled": False}
    for t, d in per_target.items():
        entry = {"R2": float(np.mean(d["R2"])) if d["R2"] else None,
                 "RMSE": float(np.mean(d["RMSE"])) if d["RMSE"] else None,
                 "MAE": float(np.mean(d["MAE"])) if d["MAE"] else None,
                 "RMSE_std": float(np.std(d["RMSE"])) if d["RMSE"] else None,
                 "R2_std": float(np.std(d["R2"])) if d["R2"] else None}
        if d["cov1"]:
            entry["coverage_1sigma"] = float(np.mean(d["cov1"]))
            entry["coverage_2sigma"] = float(np.mean(d["cov2"]))
        out["targets"][t] = entry
    return out


def estimate_minutes(df, schema, candidates, splits):
    """用 1 个折 × 1 个候选实测计时，外推总耗时（分钟）。"""
    t0 = time.time()
    probe = df.head(max(20, len(df) // 3))
    train_chain(probe, schema, None)
    per_split_s = (time.time() - t0)
    total_s = per_split_s * len(splits) * len(candidates)
    return max(1.0, round(total_s / 60.0, 1)), round(per_split_s, 1)


def apply_rule(results, rule_cfg, baseline="C0"):
    """按固定规则判定。返回 {"verdict": str, "recommended": str|None, "reasons": [...]}。

    results = {candidate: evaluate_candidate 输出}。
    """
    reasons = []
    base = results.get(baseline)
    if base is None or base.get("cancelled"):
        return {"verdict": "无法判定（基线缺失或被取消）", "recommended": None,
                "reasons": ["基线候选结果缺失"]}
    ri = (rule_cfg or {}).get("recommend_if") or {}
    best, best_margin = None, -np.inf
    for cand, res in results.items():
        if cand == baseline or res.get("cancelled"):
            continue
        ok_all, margins, reasons_c = True, [], []
        for t, bt in base["targets"].items():
            ct = res["targets"].get(t)
            if ct is None or ct["RMSE"] is None or bt["RMSE"] is None:
                ok_all = False
                reasons_c.append(f"{t}: 候选指标缺失")
                continue
            margin = bt["RMSE"] - ct["RMSE"]
            std = bt.get("RMSE_std") or 0.0
            if ri.get("all_targets_rmse_better", True) and margin <= 0:
                ok_all = False
                reasons_c.append(f"{t}: RMSE 未优于基线（{ct['RMSE']:.4f} vs {bt['RMSE']:.4f}）")
            if ri.get("margin_exceeds_fold_std", True) and margin <= std:
                ok_all = False
                reasons_c.append(f"{t}: 优势 {margin:.4f} 未超过折间标准差 {std:.4f}")
            margins.append(margin)
        if ri.get("interception_not_worse", True):
            bi, ci = base.get("interception_rate"), res.get("interception_rate")
            if bi is not None and ci is not None and ci > bi + 1e-9:
                ok_all = False
                reasons_c.append(f"拦截率 {ci:.3f} 高于基线 {bi:.3f}")
        if ri.get("monotone_violations_not_more", True):
            bv, cv = base.get("monotone_violations"), res.get("monotone_violations")
            if cv is not None and bv is not None and cv > bv:
                ok_all = False
                reasons_c.append(f"单调违反 {cv} 条多于基线 {bv} 条")
        if ok_all:
            m = float(np.mean(margins))
            if m > best_margin:
                best, best_margin = cand, m
        else:
            reasons.extend([f"[{cand}] " + r for r in reasons_c[:2]])
    if best is None:
        return {"verdict": "保持 C0（无候选满足全部推荐条件）", "recommended": None,
                "reasons": reasons[:8]}
    return {"verdict": f"推荐 {best}（仅推荐；切换需研究者确认）",
            "recommended": best, "reasons": reasons[:8]}

DECLARATIONS = [
    "小样本下候选间差异常在折间（或文献间）波动范围内，排名可能不稳定；",
    "同时比较多个模型存在选优偏差（多重比较），推荐结果需独立数据验证；",
    "文献数据不是本设备实测，跨文献可迁移性有限。",
]


def to_tables(results, verdict):
    """返回 (主表 df, 规则判定表 df)。主表：候选 × 目标 指标。"""
    rows = []
    for cand, res in results.items():
        for t, e in res["targets"].items():
            rows.append({
                "候选": cand, "目标": t,
                "R2": None if e["R2"] is None else round(e["R2"], 4),
                "RMSE": None if e["RMSE"] is None else round(e["RMSE"], 4),
                "RMSE_std": None if e.get("RMSE_std") is None else round(e["RMSE_std"], 4),
                "MAE": None if e["MAE"] is None else round(e["MAE"], 4),
                "拦截率": None if res.get("interception_rate") is None
                        else round(res["interception_rate"], 4),
                "单调违反条数": res.get("monotone_violations"),
                "覆盖率1σ": None if e.get("coverage_1sigma") is None
                          else round(e["coverage_1sigma"], 3),
                "覆盖率2σ": None if e.get("coverage_2sigma") is None
                          else round(e["coverage_2sigma"], 3),
                "训练耗时s": round(res.get("elapsed_s") or 0, 1),
            })
    df_main = pd.DataFrame(rows)
    df_rule = pd.DataFrame([
        {"判定": verdict.get("verdict")},
        {"判定": "推荐候选: " + str(verdict.get("recommended"))},
        {"判定": "声明：" + " ".join(DECLARATIONS)},
    ] + [{"判定": r} for r in verdict.get("reasons", [])],
        columns=["判定"])
    return df_main, df_rule


def write_report(results, verdict, splits_kind, out_dir, elapsed_s=None):
    """输出对照报告（md + xlsx + 误差棒分组柱状图）。返回 (md_path, xlsx_path, fig_path)。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_main, df_rule = to_tables(results, verdict)
    xlsx_path = out_dir / "模型对照报告.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        df_main.to_excel(w, sheet_name="候选×目标指标", index=False)
        df_rule.to_excel(w, sheet_name="规则判定", index=False)
    # 误差棒分组柱状图（每个目标一组，各候选一根柱：RMSE mean ± std）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    targets = sorted({t for res in results.values() for t in res["targets"]})
    cands = list(results.keys())
    width = 0.8 / max(1, len(cands))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, cand in enumerate(cands):
        means, stds = [], []
        for t in targets:
            e = results[cand]["targets"].get(t) or {}
            means.append(e.get("RMSE") or np.nan)
            stds.append(e.get("RMSE_std") or 0.0)
        xs = np.arange(len(targets)) + i * width - 0.4 + width / 2
        ax.bar(xs, means, width=width * 0.9, yerr=stds, capsize=2,
               label=str(cand), alpha=0.85)
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels(targets, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("RMSE（全集原始预测，mean ± 折间/文献间 std）")
    ax.set_title("模型对照：候选 × 目标 RMSE（误差棒 = 折间波动）", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = out_dir / "模型对照_RMSE_误差棒.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    # markdown
    lines = ["# 模型对照报告（V1.10 · T4）", "",
             f"- 划分方式：{splits_kind}（所有候选使用完全相同划分）",
             f"- 判定：**{verdict.get('verdict')}**",
             f"- 总耗时：{elapsed_s:.0f} s" if elapsed_s else "",
             "", "## 规则声明（必须阅读）", ""]
    lines += [f"- {d}" for d in DECLARATIONS]
    lines += ["", "## 候选 × 目标指标", "",
              df_main.to_markdown(index=False), "",
              "## 规则理由", ""]
    lines += [f"- {r}" for r in verdict.get("reasons", [])] or ["- （无）"]
    md_path = out_dir / "模型对照报告.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, xlsx_path, fig_path


def run_comparison(df, schema, mode_id, guard, work_root,
                   candidates=None, progress_cb=None, cancel_flag=None):
    """对照主入口。返回 {"results", "verdict", "kind", "elapsed_s", "report": {...}}。"""
    cfg = load_rule()
    candidates = candidates or cfg["candidates"]
    if "C0" not in candidates:
        candidates = ["C0"] + list(candidates)
    splits, kind = make_splits(df, schema)
    est_min, per_split_s = estimate_minutes(df, schema, candidates, splits)
    limit = float((cfg.get("limits") or {}).get("max_estimated_minutes", 30))
    if est_min > limit:
        return {"needs_confirmation": True, "estimated_minutes": est_min,
                "per_split_s": per_split_s, "n_splits": len(splits),
                "candidates": candidates}
    t0 = time.time()
    results = {}
    for cand in candidates:
        res = evaluate_candidate(df, schema, cand, splits, guard, mode_id,
                                 work_root, progress_cb=progress_cb,
                                 cancel_flag=cancel_flag)
        if res.get("cancelled"):
            return {"cancelled": True, "results": results}
        results[cand] = res
    verdict = apply_rule(results, cfg["rule"], baseline=cfg["rule"].get("baseline", "C0"))
    elapsed = time.time() - t0
    report = write_report(results, verdict, kind, Path(work_root) / "report",
                          elapsed_s=elapsed)
    return {"results": results, "verdict": verdict, "kind": kind,
            "elapsed_s": elapsed, "estimated_minutes": est_min,
            "report": {"md": str(report[0]), "xlsx": str(report[1]),
                       "fig": str(report[2])}}
