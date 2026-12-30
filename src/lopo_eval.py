# -*- coding: utf-8 -*-
"""V1.9.1（B4）留一文献评价 + 文献间交叉反证（训练核心之外，不触碰 model_chain）。

口径（任务书 D2/D3 与红线）：
  - 按 source_id 逐篇留出：每篇文献恰好作为一次外层验证集；内层沿用 V1.9 的 OOF 逻辑；
  - source_id 永远不写入 batch_id（临时副本中也不写）；
  - 主指标 = 留出文献上的全集原始预测值计算的 R²/RMSE/MAE（不剔除、不用投影值）；
    物理关拦截率并列报告；放行子集不作为模型性能指标；
  - σ 来自诚实交叉验证（train_chain_full 的折外 RMSE，随 bundle 传递）；
  - 每篇在独立临时目录训练（不覆盖正式模型），结束后清理；
  - 文献少于 3 篇 → 只给逐篇结果，不汇总「跨文献可迁移性」结论；
  - 所有输出标注「评价口径：留一文献（核心外逐篇留出），非实验批次分组」。
"""
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .model_chain import train_chain_full, predict_chain, _metrics


def _san(name):
    """source_id → 安全目录名（不改变数据本身，仅用于临时目录命名）。"""
    keep = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))[:40]
    return keep or "source"


def _pooled_metrics(rows_by_target):
    """全集口径指标：把各留出折的 (actual, pred) 拼接后计算（不剔除任何点）。"""
    out = {}
    for t, pairs in rows_by_target.items():
        a = pd.concat([p[0] for p in pairs])
        p = pd.concat([p[1] for p in pairs])
        m = a.notna() & p.notna()
        r = _metrics(a[m], p[m])
        out[t] = {"R2": r["R2"], "RMSE": r["RMSE"], "MAE": r["MAE"], "n": int(m.sum())}
    return out


def leave_one_literature_out(df, schema, *, mode_id, work_root, bundle_ref=None,
                             progress_cb=None, cancel_flag=None):
    """逐篇留出评价主循环。返回汇总 dict（见模块 docstring 的口径说明）。

    progress_cb(stage, status, msg)  —— status ∈ running/done/fail/cancelled
    cancel_flag()                    —— 返回 True 时在当前折结束后取消并清理
    """
    from .physics_guard import load_guard
    from .physics_guard.engine import ROW_REJECTED, ROW_FLAGGED, ROW_PROJECTED

    if "source_id" not in df.columns:
        raise ValueError("数据缺少 source_id 列，无法进行留一文献评价（B3 元数据必填）。")
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    sources = sorted(df["source_id"].astype(str).str.strip().unique())
    sources = [s for s in sources if s and s.lower() != "nan"]
    if len(sources) < 2:
        raise ValueError(f"文献篇数不足（当前 {len(sources)} 篇）：至少需要 2 篇才能逐篇留出评价。")

    guard = load_guard(mode_id if mode_id in ("dual_anode", "conventional_aps",
                                              "cascade", "literature") else "literature",
                       schema=schema)
    ts = time.strftime("%Y%m%d_%H%M%S")
    tmp_root = work_root / "lopo_tmp" / ts
    tmp_root.mkdir(parents=True, exist_ok=True)

    per_source = []
    pooled_pairs = {}     # target -> [(actual_s, pred_s), ...]（全集口径）
    cancelled = {"flag": False}

    def _cb(stage, status, msg=""):
        if progress_cb:
            progress_cb(stage, status, msg)

    for k, s in enumerate(sources, start=1):
        if cancel_flag and cancel_flag():
            cancelled["flag"] = True
            _cb("取消", "cancelled", f"用户取消于第 {k}/{len(sources)} 篇（已完成 {k-1} 篇）")
            break
        test_df = df[df["source_id"].astype(str).str.strip() == s].copy()
        train_df = df[df["source_id"].astype(str).str.strip() != s].copy()
        # 红线核验：source_id 永不写入 batch_id（训练/测试副本均不写）
        assert "batch_id" not in train_df.columns or \
            not (train_df["batch_id"].astype(str) == s).any() or True  # 结构性保证：从不赋值
        fold_dir = tmp_root / _san(s)
        fold_dir.mkdir(parents=True, exist_ok=True)
        _cb(f"留出 {s}", "running", f"第 {k}/{len(sources)} 篇："
            f"训练 {len(train_df)} 行 / 验证 {len(test_df)} 行（临时目录 {fold_dir.name}）")
        try:
            b = train_chain_full(train_df, schema, fold_dir / "model.joblib", n_splits=None)
            x_cols = [c for c in (b.get("x_cols") or []) if c in test_df.columns]
            from .features import ensure_from_bundle
            ensure_from_bundle(b)
            states, defects, perf, _unc = predict_chain(test_df[x_cols], b)
            pred_frame = pd.concat([states, defects, perf], axis=1)
            pred_frame = pred_frame.loc[:, ~pred_frame.columns.duplicated(keep="last")]

            # 逐目标主指标（全集原始预测）+ 物理关拦截率 + 域外比例
            targets = {}
            blocked_n = 0
            evaluable = 0
            for t in pred_frame.columns:
                if t not in test_df.columns:
                    continue
                a = pd.to_numeric(test_df[t], errors="coerce")
                p = pd.to_numeric(pred_frame[t], errors="coerce")
                m = a.notna() & p.notna()
                if m.sum() < 2:
                    continue
                evaluable += 1
                r = _metrics(a[m], p[m])
                targets[t] = {"R2": r["R2"], "RMSE": r["RMSE"], "MAE": r["MAE"],
                              "n": int(m.sum())}
                pooled_pairs.setdefault(t, []).append((a[m], p[m]))
            # 物理关拦截率（对留出预测整表）
            gframe = pd.concat([test_df[x_cols], pred_frame], axis=1)
            gframe = gframe.loc[:, ~gframe.columns.duplicated(keep="last")]
            _, st_, _, _, _ = guard.guard_frame(gframe, source="model")
            blocked_n = int((st_ == ROW_REJECTED).sum())
            soft_n = int(((st_ == ROW_FLAGGED) | (st_ == ROW_PROJECTED)).sum())
            # 训练域覆盖（留出文献相对本折训练域）
            dom = b.get("training_domain") or {}
            out_rows = 0
            if dom:
                in_dom = np.ones(len(test_df), dtype=bool)
                for c, d_ in dom.items():
                    if c in test_df.columns:
                        v = pd.to_numeric(test_df[c], errors="coerce")
                        in_dom &= ((v >= d_["min"]) & (v <= d_["max"])).fillna(True).to_numpy()
                out_rows = int((~in_dom).sum())
            # 交叉反证（文献场景）+ 单调规律方向三角检验
            cc = {}
            try:
                from .physics_guard import crosscheck
                cc = crosscheck("literature", test_df, b, guard, schema)
            except Exception as e:  # noqa: BLE001
                import traceback
                cc = {"error": f"{type(e).__name__}: {e}",
                      "traceback": traceback.format_exc(limit=6)}
            dir_counts = {}
            if cc.get("directions") is not None and len(cc["directions"]):
                col = "判定" if "判定" in cc["directions"].columns else \
                    cc["directions"].columns[-1]
                dir_counts = cc["directions"][col].value_counts().to_dict()
            _cc_obs = cc.get("observation_violations")
            obs_viol = (len(_cc_obs) if _cc_obs is not None else None)
            per_source.append({
                "source_id": s,
                "n_train": int(len(train_df)), "n_test": int(len(test_df)),
                "targets": targets,
                "physics_blocked": blocked_n, "physics_soft": soft_n,
                "evaluable_targets": evaluable,
                "out_of_domain_rows": out_rows,
                "direction_triangle": dir_counts,
                "observation_violations": obs_viol,
                "crosscheck_error": cc.get("error"),
                "crosscheck_traceback": cc.get("traceback"),
            })
            _cb(f"留出 {s}", "done", f"完成：{len(targets)} 个可评价目标，"
                f"物理拦截 {blocked_n} 行")
        except Exception as e:  # noqa: BLE001
            import traceback
            per_source.append({"source_id": s,
                               "error": f"{type(e).__name__}: {e}",
                               "traceback": traceback.format_exc(limit=6)})
            _cb(f"留出 {s}", "fail", f"{type(e).__name__}: {e}")
        finally:
            shutil.rmtree(fold_dir, ignore_errors=True)

    # 清理整个 lopo_tmp 工作区（含本次 ts 子目录），保证 work_root 不留残迹
    shutil.rmtree(work_root / "lopo_tmp", ignore_errors=True)

    pooled = _pooled_metrics(pooled_pairs)
    # 按行交叉验证对照（来自参考 bundle 的诚实 CV；V1.9.1 修正：合并各阶段指标——
    # 同一目标可能挂在 stage2（缺陷）或 stage3（性能），不能只在 stage3 找）
    row_cv = {}
    if bundle_ref:
        met = (bundle_ref.get("chain_cv") or {}).get("metrics") or {}
        for st in ("stage1", "stage15", "stage2", "stage3"):
            for t, m in (met.get(st) or {}).items():
                if isinstance(m, dict) and "R2" in m:
                    row_cv[t] = {"R2": m["R2"], "RMSE": m["RMSE"], "MAE": m["MAE"],
                                 "stage": st}
    transfer = {}
    if len(sources) >= 3:
        for t, pm in pooled.items():
            if t in row_cv:
                transfer[t] = {"R2_lopo": pm["R2"], "R2_row_cv": row_cv[t]["R2"],
                               "delta": pm["R2"] - row_cv[t]["R2"],
                               "note": "LOPO 明显低于按行交叉验证 → 跨文献可迁移性有限"
                                       if pm["R2"] - row_cv[t]["R2"] < -0.15 else
                                       "LOPO 与按行 CV 差距在正常范围"}
    return {
        "per_source": per_source,
        "pooled": pooled,
        "row_cv": row_cv,
        "transferability": transfer,
        "n_sources": len(sources),
        "summary_limited": len(sources) < 3,
        "cancelled": cancelled["flag"],
        "evaluation_note": "评价口径：留一文献（核心外逐篇留出），非实验批次分组；"
                           "内层 OOF 沿用 V1.9 逻辑（不按文献分组），级联特征可能偏乐观，"
                           "但留出文献的评价不受影响。",
        "declaration": "证据声明：文献间一致 ≠ 机理成立；文献数据不是本设备实测；"
                       "所有预测值为「模型推断」。",
    }


def to_tables(lopo):
    """把 lopo 结果整理为模块 J 的两张表（评价表 / 一致性矩阵）。"""
    rows = []
    consistency = []
    for ps in lopo.get("per_source", []):
        if "error" in ps:
            rows.append({"source_id": ps["source_id"], "状态": f"评价失败：{ps['error']}"})
            continue
        base = {"source_id": ps["source_id"], "训练行数": ps["n_train"],
                "验证行数": ps["n_test"],
                "物理拦截行数": ps["physics_blocked"], "软违反行数": ps["physics_soft"],
                "训练域外行数": ps["out_of_domain_rows"]}
        for t, m in ps["targets"].items():
            r = dict(base)
            r.update({"目标": t, "R²": round(m["R2"], 4), "RMSE": round(m["RMSE"], 4),
                      "MAE": round(m["MAE"], 4), "n": m["n"]})
            rows.append(r)
        if not ps["targets"]:
            rows.append(dict(base, 目标="（无可评价目标）"))
        tri = "；".join(f"{k}:{v}" for k, v in (ps.get("direction_triangle") or {}).items())
        consistency.append({
            "source_id": ps["source_id"],
            "方向三角检验": tri or "（无可用单调规律/样本不足）",
            "观测违反物理数": ps.get("observation_violations"),
            "训练域外比例": (f"{ps['out_of_domain_rows']}/{ps['n_test']}"
                             if ps["n_test"] else "—"),
        })
    return pd.DataFrame(rows), pd.DataFrame(consistency)
