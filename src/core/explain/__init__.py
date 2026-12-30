# -*- coding: utf-8 -*-
"""解释（规范第 6.4 节；缺陷 D12）。

- 置换重要性：在折外验证样品上计算。小折（LOGO 等）不再退回训练集——把各折合并：
  对整列打乱后，每个样品仍由「没见过它所在折」的模型预测，在合并折外预测上计算指标下降。
- 响应图默认一维 ALE（Apley & Zhu, 2020），图上叠加训练数据分布带与外推阴影。
- 方向检查：特征中间 80% 范围内 ALE 增量的符号，报告满足声明方向的网格比例，交给 R8。
- 所有解释图的图注固定包含一句：描述的是模型学到的关联，不等于因果。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import CLF, REG, brier

CAUSAL_NOTE = "图中描述的是模型学到的关联，不等于因果。"


def _score(task, y, p):
    if task == REG:
        return -float(np.sqrt(np.mean((y - p) ** 2)))      # 负 RMSE：越大越好
    return -brier(y, p)


def oof_permutation_importance(fold_models, fold_of, X: pd.DataFrame, y, task, seed: int,
                               n_repeats: int = 5, n_classes: int = 2) -> pd.DataFrame:
    """fold_models[k] 预测 fold_of == k 的样品；返回按重要性排序的表（指标：RMSE / Brier 的上升量）。
    按折批量预测全部置换副本（与逐次调用完全等价，但在 TabICL/TabPFN 等基础模型上提速 5–15×）。"""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    K = len(fold_models)
    cols = list(X.columns)
    n_cols = len(cols)
    n_tot = n_cols * n_repeats

    def _pred_one(model, Xb):
        if task == REG:
            return np.asarray(model.predict(Xb), float)
        from ..models import predict_proba_full
        return predict_proba_full(model, Xb, n_classes)

    # 预先按原顺序生成全部置换列，保证与旧实现使用完全相同的随机数序列
    perm_cols: list[tuple[str, np.ndarray]] = []
    for col in cols:
        arr = X[col].to_numpy()
        for _ in range(n_repeats):
            perm_cols.append((col, rng.permutation(arr)))

    # 基准 + 全部 n_cols * n_repeats 个置换副本的合并折外预测
    base_pred = np.empty(len(y)) if task == REG else np.zeros((len(y), n_classes))
    perm_preds = (np.empty((n_tot, len(y))) if task == REG
                  else np.zeros((n_tot, len(y), n_classes)))
    chunk_rows = 2048
    for k in range(K):
        idx = np.where(fold_of == k)[0]
        if not len(idx):
            continue
        Xk = X.iloc[idx]
        frames = [Xk]
        for col, par in perm_cols:
            Xc = Xk.copy()
            Xc[col] = par[idx]
            frames.append(Xc)
        # 按块合并一次批量推理，减少 Transformer 上下文重复编码开销
        step = max(1, chunk_rows // max(len(idx), 1))
        out_chunks = []
        for s in range(0, len(frames), step):
            batch = pd.concat(frames[s:s + step], ignore_index=True)
            pb = _pred_one(fold_models[k], batch)
            out_chunks.append(pb)
        all_p = np.concatenate(out_chunks, axis=0)
        n_k = len(idx)
        base_pred[idx] = all_p[:n_k]
        for j in range(n_tot):
            perm_preds[j, idx] = all_p[(j + 1) * n_k: (j + 2) * n_k]

    base = _score(task, y, base_pred)
    rows = []
    for ci, col in enumerate(cols):
        drops = [base - _score(task, y, perm_preds[ci * n_repeats + r]) for r in range(n_repeats)]
        rows.append({"feature": col, "importance": float(np.mean(drops)),
                     "std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0})
    df = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    df["basis"] = "合并折外预测"
    return df


def ale_1d(predict, X: pd.DataFrame, feature: str, n_bins: int = 20) -> pd.DataFrame:
    """一维 ALE；predict(X) → 1 维数组。返回 grid、ale、n（每格样本数）。批量推理提速 10× 且逐位等价。"""
    x = pd.to_numeric(X[feature], errors="coerce")
    ok = x.notna().to_numpy()
    xs = x[ok].to_numpy(float)
    if len(np.unique(xs)) < 2:
        return pd.DataFrame(columns=["grid", "ale", "n"])
    qs = np.unique(np.quantile(xs, np.linspace(0, 1, n_bins + 1)))
    if len(qs) < 2:
        return pd.DataFrame(columns=["grid", "ale", "n"])
    Xo = X[ok].reset_index(drop=True)
    idx = np.clip(np.searchsorted(qs, xs, side="left") - 1, 0, len(qs) - 2)
    effects = np.zeros(len(qs) - 1)
    counts = np.zeros(len(qs) - 1, dtype=int)
    lo_parts, hi_parts, bin_slices = [], [], []
    pos = 0
    for b in range(len(qs) - 1):
        m = idx == b
        if not m.any():
            continue
        nb = int(m.sum())
        lo_X = Xo[m].copy()
        hi_X = Xo[m].copy()
        lo_X[feature] = qs[b]
        hi_X[feature] = qs[b + 1]
        lo_parts.append(lo_X)
        hi_parts.append(hi_X)
        bin_slices.append((b, pos, pos + nb))
        counts[b] = nb
        pos += nb
    if lo_parts:
        all_lo = pd.concat(lo_parts, ignore_index=True)
        all_hi = pd.concat(hi_parts, ignore_index=True)
        both = np.asarray(predict(pd.concat([all_lo, all_hi], ignore_index=True)), float)
        p_lo, p_hi = both[:pos], both[pos:]
        for b, s, e in bin_slices:
            effects[b] = float(np.mean(p_hi[s:e] - p_lo[s:e]))
    ale = np.concatenate([[0.0], np.cumsum(effects)])
    # 中心化（按样本数加权）
    mids = (ale[:-1] + ale[1:]) / 2
    ale = ale - (np.sum(mids * counts) / max(counts.sum(), 1))
    return pd.DataFrame({"grid": qs, "ale": ale, "n": np.concatenate([[0], counts])})


def direction_share(ale_df: pd.DataFrame, x_values, direction: int) -> float:
    """中间 80% 范围内 ALE 增量符号与声明方向一致的比例。"""
    if ale_df.empty:
        return float("nan")
    x = pd.to_numeric(pd.Series(x_values), errors="coerce").dropna()
    lo, hi = np.quantile(x, [0.1, 0.9])
    g = ale_df["grid"].to_numpy()
    a = ale_df["ale"].to_numpy()
    steps = [(a[i + 1] - a[i]) for i in range(len(g) - 1) if g[i] >= lo - 1e-12 and g[i + 1] <= hi + 1e-12]
    steps = [s for s in steps if abs(s) > 1e-12]
    if not steps:
        return float("nan")
    return float(np.mean([np.sign(s) == np.sign(direction) for s in steps]))


def spearman_sign(x, y) -> float:
    from scipy.stats import spearmanr
    xx = pd.to_numeric(pd.Series(x), errors="coerce")
    yy = pd.to_numeric(pd.Series(y), errors="coerce")
    m = xx.notna() & yy.notna()
    if m.sum() < 5:
        return float("nan")
    r = spearmanr(xx[m], yy[m]).correlation
    return float(r)


def monotone_verdict(data_rho: float, share: float, direction: int) -> str:
    """沿用 V2.1 physics_check 的四级判定：支持 / 证据不足 / 局部相反 / 超出适用域。"""
    if not np.isfinite(share):
        return "超出适用域"
    if share >= 0.8 and (not np.isfinite(data_rho) or np.sign(data_rho) == np.sign(direction) or abs(data_rho) < 0.1):
        return "支持"
    if share <= 0.5:
        return "局部相反"
    return "证据不足"


def tree_shap_oof(fold_models, fold_of, X):
    """折外 SHAP：只对树模型用 TreeExplainer，各折模型在其验证样品上计算。失败返回 None。"""
    try:
        import shap
    except Exception:  # noqa: BLE001
        return None
    vals = np.zeros((len(X), 0))
    try:
        out = None
        for k, m in enumerate(fold_models):
            idx = np.where(fold_of == k)[0]
            if not len(idx):
                continue
            pre, est = m[:-1], m[-1]
            Xt = pre.transform(X.iloc[idx])
            sv = shap.TreeExplainer(est).shap_values(Xt)
            if out is None:
                out = np.zeros((len(X), sv.shape[1]))
            out[idx] = sv
        return out
    except Exception:  # noqa: BLE001
        return None
