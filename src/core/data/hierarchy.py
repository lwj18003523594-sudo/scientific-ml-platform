# -*- coding: utf-8 -*-
"""S3 层级校验与重复聚合（规范第 3.3 节，缺陷 D9）。

- 每个样品只能属于一个批次，否则硬拦截并列出冲突行；
- 同一样品的重复行聚合为一行：数值列取均值，并生成 ``<列>__sd``、``<列>__n``；
  目标的 ``__sd`` 自动成为其 sigma 列（可关闭）；类别列在样品内必须一致；
- 建模行 = 样品，分组 = 批次；没有批次列时回退为「相同输入条件分组」并警告。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class HierarchyError(ValueError):
    """层级硬拦截（R2：同一样品跨批次）。"""

    def __init__(self, msg, conflicts=None):
        super().__init__(msg)
        self.conflicts = conflicts or []


def check_sample_batch(df: pd.DataFrame, sample_key: str | None, batch_key: str | None) -> list:
    """返回冲突列表 [{sample, batches, rows}]；空 = 通过。"""
    if not sample_key or not batch_key or sample_key not in df or batch_key not in df:
        return []
    sub = df[[sample_key, batch_key]].dropna()
    nb = sub.groupby(sample_key)[batch_key].nunique()
    bad = nb[nb > 1].index.tolist()
    out = []
    for s in bad:
        rows = df.index[df[sample_key] == s].tolist()
        out.append({"sample": str(s), "batches": sorted(map(str, sub[sub[sample_key] == s][batch_key].unique())),
                    "rows": [int(r) for r in rows]})
    return out


@dataclass
class Aggregated:
    frame: pd.DataFrame
    n_raw: int
    n_samples: int
    sigma_cols: dict = field(default_factory=dict)      # 目标 → sigma 列
    notes: list = field(default_factory=list)
    replicate_sd: dict = field(default_factory=dict)    # 目标 → 样品内重复的合并方差


def aggregate_replicates(df: pd.DataFrame, sample_key: str | None, numeric_cols: list,
                         categorical_cols: list, keep_cols: list, targets: list,
                         target_sigma: bool = True) -> Aggregated:
    """按 sample_key 聚合。无 sample_key 或没有重复时原样返回（仍记录 n）。"""
    n_raw = len(df)
    if not sample_key or sample_key not in df.columns or df[sample_key].isna().all():
        return Aggregated(frame=df.copy(), n_raw=n_raw, n_samples=n_raw)
    counts = df[sample_key].value_counts()
    if counts.max() <= 1:
        return Aggregated(frame=df.copy(), n_raw=n_raw, n_samples=n_raw)
    work = df.copy()
    missing_mask = work[sample_key].isna()
    group_key = work[sample_key].astype(object).copy()
    if missing_mask.any():
        for idx in work.index[missing_mask]:
            group_key.loc[idx] = f"__missing_sample_{idx}"
    g = work.groupby(group_key, sort=False)
    out = pd.DataFrame(index=pd.Index(list(g.groups.keys()), name="_agg_key"))
    out[sample_key] = g[sample_key].first()
    notes = []
    for c in keep_cols:
        if c in work.columns and c != sample_key and c not in out.columns:
            out[c] = g[c].first()
    for c in categorical_cols:
        if c not in work.columns or c == sample_key:
            continue
        nun = g[c].nunique(dropna=True)
        if (nun > 1).any():
            bad = nun[nun > 1].index.tolist()[:5]
            raise HierarchyError(f"E-DATA-020：类别列「{c}」在同一样品内取值不一致（样品 {bad}）。"
                                 "这意味着无法确定该样品的类别；请核对原始记录后统一。")
        out[c] = g[c].first()
    rep_sd = {}
    for c in numeric_cols:
        if c not in work.columns or c == sample_key:
            continue
        v = pd.to_numeric(work[c], errors="coerce")
        gg = v.groupby(group_key, sort=False)
        out[c] = gg.mean()
        out[f"{c}__sd"] = gg.std(ddof=1)
        out[f"{c}__n"] = gg.count()
        if c in targets:
            # 合并的样品内方差（用于可预测上限 R²max）
            dev = (v - gg.transform("mean")) ** 2
            dof = (gg.count() - 1).clip(lower=0).sum()
            rep_sd[c] = float(np.sqrt(dev.sum() / dof)) if dof > 0 else np.nan
    sigma = {}
    if target_sigma:
        for t in targets:
            if f"{t}__sd" in out.columns and out[f"{t}__sd"].notna().any():
                sigma[t] = f"{t}__sd"
    out = out.reset_index(drop=True)
    notes.append(f"{n_raw} 行重复测量按样品聚合为 {len(out)} 个样品（数值取均值，另生成 __sd 与 __n 列）。")
    return Aggregated(frame=out, n_raw=n_raw, n_samples=len(out), sigma_cols=sigma, notes=notes,
                      replicate_sd=rep_sd)


def condition_groups(X: pd.DataFrame) -> pd.Series:
    """V2.1 的「相同输入条件分组」：输入完全相同的行同组。"""
    cond = X.astype("string").fillna("<NA>").agg("\x1f".join, axis=1)
    return pd.Series(pd.factorize(cond)[0], index=X.index).astype(str)
