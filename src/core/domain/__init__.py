# -*- coding: utf-8 -*-
"""适用域（规范第 6.3 节）：范围 + 最近邻距离 + 收缩马氏距离三项共同判定。

在预处理后的数值特征空间（中位数 / IQR 稳健标准化）中计算；类别特征不参与距离，
但出现训练中没有的类别直接判为外推。判定：三项都通过 = 域内；最近邻与马氏距离只有一项
不通过 = 边缘；超出范围、两项都不通过或出现新类别 = 外推。高维核密度不用于适用域。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

IN, EDGE, OUT = "域内", "边缘", "外推"


@dataclass
class Domain:
    num: list
    cat: list
    med: np.ndarray
    iqr: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    Z: np.ndarray                    # 训练样品稳健标准化后的坐标
    knn_thr: float
    prec: np.ndarray                 # Ledoit–Wolf 精度矩阵
    center: np.ndarray
    d2_thr: float
    levels: dict = field(default_factory=dict)
    leverage: dict = field(default_factory=dict)

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.num].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        A = np.where(np.isnan(A), self.med, A)
        return (A - self.med) / self.iqr

    def assess(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        if self.num:
            A = X[self.num].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            rng_bad = ((A < self.lo - 1e-12) | (A > self.hi + 1e-12)) & ~np.isnan(A)
            out["range_ok"] = ~rng_bad.any(axis=1)
            out["range_cols"] = [", ".join(np.array(self.num)[r]) for r in rng_bad]
            Z = self._z(X)
            d = np.sqrt(((Z[:, None, :] - self.Z[None, :, :]) ** 2).sum(-1)).min(axis=1)
            out["knn_dist"] = d
            out["knn_ok"] = d <= self.knn_thr
            diff = Z - self.center
            d2 = np.einsum("ij,jk,ik->i", diff, self.prec, diff)
            out["mahal_d2"] = d2
            out["mahal_ok"] = d2 <= self.d2_thr
        else:
            out["range_ok"], out["range_cols"] = True, ""
            out["knn_dist"], out["knn_ok"], out["mahal_d2"], out["mahal_ok"] = 0.0, True, 0.0, True
        new_cat = pd.Series(False, index=X.index)
        cat_desc = pd.Series("", index=X.index)
        for c in self.cat:
            if c in X:
                bad = X[c].notna() & ~X[c].astype(str).isin(self.levels.get(c, []))
                new_cat |= bad
                cat_desc[bad] = cat_desc[bad] + f"{c} "
        out["new_category"] = new_cat.to_numpy()
        out["new_category_cols"] = cat_desc.str.strip().to_numpy()
        n_fail = (~out["knn_ok"]).astype(int) + (~out["mahal_ok"]).astype(int)
        status = np.where(~out["range_ok"] | (n_fail == 2) | out["new_category"], OUT,
                          np.where(n_fail == 1, EDGE, IN))
        out["status"] = status
        out["score"] = out["knn_dist"] / max(self.knn_thr, 1e-12)
        return out


def fit_domain(X: pd.DataFrame, num: list, cat: list, knn_q=0.95, mahal_q=0.975) -> Domain:
    A = X[num].apply(pd.to_numeric, errors="coerce").to_numpy(float) if num else np.zeros((len(X), 0))
    if num:
        med = np.nanmedian(A, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        q75 = np.nanpercentile(A, 75, axis=0)
        q25 = np.nanpercentile(A, 25, axis=0)
        std = np.nanstd(A, axis=0)
        iqr = np.where(np.isfinite(q75 - q25) & ((q75 - q25) > 0), q75 - q25,
                       np.where(np.isfinite(std) & (std > 0), std, 1.0))
    else:
        med, iqr = np.zeros(0), np.ones(0)
    A = np.where(np.isnan(A), med, A)
    Z = (A - med) / iqr if num else A
    lo = A.min(axis=0) if num else np.zeros(0)
    hi = A.max(axis=0) if num else np.zeros(0)
    if num and len(Z) >= 2:
        D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(D, np.inf)
        nn = D.min(axis=1)
        knn_thr = float(np.quantile(nn, knn_q))
        lw = LedoitWolf().fit(Z)
        prec = lw.precision_
        center = lw.location_
        diff = Z - center
        d2 = np.einsum("ij,jk,ik->i", diff, prec, diff)
        d2_thr = float(np.quantile(d2, mahal_q))
    else:
        knn_thr, prec, center, d2_thr = np.inf, np.eye(len(num)), np.zeros(len(num)), np.inf
    levels = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in cat}
    lev = {}
    n, p = len(X), len(num)
    if num and n > p + 1:
        cov = np.cov(Z, rowvar=False).reshape(p, p)
        try:
            inv = np.linalg.pinv(cov)
            dd = Z - Z.mean(0)
            d2u = np.einsum("ij,jk,ik->i", dd, inv, dd)
            h = 1 / n + d2u / (n - 1)
            lev = {"h_max": float(h.max()), "h_star": float(3 * (p + 1) / n)}
        except np.linalg.LinAlgError:
            lev = {}
    return Domain(num, cat, med, iqr, lo, hi, Z, knn_thr, prec, center, d2_thr, levels, lev)


def describe_boundary(dom: Domain, labels: dict | None = None, k: int = 2) -> list:
    """用大白话描述数据覆盖范围（结论卡「什么时候不可信」）。"""
    labels = labels or {}
    out = []
    for i, c in enumerate(dom.num[:k + 2]):
        out.append(f"{labels.get(c, c)} 在 {dom.lo[i]:.4g}–{dom.hi[i]:.4g} 之外没有实验数据")
    return out
