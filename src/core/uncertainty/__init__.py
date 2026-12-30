# -*- coding: utf-8 -*-
"""按批次分组的 CV+ 保形区间（规范第 6.1 节，缺陷 D6；Barber et al., 2021）。

样品 i 所在折为 k(i)，μ₋ₖ₍ᵢ₎ 为不含该折训练的模型，残差 Rᵢ = |yᵢ − μ₋ₖ₍ᵢ₎(xᵢ)|。
新样本 x 的下限取 {μ₋ₖ₍ᵢ₎(x) − Rᵢ} 的 α 分位，上限取 {μ₋ₖ₍ᵢ₎(x) + Rᵢ} 的 1−α 分位。
因为折按批次划分，残差都来自「没见过该批次」的模型，区间针对新批次；前提是批次之间可交换，
有效样本量近似为批次数 G。理论边际覆盖下界约 1−2α，实践中通常接近 1−α——不得写「严格保证」。
自适应版本：插件能输出 σ̂(x) 时用归一化分数 Rᵢ/σ̂₋ₖ₍ᵢ₎(xᵢ)，区间宽度随局部稀疏度变化。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CVPlus:
    fold_of: np.ndarray            # 每个训练样品的折号
    residuals: np.ndarray          # Rᵢ（普通）或 Rᵢ/σ̂ᵢ（归一化）
    fold_models: list              # 每折模型（predict(X) 可调用）
    alpha: float = 0.10
    normalized: bool = False
    std_fns: list | None = None    # 归一化时每折的 σ̂ 函数

    def _fold_preds(self, X):
        P = np.vstack([np.asarray(m.predict(X), float) for m in self.fold_models])     # (K, n_new)
        S = None
        if self.normalized and self.std_fns:
            stds = [f(X) for f in self.std_fns]
            if all(s is not None for s in stds):
                S = np.vstack([np.maximum(np.asarray(s, float), 1e-12) for s in stds])
        return P, S

    def interval(self, X):
        P, S = self._fold_preds(X)
        mu = P[self.fold_of]                          # (n_train, n_new)：μ₋ₖ₍ᵢ₎(x)
        R = self.residuals[:, None]
        if self.normalized and S is not None:
            R = R * S[self.fold_of]
        lo_set = mu - R
        hi_set = mu + R
        n = len(self.residuals)
        k_lo = int(math.floor(self.alpha * (n + 1)))
        k_hi = int(math.ceil((1 - self.alpha) * (n + 1)))
        lo_sorted = np.sort(lo_set, axis=0)
        hi_sorted = np.sort(hi_set, axis=0)
        lo = lo_sorted[max(k_lo - 1, 0)] if k_lo >= 1 else np.full(lo_set.shape[1], -np.inf)
        hi = hi_sorted[min(k_hi - 1, n - 1)] if k_hi <= n else np.full(hi_set.shape[1], np.inf)
        center = np.median(P, axis=0)
        return lo, hi, center

    def half_width_typical(self) -> float:
        return float(np.quantile(self.residuals, 1 - self.alpha)) if not self.normalized else float("nan")


def build_cvplus(fold_models, fold_of, y, oof_pred, alpha=0.10, oof_std=None, std_fns=None) -> CVPlus:
    y = np.asarray(y, float)
    R = np.abs(y - np.asarray(oof_pred, float))
    normalized = oof_std is not None and std_fns is not None and np.all(np.isfinite(oof_std))
    if normalized:
        R = R / np.maximum(np.asarray(oof_std, float), 1e-12)
    return CVPlus(np.asarray(fold_of, int), R, list(fold_models), alpha, normalized,
                  list(std_fns) if normalized else None)


def coverage(lo, hi, y) -> dict:
    y = np.asarray(y, float)
    inside = (y >= lo) & (y <= hi)
    from ..selection.stats import binom_ci
    k, n = int(inside.sum()), int(len(y))
    ci = binom_ci(k, n, 0.95)
    return {"covered": k, "n": n, "coverage": float(k / n) if n else float("nan"), "ci95": ci,
            "mean_width": float(np.mean(hi - lo)) if n else float("nan")}


def sigma_calibration_diagnostic(y, oof, oof_std) -> dict:
    """V2.1 L1「σ 校准诊断」：折外 z 分数方差求因子 k（同一批折外数据上估计，非独立检验）。"""
    if oof_std is None:
        return {"available": False}
    z = (np.asarray(y, float) - np.asarray(oof, float)) / np.maximum(np.asarray(oof_std, float), 1e-12)
    z = z[np.isfinite(z)]
    if not len(z):
        return {"available": False}
    k = float(np.sqrt(np.mean(z ** 2)))
    return {"available": True, "k": k, "within_1sigma": float(np.mean(np.abs(z) <= 1)),
            "within_2sigma": float(np.mean(np.abs(z) <= 2)),
            "note": "因子是在同一批折外数据上估计的，应用后的覆盖率不是独立检验。"}
