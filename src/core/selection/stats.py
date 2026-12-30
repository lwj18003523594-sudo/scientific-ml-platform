# -*- coding: utf-8 -*-
"""冠军判定的统计部分（规范第 5.3 节）。

- 重复 K 折：逐折损失差用 Nadeau–Bengio 校正方差 σ²_corr = (1/(k·r) + n_test/n_train)·s_d²；
- LOGO：逐批次损失差的均值标准误（模型卡注明它会偏小）；
- 每次运行只做一个事先指定的检验（损失前两名）：重复 K 折用校正重抽样 t 检验（自由度 k·r−1），
  LOGO 用 Wilcoxon 符号秩检验。
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st


def corrected_se(diffs: np.ndarray, k: int, r: int, n_test: float, n_train: float) -> float:
    d = np.asarray(diffs, float)
    if len(d) < 2:
        return float("nan")
    s2 = float(np.var(d, ddof=1))
    return float(np.sqrt((1.0 / (k * r) + n_test / n_train) * s2))


def logo_se(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, float)
    if len(d) < 2:
        return float("nan")
    return float(np.std(d, ddof=1) / np.sqrt(len(d)))


def diff_se(diffs, plan, n_samples: int) -> float:
    if plan.kind == "logo":
        return logo_se(diffs)
    k, r = plan.n_folds, plan.n_repeats
    n_test = n_samples / k
    return corrected_se(diffs, k, r, n_test, n_samples - n_test)


def significance(diffs, plan, n_samples: int) -> dict:
    d = np.asarray(diffs, float)
    if plan.kind == "logo":
        if len(d) < 2 or np.allclose(d, 0):
            return {"test": "wilcoxon", "p": 1.0, "statistic": 0.0}
        try:
            res = _st.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            return {"test": "wilcoxon", "p": float(res.pvalue), "statistic": float(res.statistic)}
        except ValueError:
            return {"test": "wilcoxon", "p": 1.0, "statistic": 0.0}
    se = diff_se(d, plan, n_samples)
    dof = plan.n_folds * plan.n_repeats - 1
    if not se or not np.isfinite(se):
        return {"test": "corrected_t", "p": 1.0, "statistic": 0.0, "df": dof}
    t = float(d.mean() / se)
    p = float(2 * _st.t.sf(abs(t), dof))
    return {"test": "corrected_t", "p": p, "statistic": t, "df": dof}


def binom_ci(k: int, n: int, conf: float = 0.95) -> tuple:
    """Clopper–Pearson 区间。"""
    if n == 0:
        return (float("nan"), float("nan"))
    a = 1 - conf
    lo = 0.0 if k == 0 else _st.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else _st.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def binom_lower_bound(p0: float, n: int, conf: float) -> float:
    """名义覆盖率 p0 下，n 次中命中比例的单侧 conf 下界（低于它即「显著偏低」）。"""
    if n == 0:
        return float("nan")
    k = _st.binom.ppf(1 - conf, n, p0)
    return float(k / n)


def holm(pvals: list) -> list:
    """Holm 校正后的 p 值（非有限 NaN 项不计入检验总数 m，原位返回 nan）。"""
    p = np.asarray(pvals, float)
    adj = np.full(len(p), float("nan"))
    finite_idx = np.where(np.isfinite(p))[0]
    if not len(finite_idx):
        return adj.tolist()
    order = finite_idx[np.argsort(p[finite_idx])]
    m = len(finite_idx)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * float(p[i]))
        adj[i] = min(1.0, run)
    return adj.tolist()
