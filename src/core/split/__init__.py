# -*- coding: utf-8 -*-
"""统一分组划分（规范第 4 节；缺陷 D2、D7）。

- 全平台只有一张分级表（config/policy.yaml: sample_tiers），按有效独立批次数 G 分档；
- 划分始终按组；重复分组 K 折由内核自实现：用种子打乱批次顺序后按组大小贪心分配到各折；
  分类用 StratifiedGroupKFold(shuffle=True)；
- 一次运行只生成一张划分表，所有模型（含专家手动指定）必须使用它；
- 每一折断言训练与验证的批次交集为空；断言失败即程序缺陷，硬拦截。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..policy import Policy, tier_for


class LeakageError(AssertionError):
    """训练折与验证折出现同一批次（R2-③ 硬拦截）。"""


@dataclass
class SplitPlan:
    tier: str
    kind: str                         # logo / group_kfold / stratified_group / blocked
    n_groups: int
    n_samples: int
    n_folds: int
    n_repeats: int
    seeds: list = field(default_factory=list)
    reason: str = ""

    def describe(self) -> str:
        if self.kind == "logo":
            return f"留一批次交叉验证（LOGO，{self.n_groups} 折）"
        if self.kind == "blocked":
            return "样本不足，不做交叉验证"
        name = "分层分组" if self.kind == "stratified_group" else "分组"
        return f"{self.n_folds} 折{name}交叉验证 × {self.n_repeats} 次重复（{self.n_groups} 个独立批次）"


@dataclass
class SplitTable:
    """一次运行的唯一划分表：每次重复、每个样品的折号。"""
    plan: SplitPlan
    folds: np.ndarray                 # shape (n_repeats, n_samples)，值为折号
    groups: np.ndarray                # 每个样品的组标签（字符串）

    def splits(self, repeat: int = 0):
        f = self.folds[repeat]
        out = []
        for k in sorted(set(f.tolist())):
            va = np.where(f == k)[0]
            tr = np.where(f != k)[0]
            out.append((tr, va))
        return out

    def all_splits(self):
        return [(r, k, tr, va) for r in range(self.folds.shape[0])
                for k, (tr, va) in enumerate(self.splits(r))]

    def to_frame(self, index=None) -> pd.DataFrame:
        rows = []
        for r in range(self.folds.shape[0]):
            rows.append(pd.DataFrame({"repeat": r, "row": np.arange(self.folds.shape[1]),
                                      "sample": index if index is not None else np.arange(self.folds.shape[1]),
                                      "group": self.groups, "fold": self.folds[r]}))
        return pd.concat(rows, ignore_index=True)

    def assert_no_leak(self):
        for r, k, tr, va in self.all_splits():
            assert_disjoint(self.groups, tr, va, where=f"重复 {r} 折 {k}")


def assert_disjoint(groups, tr, va, where=""):
    g = np.asarray(groups).astype(str)
    inter = set(g[tr]) & set(g[va])
    if inter:
        raise LeakageError(f"E-SPLIT-001：{where} 训练折与验证折共有批次 {sorted(inter)[:5]}。"
                           "这是程序缺陷（划分泄漏），运行已硬拦截。请把此信息附在诊断包中反馈。")


def plan_split(groups, policy: Policy, task: str = "regression", seed_fn=None) -> SplitPlan:
    g = pd.Series(groups).astype(str)
    G, N = int(g.nunique()), int(len(g))
    tier = tier_for(G, N, policy)
    st = policy["sample_tiers"]
    if tier == "T0":
        return SplitPlan(tier, "blocked", G, N, 0, 0, reason=f"G={G} < 6 或 N={N} < {st['min_samples']}")
    if tier == "T1" or (tier == "T2" and G <= int(st["logo_max_groups"])):
        return SplitPlan(tier, "logo", G, N, G, 1, seeds=[0])
    reps = int(st["n_repeats"])
    seeds = [seed_fn("split", r) if seed_fn else r for r in range(reps)]
    kind = "stratified_group" if task == "classification" else "group_kfold"
    return SplitPlan(tier, kind, G, N, int(st["n_folds"]), reps, seeds=seeds)


def _greedy_group_kfold(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """用种子打乱批次顺序后，按组大小贪心分配到当前样品最少的折（同大小或等负载折由种子随机打破平局，确保各次重复互不相同）。"""
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    # 若各组大小互不相同，纯按 -counts 降序会完全抵消打乱；对大组先按块/随机次序分配，再小幅平衡
    # 按降序分桶（允许相邻相近大小在桶内随机重排），同时在当前最小负载的折之间随机选折，既保持高度均衡又保证不同种子划分不同
    noise = rng.uniform(0.0, 0.25, size=len(uniq)) * np.maximum(counts.mean(), 1.0)
    order = sorted(order, key=lambda i: -(counts[i] + noise[i]))
    fold_of_group = np.empty(len(uniq), dtype=int)
    sizes = np.zeros(n_folds, dtype=int)
    fold_perm = rng.permutation(n_folds)
    for gi in order:
        min_s = sizes.min()
        cands = [int(f) for f in fold_perm if sizes[f] == min_s]
        k = int(rng.choice(cands)) if len(cands) > 1 else cands[0]
        fold_of_group[gi] = k
        sizes[k] += counts[gi]
    return fold_of_group[inv]


def make_split_table(groups, plan: SplitPlan, y=None) -> SplitTable:
    g = np.asarray(pd.Series(groups).astype(str))
    if plan.kind == "blocked":
        raise ValueError("样本量处于 T0，不能生成划分表（R1 硬拦截）")
    if plan.kind == "logo":
        uniq = sorted(set(g.tolist()))
        idx = {u: i for i, u in enumerate(uniq)}
        folds = np.array([[idx[x] for x in g]])
    elif plan.kind == "group_kfold":
        folds = np.vstack([_greedy_group_kfold(g, plan.n_folds, s) for s in plan.seeds])
    else:
        yy = np.asarray(y)
        rows = []
        for s in plan.seeds:
            sgk = StratifiedGroupKFold(n_splits=plan.n_folds, shuffle=True, random_state=int(s))
            f = np.empty(len(g), dtype=int)
            for k, (_, va) in enumerate(sgk.split(np.zeros(len(g)), yy, g)):
                f[va] = k
            rows.append(f)
        folds = np.vstack(rows)
    table = SplitTable(plan, folds, g)
    table.assert_no_leak()
    return table


def inner_splits(groups, n_folds: int, seed: int, y=None, task="regression"):
    """嵌套 / 调参用的内层分组划分（同一规则，折数可小）。"""
    g = np.asarray(pd.Series(groups).astype(str))
    G = len(set(g.tolist()))
    k = int(min(n_folds, G))
    if k < 2:
        return []
    if task == "classification" and y is not None:
        try:
            sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=int(seed))
            out = list(sgk.split(np.zeros(len(g)), np.asarray(y), g))
        except ValueError:
            out = None
        if out:
            for tr, va in out:
                assert_disjoint(g, tr, va, "内层")
            return out
    f = _greedy_group_kfold(g, k, seed)
    out = [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k) if (f == j).any()]
    for tr, va in out:
        assert_disjoint(g, tr, va, "内层")
    return out
