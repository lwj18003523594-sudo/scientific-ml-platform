# -*- coding: utf-8 -*-
"""S4 能力硬过滤 + S5 同划分锦标赛 + S6 冠军判定（规范第 5.1–5.3 节；缺陷 D8）。

全部入选模型使用同一张划分表；保存逐样品折外预测和逐折损失。冠军由「一倍校正标准误
规则 + 复杂度优先」决定：与最优模型差距在一倍标准误内的视为并列，并列者中选复杂度档最低的；
同档仍并列则双推荐。只有 first_principles 约束可以把模型移出并列集。
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import models as M
from ..metrics import CLF, REG, SORT_METRIC, fold_loss, summarize
from ..split import SplitTable, assert_disjoint, inner_splits
from . import stats


@dataclass
class TaskData:
    task: str
    target: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    num: list
    cat: list
    classes: list | None = None
    sample_weight: np.ndarray | None = None
    row_index: np.ndarray | None = None

    sigma: np.ndarray | None = None

    @property
    def n_classes(self):
        return len(self.classes) if self.classes else 2

    @property
    def n(self):
        return len(self.y)

    def subset(self, idx):
        idx = np.asarray(idx)
        return TaskData(self.task, self.target, self.X.iloc[idx].reset_index(drop=True), self.y[idx],
                        self.groups[idx], self.num, self.cat, self.classes,
                        None if self.sample_weight is None else self.sample_weight[idx],
                        None if self.row_index is None else self.row_index[idx],
                        None if self.sigma is None else self.sigma[idx])


@dataclass
class Candidate:
    key: str
    spec: object
    log_target: bool = False
    params: dict | None = None
    monotone: dict | None = None
    manual: bool = False
    tune: bool = False
    reason: str = ""

    @property
    def cid(self) -> str:
        return self.key + ("+log" if self.log_target else "") + ("+tuned" if self.tune else "")

    @property
    def tier(self) -> int:
        return int(self.spec.complexity_tier)

    @property
    def family(self) -> str:
        return self.spec.family

    @property
    def label(self) -> str:
        return self.spec.label + ("（对数目标）" if self.log_target else "") + ("（调参）" if self.tune else "")


@dataclass
class EvalResult:
    cid: str
    key: str
    status: str = "ok"                  # ok / timeout / failed
    reason: str = ""
    oof: np.ndarray | None = None       # (R, N) 回归；(R, N, K) 分类概率
    std: np.ndarray | None = None       # (R, N) 预测标准差（若有）
    fold_losses: list = field(default_factory=list)
    fold_keys: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    seconds: float = 0.0
    fold_params: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    tier: int = 3
    family: str = ""
    manual: bool = False                # L3 人工指定（排行榜标「人工指定」）
    in_contest: bool = True             # 是否参加冠军评选（并列集成为 False：它不是人工指定，但另按嵌套规则采用）

    @property
    def loss(self) -> float:
        return float(self.metrics.get(self.sort_key, np.inf))

    sort_key: str = "RMSE"


class ModelTimeout(Exception):
    pass


def _fit_predict(cand, td, tr, va, seed, params=None):
    est, notes = M.build(cand.spec, td.task, td.num, td.cat, seed,
                         params=params if params is not None else cand.params,
                         monotone=cand.monotone, log_target=cand.log_target)
    sw = None if td.sample_weight is None else td.sample_weight[tr]
    sig = None if td.sigma is None else td.sigma[tr]
    M.fit(est, td.X.iloc[tr], td.y[tr], sample_weight=sw, spec=cand.spec, sigma=sig)
    Xv = td.X.iloc[va]
    if td.task == REG:
        p = np.asarray(est.predict(Xv), float)
        s = M.predict_std(cand.spec, est, Xv)
        return p, s, est, notes
    return M.predict_proba_full(est, Xv, td.n_classes), None, est, notes


def _grid(space: dict, cap: int) -> list:
    if not space:
        return [None]
    keys = sorted(space)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
    return combos[:cap]


def _tune_params(cand, td, tr, seed_fn, r, k, inner_folds, cap):
    """在外层训练折内部用 3 折分组交叉验证选超参（外层分数因此仍是诚实的）。
    树集成内层筛参时临时使用 150 棵树提速 ~2.5×，选中最优超参后外层折仍用完整树数训练。"""
    sub = td.subset(tr)
    inner = inner_splits(sub.groups, inner_folds, seed_fn("tune_split", cand.key, r, k), sub.y, td.task)
    best, best_loss = None, np.inf
    fast_inner = cand.key in ("rf", "et", "xgb", "lgbm") and "n_estimators" not in (cand.spec.search_space or {})
    base_p = dict(cand.params or {})
    for params in _grid(cand.spec.search_space, cap):
        merged = {**base_p, **(params or {})}
        inner_p = ({**merged, "n_estimators": 150} if fast_inner else merged)
        losses = []
        ok_combo = True
        for j, (itr, iva) in enumerate(inner):
            try:
                p, _, _, _ = _fit_predict(cand, sub, itr, iva, seed_fn("tune_model", cand.key, r, k, j), inner_p)
                losses.append(fold_loss(td.task, sub.y[iva], p))
            except Exception:  # noqa: BLE001 —— 单组非法超参（如小样本 n_neighbors > len(itr)）跳过，不拖垮整轮调参
                ok_combo = False
                break
        if not ok_combo or not losses:
            continue
        m = float(np.mean(losses))
        if m < best_loss - 1e-12:
            best, best_loss = merged, m
    return best


def evaluate(cand: Candidate, td: TaskData, table: SplitTable, seed_fn, *, timeout_s: float = 1e9,
             tune_cfg: dict | None = None, progress=None) -> EvalResult:
    t0 = time.time()
    R, N = table.folds.shape
    res = EvalResult(cid=cand.cid, key=cand.key, tier=cand.tier, family=cand.family, manual=cand.manual,
                     sort_key=SORT_METRIC[td.task])
    shape = (R, N) if td.task == REG else (R, N, td.n_classes)
    oof = np.full(shape, np.nan)
    std = np.full((R, N), np.nan)
    has_std = False
    try:
        for r, k, tr, va in table.all_splits():
            assert_disjoint(table.groups, tr, va, f"{cand.cid} 重复 {r} 折 {k}")
            params = None
            if cand.tune and tune_cfg:
                params = _tune_params(cand, td, tr, seed_fn, r, k, tune_cfg["inner_folds"], tune_cfg["max_configs"])
                res.fold_params.append(params)
            p, s, _, notes = _fit_predict(cand, td, tr, va, seed_fn("model", cand.cid, r, k), params)
            for n_ in notes:
                if n_ not in res.notes:
                    res.notes.append(n_)
            oof[r, va] = p
            if s is not None:
                std[r, va] = s
                has_std = True
            res.fold_losses.append(fold_loss(td.task, td.y[va], p))
            res.fold_keys.append((r, k))
            if time.time() - t0 > timeout_s:
                raise ModelTimeout()
    except ModelTimeout:
        res.status, res.reason = "timeout", f"超过单模型时限 {timeout_s:.0f} 秒，标「超时未评」，不参与排名"
        res.seconds = round(time.time() - t0, 2)
        return res
    except Exception as e:  # noqa: BLE001 —— 单模型失败不拖垮整个锦标赛
        res.status, res.reason = "failed", f"{type(e).__name__}: {str(e)[:160]}"
        res.seconds = round(time.time() - t0, 2)
        return res
    res.oof = oof
    res.std = std if has_std else None
    res.metrics = summarize(td.task, td.y, [oof[r] for r in range(R)], res.fold_losses,
                            table.groups, logo=table.plan.kind == "logo")
    res.seconds = round(time.time() - t0, 2)
    return res


def baseline(td: TaskData, table: SplitTable) -> EvalResult:
    """朴素基线（折内计算）：回归用训练折均值，分类用训练折类别先验概率。"""
    R, N = table.folds.shape
    res = EvalResult(cid="baseline", key="baseline", tier=0, family="基线", sort_key=SORT_METRIC[td.task])
    oof = np.full((R, N) if td.task == REG else (R, N, td.n_classes), np.nan)
    for r, k, tr, va in table.all_splits():
        if td.task == REG:
            p = np.full(len(va), float(np.mean(td.y[tr])))
        else:
            prior = np.bincount(td.y[tr].astype(int), minlength=td.n_classes) / len(tr)
            p = np.tile(prior, (len(va), 1))
        oof[r, va] = p
        res.fold_losses.append(fold_loss(td.task, td.y[va], p))
        res.fold_keys.append((r, k))
    res.oof = oof
    res.metrics = summarize(td.task, td.y, [oof[r] for r in range(R)], res.fold_losses,
                            table.groups, logo=table.plan.kind == "logo")
    return res


# ---------------------------------------------------------------- S6 冠军判定
@dataclass
class Decision:
    best: str                     # 损失最低者
    champion: str                 # 协议冠军（复杂度优先）
    dual: list                    # 双推荐（两个）或空
    tie_set: list
    removed_by_physics: list
    diffs: dict                   # cid → {mean_diff, se, tied}
    significance: dict
    ranking: list                 # 按损失排序的 cid
    notes: list = field(default_factory=list)

    @property
    def recommended(self) -> list:
        return self.dual if self.dual else [self.champion]


def decide(results: dict, plan, n_samples: int, tie_mult: float = 1.0,
           physics_violators: set | None = None) -> Decision:
    ok = {c: r for c, r in results.items() if r.status == "ok" and not r.manual and r.in_contest}
    if not ok:
        raise ValueError("没有可参与排名的模型")
    ranking = sorted(ok, key=lambda c: (ok[c].loss, ok[c].tier, c))
    best = ranking[0]
    bl = np.asarray(ok[best].fold_losses)
    se_best = stats.diff_se(bl, plan, n_samples) if (len(ranking) >= 2 and len(bl) >= 2) else float("nan")
    has_oof = ok[best].oof is not None
    diffs = {}
    tie = []
    # 记录已被拒绝模型的（损失, 复杂度档）：若更优且同档/更简单的模型已落选，更差模型不得借更大方差反超入围
    rejected: list[tuple[float, int]] = []
    for c in ranking:
        d = np.asarray(ok[c].fold_losses) - bl
        se = stats.diff_se(d, plan, n_samples) if c != best else 0.0
        # 上限保护：差模型自身折间剧烈波动放大差值标准误时，不得超过最优模型自身的标准误尺度
        se_eff = min(se, se_best) if (c != best and np.isfinite(se) and np.isfinite(se_best) and se_best > 0) else se
        md = float(d.mean())
        pooled_diff = float(ok[c].loss - ok[best].loss)
        eff_diff = max(md, pooled_diff) if (has_oof and ok[c].oof is not None) else md
        raw_tied = c == best or (np.isfinite(se_eff) and eff_diff <= tie_mult * se_eff)
        dominated = any(rl < ok[c].loss - 1e-12 and rt <= ok[c].tier for rl, rt in rejected)
        tied = raw_tied and not dominated
        diffs[c] = {"mean_diff": md, "pooled_diff": pooled_diff, "se": float(se), "se_eff": float(se_eff),
                    "tied": bool(tied),
                    "n_se": float(eff_diff / se_eff) if se_eff and np.isfinite(se_eff) and se_eff > 0
                    else (0.0 if c == best or abs(eff_diff) <= 1e-12 else float("inf"))}
        if tied:
            tie.append(c)
        else:
            rejected.append((ok[c].loss, ok[c].tier))
    removed = []
    if physics_violators:
        kept = [c for c in tie if c not in physics_violators]
        removed = [c for c in tie if c in physics_violators]
        tie = kept or tie            # 全部违反时不清空（R8 会判需理由放行）
    min_tier = min(ok[c].tier for c in tie)
    lowest = sorted([c for c in tie if ok[c].tier == min_tier], key=lambda c: (ok[c].loss, c))
    champion = lowest[0]
    dual = lowest[:2] if len(lowest) >= 2 else []
    sig = {}
    if len(ranking) >= 2:
        d = np.asarray(ok[ranking[1]].fold_losses) - bl
        sig = {"pair": [ranking[0], ranking[1]], **stats.significance(d, plan, n_samples)}
    return Decision(best, champion, dual, tie, removed, diffs, sig, ranking)


def leaderboard(results: dict, base: EvalResult, decision: Decision | None, labels: dict) -> pd.DataFrame:
    rows = []
    for c, r in results.items():
        row = {"cid": c, "model": r.key, "模型": labels.get(c, c), "status": r.status, "复杂度档": r.tier,
               "家族": r.family, "耗时s": r.seconds, "原因": r.reason, "人工指定": r.manual}
        row.update(r.metrics)
        if decision and c in decision.diffs:
            row.update({"与最优差": decision.diffs[c]["mean_diff"], "标准误": decision.diffs[c]["se"],
                        "并列": decision.diffs[c]["tied"]})
        rows.append(row)
    row = {"cid": "baseline", "model": "baseline", "模型": "朴素基线（训练折均值 / 先验）", "status": "ok",
           "复杂度档": 0, "家族": "基线"}
    row.update(base.metrics)
    rows.append(row)
    df = pd.DataFrame(rows)
    key = base.sort_key
    if key in df:
        df = df.sort_values(key, na_position="last").reset_index(drop=True)
    return df
