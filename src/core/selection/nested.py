# -*- coding: utf-8 -*-
"""嵌套交叉验证、并列集成与换种稳定性（规范第 5.4–5.6 节）。

- 外层沿用本次运行的划分（重复 K 折只用第一次重复）；内层在外层训练集上重跑 S5–S6
  （同一规则：分级表、并列判定、复杂度优先）。输出整套选模流程的无偏估计与
  选择乐观度 = 锦标赛冠军分数 − 嵌套分数。
- 嵌套外层同时用于 R4：用外层训练集构造 CV+，统计外层验证样品落入区间的比例。
- 并列集成：并列集中 ≥ 2 个家族时，取损失最低的至多 3 个等权平均；只有在嵌套中
  集成损失比单冠军低至少一倍校正标准误时才采用。
"""
from __future__ import annotations

import copy
import gc

import numpy as np

from .. import models as M
from ..metrics import CLF, REG, fold_loss
from ..split import SplitPlan, SplitTable, make_split_table, plan_split
from ..uncertainty import build_cvplus
from . import stats
from .tournament import Candidate, _fit_predict, _tune_params, decide, evaluate


def _ensemble_members(decision, results, max_members=3, min_families=2):
    """跨家族优先去重：先从并列集按名次挑出每个家族的最优代表，再按名次补齐上限，避免同族模型占满名额。"""
    tie = [c for c in decision.ranking if c in decision.tie_set]
    fams = {results[c].family for c in tie}
    if len(fams) < min_families:
        return []
    picked, seen_fam = [], set()
    for c in tie:
        fam = results[c].family
        if fam not in seen_fam:
            picked.append(c)
            seen_fam.add(fam)
            if len(picked) >= max_members:
                return picked
    for c in tie:
        if c not in picked:
            picked.append(c)
            if len(picked) >= max_members:
                break
    return picked


def _inner_table(td_sub, policy, seed_fn, tag, outer_kind: str | None = None):
    plan = plan_split(td_sub.groups, policy, td_sub.task, lambda *a: seed_fn("inner", tag, *a))
    if plan.kind == "blocked":
        return None
    n_folds = int(policy["sample_tiers"]["n_folds"])
    # 当外层为 K 折分组（非极小样本 LOGO）且内层批次数足够做 K 折时，内层保持 K 折（1 次重复），
    # 避免 G=24 → 内层 G=19 ≤ 20 时退化为 5×19=95 折 LOGO 导致数小时算力爆炸
    if outer_kind and outer_kind != "logo" and plan.kind == "logo" and plan.n_groups >= n_folds:
        kind = "stratified_group" if td_sub.task == CLF else "group_kfold"
        plan = SplitPlan(plan.tier, kind, plan.n_groups, plan.n_samples, n_folds, 1,
                         seeds=[seed_fn("inner", tag, "split", 0)])
    elif plan.kind != "logo":
        plan = copy.copy(plan)
        plan.n_repeats = 1
        plan.seeds = plan.seeds[:1]
    return make_split_table(td_sub.groups, plan, td_sub.y)


def fold_tournament(candidates, sub, itab, policy, seed, tie_mult, tune, timeout_s, check_stop=None):
    """Selection, ranking and optional hyperparameter search see only a training partition."""
    lookup = {c.cid:c for c in candidates if not c.tune}
    res = {}
    for key,c in lookup.items():
        if check_stop:
            check_stop()
        res[key] = evaluate(c, sub, itab, seed, timeout_s=timeout_s)
    if res and not any(a.status == "ok" and not a.manual for a in res.values()):
        for result in res.values():
            if result.status == "ok":
                result.manual = False
    decision = decide(res, itab.plan, sub.n, tie_mult)
    if tune:
        sel = policy["selection"]
        for cid in decision.ranking[:int(sel["tune_top_k"])]:
            c = lookup[cid]
            if not c.spec.search_space:
                continue
            if check_stop:
                check_stop()
            tc = copy.copy(c)
            tc.tune = True
            lookup[tc.cid] = tc
            res[tc.cid] = evaluate(tc,sub,itab,seed,timeout_s=timeout_s,
                tune_cfg={"inner_folds":int(sel["tune_inner_folds"]), "max_configs":int(sel["tune_max_configs"])})
        decision = decide(res, itab.plan, sub.n, tie_mult)
    return lookup, res, decision


def outer_prediction(c,view,tr,va,policy,seed):
    params = c.params
    if c.tune:
        sel = policy["selection"]
        params = _tune_params(c,view,tr,seed,0,0,int(sel["tune_inner_folds"]),int(sel["tune_max_configs"]))
        if params is None:
            raise ValueError("外层训练样本不足或调参失败，不能评估调参模型。")
    return _fit_predict(c,view,tr,va,seed("fit",c.cid),params=params)[0]


def nested_cv(cands: list, td, table: SplitTable, policy, seed_fn, *, alpha=0.10,
              tie_mult=1.0, ens_cfg=None, progress=None, timeout_s: float = 1e9,
              load_fold_cb=None, save_fold_cb=None, check_stop=None, prepare_fold=None, tune=False) -> dict:
    outer = table.splits(0)
    n_outer = len(outer)
    N = td.n
    task = td.task
    oof_champ = np.full(N if task == REG else (N, td.n_classes), np.nan)
    oof_ens = np.full_like(oof_champ, np.nan)
    lo = np.full(N, np.nan)
    hi = np.full(N, np.nan)
    chosen, ens_used, champ_losses, ens_losses = [], [], [], []
    audit = []
    for k, (tr, va) in enumerate(outer):
        if check_stop:
            check_stop()
        if progress:
            progress(k, n_outer)
        saved = load_fold_cb(k) if load_fold_cb else None
        if saved is not None:
            if not saved.get("skipped"):
                audit.append(saved.get("audit", {}))
                chosen.append(saved["champ"])
                oof_champ[va] = np.asarray(saved["p_champ"], float)
                oof_ens[va] = np.asarray(saved["p_ens"], float)
                champ_losses.append(float(saved["champ_loss"]))
                ens_losses.append(float(saved["ens_loss"]))
                if saved.get("members"):
                    ens_used.append(saved["members"])
                if task == REG and saved.get("lo") is not None:
                    lo[va] = np.asarray(saved["lo"], float)
                    hi[va] = np.asarray(saved["hi"], float)
            continue
        sub = td.subset(tr)
        itab = _inner_table(sub, policy, seed_fn, k, outer_kind=table.plan.kind)
        if itab is None:
            if save_fold_cb:
                save_fold_cb(k, {"skipped": True})
            continue
        view, options = prepare_fold(td,tr,itab) if prepare_fold else (td,cands)
        sub = view.subset(tr)
        def fold_seed(*a):
            return seed_fn("nested", k, *a)
        try:
            if not options:
                raise ValueError("训练折无候选模型")
            cmap,res,dec = fold_tournament(options, sub, itab, policy, fold_seed, tie_mult,
                                             tune, timeout_s, check_stop)
            champ = dec.champion
            p = outer_prediction(cmap[champ],view,tr,va,policy,fold_seed)
        except ValueError:
            if save_fold_cb:
                save_fold_cb(k, {"skipped": True})
            continue
        record = {"fold":k, "n_train":len(tr), "n_test":len(va), "inputs":view.num+view.cat,
                  "reselected":True, "searched":[cid for cid,c in cmap.items() if c.tune],
                  "selected":champ, "shared_groups":len(set(td.groups[tr]) & set(td.groups[va]))}
        audit.append(record)
        chosen.append(champ)
        oof_champ[va] = p
        closs = fold_loss(task, td.y[va], p)
        champ_losses.append(closs)
        members = _ensemble_members(dec, res, **(ens_cfg or {}))
        if members:
            ps = [p if m == champ else outer_prediction(cmap[m], view, tr, va, policy, fold_seed)
                  for m in members]
            pe = np.mean(ps, axis=0)
            ens_used.append(members)
        else:
            pe = p
        oof_ens[va] = pe
        eloss = fold_loss(task, td.y[va], pe)
        ens_losses.append(eloss)
        l_va = h_va = None
        # R4：外层训练集上构造 CV+（内层第一次重复的各折模型），统计外层验证样品覆盖
        if task == REG:
            ires = res[champ]
            fold_models, fold_of, std_fns = [], np.empty(len(tr), dtype=int), []
            for j, (itr, iva) in enumerate(itab.splits(0)):
                est, _ = M.build(cmap[champ].spec, task, view.num, view.cat, seed_fn("nested", k, "model", champ, 0, j),
                                 params=(ires.fold_params[j] if cmap[champ].tune else cmap[champ].params), monotone=cmap[champ].monotone,
                                 log_target=cmap[champ].log_target)
                M.fit(est, sub.X.iloc[itr], sub.y[itr],
                      None if sub.sample_weight is None else sub.sample_weight[itr], cmap[champ].spec,
                      sigma=None if sub.sigma is None else sub.sigma[itr])
                fold_models.append(est)
                fold_of[iva] = j
                if ires.std is not None:
                    std_fns.append(lambda X, _e=est, _s=cmap[champ].spec: M.predict_std(_s, _e, X))
            cvp = build_cvplus(fold_models, fold_of, sub.y, ires.oof[0], alpha,
                               ires.std[0] if ires.std is not None else None,
                               std_fns if ires.std is not None else None)
            l_va, h_va, _ = cvp.interval(view.X.iloc[va])
            lo[va], hi[va] = l_va, h_va
            del fold_models, std_fns, cvp
        elif task == CLF:
            # 归纳保形预测集（Inductive/Split Conformal Classification）：由内层折外真实类概率分位数检验外层覆盖率
            ires = res[champ]
            p_in = np.asarray(ires.oof[0], float)
            y_in = np.asarray(sub.y, int)
            valid_in = (y_in >= 0) & (y_in < p_in.shape[1]) & np.isfinite(p_in).all(axis=1)
            if valid_in.sum() >= 3:
                scores_in = 1.0 - p_in[valid_in, y_in[valid_in]]
                n_in = int(valid_in.sum())
                q_lv = min(1.0, np.ceil((n_in + 1) * (1.0 - alpha)) / n_in)
                q_hat = float(np.quantile(scores_in, q_lv))
                p_out_va = np.asarray(p, float)
                y_va = np.asarray(td.y[va], int)
                scores_va = 1.0 - p_out_va[np.arange(len(y_va)), y_va]
                set_sz = np.sum((1.0 - p_out_va) <= q_hat + 1e-12, axis=1).astype(float)
                # 复用 lo/hi 存储保形集命中标记（lo <= 0 <= hi 代表命中）与预测集大小
                lo[va] = np.where(scores_va <= q_hat + 1e-12, 0.0, 1.0)
                hi[va] = set_sz
                l_va, h_va = lo[va], hi[va]
        if save_fold_cb:
            save_fold_cb(k, {"skipped": False, "audit":record, "champ": champ, "members": members,
                             "p_champ": np.asarray(p, float).tolist(),
                             "p_ens": np.asarray(pe, float).tolist(),
                             "champ_loss": float(closs), "ens_loss": float(eloss),
                             "lo": None if l_va is None else np.asarray(l_va, float).tolist(),
                             "hi": None if h_va is None else np.asarray(h_va, float).tolist()})
        del res
        gc.collect()
    ok = ~np.isnan(oof_champ) if task == REG else ~np.isnan(oof_champ).any(axis=1)
    if not ok.all() or not np.isfinite(oof_champ).all():
        return {"done": False,"complete":False,"n_valid":int(ok.sum()),"n":int(N),"fold_audit":audit,
                "reason":"外层存在缺失预测，暂停发布汇总分数。"}
    from ..metrics import clf_metrics, reg_metrics
    f = reg_metrics if task == REG else clf_metrics
    out = {"done": True, "complete":True,"n":int(N),"fold_audit":audit, "metrics": f(td.y[ok], oof_champ[ok]), "chosen": chosen,
           "chosen_summary": {c: chosen.count(c) for c in sorted(set(chosen))},
           "fold_losses": champ_losses, "oof": oof_champ}
    d = np.asarray(ens_losses) - np.asarray(champ_losses)
    p1 = copy.copy(table.plan)
    p1.n_repeats = 1                     # 嵌套外层只用第一次重复
    se = stats.diff_se(d, p1, N) if len(d) >= 2 else float("nan")
    out["ensemble"] = {"used_in_folds": len(ens_used), "mean_diff": float(d.mean()) if len(d) else 0.0,
                       "se": se, "metrics": f(td.y[ok], oof_ens[ok]) if len(ens_used) else None,
                       "adopt": bool(len(ens_used) and np.isfinite(se) and se > 0 and -d.mean() >= se)}
    if task == REG:
        m = ok & np.isfinite(lo) & np.isfinite(hi) & (lo<=hi)
        from ..uncertainty import coverage
        out["coverage"] = coverage(lo[m], hi[m], td.y[m]) if m.all() else None
        out["interval_n_valid"] = int(m.sum())
        if m.all():
            hits = (lo <= td.y) & (td.y <= hi)
            group_h = [hits[td.groups==g] for g in np.unique(td.groups)]
            out["group_coverage"] = {"n_groups":len(group_h),
                "mean_group_coverage":float(np.mean([h.mean() for h in group_h])),
                "all_samples_covered":int(sum(h.all() for h in group_h))}
    elif task == CLF:
        valid_c = np.isfinite(lo) & np.isfinite(hi)
        if valid_c.all() and len(lo) > 0:
            hits = lo <= 0.5
            out["coverage"] = {
                "coverage": float(np.mean(hits)),
                "hits": int(np.sum(hits)),
                "n": int(len(hits)),
                "mean_width": float(np.mean(hi)),
                "median_width": float(np.median(hi)),
            }
            group_h = [hits[td.groups == g] for g in np.unique(td.groups)]
            out["group_coverage"] = {
                "n_groups": len(group_h),
                "mean_group_coverage": float(np.mean([h.mean() for h in group_h])),
                "all_samples_covered": int(sum(h.all() for h in group_h)),
            }

    return out


def stability(cands: list, td, policy, seed_fn, master_seed: int, n_seeds: int, tie_mult=1.0,
              *, progress=None, timeout_s: float = 1e9, check_stop=None) -> dict:
    """另取 n 个主种子，只对给定候选重跑 S5–S6，统计冠军出现频率与主指标变异系数。"""
    from ..seeds import derive
    champs, scores = [], []
    logo = False
    for s in range(n_seeds):
        if check_stop:
            check_stop()
        if progress:
            progress(s, n_seeds)
        ms = derive(master_seed, "stability", s)
        sf = lambda *a, _ms=ms: derive(_ms, *a)  # noqa: E731
        plan = plan_split(td.groups, policy, td.task, sf)
        if plan.kind == "blocked":
            return {"done": False}
        logo = plan.kind == "logo"
        # 每个换种试验本身已是独立随机划分；非 LOGO 且多种子时每个种子跑 1 次重复（5 种子 = 25 折），
        # 避免 5 种子 × 5 重复 = 125 折在基础模型上耗时近 20 分钟
        if not logo and n_seeds >= 2 and plan.n_repeats > 1:
            plan = copy.copy(plan)
            plan.n_repeats = 1
            plan.seeds = plan.seeds[:1]
        tab = make_split_table(td.groups, plan, td.y)
        res = {c.cid: evaluate(c, td, tab, sf, timeout_s=timeout_s) for c in cands}
        try:
            dec = decide(res, plan, td.n, tie_mult)
        except ValueError:
            continue
        champs.append(dec.champion)
        scores.append(res[dec.champion].loss)
        del res
        gc.collect()
    if not champs:
        return {"done": False}
    counts = {c: champs.count(c) for c in sorted(set(champs))}
    sc = np.asarray(scores, float)
    return {"done": True, "champions": champs, "counts": counts, "scores": scores,
            "cv": float(sc.std(ddof=1) / sc.mean()) if len(sc) > 1 and sc.mean() else 0.0,
            "logo_note": "LOGO 的划分不随种子变化，此处只检验模型自身的随机性。" if logo else ""}
