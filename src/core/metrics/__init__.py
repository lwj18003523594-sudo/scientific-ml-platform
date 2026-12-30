# -*- coding: utf-8 -*-
"""指标（规范第 4.3 节）。实现与 scikit-learn 独立计算逐位一致（A1）。

- 回归：排序指标 RMSE；同时报告 R²、MAE。重复 K 折：主结果 = 各次重复「合并折外预测」指标的均值，
  稳定性 = 逐折指标的标准差。LOGO：R² 在合并折外预测上计算，稳定性报逐批次绝对误差的中位数与四分位距。
- 分类：排序指标 Brier；展示主指标平衡准确率；另报宏平均 F1、ROC AUC（OvR 宏平均）、对数损失。
- 朴素基线在折内计算：回归用训练折均值，分类用训练折类别先验。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, f1_score, log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

REG, CLF = "regression", "classification"


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"RMSE": float(mean_squared_error(y, p) ** 0.5), "R2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
            "MAE": float(mean_absolute_error(y, p))}


def brier(y_codes, proba) -> float:
    y = np.asarray(y_codes, int)
    P = np.asarray(proba, float)
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def clf_metrics(y_codes, proba) -> dict:
    y = np.asarray(y_codes, int)
    P = np.asarray(proba, float)
    pred = P.argmax(1)
    k = P.shape[1]
    out = {"Brier": brier(y, P), "Balanced_Accuracy": float(balanced_accuracy_score(y, pred)),
           "F1_macro": float(f1_score(y, pred, average="macro")),
           "LogLoss": float(log_loss(y, np.clip(P, 1e-15, 1), labels=list(range(k))))}
    try:
        out["ROC_AUC"] = float(roc_auc_score(y, P[:, 1]) if k == 2 else
                               roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(k))))
    except ValueError:
        out["ROC_AUC"] = float("nan")
    return out


SORT_METRIC = {REG: "RMSE", CLF: "Brier"}
SHOW_METRIC = {REG: "R2", CLF: "Balanced_Accuracy"}


def fold_loss(task, y, pred_or_proba) -> float:
    if task == REG:
        return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(pred_or_proba, float)) ** 2)))
    return brier(y, pred_or_proba)


def summarize(task, y, oof_by_repeat: list, fold_losses: list, groups=None, logo=False) -> dict:
    """oof_by_repeat：每次重复的合并折外预测（回归 1 维、分类概率 2 维）。"""
    f = reg_metrics if task == REG else clf_metrics
    per_rep = [f(y, o) for o in oof_by_repeat]
    keys = per_rep[0].keys()
    out = {k: float(np.nanmean([m[k] for m in per_rep])) for k in keys}
    if logo and task == REG and groups is not None:
        err = np.abs(np.asarray(y, float) - np.asarray(oof_by_repeat[0], float))
        g = np.asarray(groups).astype(str)
        per_batch = np.array([err[g == u].mean() for u in sorted(set(g.tolist()))])
        out["stability_median_abs_err"] = float(np.median(per_batch))
        q75, q25 = np.percentile(per_batch, [75, 25])
        out["stability_iqr_abs_err"] = float(q75 - q25)
    else:
        out[f"{SORT_METRIC[task]}_fold_sd"] = float(np.std(fold_losses, ddof=1)) if len(fold_losses) > 1 else float("nan")
    return out
