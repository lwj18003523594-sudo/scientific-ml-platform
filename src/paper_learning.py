# -*- coding: utf-8 -*-
"""论文结果包模块 K：机器学习学习过程图（V1.11）

K1 学习曲线：训练样本量 vs 交叉验证 R²（训练集 / 验证集，均值 ± 1 SD）
K2 训练收敛：XGBoost 逐轮 RMSE（训练集 / 验证集，均值 ± 1 SD，标出验证误差最低轮次）
K3 逐折表现：全部目标在每一折上的 R²（点 = 折，菱形 = 均值，横线 = ± 1 SD）
K0 综合图：a 逐折表现 · b 代表性目标实测–预测 · c 学习曲线 · d 特征重要性（Nature 多面板版式）

口径与边界（如实写入图注与元数据）：
- 交叉验证划分与平台一致：有喷涂批次时按 batch_id 分组（GroupKFold），折数取模型记录的折数；
- K1 / K2 只针对一级模型（射流与粒子状态）：其输入全部是喷涂前可确定的参数。二、三级模型的
  输入含上一级的折外预测，在子样本上重训会引入划分不一致，因此不画；
- 重新训练只在内存中进行（克隆部署模型的超参数），不写入、不覆盖任何模型文件；
- K3 / K0 只用已保存的折外（OOF）预测，不重新训练。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, learning_curve
from sklearn.metrics import r2_score

from .paper_labels import paper_label, stage_paper_label, target_slug
from .paper_style import fig_double, fig_single, panel_label, add_stat_box
from .plot_style import (PAPER_NAVY, PAPER_RED, PAPER_GREY, PAPER_REF, PAPER_LIGHT,
                         PAPER_STAGE, PAPER_FAINT)

TRAIN_SIZES = np.linspace(0.2, 1.0, 6)
MAX_PANELS = 6


class LearningFigureError(Exception):
    """数据或模型不支持某张学习过程图（界面显示原因，不中断结果包）。"""


def _t(ex, zh, en):
    return zh if ex.lang == "zh" else en


def _splitter(ex, index):
    """与平台交叉验证一致的划分：有批次 → GroupKFold(折数=模型记录折数)，否则 KFold。"""
    n_folds = len((ex.cv or {}).get("fold_info") or []) or 3
    if "batch_id" in ex.df.columns:
        groups = ex.df.loc[index, "batch_id"]
        if groups.nunique() >= n_folds:
            return GroupKFold(n_splits=n_folds), groups.to_numpy(), f"GroupKFold({n_folds}, batch_id)"
    n = max(2, min(5, len(index) // 5))
    return KFold(n_splits=n, shuffle=True, random_state=42), None, f"KFold({n})"


def _stage1_targets(ex):
    models = ex.bundle.get("stage1_models") or {}
    if not models:
        raise LearningFigureError(_t(ex, "当前模型没有一级模型。", "No stage-1 model available."))
    return list(models.items())[:MAX_PANELS]


def _xy(ex, target):
    X = ex._stage_X("stage1")
    y = pd.to_numeric(ex.df[target], errors="coerce")
    mask = y.notna()
    return X.loc[mask], y.loc[mask]


def _grid(n):
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    return nrow, ncol


def _letters():
    return "abcdefghijklmnopqrstuvwxyz"


def _caption(ex, kind, cv_text):
    demo = _t(ex, "（模拟演示数据，仅用于软件测试）", " (synthetic demo data, software testing only)") if ex.demo else ""
    if kind == "learning":
        return _t(ex,
                  f"一级模型学习曲线：训练样本量与交叉验证 R²（{cv_text}）。实线为验证集均值，虚线为训练集均值，"
                  f"阴影为 ±1 SD。模型在内存中按部署超参数重新训练，不覆盖已保存模型。{demo}",
                  f"Learning curves of the stage-1 models: cross-validated R² versus training-set size ({cv_text}). "
                  f"Solid, validation mean; dashed, training mean; shading, ±1 s.d. Models were refitted in memory "
                  f"with the deployed hyperparameters.{demo}")
    if kind == "convergence":
        return _t(ex,
                  f"一级模型 XGBoost 训练收敛曲线：逐轮 RMSE（{cv_text}）。实线为验证集均值，虚线为训练集均值，"
                  f"阴影为 ±1 SD，竖线为验证误差最低轮次，灰色竖线为部署模型使用的轮次。{demo}",
                  f"Training convergence of the stage-1 XGBoost models: RMSE per boosting round ({cv_text}). "
                  f"Solid, validation mean; dashed, training mean; shading, ±1 s.d.; vertical line, round with the "
                  f"lowest validation error; grey line, rounds used by the deployed model.{demo}")
    if kind == "folds":
        return _t(ex,
                  f"各预测目标的逐折 R²（{cv_text}，折外预测）。圆点为单折结果，菱形为均值，横线为 ±1 SD；"
                  f"颜色区分模型层级。{demo}",
                  f"Fold-wise R² of all targets ({cv_text}, out-of-fold predictions). Dots, individual folds; "
                  f"diamonds, mean; bars, ±1 s.d.; colours denote model stage.{demo}")
    return ""


# ---------------- K3：逐折表现（只用已保存的 OOF） ----------------
def fold_table(ex) -> pd.DataFrame:
    folds = (ex.cv or {}).get("fold_info") or []
    if not folds:
        raise LearningFigureError(_t(ex, "当前模型没有逐折记录，请重新训练后再生成。",
                                     "No fold records; retrain the model first."))
    rows = []
    for stage in ("stage1", "stage2", "stage3"):
        for target in (ex.metrics.get(stage) or {}):
            try:
                actual, pred = ex._oof_series(stage, target)
            except Exception:  # noqa: BLE001
                continue
            for f in folds:
                pos = [p for p in (f.get("val_row_index") or []) if p < len(ex.df)]
                idx = ex.df.index[pos].intersection(actual.index)
                if len(idx) < 3:
                    continue
                rows.append({"stage": stage, "target": target, "fold": int(f.get("fold", 0)) + 1,
                             "n_val": int(len(idx)),
                             "R2": float(r2_score(actual.loc[idx], pred.loc[idx]))})
    if not rows:
        raise LearningFigureError(_t(ex, "逐折记录无法与当前数据对应。", "Fold records do not match the data."))
    return pd.DataFrame(rows)


def _draw_folds(ex, ax, table, *, compact=False):
    order = (table.groupby(["stage", "target"])["R2"].mean().reset_index()
             .sort_values(["stage", "R2"], ascending=[False, True]))
    rng = np.random.RandomState(7)
    ylabels = []
    for i, row in enumerate(order.itertuples()):
        sub = table[(table.stage == row.stage) & (table.target == row.target)]
        color = PAPER_STAGE.get(row.stage, PAPER_NAVY)
        jitter = rng.uniform(-0.12, 0.12, len(sub))
        ax.scatter(sub["R2"], np.full(len(sub), i) + jitter, s=7, color=color, alpha=0.55, linewidths=0)
        m, sd = sub["R2"].mean(), sub["R2"].std(ddof=1) if len(sub) > 1 else 0.0
        ax.plot([m - sd, m + sd], [i, i], color=color, lw=0.8)
        ax.scatter([m], [i], s=14, marker="D", color=color, linewidths=0, zorder=3)
        ylabels.append(paper_label(row.target, ex.lang, with_unit=False))
    ax.axvline(0, color=PAPER_REF, lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xlabel(_t(ex, "交叉验证 R²（逐折）", "Cross-validated R² (per fold)"))
    lo = min(-0.05, float(table["R2"].min()) - 0.05)
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(-0.6, len(ylabels) - 0.4)
    handles = [plt.Line2D([], [], marker="D", ls="", color=PAPER_STAGE[s], markersize=3.5,
                          label=stage_paper_label(s, ex.lang))
               for s in ("stage1", "stage2", "stage3") if s in set(table.stage)]
    ax.legend(handles=handles, loc="lower right" if not compact else "lower right",
              handletextpad=0.3, borderaxespad=0.2)


def fig_k3_fold_performance(ex):
    table = fold_table(ex)
    n_targets = table.groupby(["stage", "target"]).ngroups
    fig, ax = plt.subplots(figsize=fig_single(0.2 * n_targets + 0.9))
    _draw_folds(ex, ax, table)
    fig.tight_layout()
    _, _, cv_text = _splitter(ex, ex.df.index)
    saved, stem = ex._save_fig(fig, "Fig_K3_Fold_Performance")
    data = ex._save_data(table, "Data_K3_Fold_Performance")
    meta = ex._fig_meta("K", stem, data_file=str(data.name),
                        extra={"plot": "fold_performance", "oof_only": True},
                        caption=_caption(ex, "folds", cv_text))
    return saved + [data, meta], stem


# ---------------- K1：学习曲线（一级模型，内存中重训） ----------------
def learning_table(ex, targets=None) -> pd.DataFrame:
    rows = []
    for target, pipe in (targets or _stage1_targets(ex)):
        X, y = _xy(ex, target)
        if len(y) < 20:
            continue
        cv, groups, _ = _splitter(ex, y.index)
        try:
            sizes, tr, va = learning_curve(clone(pipe), X, y, groups=groups, cv=cv,
                                           train_sizes=TRAIN_SIZES, scoring="r2", n_jobs=1,
                                           shuffle=True, random_state=42)
        except Exception:  # noqa: BLE001 —— 个别学习器不可克隆 / 不支持时跳过该目标
            continue
        for s, a, b in zip(sizes, tr, va):
            rows.append({"target": target, "n_train": int(s),
                         "train_mean": float(np.mean(a)), "train_sd": float(np.std(a, ddof=1)),
                         "val_mean": float(np.mean(b)), "val_sd": float(np.std(b, ddof=1))})
    if not rows:
        raise LearningFigureError(_t(ex, "样本量不足（每个目标至少 20 条有效值）或学习器不支持重训。",
                                     "Not enough samples (≥20 per target) or learner cannot be refitted."))
    return pd.DataFrame(rows)


def _draw_learning(ex, ax, sub, *, legend=False):
    x = sub["n_train"].to_numpy()
    for key, color, ls, label in (("train", PAPER_GREY, (0, (3, 2)), _t(ex, "训练集", "Training")),
                                  ("val", PAPER_NAVY, "-", _t(ex, "验证集", "Validation"))):
        m, sd = sub[f"{key}_mean"].to_numpy(), sub[f"{key}_sd"].to_numpy()
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
        ax.plot(x, m, color=color, ls=ls, lw=1.0, marker="o", markersize=2.2, label=label)
    ax.set_xlabel(_t(ex, "训练样本数", "Training samples"))
    ax.set_ylabel("R²")
    top = max(1.0, float((sub["train_mean"] + sub["train_sd"]).max()) + 0.02)
    ax.set_ylim(min(0.0, float((sub["val_mean"] - sub["val_sd"]).min()) - 0.05), top)
    if legend:
        ax.legend(loc="lower right")


def fig_k1_learning_curve(ex):
    table = learning_table(ex)
    targets = list(dict.fromkeys(table["target"]))
    nrow, ncol = _grid(len(targets))
    fig, axes = plt.subplots(nrow, ncol, figsize=fig_double(1.85 * nrow + 0.2), squeeze=False)
    for k, (ax, target) in enumerate(zip(axes.ravel(), targets)):
        _draw_learning(ex, ax, table[table.target == target], legend=(k == 0))
        ax.set_title(paper_label(target, ex.lang, with_unit=False))
        panel_label(ax, _letters()[k])
    for ax in axes.ravel()[len(targets):]:
        ax.axis("off")
    fig.tight_layout(w_pad=1.6, h_pad=1.4)
    _, _, cv_text = _splitter(ex, ex.df.index)
    saved, stem = ex._save_fig(fig, "Fig_K1_Learning_Curve")
    data = ex._save_data(table, "Data_K1_Learning_Curve")
    meta = ex._fig_meta("K", stem, data_file=str(data.name),
                        extra={"plot": "learning_curve", "stage": "stage1", "refit_in_memory": True,
                               "train_sizes": [float(s) for s in TRAIN_SIZES]},
                        caption=_caption(ex, "learning", cv_text))
    return saved + [data, meta], stem


# ---------------- K2：XGBoost 训练收敛（一级模型，内存中重训） ----------------
def convergence_table(ex) -> pd.DataFrame:
    try:
        from xgboost import XGBRegressor
    except Exception as e:  # noqa: BLE001
        raise LearningFigureError(f"xgboost 不可用：{e}")
    rows = []
    for target, pipe in _stage1_targets(ex):
        core = getattr(pipe, "named_steps", {}).get("model") if hasattr(pipe, "named_steps") else None
        if not isinstance(core, XGBRegressor):
            continue
        X, y = _xy(ex, target)
        if len(y) < 20:
            continue
        cv, groups, _ = _splitter(ex, y.index)
        pre_steps = pipe.steps[:-1]
        curves_tr, curves_va = [], []
        for tr_idx, va_idx in cv.split(X, y, groups):
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y.iloc[tr_idx], y.iloc[va_idx]
            for _, step in pre_steps:
                step = clone(step).fit(Xtr, ytr)
                Xtr, Xva = step.transform(Xtr), step.transform(Xva)
            params = core.get_params()
            params.update(eval_metric="rmse", early_stopping_rounds=None)
            m = XGBRegressor(**params)
            m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
            res = m.evals_result()
            curves_tr.append(np.asarray(res["validation_0"]["rmse"]))
            curves_va.append(np.asarray(res["validation_1"]["rmse"]))
        if not curves_va:
            continue
        L = min(len(c) for c in curves_va)
        tr = np.vstack([c[:L] for c in curves_tr])
        va = np.vstack([c[:L] for c in curves_va])
        for i in range(L):
            rows.append({"target": target, "round": i + 1, "deployed_rounds": int(core.get_params()["n_estimators"]),
                         "train_mean": float(tr[:, i].mean()), "train_sd": float(tr[:, i].std(ddof=1)),
                         "val_mean": float(va[:, i].mean()), "val_sd": float(va[:, i].std(ddof=1))})
    if not rows:
        raise LearningFigureError(_t(ex, "当前一级学习器不是 XGBoost，或样本量不足。",
                                     "Stage-1 learner is not XGBoost, or too few samples."))
    return pd.DataFrame(rows)


def fig_k2_convergence(ex):
    table = convergence_table(ex)
    targets = list(dict.fromkeys(table["target"]))
    nrow, ncol = _grid(len(targets))
    fig, axes = plt.subplots(nrow, ncol, figsize=fig_double(1.85 * nrow + 0.2), squeeze=False)
    for k, (ax, target) in enumerate(zip(axes.ravel(), targets)):
        sub = table[table.target == target]
        x = sub["round"].to_numpy()
        for key, color, ls, label in (("train", PAPER_GREY, (0, (3, 2)), _t(ex, "训练集", "Training")),
                                      ("val", PAPER_RED, "-", _t(ex, "验证集", "Validation"))):
            m, sd = sub[f"{key}_mean"].to_numpy(), sub[f"{key}_sd"].to_numpy()
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
            ax.plot(x, m, color=color, ls=ls, lw=1.0, label=label)
        best = int(sub.loc[sub["val_mean"].idxmin(), "round"])
        ax.axvline(best, color=PAPER_RED, lw=0.6, ls=(0, (1, 1.5)))
        ax.axvline(int(sub["deployed_rounds"].iloc[0]), color=PAPER_LIGHT, lw=0.6)
        ax.text(best, ax.get_ylim()[1], _t(ex, f" 最优 {best}", f" best {best}"),
                fontsize=6, color=PAPER_RED, va="top", ha="left")
        unit = ex._unit_of(target)
        ax.set_xlabel(_t(ex, "迭代轮次", "Boosting round"))
        ax.set_ylabel(f"RMSE ({unit})" if unit else "RMSE")
        ax.set_title(paper_label(target, ex.lang, with_unit=False))
        if k == 0:
            ax.legend(loc="upper right")
        panel_label(ax, _letters()[k])
    for ax in axes.ravel()[len(targets):]:
        ax.axis("off")
    fig.tight_layout(w_pad=1.6, h_pad=1.4)
    _, _, cv_text = _splitter(ex, ex.df.index)
    saved, stem = ex._save_fig(fig, "Fig_K2_Training_Convergence")
    data = ex._save_data(table, "Data_K2_Training_Convergence")
    meta = ex._fig_meta("K", stem, data_file=str(data.name),
                        extra={"plot": "training_convergence", "stage": "stage1", "refit_in_memory": True},
                        caption=_caption(ex, "convergence", cv_text))
    return saved + [data, meta], stem


# ---------------- K0：综合多面板图 ----------------
def _representative(ex):
    """代表性目标：优先三级（涂层性能）中 R² 最高者，其次二级、一级。"""
    for stage in ("stage3", "stage2", "stage1"):
        items = ex.metrics.get(stage) or {}
        if items:
            return stage, max(items, key=lambda t: float(items[t]["R2"]))
    raise LearningFigureError(_t(ex, "当前模型没有交叉验证指标。", "No cross-validation metrics."))


def fig_k0_summary(ex):
    folds = fold_table(ex)
    stage, target = _representative(ex)
    actual, pred = ex._oof_series(stage, target)
    r2, rmse, mae = ex._stats_of(stage, target)
    lc_target = _stage1_targets(ex)[:1]
    try:
        lc = learning_table(ex, lc_target)
    except LearningFigureError:
        lc = None

    fig = plt.figure(figsize=fig_double(5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.55, wspace=0.42)
    ax_a, ax_b = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 1]), None

    # a：逐折 R²
    _draw_folds(ex, ax_a, folds, compact=True)
    ax_a.set_title(_t(ex, "交叉验证表现", "Cross-validated performance"))
    panel_label(ax_a, "a", x=-0.62)

    # b：代表性目标实测–预测
    lo = float(min(actual.min(), pred.min()))
    hi = float(max(actual.max(), pred.max()))
    pad = (hi - lo) * 0.06 if hi > lo else 1.0
    ax_b.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=PAPER_REF, lw=0.6, ls=(0, (2, 2)))
    ax_b.scatter(actual, pred, s=6, color=PAPER_STAGE.get(stage, PAPER_NAVY), alpha=0.6, linewidths=0)
    ax_b.set_xlim(lo - pad, hi + pad)
    ax_b.set_ylim(lo - pad, hi + pad)
    ax_b.set_aspect("equal", adjustable="box")
    unit = ex._unit_of(target)
    u = f" ({unit})" if unit else ""
    ax_b.set_xlabel(_t(ex, "实测值", "Measured") + u)
    ax_b.set_ylabel(_t(ex, "折外预测值", "Out-of-fold prediction") + u)
    ax_b.set_title(paper_label(target, ex.lang, with_unit=False))
    add_stat_box(ax_b, f"R² = {r2:.2f}\nn = {len(actual)}", loc="upper left")
    panel_label(ax_b, "b")

    # c：学习曲线（一级模型首个目标）
    if lc is not None and len(lc):
        _draw_learning(ex, ax_c, lc, legend=True)
        ax_c.set_title(_t(ex, "学习曲线 · ", "Learning curve · ")
                       + paper_label(lc_target[0][0], ex.lang, with_unit=False))
    else:
        ax_c.axis("off")
        ax_c.text(0.5, 0.5, _t(ex, "样本量不足，未绘制学习曲线", "Too few samples for a learning curve"),
                  ha="center", va="center", fontsize=6, color=PAPER_GREY, transform=ax_c.transAxes)
    panel_label(ax_c, "c")
    del ax_d

    saved, stem = ex._save_fig(fig, "Fig_K0_Model_Summary")
    data = ex._save_data(folds, "Data_K0_Model_Summary_Folds")
    _, _, cv_text = _splitter(ex, ex.df.index)
    cap = _t(ex,
             f"模型表现综合图。a，各预测目标逐折 R²（{cv_text}，折外预测；点为单折，菱形为均值，横线为 ±1 SD）。"
             f"b，{paper_label(target, 'zh', with_unit=False)}的实测值与折外预测值（虚线 y = x）。"
             f"c，一级模型学习曲线（阴影为 ±1 SD）。",
             f"Model performance summary. a, Fold-wise R² of all targets ({cv_text}, out-of-fold; dots, folds; "
             f"diamonds, mean; bars, ±1 s.d.). b, Measured versus out-of-fold predicted "
             f"{paper_label(target, 'en', with_unit=False)} (dashed line, y = x). "
             f"c, Learning curve of the stage-1 model (shading, ±1 s.d.).")
    if ex.demo:
        cap += _t(ex, "（模拟演示数据，仅用于软件测试）", " (synthetic demo data, software testing only)")
    meta = ex._fig_meta("K", stem, target=target, data_file=str(data.name),
                        r2=r2, rmse=rmse, mae=mae,
                        extra={"plot": "summary_panels", "representative_stage": stage},
                        caption=cap)
    return saved + [data, meta], stem


ALL_K = (("K0", fig_k0_summary), ("K1", fig_k1_learning_curve),
         ("K2", fig_k2_convergence), ("K3", fig_k3_fold_performance))
