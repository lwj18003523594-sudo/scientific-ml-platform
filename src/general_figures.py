# -*- coding: utf-8 -*-
"""V2.0 通用工作区论文图（与 A–K 模块同一套 Nature 规范：src/paper_style.py）

每个目标输出：模型排行（折外主指标 ± 逐折标准差）、实测–预测（回归）或混淆矩阵（分类）、
折外置换重要性；另有一张多面板综合图。PNG 600 dpi + 可编辑 SVG，配套 CSV 数据。
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from .paper_style import (SEQUENTIAL, add_stat_box, apply_paper_style, fig_double, fig_single,
                          panel_label, save_figure)
from .plot_style import PAPER_GREY, PAPER_LIGHT, PAPER_NAVY, PAPER_RED, PAPER_REF, PAPER_TEAL
from .general_ml import CLF, METRIC_ZH, PRIMARY_METRIC, REG


def _slug(s) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(s)).strip("_")[:40] or "target"


def _t(lang, zh, en):
    return en if lang == "en" else zh


def _draw_board(ax, info, lang):
    pm = PRIMARY_METRIC[info["task"]]
    lb = info["leaderboard"]
    lb = lb[lb["status"] == "ok"].sort_values(pm)
    y = np.arange(len(lb))
    err = lb.get(f"{pm}_std", pd.Series(np.nan, index=lb.index)).fillna(0).to_numpy()
    colors = [PAPER_RED if m == info["best"] else PAPER_NAVY for m in lb["model"]]
    ax.barh(y, lb[pm], xerr=err, color=colors, height=0.62,
            error_kw=dict(lw=0.6, capsize=1.5, ecolor=PAPER_GREY))
    ax.set_yticks(y, lb["模型"] if lang != "en" else lb["model"].str.upper())
    ax.set_xlabel(_t(lang, f"折外 {METRIC_ZH[pm]}", f"Out-of-fold {METRIC_ZH[pm] if pm == 'R2' else pm.replace('_', ' ')}"))
    lo = min(0.0, float(np.nanmin(lb[pm] - err)))
    ax.set_xlim(lo, max(1.0, float(np.nanmax(lb[pm] + err))) if pm != "R2" else max(0.05, float(np.nanmax(lb[pm] + err)) * 1.08))
    ax.axvline(0, color=PAPER_REF, lw=0.5, ls=":")


def _draw_parity(ax, info, lang, unit="", square=True):
    o = info["oof"]
    ax.scatter(o["actual"], o["oof"], s=10, color=PAPER_NAVY, alpha=0.7, linewidths=0)
    lo = float(np.nanmin([o["actual"].min(), o["oof"].min()]))
    hi = float(np.nanmax([o["actual"].max(), o["oof"].max()]))
    pad = (hi - lo) * 0.05
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=0.6, color=PAPER_REF)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    if square:
        ax.set_aspect("equal", adjustable="box")
    m = info["metrics"]
    add_stat_box(ax, f"R² = {m['R2']:.3f}\nRMSE = {m['RMSE']:.3g}\nn = {info['n']}")
    ax.set_xlabel(_t(lang, "实测值", "Measured"))
    ax.set_ylabel(_t(lang, "折外预测值", "Out-of-fold prediction"))


def _draw_confusion(ax, info, lang):
    o = info["oof"]
    k = len(info["classes"])
    cm = confusion_matrix(o["actual"].astype(int), o["oof"].astype(int), labels=list(range(k)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=6,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(k), info["classes"], rotation=30 if k > 3 else 0, ha="right" if k > 3 else "center")
    ax.set_yticks(range(k), info["classes"])
    ax.set_xlabel(_t(lang, "预测类别", "Predicted class"))
    ax.set_ylabel(_t(lang, "真实类别", "True class"))
    m = info["metrics"]
    ax.set_title(_t(lang, f"平衡准确率 {m['Balanced_Accuracy']:.3f}", f"Balanced accuracy {m['Balanced_Accuracy']:.3f}"))


def _draw_importance(ax, info, lang, top=12):
    imp = info["importance"].head(top).iloc[::-1]
    y = np.arange(len(imp))
    ax.barh(y, imp["importance"], xerr=imp["std"], color=PAPER_TEAL, height=0.62,
            error_kw=dict(lw=0.6, capsize=1.5, ecolor=PAPER_GREY))
    ax.set_yticks(y, [str(f)[:28] for f in imp["feature"]])
    ax.axvline(0, color=PAPER_LIGHT, lw=0.5)
    ax.set_xlabel(_t(lang, "置换重要性（主指标下降）", "Permutation importance (score drop)"))


def export_figures(bundle: dict, out_dir: Path, lang: str = "zh", formats=("png", "svg")) -> list[Path]:
    apply_paper_style(lang)
    out_dir = Path(out_dir)
    figs = out_dir / "figures"
    data = out_dir / "data"
    data.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, (t, info) in enumerate(bundle["targets"].items(), 1):
        if "model" not in info:
            continue
        tag = f"T{i}_{_slug(t)}"
        n_models = int((info["leaderboard"]["status"] == "ok").sum())
        fig, ax = plt.subplots(figsize=fig_single(0.28 * n_models + 0.8))
        _draw_board(ax, info, lang)
        ax.set_title(str(t))
        saved += save_figure(fig, f"Fig_{tag}_Leaderboard", figs, formats, lang)
        fig, ax = plt.subplots(figsize=fig_single(3.0))
        if info["task"] == REG:
            _draw_parity(ax, info, lang)
            ax.set_title(f"{t} · {info['best_label'] if lang != 'en' else info['best'].upper()}")
            saved += save_figure(fig, f"Fig_{tag}_Parity", figs, formats, lang)
        else:
            _draw_confusion(ax, info, lang)
            saved += save_figure(fig, f"Fig_{tag}_Confusion", figs, formats, lang)
        n_imp = min(12, len(info["importance"]))
        fig, ax = plt.subplots(figsize=fig_single(0.22 * n_imp + 0.7))
        _draw_importance(ax, info, lang)
        ax.set_title(str(t))
        saved += save_figure(fig, f"Fig_{tag}_Importance", figs, formats, lang)
        for name, df in (("Leaderboard", info["leaderboard"]), ("OOF", info["oof"]),
                         ("Importance", info["importance"]), ("Folds", info["folds"])):
            p = data / f"Data_{tag}_{name}.csv"
            df.to_csv(p, index=False, encoding="utf-8-sig")
            saved.append(p)
    # 综合图：第一个可用目标 a 排行 / b 实测–预测或混淆矩阵 / c 重要性
    first = next(((t, v) for t, v in bundle["targets"].items() if "model" in v), None)
    if first:
        t, info = first
        fig = plt.figure(figsize=fig_double(2.6))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.62)
        axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
        _draw_board(axes[0], info, lang)
        if info["task"] == REG:
            _draw_parity(axes[1], info, lang, square=False)
        else:
            _draw_confusion(axes[1], info, lang)
        _draw_importance(axes[2], info, lang, top=8)
        # 面板编号放在各面板（含刻度标签）实际外框的左上角，三个字母同一高度
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        boxes = [ax.get_tightbbox(fig.canvas.get_renderer()).transformed(inv) for ax in axes]
        top = max(bb.y1 for bb in boxes)
        for bb, letter in zip(boxes, "abc"):
            t = fig.text(bb.x0, top + 0.01, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
            t._dap_keep = True
        saved += save_figure(fig, "Fig_Summary", figs, formats, lang)
    return saved


def zip_dir(folder: Path) -> bytes:
    buf = io.BytesIO()
    folder = Path(folder)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder))
    return buf.getvalue()


def run_folder(root: Path, project: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[\\/:*?\"<>|]+", "_", str(project)).strip() or "project"
    return Path(root) / "outputs" / "general" / safe / stamp
