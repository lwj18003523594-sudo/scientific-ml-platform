# -*- coding: utf-8 -*-
"""论文图统一样式（V1.11：按 Nature 投稿规范重做）

Nature 图表规范要点（作者指南 Figure guidelines）：
- 文字用无衬线字体（Arial / Helvetica），终稿尺寸下 5–7 pt；面板编号 8 pt 粗体小写 a、b、c；
- 线宽 0.25–1 pt；不加阴影、3D、背景色；坐标轴只留左 / 下，刻度朝外；
- 单栏 89 mm、双栏 183 mm；位图 ≥ 300 dpi（这里 600 dpi），矢量图文字保持可编辑。

实现方式：
- apply_paper_style 设置 rcParams（字体、字号、线宽、刻度、色板循环）；
- save_figure 保存前调用 nature_finalize，把各作图函数里写死的字号、线宽、散点大小统一
  收敛到上述规范 —— A–I 全部旧图无需逐个改写即可满足同一套规范；
- 中文图：拉丁字符 Arial，中文回退微软雅黑 / 思源黑体（无衬线，与 Arial 协调）；
- 色板来自 src/plot_style.py 的 PAPER_*（本文件不出现 hex 字面量）；
- 不下载 / 打包字体，只调用系统字体。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib import font_manager
from matplotlib.collections import PathCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
from pathlib import Path

from .plot_style import (PAPER_NAVY, PAPER_RED, PAPER_CYAN, PAPER_LAVENDER, PAPER_CYCLE,
                         PAPER_INK, PAPER_GREY, PAPER_REF, PAPER_LIGHT, PAPER_DIV_MID,
                         blue_ramp)  # noqa: F401（blue_ramp 供旧调用方 re-export）

EN_SANS = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
# 不放可变字体版思源黑体（Noto Sans SC VF）与黑体：matplotlib 读不到可变字重，
# 会回退到 100 极细字重；黑体没有粗体字形。
CJK_SANS = ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC",
            "Arial Unicode MS"]


def pretty_unit(unit: str) -> str:
    """单位排版：uA/cm^2 → μA/cm²，degC → °C，m^-1 → m⁻¹（只改显示，不改数据）。"""
    u = str(unit or "")
    for a, b in (("degC", "°C"), ("deg C", "°C"), ("deg", "°"), ("^-1", "⁻¹"), ("^-2", "⁻²"),
                 ("^2", "²"), ("^3", "³"), ("um", "μm"), ("uA", "μA"), ("uL", "μL")):
        u = u.replace(a, b)
    return u

# ---------------- Nature 版式常量 ----------------
MM = 1 / 25.4                       # mm → inch
SINGLE_COL_IN = 89 * MM             # ≈ 3.50 in（Nature 单栏）
DOUBLE_COL_IN = 183 * MM            # ≈ 7.20 in（Nature 双栏）
ONE_HALF_COL_IN = 120 * MM          # 中幅（1.5 栏）

FONT_BODY = 7        # 轴标签 / 图内文字
FONT_SMALL = 6       # 刻度 / 图例 / 注脚
FONT_TITLE = 7       # 面板标题（粗体）
FONT_PANEL = 8       # 面板编号 a、b、c（粗体）
LINE_AXIS = 0.6      # 坐标轴与刻度线宽（pt）

# 色标：发散（相关系数 / SHAP 依赖）、SHAP 特征值、顺序（混淆矩阵 / 密度）
DIVERGING = LinearSegmentedColormap.from_list("dap_diverging", [PAPER_NAVY, PAPER_DIV_MID, PAPER_RED])
SHAP_CMAP = LinearSegmentedColormap.from_list("dap_shap", [PAPER_NAVY, PAPER_LAVENDER, PAPER_RED])
SEQUENTIAL = LinearSegmentedColormap.from_list("dap_sequential", [PAPER_DIV_MID, PAPER_CYAN, PAPER_NAVY])


def fig_single(h, /) -> tuple[float, float]:
    """单栏图尺寸（宽锁定 89mm，高度由调用方按内容定）。"""
    return (SINGLE_COL_IN, float(h))


def fig_double(h, /) -> tuple[float, float]:
    """双栏图尺寸（宽锁定 183mm）。"""
    return (DOUBLE_COL_IN, float(h))


def fig_mid(h, /) -> tuple[float, float]:
    """中幅图尺寸（宽 120mm）。"""
    return (ONE_HALF_COL_IN, float(h))


BASE_RC = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": FONT_BODY,
    "axes.labelsize": FONT_BODY, "axes.titlesize": FONT_TITLE, "axes.titleweight": "bold",
    "axes.titlepad": 4, "axes.labelpad": 2.5,
    "xtick.labelsize": FONT_SMALL, "ytick.labelsize": FONT_SMALL, "legend.fontsize": FONT_SMALL,
    "axes.edgecolor": PAPER_INK, "axes.labelcolor": PAPER_INK, "text.color": PAPER_INK,
    "xtick.color": PAPER_INK, "ytick.color": PAPER_INK,
    "axes.linewidth": LINE_AXIS,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": LINE_AXIS, "ytick.major.width": LINE_AXIS,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.top": False, "ytick.right": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": PAPER_LIGHT, "grid.linewidth": 0.4, "grid.alpha": 0.5,
    "lines.linewidth": 1.0, "lines.markersize": 3, "patch.linewidth": 0.5,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.borderaxespad": 0.3,
    "axes.prop_cycle": cycler(color=PAPER_CYCLE),
    "axes.unicode_minus": True,
    "mathtext.default": "regular",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 600,
    "svg.fonttype": "none",          # SVG 文字保持可编辑（期刊排版与 Illustrator 修改用）
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def _installed(names):
    """过滤出 matplotlib 实际识别的字体名（不崩溃，缺失自动回退）。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n in installed]


def apply_paper_style(lang="zh"):
    """按图表语言设置 rcParams：英文 Arial；中文图拉丁字符 Arial、中文回退无衬线黑体。"""
    plt.rcParams.update(BASE_RC)
    chain = _installed(EN_SANS) + (_installed(CJK_SANS) if lang != "en" else _installed(CJK_SANS)[:1])
    plt.rcParams["font.family"] = chain or ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chain or ["DejaVu Sans"]


def _norm_size(size: float) -> float:
    """把各作图函数写死的字号收敛到 Nature 字号（标题 7 粗 / 正文 7 / 小字 6）。"""
    if size >= 10:
        return FONT_TITLE
    if size >= 8:
        return FONT_BODY
    return FONT_SMALL


def nature_finalize(fig):
    """保存前统一规范化：字号、坐标轴、刻度、散点大小、注脚框。幂等。"""
    if getattr(fig, "_dap_finalized", False):
        return fig
    for t in fig.findobj(Text):
        if not t.get_text().strip() or getattr(t, "_dap_keep", False):
            continue
        t.set_fontsize(_norm_size(t.get_fontsize()))
        bbox = t.get_bbox_patch()
        if bbox is not None:
            bbox.set_linewidth(0.4)
    sup = getattr(fig, "_supxlabel", None)
    if sup is not None and sup.get_text():
        sup.set_fontsize(FONT_SMALL)
        sup.set_color(PAPER_GREY)
    for ax in fig.axes:
        is_cbar = ax.get_label() == "<colorbar>"
        has_image = bool(ax.images)
        if not is_cbar and not has_image:
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5 if is_cbar else LINE_AXIS)
            sp.set_color(PAPER_INK)
        ax.tick_params(which="major", width=LINE_AXIS, length=2.5, direction="out",
                       labelsize=FONT_SMALL, color=PAPER_INK)
        ax.tick_params(which="minor", width=0.4, length=1.5, direction="out")
        title = ax.title
        if title.get_text():
            title.set_fontsize(FONT_TITLE)
            title.set_fontweight("bold")
        for coll in ax.collections:
            if isinstance(coll, PathCollection):
                sizes = coll.get_sizes()
                if sizes is not None and len(sizes) and float(np.max(sizes)) > 14:
                    coll.set_sizes(np.clip(np.asarray(sizes) * 0.5, 4, None))
                coll.set_linewidth(0)
        for line in ax.lines:
            if line.get_linewidth() > 1.4:
                line.set_linewidth(1.2)
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(False)
    fig._dap_finalized = True
    return fig


def panel_label(ax, letter: str, *, x: float = -0.16, y: float = 1.04):
    """Nature 面板编号：8 pt 粗体小写字母，位于面板左上角外侧。"""
    t = ax.text(x, y, letter, transform=ax.transAxes, fontsize=FONT_PANEL, fontweight="bold",
                va="bottom", ha="left", color=PAPER_INK)
    t._dap_keep = True
    return t


def add_stat_box(ax, note: str, *, loc="upper left", fontsize: float = FONT_SMALL) -> None:
    """统一注脚框：parity / residual 的 n、R²、RMSE、MAE 直接标注（无边框，贴角放置）。"""
    if not note:
        return
    pos = {"upper left": (0.04, 0.96, "top", "left"),
           "upper right": (0.96, 0.96, "top", "right"),
           "lower left": (0.04, 0.04, "bottom", "left"),
           "lower right": (0.96, 0.04, "bottom", "right")}.get(loc, (0.04, 0.96, "top", "left"))
    ax.text(pos[0], pos[1], note, transform=ax.transAxes, va=pos[2], ha=pos[3],
            fontsize=FONT_SMALL, color=PAPER_INK, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))


def add_demo_watermark(fig, lang="zh"):
    """Demo 模式水印：右下角，低透明度，不遮挡数据。"""
    text = "DEMO DATA" if lang == "en" else "DEMO 数据"
    # 放在全部内容（含图底注脚）之下，避免与 supxlabel 注脚重叠；tight bbox 会把它包含进来
    x, y, va = 0.99, 0.005, "bottom"
    try:
        renderer = fig.canvas.get_renderer()
        bb = fig.get_tightbbox(renderer)
        w_in, h_in = fig.get_size_inches()
        x = min(bb.x1 / w_in, 0.99) if bb.x1 > 0 else 0.99
        y, va = bb.y0 / h_in - 0.01, "top"
    except Exception:  # noqa: BLE001
        pass
    t = fig.text(x, y, text, ha="right", va=va,
                 fontsize=FONT_SMALL, color=PAPER_RED, alpha=0.6, style="italic", zorder=1000)
    t._dap_keep = True


def save_figure(fig, stem, figures_dir, formats=("png", "svg"), lang="zh", demo=False):
    """保存论文图：PNG(600dpi)/SVG/PDF。返回保存路径列表。（签名与行为不变，保存前做 Nature 规范化）"""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    nature_finalize(fig)
    if demo:
        add_demo_watermark(fig, lang)
    saved = []
    fmts = []
    for f in formats:
        if f == "png_svg":
            fmts += ["png", "svg"]
        else:
            fmts.append(f)
    for fmt in fmts:
        if fmt not in ("png", "svg", "pdf"):
            continue
        path = figures_dir / f"{stem}.{fmt}"
        fig.savefig(path, format=fmt)
        saved.append(path)
    plt.close(fig)
    return saved
