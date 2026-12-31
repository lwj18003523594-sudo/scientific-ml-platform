# -*- coding: utf-8 -*-
"""V3 论文图与结果包（规范第 11 节）：两套出图预设、标准图谱 ①②③④⑤⑨⑩、S8 样式自检、五类文件。

出图不依赖界面；样式沿用 V2.1 Nature 预设思路（paper_style / plot_style），并按预设 A / B 改轴、字号、刻度。
其余图（⑥⑦⑧⑪⑫）为可延后项，接口 FIGURES 已留好。

V3.1.1（图与数据一致性）：
- 图上标注的每个数字都从刚写出的 CSV 读回重算，对不上就报错、不出结果包（FigureDataError）；
- ① 实测–预测图：标注改为图中各点（第 1 次重复）的指标，另列各次重复的均值 ± 标准差，CSV 带全部重复；
- ③ ⑤ ⑨ 的 CSV 补全图中画出的全部元素（基线线、数据分布短线、稀疏区边界、候选点的工艺参数与推荐标记）；
- 图中文字可选中文 / 英文；轴标题用「名称 (单位)」，名称可在工作区 ledger/figure_labels.yaml 设置。
"""
from __future__ import annotations

import colorsys  # noqa: F401  （保留：外部脚本曾经从这里导入）
import hashlib
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .core.policy import ROOT  # noqa: E402

PRESETS = ROOT / "config" / "figure_presets"
MM = 1 / 25.4
CAUSAL = "图中描述的是模型学到的关联，不等于因果。"
CAUSAL_EN = "The figure shows associations learned by the model, not causal effects."


class FigureDataError(RuntimeError):
    """图上标注的数字与随图导出的 CSV 重算结果不一致。"""


def load_preset(name="nature"):
    return yaml.safe_load((PRESETS / f"{name}.yaml").read_text(encoding="utf-8"))


def colors():
    return yaml.safe_load((PRESETS / "colors.yaml").read_text(encoding="utf-8"))


def _installed_fonts(names: list) -> list:
    """预设字体中本机实际装了的（保持顺序）；不改预设取值，只决定传给 matplotlib 的回退链。"""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    return [n for n in names if n in have]


def apply_preset(p):
    fonts = _installed_fonts(p["font_family"]) or ["DejaVu Sans"]
    lw = p["axis_linewidth_pt"]
    plt.rcParams.update({
        # font.family 直接给字体名列表：matplotlib 只在 font.family 的各项之间逐字回退；
        # 写成通用名 "sans-serif" 时只取 font.sans-serif 中第一个找到的字体（Arial），中文会变成方框
        "font.family": fonts, "font.sans-serif": fonts,
        "font.size": p["font_size_pt"],
        "axes.labelsize": p["font_size_pt"], "xtick.labelsize": p["tick_size_pt"], "ytick.labelsize": p["tick_size_pt"],
        "legend.fontsize": p["legend_size_pt"], "axes.linewidth": lw,
        "axes.edgecolor": "#374151", "axes.labelcolor": "#1F2937", "text.color": "#1F2937",
        "xtick.color": "#374151", "ytick.color": "#374151",
        "xtick.major.width": lw, "ytick.major.width": lw,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "axes.labelpad": 3.5, "grid.color": "#E5E7EB", "grid.linewidth": 0.45, "grid.linestyle": "--",
        "lines.linewidth": p["line_width_pt"], "xtick.direction": p["tick_direction"],
        "ytick.direction": p["tick_direction"], "xtick.minor.visible": bool(p.get("minor_ticks")),
        "ytick.minor.visible": bool(p.get("minor_ticks")), "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.spines.top": "top" in p["spines"], "axes.spines.right": "right" in p["spines"],
    })


def _lstar(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    Y = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    return 116 * (Y ** (1 / 3) if Y > 0.008856 else 7.787 * Y + 16 / 116) - 16


def gray_check(series: list) -> dict:
    """相邻系列 CIE L* 差 ≥ 15，否则必须用不同标记或线型。series=[{color, marker, linestyle}]。"""
    bad = []
    for a, b in zip(series, series[1:]):
        if abs(_lstar(a["color"]) - _lstar(b["color"])) < 15 and a.get("marker") == b.get("marker") \
                and a.get("linestyle") == b.get("linestyle"):
            bad.append((a["color"], b["color"]))
    return {"ok": not bad, "bad_pairs": bad}


# ---------------------------------------------------------------- 图中文字（中文 / 英文）
TXT = {
    "zh": {
        "demo": "DEMO 数据", "warn": "【警告】",
        "measured": "实测值", "oof": "折外预测值", "residual": "残差（实测 − 预测）",
        "rep1": "第 1 次重复（图中各点）", "reps": "{R} 次重复的均值 ± 标准差", "reps_nosd": "{R} 次重复的均值（取自运行结果）",
        "nominal": "名义 90% 区间", "cov": "；实测覆盖率 {c:.1f}%", "cov_none": "；实测覆盖率未检验",
        "sep": "，", "colon": "：",
        "lb_sd": "（均值 ± 逐折标准差）", "imp": "置换重要性：折外 {k} 上升",
        "ale_y": "{name}：ALE", "pred_of": "{name} 预测值",
        "edge": "边缘 / 外推", "inside": "域内候选", "front": "Pareto 前沿", "rec": "推荐",
        "chain_y": "全链折外 R²", "stage1": "一级", "stage2": "二级", "stage3": "三级",
        "baseline": "朴素基线（训练折均值 / 先验）", "ensemble": "并列集成", "tuned": "（调参）",
        "cap_parity": "折外实测–预测（{split}）；图中各点为第 1 次重复的折外预测（与分组 CV+ 区间同一划分），"
                      "误差棒为分组 CV+ 90% 区间典型半宽；各次重复的折外预测见 CSV。",
        "cap_resid": "残差对预测值；R5 的逐批次检验结果见模型卡。",
        "cap_lb": "模型排行；* 为并列集（一倍校正标准误内），点线为朴素基线。",
        "cap_imp": "折外置换重要性（合并各折折外预测计算）。" + CAUSAL,
        "cap_ale": "一维 ALE 响应；底部短线为训练数据分布，灰色为数据稀疏（外推）区域。" + CAUSAL,
        "cap_pareto": "只在适用域「域内」候选中做非支配排序（种子 {seed}）。",
        "cap_chain": "全链分组交叉验证（{method}）。",
        "override": "研究者覆盖 {g}，理由见运行清单",
        # V3.2：固定四段图注（方法、结果、解读、说明）
        "part_labels": {"method": "方法", "result": "结果", "interp": "解读", "note": "说明"},
        "part_join": "；",
        "i_parity": "点越靠近 1:1 虚线，折外预测越接近实测值；误差棒表示 90% 预测区间的典型半宽。",
        "n_parity": "折外预测指该样品所在批次未参与训练时的预测；N 为样品数，G 为独立批次数。",
        "r_resid": "残差均值 = {m}{u}，残差标准差 = {s}{u}（N = {n}）",
        "i_resid": "残差围绕 0 随机分布、且不随预测值呈趋势时，说明模型没有明显的系统偏差。",
        "n_resid": "残差 = 实测值 − 折外预测值（第 1 次重复）。",
        "r_lb": "最终模型 {name}：{k} = {v}{u}；朴素基线 {k} = {b}{u}",
        "r_lb_nobase": "最终模型 {name}：{k} = {v}{u}",
        "i_lb": "柱越短，折外误差越小；带 * 的模型彼此差异在一倍校正标准误以内，按协议视为并列。",
        "n_lb": "全部模型使用同一张分组划分表与同一种子规则。",
        "r_imp": "重要性排名前 {k} 的特征：{names}",
        "i_imp": "打乱某个特征后折外误差上升越多，模型对该特征的依赖越强。",
        "r_ale": "{f} 在训练数据范围内的 ALE 变化幅度 = {v}{u}",
        "i_ale": "曲线上升表示该特征增大时预测值随之增大（按其他特征的条件分布平均）；灰色区域数据稀疏，曲线仅供参考。",
        "r_pareto": "域内候选 {a} 个，Pareto 前沿 {b} 个，推荐点 {c} 个",
        "i_pareto": "前沿上的点在两个目标之间无法同时改进；推荐点由平台推荐规则从前沿中选出。",
        "n_pareto": "只在适用域「域内」的候选中排序；默认方向见坐标轴箭头（↑ 表示越大越优、↓ 表示越小越优，可在优化页自定义）；边缘 / 外推点仅作参考，均为模型预测而非实测。",
        "r_chain": "各目标全链折外 R² 范围 {lo} – {hi}",
        "i_chain": "下游使用上游的折外预测，误差沿链传递；R² 越高，该环节的预测越可用。",
        "n_chain": "每一折都重训全部阶段，同一批次不同时出现在训练与验证中。",
    },
    "en": {
        "demo": "DEMO DATA", "warn": "[Warning] ",
        "measured": "Measured", "oof": "Out-of-fold prediction", "residual": "Residual (measured − predicted)",
        "rep1": "Repeat 1 (points shown)", "reps": "Mean ± s.d. over {R} repeats", "reps_nosd": "Mean over {R} repeats (from run results)",
        "nominal": "Nominal 90% interval", "cov": "; empirical coverage {c:.1f}%", "cov_none": "; coverage not tested",
        "sep": ", ", "colon": ": ",
        "lb_sd": ", mean ± s.d. across folds", "imp": "Permutation importance: increase in out-of-fold {k}",
        "ale_y": "{name}: ALE", "pred_of": "{name}, predicted",
        "edge": "Edge / extrapolation", "inside": "In-domain candidates", "front": "Pareto front", "rec": "Recommended",
        "chain_y": "Full-chain out-of-fold R²", "stage1": "Stage 1", "stage2": "Stage 2", "stage3": "Stage 3",
        "baseline": "Naive baseline (training-fold mean)", "ensemble": "Tie ensemble", "tuned": " (tuned)",
        "cap_parity": "Out-of-fold measured vs. predicted ({split}). Points are the out-of-fold predictions of repeat 1 "
                      "(the same partition as the grouped CV+ intervals); error bars show the typical half-width of the "
                      "grouped CV+ 90% interval. Out-of-fold predictions of all repeats are in the CSV.",
        "cap_resid": "Residuals vs. predictions; batch-wise tests (R5) are reported in the model card.",
        "cap_lb": "Model ranking; * marks the tie set (within one corrected standard error); "
                  "the dotted line is the naive baseline.",
        "cap_imp": "Out-of-fold permutation importance (computed on pooled out-of-fold predictions). " + CAUSAL_EN,
        "cap_ale": "One-dimensional ALE; ticks at the bottom show the training data, grey areas are sparse "
                   "(extrapolation) regions. " + CAUSAL_EN,
        "cap_pareto": "Non-dominated sorting among in-domain candidates only (seed {seed}).",
        "cap_chain": "Full-chain grouped cross-validation ({method}).",
        "override": "Researcher override of {g}; see the run manifest for the reason",
        "part_labels": {"method": "Methods", "result": "Results", "interp": "Interpretation", "note": "Notes"},
        "part_join": "; ",
        "i_parity": "The closer the points lie to the 1:1 dashed line, the closer the out-of-fold predictions are to the "
                    "measurements; error bars show the typical half-width of the 90% prediction interval.",
        "n_parity": "Out-of-fold means the batch of a sample was not used for training when it was predicted; "
                    "N is the number of samples and G the number of independent batches.",
        "r_resid": "Mean residual = {m}{u}, s.d. of residuals = {s}{u} (N = {n})",
        "i_resid": "Residuals scattered randomly around 0 without a trend against the prediction indicate no "
                   "obvious systematic bias.",
        "n_resid": "Residual = measured − out-of-fold prediction (repeat 1).",
        "r_lb": "Final model {name}: {k} = {v}{u}; naive baseline {k} = {b}{u}",
        "r_lb_nobase": "Final model {name}: {k} = {v}{u}",
        "i_lb": "Shorter bars mean smaller out-of-fold errors; models marked * differ by less than one corrected "
                "standard error and are treated as tied by the protocol.",
        "n_lb": "All models use the same grouped split table and the same seed rule.",
        "r_imp": "Top {k} features: {names}",
        "i_imp": "The more the out-of-fold error increases after shuffling a feature, the more the model relies on it.",
        "r_ale": "ALE range of {f} within the training data = {v}{u}",
        "i_ale": "A rising curve means the prediction increases with the feature (averaged over the conditional "
                 "distribution of the other features); grey areas are sparse and only indicative.",
        "r_pareto": "{a} in-domain candidates, {b} on the Pareto front, {c} recommended",
        "i_pareto": "Points on the front cannot improve one objective without worsening the other; recommended "
                    "points are selected from the front by the platform's recommendation rule.",
        "n_pareto": "Ranking uses in-domain candidates only; arrows on axes show assumed directions (↑ maximize, ↓ minimize, configurable in the Optimize page). Edge / extrapolated points are indicative; all values are model predictions, not measurements.",
        "r_chain": "Full-chain out-of-fold R² ranges from {lo} to {hi}",
        "i_chain": "Downstream stages use upstream out-of-fold predictions, so errors propagate along the chain; "
                   "higher R² means a more usable stage.",
        "n_chain": "All stages are refitted in every fold; no batch appears in both training and validation.",
    },
}


def caption4(T: dict, method: str, result: str, interp: str, note: str) -> dict:
    """固定四段图注（V3.2）：方法、结果、解读、说明。结果段里的数字必须同时出现在 verify 核对项中。"""
    return {"method": str(method).strip(), "result": str(result).strip(), "interp": str(interp).strip(),
            "note": str(note).strip()}


def caption_text(T: dict, parts: dict) -> str:
    lab = T["part_labels"]
    sep = "：" if T is TXT["zh"] else ": "
    return " ".join(f"{lab[k]}{sep}{parts[k]}" for k in ("method", "result", "interp", "note"))


# 自动生成文字的禁用词（沿用 figure_analysis 的红线：无检验支撑不说「显著」，不用绝对化措辞）
def forbidden_words() -> list:
    from .figure_analysis import _ABSOLUTE_WORDS, _FORBIDDEN_STAT
    return list(_FORBIDDEN_STAT) + list(_ABSOLUTE_WORDS)

# 双阳极演示与拉瓦尔喷管领域的列：内置显示名（工作区 ledger/figure_labels.yaml 中的设置优先）
DEFAULT_NAMES = {
    "arc_current_A": {"zh": "弧电流", "en": "Arc current"},
    "arc_voltage_V": {"zh": "弧电压", "en": "Arc voltage"},
    "anode1_current_A": {"zh": "一级阳极电流", "en": "Anode 1 current"},
    "anode2_current_A": {"zh": "二级阳极电流", "en": "Anode 2 current"},
    "anode1_voltage_V": {"zh": "一级阳极电压", "en": "Anode 1 voltage"},
    "anode2_voltage_V": {"zh": "二级阳极电压", "en": "Anode 2 voltage"},
    "anode1_efficiency": {"zh": "一级入气效率", "en": "Anode 1 efficiency", "unit": ""},
    "anode2_efficiency": {"zh": "二级入气效率", "en": "Anode 2 efficiency", "unit": ""},
    "anode_spacing_mm": {"zh": "阳极间距", "en": "Anode spacing"},
    "nozzle_throat_mm": {"zh": "一级喉径", "en": "Primary throat diameter"},
    "secondary_throat_mm": {"zh": "二级喉径", "en": "Secondary throat diameter"},
    "nozzle_exit_mm": {"zh": "喷嘴出口直径", "en": "Nozzle exit diameter"},
    "secondary_laval_length_mm": {"zh": "二级拉瓦尔段长度", "en": "Secondary Laval length"},
    "channel_wall_K": {"zh": "通道壁温", "en": "Channel wall temperature"},
    "channel_htc_W_m2K": {"zh": "通道壁面换热系数", "en": "Channel wall HTC", "unit": "W/(m²·K)"},
    "powder_injection_angle_deg": {"zh": "送粉注入角", "en": "Powder injection angle"},
    "powder_feed_g_min": {"zh": "送粉速率", "en": "Powder feed rate"},
    "carrier_gas_slpm": {"zh": "载气流量", "en": "Carrier gas flow"},
    "traverse_speed_mm_s": {"zh": "喷枪横移速度", "en": "Traverse speed"},
    "substrate_temperature_C": {"zh": "基体预热温度", "en": "Substrate temperature"},
    "powder_d10_um": {"zh": "粉末细径 d10", "en": "Powder d10"},
    "powder_d50_um": {"zh": "粉末中位粒径 d50", "en": "Powder d50"},
    "powder_d90_um": {"zh": "粉末粗径 d90", "en": "Powder d90"},
    "spray_distance_mm": {"zh": "喷涂距离", "en": "Spray distance"},
    "standoff_distance_mm": {"zh": "喷涂距离", "en": "Standoff distance"},
    "Ar_flow_slpm": {"zh": "Ar 主气流量", "en": "Ar flow rate"},
    "H2_flow_slpm": {"zh": "H₂ 辅气流量", "en": "H₂ flow rate"},
    "particle_temperature_C": {"zh": "粒子温度", "en": "Particle temperature"},
    "particle_velocity_m_s": {"zh": "粒子速度", "en": "Particle velocity"},
    "melting_fraction_pct": {"zh": "熔融比例", "en": "Melting fraction"},
    "spread_factor": {"zh": "扁平铺展比", "en": "Spread factor", "unit": ""},
    "unmelted_particle_pct": {"zh": "未熔颗粒比例", "en": "Unmelted particle fraction"},
    "porosity_pct": {"zh": "涂层孔隙率", "en": "Coating porosity"},
    "bond_strength_MPa": {"zh": "结合强度", "en": "Bond strength"},
    "coating_thickness_um": {"zh": "涂层厚度", "en": "Coating thickness"},
    "residual_stress_MPa": {"zh": "残余应力", "en": "Residual stress"},
    "alpha_gamma_ratio": {"zh": "α/γ 相比例", "en": "α/γ phase ratio", "unit": ""},
    "hardness_HV": {"zh": "显微硬度", "en": "Microhardness", "unit": "HV"},
    "thermal_conductivity_W_mK": {"zh": "涂层热导率", "en": "Thermal conductivity", "unit": "W/(m·K)"},
    "r_out_mm": {"zh": "出口半径", "en": "Exit radius", "unit": "mm"},
    "P0_MPa": {"zh": "入口总压", "en": "Inlet total pressure", "unit": "MPa"},
    "mdot_kg_s": {"zh": "质量流量", "en": "Mass flow rate", "unit": "kg/s"},
    "exit_mach": {"zh": "出口马赫数", "en": "Exit Mach number", "unit": ""},
    "exit_p_abs_kPa": {"zh": "出口绝对静压", "en": "Exit static pressure", "unit": "kPa"},
    "exit_T_static_K": {"zh": "出口静温", "en": "Exit static temperature", "unit": "K"},
    "sonic_x_mm": {"zh": "声速点轴向位置", "en": "Sonic axial location", "unit": "mm"},
    "throat_x_mm": {"zh": "实测喉部位置", "en": "Throat axial location", "unit": "mm"},
    "throat_r_mm": {"zh": "实测喉部半径", "en": "Throat radius", "unit": "mm"},
    "area_mm2": {"zh": "轴对称截面面积", "en": "Planar area", "unit": "mm²"},
}
# 英文图中的模型名（论文常用写法）；其余取模型库的 en_name
MODEL_EN = {"xgb": "XGBoost", "rf": "Random forest", "et": "Extra trees", "hgb": "Hist. gradient boosting",
            "ridge": "Ridge", "svr": "SVR", "svr_y": "SVR (scaled-y)", "knn": "k-nearest neighbours",
            "gp": "Gaussian process", "enet": "Elastic net", "ard": "ARD regression", "pls": "PLS",
            "ebm": "EBM", "catboost": "CatBoost", "ngboost": "NGBoost", "logit": "Logistic regression", "svc": "SVC"}


def split_unit(col) -> tuple:
    """列名 → (名称部分, 单位)。识别末尾括号单位「粒子温度(°C)」与后缀单位「particle_temperature_C」。"""
    from .core.data.units import _SUFFIX_UNITS
    from .paper_labels import unit_from_header
    s = str(col)
    u = unit_from_header(s)
    if u:
        return re.sub(r"\s*[（(][^()（）]+[)）]\s*$", "", s), u
    for suf, unit in _SUFFIX_UNITS:
        if s.endswith(suf) and len(s) > len(suf):
            return s[: -len(suf)], unit
    return s, ""


class Names:
    """列的显示名称与单位。columns：{列名: {zh, en, unit}}，空字符串表示用自动名称。"""

    def __init__(self, lang: str = "zh", columns: dict | None = None):
        self.lang = lang if lang in TXT else "zh"
        self.columns = dict(columns or {})

    def _ov(self, col) -> dict:
        ov = dict(DEFAULT_NAMES.get(str(col), {}))
        ov.update({k: v for k, v in (self.columns.get(str(col)) or {}).items() if v is not None})
        return ov

    def name(self, col) -> str:
        n = str(self._ov(col).get(self.lang) or "").strip()
        if n:
            return n
        base = split_unit(col)[0].replace("_", " ").strip() or str(col)
        base = re.sub(r"^target\s+", "", base, flags=re.I).strip() or base
        return base[:1].upper() + base[1:] if self.lang == "en" else base

    def unit(self, col) -> str:
        from .paper_style import pretty_unit
        ov = self._ov(col)
        raw = str(ov["unit"]).strip() if "unit" in ov else split_unit(col)[1]
        return pretty_unit(raw) if raw else ""

    def axis(self, col) -> str:
        return self.with_unit(self.name(col), col)

    def with_unit(self, text: str, col) -> str:
        u = self.unit(col)
        return f"{text} ({u})" if u else text


def figure_settings_path(workspace=None) -> Path:
    from .core.workspace import Workspace
    return Workspace(workspace).root / "ledger" / "figure_labels.yaml"


def load_figure_settings(workspace=None) -> dict:
    """出图设置（存在工作区 ledger/ 下：含使用者的列名，不入版本库）。"""
    p = figure_settings_path(workspace)
    d = {}
    if p.exists():
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 —— 设置文件损坏时退回默认，不影响出图
            d = {}
    lang = d.get("language") if d.get("language") in TXT else "zh"
    return {"language": lang, "columns": dict(d.get("columns") or {})}


def save_figure_settings(settings: dict, workspace=None) -> Path:
    p = figure_settings_path(workspace)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = {"language": settings.get("language", "zh") if settings.get("language") in TXT else "zh",
           "columns": {str(k): {kk: ("" if vv is None else str(vv)) for kk, vv in (v or {}).items()}
                       for k, v in (settings.get("columns") or {}).items()}}
    p.write_text("# 结果包出图设置：图中文字语言与各列的显示名称（空字符串 = 自动生成）\n"
                 + yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def _model_en(cid: str, r: dict) -> str:
    if cid == "baseline":
        return TXT["en"]["baseline"]
    if cid == "ensemble":
        mem = (r.get("ensemble") or {}).get("members") or []
        return TXT["en"]["ensemble"] + (" (" + " + ".join(_model_en(m, r) for m in mem) + ")" if mem else "")
    key, _, suffix = str(cid).partition("+")
    name = MODEL_EN.get(key)
    if not name:
        try:
            from .model_zoo import get
            name = get(key).en
        except Exception:  # noqa: BLE001
            name = key
    if suffix == "tuned":
        return name + TXT["en"]["tuned"]
    return name + (f" ({suffix})" if suffix else "")


def _num(v, sig=3) -> str:
    """有效数字（保留末尾的 0：39.0 不写成 39）。"""
    if v is None or not np.isfinite(v):
        return "—"
    s = f"{v:#.{sig}g}"
    if "e" in s:
        return f"{v:.{sig}g}"
    return s.rstrip(".")


def _read_csv(path) -> pd.DataFrame:
    """按写入时的原值读回（pandas 默认解析器末位会差 1 ulp，核对与「逐位相同」判断都要用原值）。"""
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def _same(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-12, atol=0.0, equal_nan=True))


def _reg_metrics(y, p) -> dict:
    from .core.metrics import reg_metrics
    return reg_metrics(np.asarray(y, float), np.asarray(p, float))


# ---------------------------------------------------------------- 出图
class FigureWriter:
    def __init__(self, out_dir: Path, preset: str, meta: dict, demo: bool, warnings: list,
                 lang: str = "zh", names: Names | None = None):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.p = load_preset(preset)
        self.preset = preset
        self.meta = meta
        self.demo = demo
        self.warnings = warnings
        self.lang = lang if lang in TXT else "zh"
        self.T = TXT[self.lang]
        self.names = names or Names(self.lang)
        self.records = []
        apply_preset(self.p)

    def new(self, width="single", height_mm=70):
        w = self.p["widths_mm"].get(width, self.p["widths_mm"]["single"]) * MM
        fig, ax = plt.subplots(figsize=(w, height_mm * MM))
        return fig, ax

    def _label(self, ax, i=0):
        style = self.p["panel_label"]["style"]
        lab = chr(ord("a") + i)
        lab = f"({lab})" if style.startswith("(") else lab
        # 面板字母固定在整张图的左上角（V3.1：V3.0 按坐标区定位，左侧刻度标签很长时字母会跑到图中间）
        ax.figure.text(0.012, 0.988, lab, fontsize=self.p["panel_label"]["size_pt"], fontweight="bold",
                       va="top", ha="left")

    def new_grid(self, nrows=1, ncols=2, width="double", height_mm=70, **kw):
        """多面板图（V3.2 过程图）：返回 (fig, axes 一维列表)。"""
        w = self.p["widths_mm"].get(width, self.p["widths_mm"]["single"]) * MM
        fig, axes = plt.subplots(nrows, ncols, figsize=(w, height_mm * MM), squeeze=False, **kw)
        return fig, list(axes.ravel())

    def _label_panels(self, fig, panels):
        """多面板：tight_layout 之后按每个坐标区（含刻度标签）的左上角放 a、b、c…"""
        style = self.p["panel_label"]["style"]
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for i, a in enumerate(panels):
            bb = a.get_tightbbox(r).transformed(fig.transFigure.inverted())
            lab = chr(ord("a") + i)
            lab = f"({lab})" if style.startswith("(") else lab
            fig.text(max(bb.x0 - 0.005, 0.002), min(bb.y1 + 0.005, 0.998), lab,
                     fontsize=self.p["panel_label"]["size_pt"], fontweight="bold", va="top", ha="left")

    def save(self, fig, ax, fid, kind, data: pd.DataFrame, caption: str, n_points: int, series=None, target="",
             verify=None, parts: dict | None = None, panels: list | None = None, extra: dict | None = None):
        """verify：[(名称, 图上标注的数值, fn(读回的 CSV) -> 重算值)]。任何一项对不上即抛 FigureDataError。
        parts：固定四段图注 {method, result, interp, note}（V3.2：每张图都要有）；给出时 caption 由四段拼成。
        panels：多面板图的坐标区列表（逐个标 a、b…）；单面板沿用原来的左上角字母。"""
        if panels and len(panels) > 1:
            fig.tight_layout(pad=0.6)
            self._label_panels(fig, panels)
        if self.demo:
            fig.text(0.99, 0.99, self.T["demo"], ha="right", va="top", fontsize=6, color="#CC79A7", alpha=0.8)
        head = "；".join(self.warnings) if self.lang == "zh" else "; ".join(self.warnings)
        if parts:
            caption = caption_text(self.T, parts)
        full_caption = (f"{self.T['warn']}{head} " if head else "") + caption
        base = self.out / fid
        if not (panels and len(panels) > 1):
            fig.tight_layout(pad=0.6)
        width_mm = float(fig.get_size_inches()[0] / MM)
        for fmt in ("png", "svg", "pdf"):
            fig.savefig(f"{base}.{fmt}", dpi=self.p["dpi"] if fmt == "png" else None)
        plt.close(fig)
        data.to_csv(f"{base}.csv", index=False, encoding="utf-8-sig")
        annotations = self._verify(fid, f"{base}.csv", verify)
        hashes = {fmt: hashlib.sha256(Path(f"{base}.{fmt}").read_bytes()).hexdigest() for fmt in ("png", "svg", "csv")}
        md = {**self.meta, "figure_id": fid, "kind": kind, "preset": self.preset, "lang": self.lang, "target": target,
              "caption": full_caption, "caption_parts": parts or {}, "n_points": int(n_points),
              "csv_rows": int(len(data)), "width_mm": round(width_mm, 2), "sha256": hashes,
              "annotations": annotations, "demo": self.demo, "created": datetime.now().isoformat(timespec="seconds")}
        if extra:
            md.update(extra)
        md["s8"] = self.s8_check(base, data, n_points, series)
        md["s8"]["annotations_match"] = True
        md["s8"].update(self.spec_check(base, width_mm, parts))
        md["s8"]["passed"] = all(v for k, v in md["s8"].items() if k != "passed" and isinstance(v, bool))
        Path(f"{base}.json").write_text(json.dumps(md, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        self.records.append(md)
        return md

    def spec_check(self, base, width_mm, parts) -> dict:
        """V3.2 输出规范：600 dpi PNG、图幅为预设宽度之一（89/120/183 mm）、四段图注齐全且无禁用词。"""
        dpi_ok = False
        try:
            from PIL import Image
            with Image.open(f"{base}.png") as im:
                d = im.info.get("dpi")
            dpi_ok = bool(d) and abs(float(d[0]) - float(self.p["dpi"])) < 1.0
        except Exception:  # noqa: BLE001
            dpi_ok = False
        widths = [float(v) for v in self.p["widths_mm"].values()]
        text = " ".join((parts or {}).values())
        bad = [w for w in forbidden_words() if w in text]
        return {"png_dpi_ok": dpi_ok, "width_ok": any(abs(width_mm - w) < 0.5 for w in widths),
                "caption_complete": bool(parts) and all(str((parts or {}).get(k) or "").strip()
                                                         for k in ("method", "result", "interp", "note")),
                "caption_wording_ok": not bad}

    @staticmethod
    def _verify(fid, csv_path, verify) -> list:
        if not verify:
            return []
        back = _read_csv(csv_path)
        out, bad = [], []
        for label, shown, fn in verify:
            got = fn(back)
            shown_f, got_f = float(shown), float(got)
            ok = (np.isnan(shown_f) and np.isnan(got_f)) or bool(np.isclose(shown_f, got_f, rtol=1e-9, atol=1e-12))
            out.append({"item": label, "shown": shown_f, "from_csv": got_f, "ok": ok})
            if not ok:
                bad.append(f"{label}：图上 {shown_f!r}，CSV 重算 {got_f!r}")
        if bad:
            raise FigureDataError(f"图 {fid} 的标注与随图导出的 CSV 不一致（不生成结果包）：" + "；".join(bad))
        return out

    def s8_check(self, base, data, n_points, series):
        svg = Path(f"{base}.svg").read_text(encoding="utf-8")
        checks = {"svg_text_elements": "<text" in svg, "csv_rows_match": len(data) == n_points,
                  "font_size_ok": plt.rcParams["font.size"] == self.p["font_size_pt"],
                  "demo_watermark_ok": (not self.demo) or ("DEMO" in svg)}
        if series:
            checks["grayscale"] = gray_check(series)["ok"]
        checks["passed"] = all(checks.values())
        return checks


# ---------------------------------------------------------------- 标准图谱
def _rep_cols(df) -> list:
    return sorted([c for c in df.columns if re.fullmatch(r"oof_rep\d+", str(c))], key=lambda c: int(c[7:]))


def _n_repeats_from_split(r) -> int | None:
    m = re.search(r"×\s*(\d+)\s*次重复", str(r.get("split") or ""))
    return int(m.group(1)) if m else None


def _keep_text_clear(fig, ax, txt, x, y, hw=None, max_steps=12):
    """标注框不得压住任何数据点或误差棒：有重叠就把 y 轴上限每次抬高 8%（标注固定在坐标区左上角）。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = float(hw or 0.0)
    lo_, hi_ = float(np.nanmin([x.min(), y.min()])), float(np.nanmax([x.max(), y.max()]))
    diag = np.linspace(lo_, hi_, 60)                       # 1:1 参考线也不能被压住
    pts = np.column_stack([np.r_[x, x, x, diag], np.r_[y, y - h, y + h, diag]])
    for _ in range(max_steps):
        fig.tight_layout()                                  # 与保存时同样的版面再判断
        fig.canvas.draw()
        bb = txt.get_window_extent().expanded(1.03, 1.08)
        d = ax.transData.transform(pts)
        if not np.any((d[:, 0] >= bb.x0) & (d[:, 0] <= bb.x1) & (d[:, 1] >= bb.y0) & (d[:, 1] <= bb.y1)):
            return
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))


def fig_parity(fw: FigureWriter, t, r, oof: pd.DataFrame, i=1, reps: np.ndarray | None = None):
    """reps：(n, R) 各次重复的折外预测，第 1 列必须就是图中各点（oof["oof"]）。"""
    T, N = fw.T, fw.names
    fig, ax = fw.new("single", 76)
    y, p = oof["actual"].to_numpy(float), oof["oof"].to_numpy(float)
    if reps is not None:
        reps = np.asarray(reps, float)
        if reps.ndim != 2 or reps.shape[0] != len(y) or not _same(reps[:, 0], p):
            raise FigureDataError(f"「{t}」各次重复的折外预测与 oof 文件对不上，不能作为图的源数据。")
    hw = r.get("cvplus_half_width")
    c = colors()["roles"]
    ax.grid(True, zorder=0, alpha=0.8)
    lo, hi = float(np.nanmin([y.min(), p.min()])), float(np.nanmax([y.max(), p.max()]))
    pad = 0.04 * (hi - lo) if hi > lo else 1.0
    d_lo, d_hi = lo - pad, hi + pad
    if hw is not None:
        ax.fill_between([d_lo, d_hi], [d_lo - hw, d_hi - hw], [d_lo + hw, d_hi + hw],
                        color=c["interval"], alpha=0.14, lw=0, zorder=1)
        eb_alpha = 0.20 if len(y) > 100 else 0.50
        eb_lw = 0.35 if len(y) > 100 else 0.55
        ax.errorbar(y, p, yerr=hw, fmt="none", ecolor=c["interval"], elinewidth=eb_lw, alpha=eb_alpha, zorder=2)
    pt_s = 12 if len(y) > 150 else 18
    pt_a = 0.62 if len(y) > 150 else 0.84
    ax.scatter(y, p, s=pt_s, color=c["prediction"], alpha=pt_a, edgecolors="#FFFFFF", linewidths=0.35, zorder=3)
    ax.plot([d_lo, d_hi], [d_lo, d_hi], "--", color="#374151", lw=0.9, zorder=2.5)
    ax.set_xlim(d_lo, d_hi)
    unit = N.unit(t)
    us = f" {unit}" if unit else ""
    sep = T["sep"]
    m1 = _reg_metrics(y, p)
    data = pd.DataFrame({"actual": y, "oof_pred": p, "interval_half_width": hw})
    verify = [("R2（第 1 次重复）", m1["R2"], lambda d: _reg_metrics(d["actual"], d["oof_pred"])["R2"]),
              ("RMSE（第 1 次重复）", m1["RMSE"], lambda d: _reg_metrics(d["actual"], d["oof_pred"])["RMSE"])]
    R = reps.shape[1] if reps is not None else (_n_repeats_from_split(r) or 1)
    lines = [N.name(t)]
    if R > 1:
        lines += [T["rep1"], f"    R² = {m1['R2']:.3f}{sep}RMSE = {_num(m1['RMSE'])}{us}"]
    else:
        lines.append(f"R² = {m1['R2']:.3f}{sep}RMSE = {_num(m1['RMSE'])}{us}")
    cm = r.get("champion_metrics") or {}
    if reps is not None and R > 1:
        for j in range(R):
            data[f"oof_rep{j + 1}"] = reps[:, j]

        def _stat(key, how):
            def f(d):
                vals = [_reg_metrics(d["actual"], d[cc])[key] for cc in _rep_cols(d)]
                return float(np.mean(vals)) if how == "mean" else float(np.std(vals, ddof=1))
            return f
        stats = {(k, h): _stat(k, h)(data) for k in ("R2", "RMSE") for h in ("mean", "sd")}
        lines += [T["reps"].format(R=R),
                  f"    R² = {stats['R2', 'mean']:.3f} ± {stats['R2', 'sd']:.3f}{sep}"
                  f"RMSE = {_num(stats['RMSE', 'mean'])} ± {_num(stats['RMSE', 'sd'], 2)}{us}"]
        for (k, h), v in stats.items():
            verify.append((f"{k}（{R} 次重复{'均值' if h == 'mean' else '标准差'}）", v, _stat(k, h)))
        # 与模型卡、结果页里的指标是同一个数（各次重复取均值）
        for k in ("R2", "RMSE"):
            if cm.get(k) is not None:
                verify.append((f"{k}（{R} 次重复均值，对照 results.json）", float(cm[k]), _stat(k, "mean")))
    elif R > 1 and cm.get("R2") is not None:
        lines += [T["reps_nosd"].format(R=R), f"    R² = {cm['R2']:.3f}{sep}RMSE = {_num(cm.get('RMSE'))}{us}"]
    cov = ((r.get("nested") or {}).get("coverage") or {}).get("coverage")
    lines.append(f"N = {r['n']}{sep}G = {r['G']}")
    if hw is not None:
        lines.append(T["nominal"] + (T["cov"].format(c=cov * 100) if cov is not None else T["cov_none"]))
    ax.set_xlabel(N.with_unit(T["measured"], t))
    ax.set_ylabel(N.with_unit(T["oof"], t))
    txt = ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=fw.p["tick_size_pt"],
                  linespacing=1.3, bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#D1D5DB", lw=0.45, alpha=0.92))
    _keep_text_clear(fig, ax, txt, y, p, hw)
    parts = caption4(T, T["cap_parity"].format(split=r.get("split", "")),
                     T["part_join"].join(x.strip() for x in lines[1:]), T["i_parity"], T["n_parity"])
    return fw.save(fig, ax, f"fig1_parity_{_s(t)}", "①折外实测–预测", data,
                   T["cap_parity"].format(split=r.get("split", "")), len(y), target=t, verify=verify, parts=parts)


def fig_residual(fw, t, r, oof):
    T, N = fw.T, fw.names
    fig, ax = fw.new("single", 72)
    res = oof["actual"] - oof["oof"]
    ax.grid(True, zorder=0, alpha=0.8)
    s_res = float(np.std(res, ddof=1)) if len(res) > 1 else float("nan")
    if np.isfinite(s_res) and s_res > 0:
        ax.axhspan(-s_res, s_res, color="#6B7280", alpha=0.08, lw=0, zorder=1)
    pt_s = 12 if len(res) > 150 else 18
    pt_a = 0.62 if len(res) > 150 else 0.84
    ax.scatter(oof["oof"], res, s=pt_s, color=colors()["roles"]["prediction"], alpha=pt_a,
               edgecolors="#FFFFFF", linewidths=0.35, zorder=3)
    ax.axhline(0, color="#374151", lw=0.9, ls="--", zorder=2)
    ax.set_xlabel(N.with_unit(T["oof"], t))
    ax.set_ylabel(N.with_unit(T["residual"], t))
    data = pd.DataFrame({"actual": oof["actual"], "oof_pred": oof["oof"], "residual": res, "group": oof["group"]})
    scale = max(float(np.nanmax(np.abs(oof["actual"]))), 1e-300)
    verify = [("残差 = 实测 − 预测（最大偏差 / 量级）", 0.0,
               lambda d: float(np.nanmax(np.abs(d["residual"] - (d["actual"] - d["oof_pred"])))) / scale
               if len(d) else 0.0)]
    m_res = float(np.mean(res))
    verify += [("残差均值（图注）", m_res, lambda d: float(np.mean(d["residual"]))),
               ("残差标准差（图注）", s_res, lambda d: float(np.std(d["residual"], ddof=1)) if len(d) > 1 else np.nan)]
    unit = N.unit(t)
    us = f" {unit}" if unit else ""
    parts = caption4(T, T["cap_resid"], T["r_resid"].format(m=_num(m_res), s=_num(s_res), u=us, n=len(data)),
                     T["i_resid"], T["n_resid"])
    return fw.save(fig, ax, f"fig2_residual_{_s(t)}", "②残差诊断", data, T["cap_resid"], len(data), target=t,
                   verify=verify, parts=parts)


def _wrap_label(s: str, width: int = 22) -> str:
    """按显示宽度（中文算 2、西文算 1）折行，在空格后和「（」前断开，不在单词中间断（V3.1：V3.0 中并列集成的
    长名字把排行图的绘图区挤成右侧一窄条）；末尾的「 *」粘在最后一行，不单独成行。"""
    s = str(s)
    star = ""
    if s.endswith(" *"):
        s, star = s[:-2], " *"
    w = lambda x: sum(2 if ord(ch) > 0x2E80 else 1 for ch in x)   # noqa: E731
    if w(s + star) <= width:
        return s + star
    parts, cur = [], ""
    for tok in [x for x in re.split(r"(?<= )|(?=（)", s) if x]:
        if cur.strip() and w((cur + tok).rstrip()) > width:
            parts.append(cur.rstrip())
            cur = tok.lstrip()
        else:
            cur += tok
        while w(cur) > width:                          # 单个片段本身过长：硬折
            k, acc = 0, 0
            while k < len(cur) and acc + (2 if ord(cur[k]) > 0x2E80 else 1) <= width:
                acc += 2 if ord(cur[k]) > 0x2E80 else 1
                k += 1
            parts.append(cur[:k])
            cur = cur[k:]
    if cur:
        parts.append(cur.rstrip())
    out = [p for p in parts if p]
    if star and out:
        out[-1] = out[-1] + star
    return "\n".join(out) if out else star.strip()


def fig_leaderboard(fw, t, r):
    T, N = fw.T, fw.names
    lb = pd.DataFrame(r["leaderboard"])
    key = "RMSE" if r["task"] == "regression" else "Brier"
    lb = lb[lb["status"] == "ok"].dropna(subset=[key]).sort_values(key)
    names = [m if fw.lang == "zh" else _model_en(c, r) for m, c in zip(lb["模型"], lb["cid"])]
    mem_n = len((r.get("ensemble") or {}).get("members") or [])
    disp = []
    for m, c in zip(names, lb["cid"]):
        if c == "ensemble" and mem_n:
            short = f"并列集成（{mem_n} 模型）" if fw.lang == "zh" else f"Tie ensemble ({mem_n})"
        else:
            short = m
        disp.append(_wrap_label(f"{short}{' *' if c in r['decision']['tie_set'] else ''}", 22))
    n_lines = sum(x.count("\n") + 1 for x in disp)
    width_key = "onehalf" if len(lb) >= 8 or any(len(x) > 16 for x in disp) else "single"
    fig, ax = fw.new(width_key, max(76, 6.2 * n_lines + 22))
    # 多种子稳定性运行的排行榜没有逐折标准差：不画误差线、不写「± 标准差」，CSV 留空（不得填 0 冒充「无波动」）
    sd = lb.get(f"{key}_fold_sd", pd.Series(np.nan, index=lb.index))
    has_sd = bool(sd.notna().any())
    tie_set = set(r["decision"].get("tie_set") or [])
    cols = []
    for c in lb["cid"]:
        if c == r["decision"]["final"]:
            cols.append(colors()["roles"]["champion"])
        elif c == "baseline":
            cols.append("#9CA3AF")
        elif c in tie_set:
            cols.append(colors()["roles"]["prediction"])
        else:
            cols.append("#5B8DB8")
    ax.grid(axis="x", zorder=0, alpha=0.8)
    vals = lb[key].to_numpy(float)
    svals = sd.fillna(0).to_numpy(float) if has_sd else np.zeros(len(lb))
    ax.barh(range(len(lb)), vals, xerr=svals if has_sd else None, color=cols, height=0.62,
            edgecolor="#FFFFFF", linewidth=0.35, zorder=3,
            error_kw={"ecolor": "#374151", "elinewidth": 0.65, "capsize": 1.6, "capthick": 0.6})
    xmax = float(np.nanmax(vals + svals)) if len(vals) else 1.0
    base = r["baseline"].get(key)
    if base is not None:
        xmax = max(xmax, float(base))
        ax.axvline(base, color="#6B7280", ls=":", lw=0.9, zorder=2)
    for idx_bar, (v, sv) in enumerate(zip(vals, svals)):
        ax.text(v + sv + 0.018 * xmax, idx_bar, _num(v), va="center", ha="left",
                fontsize=max(5, fw.p["tick_size_pt"] - 0.5), color="#374151")
    ax.set_xlim(0, xmax * 1.18)
    ax.set_yticks(range(len(lb)))
    ax.set_yticklabels(disp)
    xl = N.with_unit(key, t) if key == "RMSE" else key
    ax.set_xlabel(xl + (T["lb_sd"] if has_sd else ""))
    ax.invert_yaxis()
    data = lb[["cid", "模型", key]].assign(label=names, fold_sd=sd.to_numpy(),
                                          **{f"baseline_{key}": base if base is not None else np.nan})
    verify = []
    if base is not None:
        verify.append((f"基线虚线 {key}", float(base), lambda d: float(d[f"baseline_{key}"].iloc[0])))
    final = r["decision"].get("final")
    unit = N.unit(t) if key == "RMSE" else ""
    us = f" {unit}" if unit else ""
    fin_rows = lb[lb["cid"] == final]
    if len(fin_rows):
        v_fin = float(fin_rows[key].iloc[0])
        fname = names[list(lb["cid"]).index(final)]
        verify.append((f"最终模型 {key}（图注）", v_fin,
                       lambda d, _c=final: float(d.loc[d["cid"] == _c, key].iloc[0])))
        res_txt = (T["r_lb"].format(name=fname, k=key, v=_num(v_fin), b=_num(float(base)), u=us) if base is not None
                   else T["r_lb_nobase"].format(name=fname, k=key, v=_num(v_fin), u=us))
    else:
        res_txt = "—"
    parts = caption4(T, T["cap_lb"], res_txt, T["i_lb"], T["n_lb"])
    return fw.save(fig, ax, f"fig3_leaderboard_{_s(t)}", "③模型排行", data, T["cap_lb"], len(data), target=t,
                   verify=verify, parts=parts)


def fig_importance(fw, t, r):
    T, N = fw.T, fw.names
    imp = pd.DataFrame(r["importance"]).head(12)
    key = "RMSE" if r["task"] == "regression" else "Brier"
    ylabs = [_wrap_label(N.name(f), 20) for f in imp["feature"]]
    width_key = "onehalf" if any(len(x) > 14 for x in ylabs) else "single"
    fig, ax = fw.new(width_key, max(66, 7.2 * len(imp) + 20))
    ax.grid(axis="x", zorder=0, alpha=0.8)
    vals = imp["importance"].to_numpy(float)
    errs = imp["std"].fillna(0).to_numpy(float)
    bar_cols = [colors()["roles"]["champion"] if i == 0 else
                (colors()["roles"]["prediction"] if i < 3 else "#6B9AC4") for i in range(len(imp))]
    ax.barh(range(len(imp)), vals, xerr=errs, color=bar_cols, height=0.60, edgecolor="#FFFFFF",
            linewidth=0.35, zorder=3,
            error_kw={"ecolor": "#374151", "elinewidth": 0.65, "capsize": 1.6, "capthick": 0.6})
    xmax = float(np.nanmax(vals + errs)) if len(vals) else 1.0
    if xmax > 0:
        for i_b, (v, ev) in enumerate(zip(vals, errs)):
            ax.text(max(0.0, v) + ev + 0.02 * xmax, i_b, _num(v), va="center", ha="left",
                    fontsize=max(5, fw.p["tick_size_pt"] - 0.5), color="#374151")
        ax.set_xlim(min(0.0, float(np.nanmin(vals - errs)) * 1.1), xmax * 1.20)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels(ylabs)
    ax.invert_yaxis()
    xl = T["imp"].format(k=key)
    ax.set_xlabel(N.with_unit(xl, t) if key == "RMSE" else xl)
    data = imp[["feature", "importance", "std"]].assign(label=[N.name(f) for f in imp["feature"]])
    k = min(3, len(imp))
    method = T["cap_imp"].replace(CAUSAL, "").replace(CAUSAL_EN, "").strip()
    parts = caption4(T, method, T["r_imp"].format(k=k, names=("、" if fw.lang == "zh" else ", ").join(
        N.name(f) for f in imp["feature"].head(k))), T["i_imp"], CAUSAL if fw.lang == "zh" else CAUSAL_EN)
    return fw.save(fig, ax, f"fig4_importance_{_s(t)}", "④置换重要性", data, T["cap_imp"], len(imp), target=t,
                   parts=parts)


def fig_ale(fw, t, r):
    """CSV 为长表：layer = curve（ALE 曲线）/ data（底部短线 = 训练数据）/ sparse_region（灰色区域 [x, x_end]）。"""
    T, N = fw.T, fw.names
    out = []
    for f, a in (r.get("ale") or {}).items():
        if len(out) >= 2:
            break
        if not a.get("grid"):
            continue
        fig, ax = fw.new("single", 68)
        ax.grid(True, zorder=0, alpha=0.8)
        ax.axhline(0, color="#9CA3AF", ls=":", lw=0.7, zorder=1)
        ax.plot(a["grid"], a["ale"], color=colors()["roles"]["prediction"], lw=1.4,
                marker="o", ms=3.0, mfc="#FFFFFF", mew=0.8, zorder=3)
        d = np.asarray(a["data"], float)
        rug_y = min(a["ale"]) - 0.06 * (np.ptp(a["ale"]) or 1)
        ax.plot(d, np.full_like(d, rug_y), "|", color="#4B5563", markersize=4, alpha=0.45, zorder=2)
        lo, hi = np.quantile(d, [0.05, 0.95])
        g0, g1 = min(a["grid"]), max(a["grid"])
        ax.axvspan(g0, lo, color="#E5E7EB", alpha=0.55, lw=0, zorder=1)
        ax.axvspan(hi, g1, color="#E5E7EB", alpha=0.55, lw=0, zorder=1)
        ax.set_xlabel(N.axis(f))
        ax.set_ylabel(N.with_unit(T["ale_y"].format(name=N.name(t)), t))
        curve = pd.DataFrame({"layer": "curve", "x": a["grid"], "y": a["ale"], "n": a["n"], "x_end": np.nan})
        rug = pd.DataFrame({"layer": "data", "x": d, "y": rug_y, "n": np.nan, "x_end": np.nan})
        sparse = pd.DataFrame({"layer": "sparse_region", "x": [g0, hi], "y": np.nan, "n": np.nan, "x_end": [lo, g1]})
        data = pd.concat([curve, rug, sparse], ignore_index=True)
        verify = [("稀疏区左边界（训练数据 5% 分位）", float(lo),
                   lambda dd: float(np.quantile(dd.loc[dd["layer"] == "data", "x"], 0.05))),
                  ("稀疏区右边界（训练数据 95% 分位）", float(hi),
                   lambda dd: float(np.quantile(dd.loc[dd["layer"] == "data", "x"], 0.95)))]
        rng_ale = float(np.max(a["ale"]) - np.min(a["ale"]))
        verify.append(("ALE 变化幅度（图注）", rng_ale,
                       lambda dd: float(np.ptp(dd.loc[dd["layer"] == "curve", "y"].to_numpy(float)))))
        unit = N.unit(t)
        method = T["cap_ale"].replace(CAUSAL, "").replace(CAUSAL_EN, "").strip()
        parts = caption4(T, method, T["r_ale"].format(f=N.name(f), v=_num(rng_ale), u=f" {unit}" if unit else ""),
                         T["i_ale"], CAUSAL if fw.lang == "zh" else CAUSAL_EN)
        out.append(fw.save(fig, ax, f"fig5_ale_{_s(t)}_{_s(f)}", "⑤ALE 响应图", data, T["cap_ale"],
                           len(data), target=t, verify=verify, parts=parts))
    return out


def fig_pareto(fw, opt: dict, targets: list):
    """CSV 含每个候选点的工艺参数、各目标预测值与区间、适用域、是否在前沿、是否被推荐。"""
    T, N = fw.T, fw.names
    c = opt["candidates"]
    a, b = targets[:2]
    dirs = opt.get("directions") or {a: "max", b: "max"}
    arr_a = "↑" if dirs.get(a, "max") == "max" else "↓"
    arr_b = "↑" if dirs.get(b, "max") == "max" else "↓"
    fig, ax = fw.new("onehalf", 78)
    ax.grid(True, zorder=0, alpha=0.8)
    inside = c["domain"] == "域内"
    # 灰色与浅蓝 L* 只差约 12（< 15）：域外点改用 × 标记，灰度打印时靠形状区分（S8）
    ax.scatter(c.loc[~inside, f"{a}_pred"], c.loc[~inside, f"{b}_pred"], s=9, color="#CCCCCC", marker="x",
               linewidths=0.6, alpha=0.65, label=T["edge"], zorder=2)
    ax.scatter(c.loc[inside, f"{a}_pred"], c.loc[inside, f"{b}_pred"], s=9, color="#56B4E9", alpha=0.50,
               edgecolors="none", label=T["inside"], zorder=2.5)
    fr = opt["front"]
    fr_sorted = fr.sort_values(f"{a}_pred")
    if len(fr_sorted) >= 2:
        ax.plot(fr_sorted[f"{a}_pred"], fr_sorted[f"{b}_pred"], color="#D55E00", lw=0.85, alpha=0.65, zorder=3)
    ax.scatter(fr[f"{a}_pred"], fr[f"{b}_pred"], s=18, color="#D55E00", marker="s",
               edgecolors="#FFFFFF", linewidths=0.35, label=T["front"], zorder=3.5)
    rec = opt["recommend"]
    ax.scatter(rec[f"{a}_pred"], rec[f"{b}_pred"], s=44, facecolor="none", edgecolor="#000000", marker="o",
               linewidths=1.0, label=T["rec"], zorder=4)
    ax.set_xlabel(f"{N.with_unit(T['pred_of'].format(name=N.name(a)), a)} ({arr_a})")
    ax.set_ylabel(f"{N.with_unit(T['pred_of'].format(name=N.name(b)), b)} ({arr_b})")
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.88, edgecolor="#E5E7EB", loc="best")
    data = c.copy()
    data["pareto"] = data.index.isin(fr.index)
    data["recommended"] = data.index.isin(rec.index)
    if "score" in rec.columns:
        data["recommend_score"] = rec["score"].reindex(data.index)
    if fw.lang == "en":
        data["domain_label"] = data["domain"].map({"域内": "in-domain", "边缘": "edge", "外推": "extrapolation"}) \
            .fillna(data["domain"])
    data.insert(0, "candidate", range(1, len(data) + 1))
    series = [{"color": "#CCCCCC", "marker": "x"}, {"color": "#56B4E9", "marker": "o"},
              {"color": "#D55E00", "marker": "s"}, {"color": "#000000", "marker": "o-open"}]
    verify = [("Pareto 前沿点数", float(len(fr)), lambda d: float(d["pareto"].astype(bool).sum())),
              ("推荐点数", float(len(rec)), lambda d: float(d["recommended"].astype(bool).sum())),
              ("域内候选数", float(inside.sum()), lambda d: float((d["domain"] == "域内").sum()))]
    for col in (f"{a}_pred", f"{b}_pred"):
        if len(rec):
            verify.append((f"推荐点 {col} 之和", float(rec[col].sum()),
                           lambda d, _c=col: float(d.loc[d["recommended"].astype(bool), _c].sum())))
    parts = caption4(T, T["cap_pareto"].format(seed=opt["seed"]),
                     T["r_pareto"].format(a=int(inside.sum()), b=len(fr), c=len(rec)), T["i_pareto"], T["n_pareto"])
    return fw.save(fig, ax, "fig9_pareto", "⑨多目标 Pareto", data, T["cap_pareto"].format(seed=opt["seed"]),
                   len(data), series=series, verify=verify, parts=parts)


def fig_chain(fw, chain: dict):
    T, N = fw.T, fw.names
    rows = [(s, t, m["R2"]) for s in ("stage1", "stage2", "stage3") for t, m in chain["metrics"].get(s, {}).items()]
    if not rows:
        return None
    data = pd.DataFrame(rows, columns=["stage", "target", "R2"])
    fig, ax = fw.new("double", 70)
    cmap = {"stage1": "#0072B2", "stage2": "#E69F00", "stage3": "#009E73"}
    # 二、三级颜色 L* 只差约 13（< 15）：三级柱加斜线填充，灰度打印时可区分（S8；填充对柱状图相当于线型）
    hatch = {"stage1": "", "stage2": "", "stage3": "////"}
    bars = ax.bar(range(len(data)), data["R2"], color=[cmap[s] for s in data["stage"]], edgecolor="#FFFFFF",
                  linewidth=0.3)
    for bar, s in zip(bars, data["stage"]):
        bar.set_hatch(hatch[s])
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([N.name(x) for x in data["target"]], rotation=60, ha="right")
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_ylabel(T["chain_y"])
    from matplotlib.patches import Patch
    # 图例放在坐标区上方居中（V3.1：V3.0 放在右上角，会盖住最后一根柱子）
    ax.legend(handles=[Patch(facecolor=cmap[s], hatch=hatch[s], edgecolor="#FFFFFF", label=T[s])
                       for s in ("stage1", "stage2", "stage3") if s in set(data["stage"])], frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_ylim(top=max(1.0, float(data["R2"].max()) * 1.02))
    data["label"] = [N.name(x) for x in data["target"]]
    series = [{"color": cmap[s], "marker": "s", "linestyle": hatch[s] or "solid"} for s in ("stage1", "stage2", "stage3")]
    lo_r2, hi_r2 = float(data["R2"].min()), float(data["R2"].max())
    verify = [("全链 R² 最小值（图注）", lo_r2, lambda d: float(d["R2"].min())),
              ("全链 R² 最大值（图注）", hi_r2, lambda d: float(d["R2"].max()))]
    parts = caption4(T, T["cap_chain"].format(method=chain["method"]),
                     T["r_chain"].format(lo=f"{lo_r2:.3f}", hi=f"{hi_r2:.3f}"), T["i_chain"], T["n_chain"])
    return fw.save(fig, ax, "fig10_chain", "⑩DAG 全链折外预测", data,
                   T["cap_chain"].format(method=chain["method"]), len(data), series=series, verify=verify, parts=parts)


FIGURES = {"parity": fig_parity, "residual": fig_residual, "leaderboard": fig_leaderboard,
           "importance": fig_importance, "ale": fig_ale, "pareto": fig_pareto, "chain": fig_chain}


def _s(x):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(x))


# ---------------------------------------------------------------- 各次重复的折外预测
def load_oof_repeats(run_dir: Path, t: str, r: dict, oof: pd.DataFrame) -> np.ndarray | None:
    """(n, R)：第 1 列与 oof 文件逐位相同才返回，否则 None。
    新运行读 oof_reps_<目标>.csv；V3.1.0 及更早的运行从 stages/ 里冠军（或并列集成各成员）的 S5 检查点重建。"""
    p = run_dir / f"oof_reps_{_s(t)}.csv"
    ref = oof["oof"].to_numpy(float)
    arr = None
    if p.exists():
        df = _read_csv(p)
        cols = _rep_cols(df)
        if cols and len(df) == len(ref):
            arr = df[cols].to_numpy(float)
    if arr is None:
        final = (r.get("decision") or {}).get("final")
        members = (r.get("ensemble") or {}).get("members") if final == "ensemble" else [final]
        mats = []
        for cid in members or []:
            f = run_dir / "stages" / f"{_s(t)}__S5__{_s(cid)}.npz"
            if not f.exists():
                return None
            with np.load(f, allow_pickle=False) as z:
                if "oof" not in z.files:
                    return None
                mats.append(np.asarray(z["oof"], float))
        if not mats:
            return None
        m = np.mean(mats, axis=0)            # 与流水线并列集成的算法相同：各成员折外预测逐次重复取均值
        if m.ndim != 2 or m.shape[1] != len(ref):
            return None
        arr = m.T
    if arr.shape[1] < 1 or not _same(arr[:, 0], ref):
        return None
    arr = arr.copy()
    arr[:, 0] = ref                          # 第 1 列就是图中各点本身
    return arr


# ---------------------------------------------------------------- 结果包
def build_result_package(run_dir: str | Path, preset: str = "nature", workspace=None, overrides: list | None = None,
                         with_pareto: bool = True, progress=None, lang: str | None = None) -> dict:
    """五类文件：图（V3.2 起分两部分：01_过程图/、02_结果图/）、model_card.md、run_manifest.json + decision_log.jsonl、
    methods_zh/en.md、source_data.xlsx；另有 出图日志.md 与两个目录各自的 图注.md（固定四段图注）。
    被拦截或未放行的目标只输出拦截诊断书与体检报告，不出拟合图，也不出过程图。
    progress(f, msg)：可选进度回调（V3.1：结果包改由后台工作进程生成，界面显示进度，不再整页卡住）。
    lang：图中文字 zh / en；None 时取工作区出图设置（ledger/figure_labels.yaml）。
    02_结果图中任何一张图的标注与其 CSV 对不上即抛 FigureDataError，不生成 zip；
    01_过程图某张图数据不足或核对失败只跳过该图并写入出图日志（不中断）。"""
    from . import process_figures as PF
    from .core.report import methods, model_card, warnings_of

    def _p(f, msg):
        if progress is not None:
            try:
                progress(float(f), msg)
            except Exception:  # noqa: BLE001 —— 进度汇报失败不影响出图
                pass
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    settings = load_figure_settings(workspace)
    lang = lang if lang in TXT else settings["language"]
    names = Names(lang, settings["columns"])
    T = TXT[lang]
    pkg = run_dir / "result_package"
    if pkg.exists():
        shutil.rmtree(pkg)
    figs = pkg / PF.PART2
    figs.mkdir(parents=True)
    pfigs = pkg / PF.PART1
    pfigs.mkdir(parents=True)
    from .core.pipeline import Workspace
    led = Workspace(workspace).ledger()
    released = {}
    all_figs = []
    proc_figs = []
    flog = PF.FigureLog()
    pcfg = PF.load_cfg()
    oof_tables = {}
    ov = {(o["target"], o["gate"]) for o in led.overrides(man["run_id"])} | set(overrides or [])
    n_t = max(len(results), 1)

    def _register(recs, pk_id):
        for rec in recs:
            led.add_figure(id=f"{man['run_id']}:{rec['figure_id']}", run_id=man["run_id"], kind=rec["kind"],
                           preset=preset, png_sha256=rec["sha256"]["png"], svg_sha256=rec["sha256"]["svg"],
                           csv_sha256=rec["sha256"]["csv"], package_ids=json.dumps([pk_id]),
                           dataset_id=man["dataset_id"])
    for k, (t, r) in enumerate(results.items()):
        _p(0.02 + 0.80 * k / n_t, f"出图：{t}（{k + 1}/{n_t}）")
        unreleased = [g["gate"] for g in r.get("gates", []) if g["level"] == "release" and (t, g["gate"]) not in ov]
        hard = [g["gate"] for g in r.get("gates", []) if g["level"] == "hard"]
        released[t] = not (r.get("blocked") or unreleased or hard)
        oof_path = run_dir / f"oof_{_s(t)}.csv"
        if oof_path.exists():
            oof = _read_csv(oof_path)
            reps = load_oof_repeats(run_dir, t, r, oof) if r.get("task") == "regression" and "oof" in oof else None
            tab = oof.copy()
            if reps is not None and reps.shape[1] > 1:
                for j in range(reps.shape[1]):
                    tab[f"oof_rep{j + 1}"] = reps[:, j]
            oof_tables[t] = tab
        else:
            oof, reps = None, None
        if not released[t]:
            if r.get("block_report"):
                (pkg / f"block_report_{_s(t)}.md").write_text(r["block_report"]["markdown"], encoding="utf-8")
            else:
                (pkg / f"not_released_{_s(t)}.md").write_text(
                    f"# 未放行：{t}\n\n" + "\n".join(f"- {g['gate']}：{g['text']}" for g in r["gates"]
                                                     if g["level"] in ("release", "hard")), encoding="utf-8")
            why = "被拦截" if r.get("blocked") or hard else "可靠门未放行（" + "、".join(unreleased) + "）"
            flog.skip(PF.PART2, t, "全部结果图", f"{why}：只输出拦截诊断书 / 未放行说明，不出结果图")
            flog.skip(PF.PART1, t, "全部过程图", f"{why}：过程图含拟合与残差，同样不输出")
            continue
        pk = r.get("package") or {}
        meta = {"run_id": man["run_id"], "dataset_id": man["dataset_id"], "dataset_hash": man["dataset_hash"],
                "package_id": pk.get("id"), "package_sha256": pk.get("sha256"), "validation": r.get("split"),
                "protocol": man.get("protocol", "V3")}
        warns = warnings_of(r) + [T["override"].format(g=g) for (tt, g) in ov if tt == t]
        # ---- 02_结果图（V3.1.1 的标准图谱原样保留，另加 ⑬ 预测场）----
        fw = FigureWriter(figs, preset, {**meta, "part": PF.PART2}, bool(man.get("is_demo")), warns, lang=lang,
                          names=names)
        if r["task"] == "regression":
            fig_parity(fw, t, r, oof, reps=reps)
            fig_residual(fw, t, r, oof)
        fig_leaderboard(fw, t, r)
        fig_importance(fw, t, r)
        fig_ale(fw, t, r)
        for rec in fw.records:
            flog.ok(PF.PART2, t, rec)
        _p(0.02 + 0.80 * (k + 0.4) / n_t, f"出图：{t} · 过程图")
        ctx = PF.load_context(run_dir, man, t, r, oof, reps, workspace, lang, names)
        PF._run(PF.fig_field, flog, PF.PART2, t, "⑬预测场等值线", fw, ctx, pcfg)
        all_figs += fw.records
        _register(fw.records, pk.get("id"))
        # ---- 01_过程图 ----
        fwp = FigureWriter(pfigs, preset, {**meta, "part": PF.PART1, "process_cfg_sha256": pcfg["_sha256"],
                                           "training_matrix": ctx.x_note}, bool(man.get("is_demo")), warns,
                           lang=lang, names=names)
        PF.process_figures_for_target(fwp, ctx, pcfg, flog)
        proc_figs += fwp.records
        _register(fwp.records, pk.get("id"))
    if not any(r.get("part") == PF.PART1 and r.get("kind", "").startswith("P5") for r in proc_figs):
        flog.skip(PF.PART1, "—", "P5 PINN 网络结构图",
                  "本次运行的放行模型中没有 PINN（PINN 未上场或未当选：只有声明并启用了物理方程项的目标 PINN 才上场，"
                  "见 config/pinn/physics.yaml 与运行的规划记录）。结构图只取决于网络设计：也可用 "
                  "scripts/draw_pinn_architecture.py --design <设计.yaml> 单独绘制（示例 config/pinn/example_jet_field.yaml）")
    regs = [t for t, r in results.items() if released.get(t) and r["task"] == "regression" and r.get("package")]
    if with_pareto and len(regs) >= 2:
        _p(0.84, "出图：多目标 Pareto")
        try:
            from .core.optimize import optimize
            from .core.predict import LoadedModel
            models = {t: LoadedModel(results[t]["package"]["path"], workspace) for t in regs[:2]}
            ranges: dict = {}
            for _lm in models.values():
                for _c, _v in _lm.training_ranges().items():
                    if _c not in ranges:
                        ranges[_c] = [float(_v[0]), float(_v[1])]
                    else:
                        ranges[_c] = [max(ranges[_c][0], float(_v[0])), min(ranges[_c][1], float(_v[1]))]
                        if ranges[_c][0] > ranges[_c][1]:
                            ranges[_c] = [float(_v[0]), float(_v[1])]
            existing = pd.DataFrame()
            dirs = {t: "max" for t in regs[:2]}
            opt = optimize(models, dirs, {c: tuple(v) for c, v in ranges.items()},
                           existing, seed=int(man["seeds"]["master_seed"]) % (2 ** 31), n_candidates=1024)
            opt["directions"] = dirs
        except Exception as e:  # noqa: BLE001 —— 只有「算不出候选」才跳过；出图与核对失败照常报错
            (pkg / "pareto_skipped.txt").write_text(f"{type(e).__name__}: {e}", encoding="utf-8")
            flog.skip(PF.PART2, "、".join(regs[:2]), "⑨多目标 Pareto", f"算不出候选：{type(e).__name__}: {e}")
        else:
            fw = FigureWriter(figs, preset, {"run_id": man["run_id"], "dataset_id": man["dataset_id"],
                                             "dataset_hash": man["dataset_hash"], "part": PF.PART2},
                              bool(man.get("is_demo")), [], lang=lang, names=names)
            fig_pareto(fw, opt, regs[:2])
            all_figs += fw.records
            for rec in fw.records:
                flog.ok(PF.PART2, "、".join(regs[:2]), rec)
    else:
        flog.skip(PF.PART2, "—", "⑨多目标 Pareto", "放行的回归目标少于 2 个" if with_pareto else "本次导出未要求")
    if man.get("chain_cv") and man["chain_cv"].get("metrics"):
        fw = FigureWriter(figs, preset, {"run_id": man["run_id"], "dataset_id": man["dataset_id"],
                                         "dataset_hash": man["dataset_hash"], "part": PF.PART2},
                          bool(man.get("is_demo")), [], lang=lang, names=names)
        if fig_chain(fw, man["chain_cv"]):
            all_figs += fw.records
            for rec in fw.records:
                flog.ok(PF.PART2, "—", rec)
    else:
        flog.skip(PF.PART2, "—", "⑩DAG 全链折外预测", "本次运行没有级联链（通用数据或无批次列）")
    _p(0.90, "写图注与出图日志")
    (figs / "图注.md").write_text(PF.captions_markdown(all_figs, f"{PF.PART2} · 图注（方法、结果、解读、说明）", lang),
                                 encoding="utf-8")
    (pfigs / "图注.md").write_text(PF.captions_markdown(proc_figs, f"{PF.PART1} · 图注（方法、结果、解读、说明）", lang),
                                  encoding="utf-8")
    (pkg / "出图日志.md").write_text(flog.markdown(), encoding="utf-8")
    (pkg / "figure_log.json").write_text(json.dumps(flog.rows, ensure_ascii=False, indent=1), encoding="utf-8")
    _p(0.92, "写模型卡、方法段落与源数据表")
    from .core import gates as GT
    results_eff = {}
    for _t, _r in results.items():
        _t_ov = [g for (tt, g) in ov if tt == _t]
        results_eff[_t] = {**_r, "grade": GT.effective_grade(_r, _t_ov)} if _t_ov else _r
    pk = {t: r.get("package") for t, r in results_eff.items() if r.get("package")}
    (pkg / "model_card.md").write_text(model_card(man, results_eff, None, pk), encoding="utf-8")
    shutil.copy2(run_dir / "run_manifest.json", pkg / "run_manifest.json")
    if (run_dir / "decision_log.jsonl").exists():
        shutil.copy2(run_dir / "decision_log.jsonl", pkg / "decision_log.jsonl")
    if (run_dir / "doctor_report.md").exists():
        shutil.copy2(run_dir / "doctor_report.md", pkg / "doctor_report.md")
    (pkg / "methods_zh.md").write_text(methods(man, results_eff, "zh"), encoding="utf-8")
    (pkg / "methods_en.md").write_text(methods(man, results_eff, "en"), encoding="utf-8")
    with pd.ExcelWriter(pkg / "source_data.xlsx", engine="openpyxl") as w:
        used_sheets: set[str] = set()

        def _uniq_sheet(stem: str, suffix: str) -> str:
            max_stem = 31 - len(suffix)
            cand = stem[:max_stem] + suffix
            idx = 2
            while cand in used_sheets:
                tag = f"_{idx}"
                cand = stem[:max_stem - len(tag)] + tag + suffix
                idx += 1
            used_sheets.add(cand)
            return cand

        if man.get("is_demo"):
            used_sheets.add("说明")
            pd.DataFrame({"说明": ["DEMO SYNTHETIC DATA — FOR SOFTWARE TESTING ONLY"]}).to_excel(w, sheet_name="说明", index=False)
        for t, r in results.items():
            if t in oof_tables:
                oof_tables[t].to_excel(w, sheet_name=_uniq_sheet(_s(t), "_oof"), index=False)
            pd.DataFrame(r.get("gates", [])).drop(columns=["details"], errors="ignore") \
                .to_excel(w, sheet_name=_uniq_sheet(_s(t), "_gates"), index=False)
        every = all_figs + proc_figs
        fig_tab = pd.DataFrame(every).drop(columns=["s8", "sha256", "annotations", "caption_parts"], errors="ignore")
        for key in ("method", "result", "interp", "note"):
            fig_tab[f"caption_{key}"] = [(f.get("caption_parts") or {}).get(key, "") for f in every]
        fig_tab.to_excel(w, sheet_name="figures", index=False)
        ann = [{"figure_id": f["figure_id"], "part": f.get("part", ""), **a} for f in every
               for a in f.get("annotations") or []]
        if ann:
            pd.DataFrame(ann).to_excel(w, sheet_name="annotation_check", index=False)
        pd.DataFrame(flog.rows).to_excel(w, sheet_name="figure_log", index=False)
    s8_ok = all(f["s8"]["passed"] for f in all_figs + proc_figs)
    led.close()
    _p(0.97, "打包")
    # 先写临时文件再改名（V3.1）：打包到一半时界面不会把不完整的 zip 当成结果包提供下载
    tmp = shutil.make_archive(str(run_dir / f".tmp_result_package_{man['run_id']}"), "zip", pkg)
    zip_path = str(run_dir / f"result_package_{man['run_id']}.zip")
    os.replace(tmp, zip_path)
    return {"dir": str(pkg), "zip": zip_path, "figures": all_figs, "process_figures": proc_figs,
            "released": released, "s8_ok": s8_ok, "lang": lang, "figure_log": flog.rows,
            "process_errors": flog.errors}
