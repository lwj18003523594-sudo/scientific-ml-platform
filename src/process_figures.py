# -*- coding: utf-8 -*-
"""V3.2 两段式出图 · 01_过程图（训练过程与模型「思考过程」）+ 02_结果图新增的 ⑬ 预测场等值线图。

遵循 3.x 冻结线：只加图，不改流水线（S1–S8）、不改选模协议、不改 R1–R8 可靠门。
全部数据都取自运行目录里已经存在的文件，出图时不改动其中任何一个：
  - 签名模型包 packages/<目标>.mlpkg：最终模型、CV+ 保存的第 1 次重复各折模型（与折外预测同种子、同超参）、适用域统计量；
  - oof_<目标>.csv / oof_reps_<目标>.csv / split_<目标>.csv / stages/*.npz：折外预测、划分表、各候选的折外预测；
  - results.json：重要性排序、标签、留一法对照等。
训练数据矩阵从数据集版本库读取，并与模型包内的适用域统计量逐值核对；对不上时用适用域统计量反算（只含数值特征）。

规则：
  - 只出当前模型适用的图，不适用或数据不足的跳过并写入出图日志，不报错中断；
  - 每张图沿用 paper_v3.FigureWriter：600 dpi PNG + 可编辑 SVG（+ PDF）+ CSV + JSON，图幅 89 / 120 / 183 mm，
    Okabe–Ito 色盲友好配色，固定四段图注（方法、结果、解读、说明）；
  - 图上（含图注结果段）出现的每个数字都有 verify 核对项，从刚写出的 CSV 读回重算；
  - 过程图中任何一张核对失败只跳过这张图并在日志中记为「错误」，不影响其余图和结果包。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import paper_v3 as PV
from .core.policy import ROOT

plt = PV.plt
CFG_PATH = ROOT / "config" / "figure_presets" / "process_figures.yaml"
DEFAULTS = {"loocv_max_n": 30, "learning_curve_min_n": 60, "learning_curve_min_groups": 10,
            "learning_curve_fractions": [0.2, 0.4, 0.6, 0.8, 1.0], "validation_curve_min_n": 10,
            "loss_max_points": 100, "tree_max_depth_draw": 3, "top_k_features": 10, "shap_max_samples": 500,
            "waterfall_sample": "median", "waterfall_top_k": 8, "pdp_top_k": 2, "pdp_grid": 30, "pdp_ice_lines": 30,
            "gp_band_z": 1.959963984540054, "gp_grid": 100, "field_grid": 60}
BLUE, VERM, ORANGE, SKY, GREEN, GREY = "#0072B2", "#D55E00", "#E69F00", "#56B4E9", "#009E73", "#999999"
PART1, PART2 = "01_过程图", "02_结果图"


def load_cfg() -> dict:
    d = dict(DEFAULTS)
    if CFG_PATH.exists():
        d.update(yaml.safe_load(CFG_PATH.read_text(encoding="utf-8")) or {})
    d["_sha256"] = hashlib.sha256(CFG_PATH.read_bytes()).hexdigest() if CFG_PATH.exists() else ""
    return d


class Skip(Exception):
    """这张图对当前模型不适用或数据不足：跳过并写入日志（不是错误）。"""


# ---------------------------------------------------------------- 出图日志
class FigureLog:
    def __init__(self):
        self.rows: list = []

    def ok(self, part, target, md):
        self.rows.append({"part": part, "target": target, "figure": md["figure_id"], "kind": md["kind"],
                          "status": "已生成", "reason": ""})

    def skip(self, part, target, kind, reason, status="跳过"):
        self.rows.append({"part": part, "target": target, "figure": "", "kind": kind, "status": status,
                          "reason": str(reason)})

    @property
    def errors(self):
        return [r for r in self.rows if r["status"] == "错误"]

    def markdown(self) -> str:
        L = ["# 出图日志", "", "两段式出图（V3.2）：`01_过程图/` 证明模型训好了、收敛了、没有过拟合；"
             "`02_结果图/` 证明结果准、有用。不适用或数据不足的图跳过并在此说明原因；「错误」表示该图的数字核对未通过，"
             "已跳过且不影响其他图。", ""]
        for part in (PART1, PART2):
            rows = [r for r in self.rows if r["part"] == part]
            L += [f"## {part}", "", "| 目标 | 图 | 状态 | 文件 / 原因 |", "|---|---|---|---|"]
            for r in rows:
                L.append(f"| {r['target']} | {r['kind']} | {r['status']} | {r['figure'] or r['reason']} |")
            L.append("")
        n_ok = sum(r["status"] == "已生成" for r in self.rows)
        L.append(f"合计：已生成 {n_ok} 张，跳过 {sum(r['status'] == '跳过' for r in self.rows)} 项，"
                 f"错误 {len(self.errors)} 项。")
        return "\n".join(L) + "\n"


def captions_markdown(records: list, title: str, lang: str) -> str:
    T = PV.TXT[lang]
    lab = T["part_labels"]
    L = [f"# {title}", ""]
    for m in records:
        L += [f"## {m['figure_id']}（{m['kind']}）", ""]
        cp = m.get("caption_parts") or {}
        head = m["caption"].split(T["part_labels"]["method"])[0].strip() if cp else ""
        if head:
            L += [head, ""]
        for k in ("method", "result", "interp", "note"):
            L.append(f"- **{lab[k]}**：{cp.get(k, '')}")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- 文字（中文 / 英文）
PT = {
    "zh": {
        "train": "训练折", "val": "验证折", "val_fold": "各折验证曲线", "mean_of": "{K} 折均值",
        "iter_boost": "提升轮数", "iter_trees": "参与平均的树的数量", "iter_epoch": "训练轮次（epoch）",
        "loss_ann": "最后一轮（{K} 折均值）\n训练 RMSE = {a}{u}\n验证 RMSE = {b}{u}\n验证最低：第 {k} 轮（{c}{u}）",
        "best": "验证损失最低",
        "c_loss_m": "对模型包中 CV+ 保存的第 1 次重复各折模型（与折外预测同种子、同超参）逐轮计算训练折与验证折的 RMSE；"
                    "粗线为 {K} 折均值，细线为各折验证曲线。模型：{model}。",
        "c_loss_m_rf": "随机森林没有逐轮梯度下降，横轴是参与平均的树的数量；其余同上。",
        "c_loss_r": "最后一轮训练 RMSE = {a}{u}、验证 RMSE = {b}{u}（{K} 折均值）；验证损失最低出现在第 {k} 轮（{c}{u}）。",
        "c_loss_i": "训练与验证曲线都趋于平稳说明训练已收敛；若验证曲线越过最低点后明显回升、而训练曲线继续下降，提示过拟合。",
        "c_loss_n": "最后一轮各折验证预测合并后与流水线的折外预测逐值一致（已核对，最大相对偏差 {dev:.1e}）。",
        "pinn_y": "损失", "pinn_total": "总损失", "pinn_pde": "方程残差 L_PDE", "pinn_bc": "边界条件 L_BC",
        "pinn_data": "数据 L_Data", "pinn_train": "训练损失", "pinn_val": "验证损失",
        "c_pinn_m": "PINN 训练日志中逐轮记录的分项损失：方程残差（PDE）、边界条件（BC）、数据（Data）与总损失，对数纵轴。",
        "c_pinn_r": "最后一轮：{items}。",
        "c_pinn_i": "各分项同时下降并趋平说明物理约束与数据拟合都已收敛；某一项停滞或反弹时应调整该项的权重。",
        "c_pinn_n": "数值取自模型对象的 loss_history_，出图未做任何平滑。",
        "c_pinn_n2": "数据损失为标准化目标的均方误差；方程项与边界项为约束违反量的平均（乘权重前，全部满足时为 0）；"
                     "总损失 = 数据 + λ_PDE·方程 + λ_BC·边界。",
        "c_pinn_zero": "取值为 0 的轮次（约束全部满足）在对数纵轴上不显示：{items}。",
        "phys_x": "满足该规律的检查点比例（%）",
        "c_phys_m": "PINN 训练完成后，在训练范围外扩 10% 的输入空间内取 {n} 个未参与训练的 Sobol 检查点，"
                    "用自动微分逐条检验已声明的物理规律。实心：方程项（单调 / 凹凸 / 不等式）；斜线：边界项。模型：{model}。",
        "c_phys_r": "{k} 条可按比例检验的规律中，满足比例最低的是 {w}（{wp}%）。",
        "c_phys_i": "比例越接近 100% 说明模型在没有样品的区域也遵守该规律；明显低于 100% 时，数据与该规律存在冲突或权重 λ 不足，"
                    "应先复核这条规律在你的工艺窗口内是否成立。",
        "c_phys_n": "判为满足的容差为 {tol}（标准化单位）。",
        "c_phys_rms": "等式类规律以归一化残差的均方根表示：{items}。",
        "resid": "残差（实测 − 预测）", "count": "样品数", "normal": "同均值、同标准差的正态曲线", "oof": "折外预测值",
        "c_res_m": "第 1 次重复的折外残差：(a) 残差分布直方图（{b} 个等宽区间），叠加同均值、同标准差的正态曲线作形状参照；"
                   "(b) 残差对折外预测值。",
        "c_res_r": "残差均值 = {m}{u}，标准差 = {s}{u}，偏度 = {sk}（N = {n}）。",
        "c_res_i": "阅读方法：若直方图大致对称、以 0 为中心，且 (b) 中没有随预测值变化的趋势或喇叭形，说明误差以随机误差为主；"
                   "否则提示存在系统偏差或异方差。",
        "c_res_n": "正态曲线只作形状参照，不代表残差服从正态分布；逐批次检验（R5）见模型卡。",
        "fold": "折", "fold_rmse": "验证 RMSE", "fold_r2": "验证 R²", "repeat": "第 {r} 次重复",
        "base_x": "朴素基线（第 1 次重复）", "fold_mean": "全部折的均值", "abs_err": "绝对误差", "sample": "样品（按行号）",
        "loo_ref": "LOOCV 参考（{model}）",
        "c_cv_m": "按本次运行唯一的划分表（{split}）逐折计算最终模型的验证 RMSE 与 R²：每个点是某次重复中的一折，"
                  "实横线为全部 {nf} 折的均值，灰色 × 为同一折上朴素基线（训练折均值）的 RMSE。",
        "c_cv_m_loo": "留一交叉验证（{split}）：每折只留 1 个样品，柱高为该样品的绝对误差，灰色 × 为朴素基线的绝对误差。",
        "c_cv_r": "逐折 RMSE = {m} ± {s}{u}（均值 ± 标准差，{nf} 折）；逐折 R² 中位数 = {r2}。",
        "c_cv_r_loo": "LOOCV RMSE = {v}{u}（N = {n}）；朴素基线 = {b}{u}。",
        "c_cv_r_ref": "流水线留一法对照的 RMSE = {v}{u}（虚线）。",
        "c_cv_i": "各折误差越集中，模型在不同数据子集上的表现越稳定；某折高于朴素基线，说明模型在该折对应的数据子集上不如直接猜平均值。",
        "c_cv_r_base": "第 1 次重复中 {k}/{K} 折的 RMSE 低于同折朴素基线。",
        "c_cv_n_small": "N = {n} ≤ {lim}，小数据按 LOOCV 口径出图；划分由流水线按独立批次数决定，出图不改变划分。",
        "c_cv_n_small2": "N = {n} ≤ {lim}，但流水线按独立批次数采用了 {split}（出图不改划分）；LOOCV 口径的参考值见虚线。",
        "c_cv_n": "划分由流水线按独立批次数决定，出图不改变划分；虚线（若有）为留一法对照，只作外部参考，不作选模依据。",
        "n_train": "训练样品数（各折均值）",
        "c_lc_m": "在第 1 次重复的每一折内，按运行主种子派生的种子抽取训练折中 {fr} 比例的独立批次重新训练"
                  "（超参数与各折模型相同），计算训练与验证 RMSE；线为 {K} 折均值，阴影为 ±1 标准差。",
        "c_lc_r": "使用全部训练折时验证 RMSE = {v}{u}，训练 RMSE = {t}{u}（{K} 折均值）。",
        "c_lc_i": "验证曲线随训练量增加仍在下降，说明补充数据还有收益；两条曲线收拢并趋平，说明继续加数据的收益有限。",
        "c_lc_n": "学习曲线只在样品数 ≥ {n} 且独立批次 ≥ {g} 时生成（阈值见 config/figure_presets/process_figures.yaml）。",
        "yes": "是", "no": "否", "more": "…（n = {n}）",
        "c_tree_m_dt": "最终模型（全数据训练的决策树）的前 {d} 层；每个节点标注分裂条件、节点样品数 n 与节点预测值 ŷ。",
        "c_tree_m_rf": "从 {T} 棵树中选出与森林整体预测最接近（训练样品上 RMSE 最小，= {s}{u}）的第 {i} 棵作为代表树，"
                       "画出前 {d} 层；节点标注分裂条件、样品数 n 与节点预测值 ŷ。",
        "c_tree_m_gb": "从 {T} 棵树中选出对训练样品的预测增量方差最大（标准差 = {s}{u}）的第 {i} 棵作为代表树，画出前 {d} 层；"
                       "叶节点 Δ 为该树对预测的增量。",
        "c_tree_r": "根节点按「{f} {op} {thr}{fu}」分裂（n = {n}），满足条件的样品走左支（是）。",
        "c_tree_i": "越靠近根节点的分裂对样品的划分作用越大；从根沿一条路径走到叶，就是模型对一个样品的判断过程。",
        "c_tree_n_dt": "超过 {d} 层的子树折叠为「…」并标出样品数。",
        "c_tree_n_rf": "代表树只说明森林中典型的判断方式，森林的预测是全部树的平均；每棵树用自助抽样训练，节点 n 为落入该节点的"
                       "不重复训练样品数，因此根节点 n 小于样品总数；超过 {d} 层的子树折叠为「…」。",
        "c_tree_n_gb": "提升模型的预测是初始值加全部树的增量之和，单棵树只展示局部结构；超过 {d} 层的子树折叠为「…」。",
        "imp_x": "内置特征重要性（{how}，归一化）",
        "how_mdi": "不纯度下降 MDI", "how_gain": "增益 gain", "how_pvc": "预测值变化", "how_split": "分裂次数",
        "c_imp_m": "最终模型内置的特征重要性（{how}），归一化为总和 1，显示前 {k} 个。",
        "c_imp_r": "前 {k} 个特征：{names}；第一名占 {p}%。",
        "c_imp_i": "数值越大，模型的分裂越依赖该特征。",
        "c_imp_n": "内置重要性偏向取值多的连续特征，口径与图 ④ 的折外置换重要性不同，应对照阅读。" + PV.CAUSAL,
        "shap_x": "SHAP 值（对预测的影响，{u0}）", "fv": "特征取值", "low": "低", "high": "高",
        "c_bee_m": "TreeExplainer 计算的 SHAP 值（{n} 个训练样品）：每个点是一个样品，横坐标为该特征把预测推高（正）"
                   "或拉低（负）的量，颜色表示该特征取值的高低；特征按平均 |SHAP| 排序，显示前 {k} 个。",
        "c_bee_r": "平均 |SHAP| 最大的特征：{f}（{v}{u}）。",
        "c_bee_i": "阅读方法：若同一行中高取值（橙）的点集中在右侧、低取值（蓝）的点集中在左侧，表示该特征增大会推高预测；"
                   "方向相反则表示拉低；颜色混杂说明影响方向依赖其他特征。",
        "c_bee_n": "SHAP 满足可加性：基准值 + 各特征 SHAP 之和 = 模型输出（已逐样品核对）。" + PV.CAUSAL,
        "wf_x": "模型输出（{u0}）", "rest": "其余 {k} 个特征",
        "c_wf_m": "解释单个训练样品（第 {row} 行，组 {g}；其预测值最接近全部预测的中位数）：从基准值 E[f(X)]（训练样品的"
                  "平均模型输出）出发，各特征依次把预测推高（橙）或拉低（蓝），最终到达该样品的模型输出 f(x)。",
        "c_wf_r": "E[f(X)] = {b}{u}，f(x) = {fx}{u}；贡献最大的特征是 {f}（{c}{u}）。",
        "c_wf_i": "条形越长，该特征对这个样品的预测影响越大；方向说明它把预测推高还是拉低。",
        "c_wf_n": "只显示贡献最大的 {k} 个特征，其余合并为一行；轴标签中为该样品的特征取值。" + PV.CAUSAL,
        "log_note": "目标取对数后建模，SHAP / 系数在对数尺度上。",
        "pc": "主成分 {i}（{v}%）", "sv": "支持向量", "train_pts": "训练样品",
        "c_svm_m": "把预处理（标准化）后的 {p} 维特征用主成分分析投影到二维平面，在平面网格上用最终的支持向量模型预测并画出"
                   "等值线（平面外的方向固定在数据均值）；黑圈标出支持向量，点的颜色为实测值。",
        "c_svm_r": "支持向量 {k} / {n} 个；PC1、PC2 解释方差 {a}%、{b}%。",
        "c_svm_i": "等值线表示模型在这个平面上的预测；支持向量是落在 ε 不敏感带边界上或带外的样品，它们决定了模型的形状。",
        "c_svm_n": "二维投影只用于展示，模型在全部 {p} 维特征上计算；投影平面之外的差异在图中不可见。",
        "gp_mean": "预测均值", "gp_band": "95% 置信带", "gp_obs": "实测值（投影）", "rank": "样品（按折外预测值排序）",
        "c_gp_m": "(a) 沿 {f} 的剖面（其余特征固定在训练中位数）画出高斯过程预测均值与 95% 置信带（均值 ± {z}σ）；"
                  "(b) 第 1 次重复的折外预测均值与 95% 置信带，按预测值排序，黑点为实测值。",
        "c_gp_m1": "沿 {f} 的剖面（其余特征固定在训练中位数）画出高斯过程预测均值与 95% 置信带（均值 ± {z}σ）。",
        "c_gp_r": "剖面上 95% 带的平均半宽 = {h}{u}",
        "c_gp_r2": "；折外实测值落在 95% 带内的比例 = {c}%（{k}/{n}）",
        "c_gp_i": "带越宽，模型越不确定；远离训练数据的位置带会变宽。",
        "c_gp_n": "σ 为高斯过程自身的后验预测标准差（含噪声核），与结果包中的 CV+ 区间口径不同；灰点为实测值，其余特征并不等于中位数。",
        "coef_x": "系数（特征增加 1 个标准差时预测的变化，{u0}）", "coef_x_raw": "系数（{u0}）",
        "c_coef_m": "最终线性模型（{model}）的系数。特征已标准化，系数表示该特征增加 1 个标准差时预测值的变化，可直接比较大小。",
        "c_coef_m_raw": "最终线性模型（{model}）的系数（特征未标准化，单位随特征而定）。",
        "c_coef_r": "截距 = {b}{u}；绝对值最大的系数：{f}（{c}{u}）。",
        "c_coef_i": "正系数（橙红）表示该特征增大时预测增大，负系数（深蓝）表示预测减小。",
        "c_coef_n": "原始单位下的系数（÷ 标准差）见 CSV 的 coef_raw 列；系数已用训练样品逐个复算预测核对。" + PV.CAUSAL,
        "query": "新样本（各特征中位数）", "neighbors": "最近的 {k} 个邻居",
        "c_knn_m": "以训练数据各特征中位数组成的工况作为新样本，在标准化特征空间中找出最近的 K = {k} 个训练样品，"
                   "用主成分投影到二维展示（线段连接新样本与邻居）。",
        "c_knn_r": "新样本预测值 = {p}{u}，由 {k} 个邻居的实测值按{w}平均得到；最近邻距离 = {d}（标准化单位）。",
        "w_dist": "距离倒数加权", "w_unif": "等权",
        "c_knn_i": "预测值完全由这些邻居决定；邻居越近、实测值越集中，预测越可靠。",
        "c_knn_n": "距离在全部 {p} 维标准化特征上计算，二维投影只用于展示，图中远近不等于真实距离。",
        "param": "超参数 {p}", "final_val": "最终模型取值",
        "c_vc_m": "在第 1 次重复的各折内只改变超参数 {p}（其余超参数保持各折模型的取值）重新训练，计算训练折与验证折 RMSE；"
                  "线为 {K} 折均值。模型：{model}。",
        "c_vc_r": "验证 RMSE 最低时 {p} = {v}（{r}{u}）",
        "c_vc_r2": "；最终模型的取值 = {fv}",
        "c_vc_i": "训练误差随复杂度增加持续下降而验证误差回升，说明开始过拟合；两者都高说明欠拟合。",
        "c_vc_n": "验证曲线只用于诊断，不改变流水线已选定的模型与超参数。",
        "pd_y": "{name} 预测值", "pd": "部分依赖（平均）", "ice": "个体条件期望（ICE）",
        "c_pd_m": "部分依赖：把每个训练样品的该特征依次设为网格值（{g} 点，训练数据范围），对最终模型的预测取平均（粗线）；"
                  "细线为 {m} 个样品的个体条件期望（ICE）。",
        "c_pd_r1": "{f}：部分依赖从 {a} 变到 {b}{u}",
        "c_pd_i": "曲线上升表示该特征增大时平均预测增大；ICE 线不平行说明该特征与其他特征存在交互。",
        "c_pd_n": "特征相关时部分依赖可能用到数据中没有的组合，应与图 ⑤ ALE 对照阅读。" + PV.CAUSAL,
        "field_cb": "{name} 预测值", "extrap": "外推区域", "train_pts2": "训练样品",
        "c_fd_m": "在 {f1} 与 {f2} 张成的 {g}×{g} 网格（训练数据范围）上用最终模型预测并画等值线，其余特征固定在训练中位数"
                  "（{fixed}）；斜线区域为适用域判定为外推的组合，黑点为训练样品。",
        "c_fd_r": "网格上预测值范围 {lo} – {hi}{u}；适用域内（含边缘）网格占 {p}%。",
        "c_fd_i": "等值线越密，预测随这两个参数变化越快；外推区域的预测没有数据支撑，只作参考。",
        "c_fd_n": "预测场是模型预测而非实测。" + PV.CAUSAL,
        "arch_in": "输入层", "arch_hidden": "隐藏层 {i}", "arch_out": "输出层", "arch_loss": "物理损失项",
        "arch_ad": "自动微分", "arch_total": "总损失",
        "c_arch_m": "按网络设计绘制：输入层 → {h} 个隐藏层 → 输出层，右侧为物理损失项；结构图只取决于网络设计，不依赖训练结果。",
        "c_arch_r": "输入 {i} 个（{inames}），隐藏层神经元数 {hidden}，输出 {o} 个（{onames}），激活函数 {act}。",
        "c_arch_i": "方程残差项通过自动微分把控制方程加到训练中，边界条件项约束边界，数据项拟合实测点，三者加权求和为总损失。",
        "c_arch_n": "每个隐藏层只画出部分神经元（⋮ 表示省略），连线只示意全连接关系；设计来源：{src}。",
    },
    "en": {
        "train": "Training folds", "val": "Validation fold", "val_fold": "Validation, each fold", "mean_of": "mean of {K} folds",
        "iter_boost": "Boosting round", "iter_trees": "Number of trees averaged", "iter_epoch": "Epoch",
        "loss_ann": "Last round (mean of {K} folds)\nTraining RMSE = {a}{u}\nValidation RMSE = {b}{u}\n"
                    "Lowest validation: round {k} ({c}{u})",
        "best": "Lowest validation loss",
        "c_loss_m": "Training- and validation-fold RMSE computed round by round for the repeat-1 fold models stored for "
                    "CV+ in the model package (same seeds and hyperparameters as the out-of-fold predictions); thick "
                    "lines are the mean of {K} folds, thin lines the validation curve of each fold. Model: {model}.",
        "c_loss_m_rf": "A random forest has no gradient steps; the x axis is the number of trees averaged.",
        "c_loss_r": "Last round: training RMSE = {a}{u}, validation RMSE = {b}{u} (mean of {K} folds); the lowest "
                    "validation loss occurs at round {k} ({c}{u}).",
        "c_loss_i": "Both curves levelling off indicates convergence; a validation curve that rises clearly after its "
                    "minimum while the training curve keeps falling indicates overfitting.",
        "c_loss_n": "Pooled last-round validation predictions reproduce the pipeline's out-of-fold predictions "
                    "(checked; maximum relative deviation {dev:.1e}).",
        "pinn_y": "Loss", "pinn_total": "Total loss", "pinn_pde": "PDE residual L_PDE", "pinn_bc": "Boundary L_BC",
        "pinn_data": "Data L_Data", "pinn_train": "Training loss", "pinn_val": "Validation loss",
        "c_pinn_m": "Loss components logged per epoch during PINN training: PDE residual, boundary condition (BC), "
                    "data and total loss; logarithmic y axis.",
        "c_pinn_r": "Last epoch: {items}.",
        "c_pinn_i": "All components decreasing and levelling off indicates that physics constraints and data fit have "
                    "converged; a stalled or rebounding term calls for re-weighting.",
        "c_pinn_n": "Values are taken from the model's loss_history_ without smoothing.",
        "c_pinn_n2": "Data loss is the mean squared error of the standardized target; PDE and boundary terms are mean "
                     "constraint violations (before weighting; 0 when fully satisfied); total = data + λ_PDE·PDE + λ_BC·BC.",
        "c_pinn_zero": "Epochs with value 0 (constraints fully satisfied) are not shown on the log axis: {items}.",
        "phys_x": "Check points satisfying the rule (%)",
        "c_phys_m": "After training, the declared physical rules were checked one by one by automatic differentiation at "
                    "{n} Sobol check points not used in training, covering the input range expanded by 10%. Solid: PDE "
                    "terms (monotonicity / curvature / inequality); hatched: boundary terms. Model: {model}.",
        "c_phys_r": "Of {k} rules checked by share, the lowest is {w} ({wp}%).",
        "c_phys_i": "Shares close to 100% show the model obeys the rule also where there are no samples; clearly lower "
                    "values indicate conflict between data and the rule or an insufficient weight λ — first verify that "
                    "the rule holds in your process window.",
        "c_phys_n": "Tolerance for satisfaction: {tol} (standardized units).",
        "c_phys_rms": "Equality rules are reported as the RMS of the normalized residual: {items}.",
        "resid": "Residual (measured − predicted)", "count": "Number of samples",
        "normal": "Normal curve with the same mean and s.d.", "oof": "Out-of-fold prediction",
        "c_res_m": "Out-of-fold residuals of repeat 1: (a) histogram ({b} equal-width bins) with a normal curve of the "
                   "same mean and s.d. as a shape reference; (b) residuals vs. out-of-fold predictions.",
        "c_res_r": "Mean residual = {m}{u}, s.d. = {s}{u}, skewness = {sk} (N = {n}).",
        "c_res_i": "How to read: a roughly symmetric histogram centred at 0 and no trend or funnel shape in (b) indicate "
                   "mainly random errors; otherwise there is systematic bias or heteroscedasticity.",
        "c_res_n": "The normal curve is a shape reference only and does not imply normally distributed residuals; "
                   "batch-wise tests (R5) are in the model card.",
        "fold": "Fold", "fold_rmse": "Validation RMSE", "fold_r2": "Validation R²", "repeat": "Repeat {r}",
        "base_x": "Naive baseline (repeat 1)", "fold_mean": "Mean of all folds", "abs_err": "Absolute error",
        "sample": "Sample (row order)", "loo_ref": "LOOCV reference ({model})",
        "c_cv_m": "Validation RMSE and R² of the final model in every fold of the run's single split table ({split}); "
                  "each point is one fold of one repeat, the solid line is the mean of all {nf} folds and grey × "
                  "marks the naive baseline (training-fold mean) in the same fold.",
        "c_cv_m_loo": "Leave-one-out cross-validation ({split}): each fold holds out one sample; bars show its absolute "
                      "error, grey × the absolute error of the naive baseline.",
        "c_cv_r": "Fold RMSE = {m} ± {s}{u} (mean ± s.d., {nf} folds); median fold R² = {r2}.",
        "c_cv_r_loo": "LOOCV RMSE = {v}{u} (N = {n}); naive baseline = {b}{u}.",
        "c_cv_r_ref": " Leave-one-out reference RMSE from the pipeline = {v}{u} (dashed line).",
        "c_cv_i": "Tightly clustered fold errors indicate stable performance across data subsets; a fold above the "
                  "naive baseline means the model did worse than guessing the mean on that subset.",
        "c_cv_r_base": " In repeat 1, {k} of {K} folds have a lower RMSE than the naive baseline of the same fold.",
        "c_cv_n_small": "N = {n} ≤ {lim}: plotted as LOOCV for small data; the split is set by the pipeline from the "
                        "number of independent batches and is not changed for plotting.",
        "c_cv_n_small2": "N = {n} ≤ {lim}, but the pipeline used {split} based on the number of independent batches "
                         "(not changed for plotting); the LOOCV reference is the dashed line.",
        "c_cv_n": "The split is set by the pipeline from the number of independent batches and is not changed for "
                  "plotting; the dashed line (if any) is a leave-one-out reference, not used for model selection.",
        "n_train": "Training samples (mean over folds)",
        "c_lc_m": "Within every fold of repeat 1, {fr} of the independent batches of the training fold were drawn with "
                  "a seed derived from the run's master seed and the fold model refitted (same hyperparameters); lines "
                  "are the mean of {K} folds, bands ±1 s.d.",
        "c_lc_r": "With the full training folds: validation RMSE = {v}{u}, training RMSE = {t}{u} (mean of {K} folds).",
        "c_lc_i": "A validation curve still falling with more data means additional data would help; converging, "
                  "flat curves mean limited gains from more data.",
        "c_lc_n": "Learning curves are drawn only when N ≥ {n} and the number of batches ≥ {g} "
                  "(thresholds in config/figure_presets/process_figures.yaml).",
        "yes": "yes", "no": "no", "more": "… (n = {n})",
        "c_tree_m_dt": "First {d} levels of the final decision tree (trained on all data); nodes show the split rule, "
                       "node size n and node prediction ŷ.",
        "c_tree_m_rf": "Of {T} trees, tree {i} is closest to the forest prediction (RMSE on training samples = {s}{u}) "
                       "and is shown as the representative tree (first {d} levels).",
        "c_tree_m_gb": "Of {T} trees, tree {i} has the largest variance of its prediction increments on the training "
                       "samples (s.d. = {s}{u}) and is shown (first {d} levels); leaf Δ is the tree's increment.",
        "c_tree_r": "The root splits on '{f} {op} {thr}{fu}' (n = {n}); samples meeting the rule go left (yes).",
        "c_tree_i": "Splits near the root separate samples the most; following a path from root to leaf is how the "
                    "model reaches a decision for one sample.",
        "c_tree_n_dt": "Subtrees deeper than {d} levels are collapsed into '…' with their sample count.",
        "c_tree_n_rf": "The representative tree illustrates a typical decision path; the forest averages all trees. "
                       "Each tree is trained on a bootstrap sample, so node n counts distinct training samples and the "
                       "root n is below the total. Subtrees deeper than {d} levels are collapsed.",
        "c_tree_n_gb": "A boosted model sums the increments of all trees plus an initial value; one tree shows only "
                       "local structure. Subtrees deeper than {d} levels are collapsed.",
        "imp_x": "Built-in feature importance ({how}, normalised)",
        "how_mdi": "impurity decrease, MDI", "how_gain": "gain", "how_pvc": "prediction values change",
        "how_split": "split count",
        "c_imp_m": "Built-in feature importance of the final model ({how}), normalised to sum to 1; top {k} shown.",
        "c_imp_r": "Top {k} features: {names}; the first accounts for {p}%.",
        "c_imp_i": "Larger values mean the model's splits rely more on the feature.",
        "c_imp_n": "Built-in importance favours continuous features with many values and differs from the "
                   "out-of-fold permutation importance in Fig. ④. " + PV.CAUSAL_EN,
        "shap_x": "SHAP value (impact on prediction, {u0})", "fv": "Feature value", "low": "Low", "high": "High",
        "c_bee_m": "SHAP values from TreeExplainer ({n} training samples): each point is a sample, its x position "
                   "how much the feature pushes the prediction up (positive) or down (negative), its colour the "
                   "feature value; features sorted by mean |SHAP|, top {k} shown.",
        "c_bee_r": "Largest mean |SHAP|: {f} ({v}{u}).",
        "c_bee_i": "How to read: high values (orange) on the right and low values (blue) on the left mean that "
                   "increasing the feature raises the prediction; the reverse means it lowers it; mixed colours mean "
                   "the direction depends on other features.",
        "c_bee_n": "SHAP values are additive: base value + sum of SHAP values = model output (checked for every "
                   "sample). " + PV.CAUSAL_EN,
        "wf_x": "Model output ({u0})", "rest": "{k} other features",
        "c_wf_m": "Explanation of one training sample (row {row}, group {g}; its prediction is closest to the median "
                  "prediction): starting from the base value E[f(X)] (mean model output on the training samples), "
                  "each feature pushes the prediction up (orange) or down (blue) to the model output f(x).",
        "c_wf_r": "E[f(X)] = {b}{u}, f(x) = {fx}{u}; largest contribution: {f} ({c}{u}).",
        "c_wf_i": "Longer bars mean a larger effect on this sample's prediction; the direction shows whether the "
                  "feature pushes it up or down.",
        "c_wf_n": "The {k} largest contributions are shown and the rest merged into one row; axis labels give the "
                  "sample's feature values. " + PV.CAUSAL_EN,
        "log_note": "The target was modelled on a log scale; SHAP values / coefficients are on that scale.",
        "pc": "PC{i} ({v}%)", "sv": "Support vectors", "train_pts": "Training samples",
        "c_svm_m": "The {p} pre-processed (standardised) features were projected onto two principal components; the "
                   "final support-vector model was evaluated on a grid in that plane (other directions at the data "
                   "mean) and contoured. Black circles mark support vectors; point colours are measured values.",
        "c_svm_r": "{k} of {n} samples are support vectors; PC1 and PC2 explain {a}% and {b}% of the variance.",
        "c_svm_i": "Contours show the model's prediction in this plane; support vectors lie on or outside the "
                   "ε-insensitive tube and determine the model's shape.",
        "c_svm_n": "The 2-D projection is for display only; the model uses all {p} features, and differences "
                   "outside the plane are not visible.",
        "gp_mean": "Predictive mean", "gp_band": "95% band", "gp_obs": "Measured (projected)",
        "rank": "Sample (sorted by out-of-fold prediction)",
        "c_gp_m": "(a) Gaussian-process predictive mean and 95% band (mean ± {z}σ) along {f} with the other features "
                  "at their training medians; (b) out-of-fold predictive mean and 95% band of repeat 1, sorted by "
                  "prediction; black points are measurements.",
        "c_gp_m1": "Gaussian-process predictive mean and 95% band (mean ± {z}σ) along {f} with the other features at "
                   "their training medians.",
        "c_gp_r": "Mean half-width of the 95% band along the profile = {h}{u}",
        "c_gp_r2": "; {c}% of the out-of-fold measurements lie inside the 95% band ({k}/{n})",
        "c_gp_i": "Wider bands mean more uncertainty; bands widen away from the training data.",
        "c_gp_n": "σ is the Gaussian process's own posterior predictive s.d. (including the noise kernel), which "
                  "differs from the CV+ intervals of the result package; grey points are measurements whose other "
                  "features are not at the medians.",
        "coef_x": "Coefficient (change in prediction per 1 s.d. of the feature, {u0})", "coef_x_raw": "Coefficient ({u0})",
        "c_coef_m": "Coefficients of the final linear model ({model}). Features are standardised, so a coefficient "
                    "is the change in prediction per one standard deviation of the feature and magnitudes are comparable.",
        "c_coef_m_raw": "Coefficients of the final linear model ({model}) (features not standardised).",
        "c_coef_r": "Intercept = {b}{u}; largest absolute coefficient: {f} ({c}{u}).",
        "c_coef_i": "Positive coefficients (vermilion) raise the prediction as the feature increases; negative ones "
                    "(deep navy) lower it.",
        "c_coef_n": "Coefficients in original units (÷ s.d.) are in the CSV column coef_raw; the coefficients were "
                    "checked by recomputing the prediction of every training sample. " + PV.CAUSAL_EN,
        "query": "New sample (feature medians)", "neighbors": "{k} nearest neighbours",
        "c_knn_m": "A new sample made of the training medians of all features; its K = {k} nearest training samples "
                   "in the standardised feature space are shown on two principal components (lines connect the new "
                   "sample to its neighbours).",
        "c_knn_r": "Prediction for the new sample = {p}{u}, the {w} mean of the measured values of its {k} "
                   "neighbours; nearest distance = {d} (standardised units).",
        "w_dist": "inverse-distance weighted", "w_unif": "equally weighted",
        "c_knn_i": "The prediction is determined entirely by these neighbours; closer neighbours with similar values "
                   "give a more reliable prediction.",
        "c_knn_n": "Distances use all {p} standardised features; the 2-D projection is for display and does not "
                   "preserve distances.",
        "param": "Hyperparameter {p}", "final_val": "Final model",
        "c_vc_m": "Within every fold of repeat 1, only hyperparameter {p} was varied (others kept at the fold model's "
                  "values) and the model refitted; training- and validation-fold RMSE, mean of {K} folds. "
                  "Model: {model}.",
        "c_vc_r": "Lowest validation RMSE at {p} = {v} ({r}{u})",
        "c_vc_r2": "; final model value = {fv}",
        "c_vc_i": "Training error that keeps falling while validation error rises indicates overfitting; both high "
                  "indicates underfitting.",
        "c_vc_n": "The validation curve is diagnostic only and does not change the model or hyperparameters "
                  "selected by the pipeline.",
        "pd_y": "{name}, predicted", "pd": "Partial dependence (mean)", "ice": "Individual conditional expectation",
        "c_pd_m": "Partial dependence: the feature of every training sample was set to each grid value ({g} points, "
                  "training range) and the final model's predictions averaged (thick line); thin lines are ICE "
                  "curves of {m} samples.",
        "c_pd_r1": "{f}: partial dependence changes from {a} to {b}{u}",
        "c_pd_i": "A rising curve means the mean prediction increases with the feature; non-parallel ICE curves "
                  "indicate interactions with other features.",
        "c_pd_n": "With correlated features partial dependence may use combinations absent from the data; read it "
                  "together with the ALE in Fig. ⑤. " + PV.CAUSAL_EN,
        "field_cb": "{name}, predicted", "extrap": "Extrapolation", "train_pts2": "Training samples",
        "c_fd_m": "Final-model predictions on a {g}×{g} grid spanned by {f1} and {f2} (training range), contoured, "
                  "with the other features at their training medians ({fixed}); hatched areas are combinations judged "
                  "as extrapolation by the applicability domain; black points are training samples.",
        "c_fd_r": "Predictions on the grid range from {lo} to {hi}{u}; {p}% of the grid is in-domain or edge.",
        "c_fd_i": "Denser contours mean the prediction changes faster with these two parameters; predictions in "
                  "the extrapolation area are not supported by data.",
        "c_fd_n": "The field shows model predictions, not measurements. " + PV.CAUSAL_EN,
        "arch_in": "Input layer", "arch_hidden": "Hidden {i}", "arch_out": "Output layer", "arch_loss": "Physics losses",
        "arch_ad": "Automatic differentiation", "arch_total": "Total loss",
        "c_arch_m": "Drawn from the network design: input layer → {h} hidden layers → output layer, with the physics "
                    "loss terms on the right; the diagram depends only on the design, not on training results.",
        "c_arch_r": "{i} inputs ({inames}), hidden widths {hidden}, {o} outputs ({onames}), activation {act}.",
        "c_arch_i": "The PDE residual adds the governing equation via automatic differentiation, the boundary term "
                    "constrains the boundaries and the data term fits measurements; their weighted sum is the total loss.",
        "c_arch_n": "Only some neurons per hidden layer are drawn (⋮ marks omitted ones); connections only indicate "
                    "full connectivity. Design source: {src}.",
    },
}


def _s(x):
    return PV._s(x)


def _u(names, t):
    u = names.unit(t)
    return f" {u}" if u else ""


def _sd(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def _nf(v, sig=3) -> str:
    """图上数字：有效数字不少于 sig 位，且不用科学计数法（2697 不写成 2.7e+03）；整数计数直接写整数。"""
    if v is None:
        return "—"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(v):
        return "—"
    a = abs(v)
    if a >= 10 ** (sig - 1) or (a >= 1 and float(v).is_integer() and a < 1e7):
        return f"{v:.0f}"
    if a < 1e-3 and a != 0:
        return f"{v:.{sig - 1}e}"
    return PV._num(v, sig)


def _text_clear(fig, ax, txt, x, y, max_steps=15):
    """标注框（及图例）不得压住数据点或曲线：有重叠就把 y 轴上限每次抬高 8%（与 paper_v3._keep_text_clear 同一做法）。
    txt 可以是一个文字对象或文字 / 图例对象的列表。"""
    arts = txt if isinstance(txt, (list, tuple)) else [txt]
    pts = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    pts = pts[np.isfinite(pts).all(axis=1)]
    for _ in range(max_steps):
        fig.tight_layout()
        fig.canvas.draw()
        d = ax.transData.transform(pts)
        hit = False
        for a in arts:
            bb = a.get_window_extent().expanded(1.05, 1.1)
            hit |= bool(np.any((d[:, 0] >= bb.x0) & (d[:, 0] <= bb.x1) & (d[:, 1] >= bb.y0) & (d[:, 1] <= bb.y1)))
        if not hit:
            return
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))


def _rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


# ---------------------------------------------------------------- 上下文
@dataclass
class Member:
    cid: str
    key: str
    label: str
    final: object
    folds: list | None = None


@dataclass
class Ctx:
    t: str
    r: dict
    task: str
    run_dir: Path
    man: dict
    lang: str
    names: PV.Names
    oof: pd.DataFrame | None = None
    reps: np.ndarray | None = None
    split: pd.DataFrame | None = None
    pkg_man: dict | None = None
    objs: dict | None = None
    X: pd.DataFrame | None = None
    x_note: str = ""
    num: list = field(default_factory=list)
    cat: list = field(default_factory=list)
    members: list = field(default_factory=list)
    fold_of: np.ndarray | None = None
    final: object = None
    load_note: str = ""

    @property
    def P(self):
        return PT[self.lang]

    @property
    def T(self):
        return PV.TXT[self.lang]

    @property
    def y(self):
        return self.oof["actual"].to_numpy(float)

    @property
    def n(self):
        return int(len(self.oof)) if self.oof is not None else 0

    def label(self, cid):
        if self.lang == "en":
            return PV._model_en(cid, self.r)
        return (self.r.get("labels") or {}).get(cid, cid)

    def seed(self, *purpose) -> int:
        from .core.seeds import derive
        return int(derive(int(self.man["seeds"]["master_seed"]), "figures_v32", self.t, *purpose))


def _stage_oof(run_dir, t, cid):
    f = Path(run_dir) / "stages" / f"{_s(t)}__S5__{_s(cid)}.npz"
    if not f.exists():
        return None, None
    with np.load(f, allow_pickle=False) as z:
        oof = np.asarray(z["oof"], float) if "oof" in z.files else None
        std = np.asarray(z["std"], float) if "std" in z.files else None
    return oof, std


def load_context(run_dir, man, t, r, oof, reps, workspace, lang, names) -> Ctx:
    """读一个放行目标出过程图所需的全部材料；缺的部分留空，由各图自行判断是否跳过。"""
    from .core import models as M
    run_dir = Path(run_dir)
    ctx = Ctx(t=t, r=r, task=r.get("task", "regression"), run_dir=run_dir, man=man, lang=lang, names=names,
              oof=oof, reps=reps)
    sp = run_dir / f"split_{_s(t)}.csv"
    if sp.exists():
        ctx.split = PV._read_csv(sp)
    pk = r.get("package") or {}
    if not pk.get("path"):
        ctx.load_note = "该目标没有模型包"
        return ctx
    try:
        from .core.packages import load_package
        ctx.pkg_man, ctx.objs = load_package(pk["path"], workspace)
    except Exception as e:  # noqa: BLE001 —— 拒载时只影响需要模型的图
        ctx.load_note = f"模型包无法加载：{type(e).__name__}: {e}"
        return ctx
    fc = ctx.pkg_man["feature_contract"]
    ctx.num, ctx.cat = list(fc["numeric"]), list(fc["categorical"])
    ctx.final = ctx.objs["final"]
    meta = ctx.objs.get("cvplus_meta")
    fms = ctx.objs.get("cvplus_fold_models")
    if meta is not None and fms:
        ctx.fold_of = np.asarray(meta["fold_of"])
    plugins = ctx.pkg_man.get("plugins") or []
    finals = list(getattr(ctx.final, "members", None) or [ctx.final])
    for i, pl in enumerate(plugins):
        folds = None
        if fms:
            folds = [list(getattr(f, "members", None) or [f])[i] for f in fms]
        ctx.members.append(Member(pl["cid"], pl["id"], ctx.label(pl["cid"]), finals[i] if i < len(finals) else None,
                                  folds))
    if oof is not None:
        ctx.X, ctx.x_note = _training_X(workspace, man, t, ctx, M)
    return ctx


def _training_X(workspace, man, t, ctx, M):
    dom = ctx.objs.get("domain")
    rows = ctx.oof["row"].to_numpy(int)
    num, cat = ctx.num, ctx.cat
    try:
        from .core.workspace import Workspace
        store = Workspace(workspace).datasets
        roles = man.get("roles") or {}
        origin = next((c for c, rr in roles.items() if rr == "origin"), None)
        for ds in (man.get("dataset_fixed"), man.get("dataset_id")):
            if not ds or not store.exists(ds):
                continue
            df = store.load(ds)
            if origin and origin in df:
                df = df[df[origin].astype(str).str.lower() != "model"]
            df = df.reset_index(drop=True)
            if not set(num + cat + [t]) <= set(map(str, df.columns)) or (len(rows) and rows.max() >= len(df)):
                continue
            sub = df.iloc[rows]
            X = M.prepare_X(sub, num, cat).reset_index(drop=True)
            if ctx.task == "regression":
                ok_y = PV._same(pd.to_numeric(sub[t], errors="coerce").to_numpy(float), ctx.y)
            else:
                ok_y = bool((sub[t].astype(str).to_numpy() == ctx.oof["actual"].astype(str).to_numpy()).all())
            ok_z = True
            if dom is not None and list(dom.num) == list(num) and len(num):
                Z = dom._z(X)
                ok_z = Z.shape == dom.Z.shape and bool(np.allclose(Z, dom.Z, rtol=1e-12, atol=1e-12))
            if ok_y and ok_z:
                return X, f"数据集 {ds}（与模型包适用域统计量逐值核对一致）"
    except Exception:  # noqa: BLE001 —— 退回反算
        pass
    if dom is None or cat or list(dom.num) != list(num) or dom.Z.shape[0] != len(rows):
        return None, "训练数据矩阵无法还原（数据集与模型包核对不一致，且含类别特征或适用域统计量不完整）"
    A = dom.Z * dom.iqr + dom.med
    return pd.DataFrame(A, columns=num), "由模型包适用域统计量反算（数值特征；缺失值已按中位数填补）"


# ---------------------------------------------------------------- 估计器拆解
@dataclass
class Unwrapped:
    pre: object
    model: object
    inv: object = None

    def Xt(self, X):
        Z = self.pre.transform(X) if self.pre is not None else np.asarray(X, float)
        return np.asarray(Z, float)

    def names(self, X=None):
        if self.pre is not None:
            try:
                return [str(x) for x in self.pre.get_feature_names_out()]
            except Exception:  # noqa: BLE001
                pass
        return list(X.columns) if X is not None else []

    def out(self, p):
        p = np.asarray(p, float)
        return self.inv(p) if self.inv is not None else p


def unwrap(est) -> Unwrapped:
    from sklearn.compose import TransformedTargetRegressor
    inv = None
    if isinstance(est, TransformedTargetRegressor):
        inv = est.inverse_func
        est = est.regressor_
    steps = getattr(est, "named_steps", None)
    if steps is not None:
        return Unwrapped(steps.get("pre"), steps["model"], inv)
    return Unwrapped(None, est, inv)


def _scaler(pre, num):
    """数值特征的标准化器（若有）：返回 (mean, scale) 或 None。"""
    try:
        sc = pre.named_transformers_["num"].named_steps.get("scale")
    except Exception:  # noqa: BLE001
        return None
    if sc is None:
        return None
    return np.asarray(sc.mean_, float), np.asarray(sc.scale_, float)


MODEL_KIND = {
    "DecisionTreeRegressor": "tree", "DecisionTreeClassifier": "tree",
    "RandomForestRegressor": "forest", "RandomForestClassifier": "forest",
    "ExtraTreesRegressor": "forest", "ExtraTreesClassifier": "forest",
    "XGBRegressor": "boost", "XGBClassifier": "boost", "HistGradientBoostingRegressor": "boost",
    "HistGradientBoostingClassifier": "boost", "GradientBoostingRegressor": "boost",
    "GradientBoostingClassifier": "boost", "CatBoostRegressor": "boost", "CatBoostClassifier": "boost",
    "LGBMRegressor": "boost", "LGBMClassifier": "boost",
    "SVR": "svm", "SVRYRegressor": "svm", "SVC": "svm", "GaussianProcessRegressor": "gp",
    "RidgeCV": "linear", "Ridge": "linear", "ElasticNetCV": "linear", "ElasticNet": "linear", "LassoCV": "linear",
    "Lasso": "linear", "LinearRegression": "linear", "ARDRegression": "linear", "BayesianRidge": "linear",
    "PLS1": "linear", "PLSRegression": "linear", "LogisticRegression": "linear",
    "KNeighborsRegressor": "knn", "KNeighborsClassifier": "knn",
    "PINNRegressor": "pinn",
}
KIND_ZH = {"tree": "决策树", "forest": "随机森林 / 极端随机树", "boost": "梯度提升树", "svm": "支持向量机",
           "gp": "高斯过程", "linear": "线性模型", "knn": "K 近邻", "pinn": "物理信息神经网络", "other": "其他"}
THINKING = {"tree": ["M1 决策树结构"],
            "forest": ["M2 代表树", "M3 内置特征重要性", "M4 SHAP 蜂群图", "M5 SHAP 瀑布图"],
            "boost": ["M2 代表树", "M3 内置特征重要性", "M4 SHAP 蜂群图", "M5 SHAP 瀑布图"],
            "svm": ["M6 SVM 决策边界"], "gp": ["M7 高斯过程均值与置信带"], "linear": ["M8 线性模型系数"],
            "knn": ["M9 KNN 邻居示意"], "pinn": ["M10 PINN 物理约束满足情况"], "other": []}


def model_kind(est) -> str:
    return MODEL_KIND.get(type(unwrap(est).model).__name__, "other")


# ---------------------------------------------------------------- P1 损失曲线
def _grid(n, k):
    if n <= k:
        return np.arange(1, n + 1)
    return np.unique(np.round(np.linspace(1, n, k)).astype(int))


def staged(model, Xt, max_points):
    """逐轮预测：返回 (轴类型, 迭代点, [各迭代点的预测])；模型不是迭代训练的返回 None。"""
    name = type(model).__name__
    if name in ("XGBRegressor",):
        n = int(model.get_booster().num_boosted_rounds())
        its = _grid(n, max_points)
        return "boost", its, [model.predict(Xt, iteration_range=(0, int(k))) for k in its]
    if name in ("HistGradientBoostingRegressor", "GradientBoostingRegressor", "NGBRegressor"):
        preds = list(model.staged_predict(Xt))
        its = _grid(len(preds), max_points)
        return "boost", its, [np.asarray(preds[k - 1], float) for k in its]
    if name == "CatBoostRegressor":
        preds = list(model.staged_predict(Xt, eval_period=1))
        its = _grid(len(preds), max_points)
        return "boost", its, [np.asarray(preds[k - 1], float) for k in its]
    if name == "LGBMRegressor":
        n = int(model.booster_.num_trees())
        its = _grid(n, max_points)
        return "boost", its, [model.predict(Xt, num_iteration=int(k)) for k in its]
    if name in ("RandomForestRegressor", "ExtraTreesRegressor"):
        P = np.vstack([e.predict(Xt) for e in model.estimators_])
        cum = np.cumsum(P, axis=0) / np.arange(1, len(P) + 1)[:, None]
        its = _grid(len(P), max_points)
        return "trees", its, [cum[k - 1] for k in its]
    return None


def fig_loss(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression":
        raise Skip("分类任务的模型包不保存各折模型，无法逐轮计算验证损失")
    hist = getattr(unwrap(m.final).model, "loss_history_", None) if m.final is not None else None
    if isinstance(hist, dict) and hist:
        return fig_pinn_loss(fw, ctx, m, hist, multi)
    if not m.folds or ctx.fold_of is None or ctx.X is None:
        raise Skip("模型包中没有各折模型或训练数据矩阵：" + (ctx.load_note or ctx.x_note or "缺少 CV+ 各折模型"))
    labels = sorted(set(ctx.fold_of.tolist()))
    y = ctx.y
    rows, final_val = [], np.full(len(y), np.nan)
    axis_kind = None
    for k, fm in enumerate(m.folds):
        u = unwrap(fm)
        st = staged(u.model, u.Xt(ctx.X), int(cfg["loss_max_points"]))
        if st is None:
            if type(u.model).__name__ in ("TabPFNRegressorLite", "TabPFNClassifierLite",
                                          "TabICLRegressorLite", "TabICLClassifierLite"):
                raise Skip(f"{m.label} 是预训练表格基础模型，靠上下文学习：在你的数据上不更新网络参数、没有训练迭代，"
                           f"因此没有损失曲线；表现由交叉验证表现图与残差诊断图说明")
            raise Skip(f"{m.label} 为一次性求解（非迭代训练），没有逐轮损失；收敛与过拟合由交叉验证表现图、"
                       f"残差诊断图与验证曲线说明")
        axis_kind, its, preds = st
        va = ctx.fold_of == labels[k]
        tr = ~va
        for it, p in zip(its, preds):
            p = u.out(p)
            rows.append((m.cid, k + 1, int(it), "train", _rmse(y[tr], p[tr])))
            rows.append((m.cid, k + 1, int(it), "val", _rmse(y[va], p[va])))
        final_val[va] = u.out(preds[-1])[va]
    ref, _ = _stage_oof(ctx.run_dir, t, m.cid)
    ref = ref[0] if ref is not None and ref.ndim == 2 else (ctx.oof["oof"].to_numpy(float) if len(ctx.members) == 1
                                                          else None)
    if ref is None:
        raise Skip("找不到该模型的折外预测，无法核对各折模型")
    scale = max(float(np.nanmax(np.abs(ref))), 1e-300)
    dev = float(np.nanmax(np.abs(final_val - ref))) / scale
    if not np.isfinite(dev) or dev > 1e-6:
        raise PV.FigureDataError(f"各折模型最后一轮的验证预测与折外预测不一致（最大相对偏差 {dev:.2e}），不出损失曲线")
    data = pd.DataFrame(rows, columns=["member", "fold", "iteration", "split", "rmse"])
    K = len(labels)
    mv = data[data["split"] == "val"].groupby("iteration")["rmse"].mean()
    mt = data[data["split"] == "train"].groupby("iteration")["rmse"].mean()
    fig, ax = fw.new("onehalf", 72)
    ax.grid(True, zorder=0, alpha=0.8)
    for k in range(1, K + 1):
        d = data[(data["split"] == "val") & (data["fold"] == k)]
        ax.plot(d["iteration"], d["rmse"], color=VERM, lw=0.45, alpha=0.22, zorder=1.5)
    ax.plot(mt.index, mt.values, color=BLUE, lw=1.35, zorder=3, label=f"{P['train']}（{P['mean_of'].format(K=K)}）"
            if ctx.lang == "zh" else f"{P['train']} ({P['mean_of'].format(K=K)})")
    ax.plot(mv.index, mv.values, color=VERM, lw=1.35, ls="--", zorder=3.5, label=f"{P['val']}（{P['mean_of'].format(K=K)}）"
            if ctx.lang == "zh" else f"{P['val']} ({P['mean_of'].format(K=K)})")
    kbest = int(mv.idxmin())
    ax.axvline(kbest, color="#6B7280", lw=0.75, ls=":", zorder=2)
    ax.set_xlabel(P["iter_trees"] if axis_kind == "trees" else P["iter_boost"])
    ax.set_ylabel(N.with_unit("RMSE", t))
    leg = ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.88, edgecolor="#E5E7EB", loc="upper right")
    us = _u(N, t)
    a, b, c = float(mt.iloc[-1]), float(mv.iloc[-1]), float(mv.min())
    fig.canvas.draw()
    lb = leg.get_window_extent().transformed(ax.transAxes.inverted())
    txt = ax.text(0.97, lb.y0 - 0.03, P["loss_ann"].format(K=K, a=_nf(a), b=_nf(b), k=kbest, c=_nf(c), u=us),
                  transform=ax.transAxes, ha="right", va="top", fontsize=fw.p["tick_size_pt"], linespacing=1.3,
                  bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#D1D5DB", lw=0.45, alpha=0.92))
    _text_clear(fig, ax, [txt, leg], data["iteration"], data["rmse"])

    def _mean(split):
        return lambda d: d[d["split"] == split].groupby("iteration")["rmse"].mean()
    verify = [("最后一轮训练 RMSE（折均值）", a, lambda d: float(_mean("train")(d).iloc[-1])),
              ("最后一轮验证 RMSE（折均值）", b, lambda d: float(_mean("val")(d).iloc[-1])),
              ("验证最低 RMSE", c, lambda d: float(_mean("val")(d).min())),
              ("验证最低所在轮次", float(kbest), lambda d: float(_mean("val")(d).idxmin()))]
    method = P["c_loss_m"].format(K=K, model=m.label) + (P["c_loss_m_rf"] if axis_kind == "trees" else "")
    parts = PV.caption4(ctx.T, method, P["c_loss_r"].format(a=_nf(a), b=_nf(b), K=K, k=kbest,
                                                            c=_nf(c), u=us),
                        P["c_loss_i"], P["c_loss_n"].format(dev=dev))
    fid = f"p1_loss_{_s(t)}" + (f"_{_s(m.cid)}" if multi else "")
    series = [{"color": BLUE, "linestyle": "solid"}, {"color": VERM, "linestyle": "dashed"}]
    return fw.save(fig, ax, fid, "P1 损失曲线", data, method, len(data), series=series, target=t, verify=verify,
                   parts=parts, extra={"part": PART1, "model": m.cid, "consistency_max_rel_dev": dev})


def fig_pinn_loss(fw, ctx, m, hist, multi):
    """PINN 等神经网络：模型对象带 loss_history_ = {total, pde, bc, data[, train, val]: [逐轮值]}。"""
    P, t = ctx.P, ctx.t
    keys = [k for k in ("total", "pde", "bc", "data", "train", "val") if k in hist and len(hist[k])]
    if not keys:
        raise Skip("模型的 loss_history_ 中没有可识别的分项（total / pde / bc / data / train / val）")
    rows = [(k, i + 1, float(v)) for k in keys for i, v in enumerate(hist[k])]
    data = pd.DataFrame(rows, columns=["component", "epoch", "loss"])
    style = {"total": ("#000000", "-"), "pde": (VERM, "--"), "bc": (BLUE, "-."), "data": (GREEN, ":"),
             "train": (BLUE, "-"), "val": (VERM, "--")}
    fig, ax = fw.new("onehalf", 70)
    for k in keys:
        d = data[data["component"] == k]
        if (d["loss"] <= 0).any():
            # 约束项（hinge）常有恰好为 0 的轮次：连线在对数轴上会断成竖线，改用小点逐轮绘制（不平滑），0 值写入图注
            ax.scatter(d["epoch"], d["loss"].where(d["loss"] > 0), s=1.2, color=style[k][0], lw=0,
                       label=P[f"pinn_{k}"], rasterized=False)
        else:
            ax.plot(d["epoch"], d["loss"], color=style[k][0], ls=style[k][1], lw=1.0, label=P[f"pinn_{k}"])
    ax.set_yscale("log")
    ax.set_xlabel(P["iter_epoch"])
    ax.set_ylabel(P["pinn_y"])
    ax.legend(frameon=False, markerscale=4)
    last = {k: float(hist[k][-1]) for k in keys}
    verify = [(f"最后一轮 {k}", v, lambda d, _k=k: float(d.loc[d["component"] == _k, "loss"].iloc[-1]))
              for k, v in last.items()]
    sep = "；" if ctx.lang == "zh" else "; "
    items = sep.join(f"{P['pinn_' + k]} = {_nf(v)}" for k, v in last.items())
    note = P["c_pinn_n"] + P["c_pinn_n2"]
    zeros = {k: int(np.sum(np.asarray(hist[k], float) <= 0)) for k in keys}
    if any(zeros.values()):
        note += P["c_pinn_zero"].format(items=sep.join(f"{P['pinn_' + k]} {v}" for k, v in zeros.items() if v))
    parts = PV.caption4(ctx.T, P["c_pinn_m"], P["c_pinn_r"].format(items=items), P["c_pinn_i"], note)
    fid = f"p1_loss_{_s(t)}" + (f"_{_s(m.cid)}" if multi else "")
    series = [{"color": style[k][0], "linestyle": style[k][1]} for k in keys]
    return fw.save(fig, ax, fid, "P1 损失曲线（PINN 分项）", data, P["c_pinn_m"], len(data), series=series, target=t,
                   verify=verify, parts=parts, extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- P2 残差诊断
def fig_residual_diag(fw, ctx: Ctx, cfg):
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression":
        raise Skip("分类任务没有连续残差")
    if ctx.oof is None or ctx.n < 3:
        raise Skip("折外预测不足 3 个")
    from scipy import stats as st
    y, p = ctx.y, ctx.oof["oof"].to_numpy(float)
    res = y - p
    nb = int(max(5, min(30, math.ceil(math.log2(len(res)) + 1))))          # Sturges
    counts, edges = np.histogram(res, bins=nb)
    mu, sd = float(np.mean(res)), _sd(res)
    sk = float(st.skew(res, bias=False)) if len(res) > 2 else float("nan")
    xs = np.linspace(edges[0], edges[-1], 120)
    width = float(edges[1] - edges[0])
    dens = st.norm.pdf(xs, mu, sd) * len(res) * width if sd > 0 else np.zeros_like(xs)
    fig, (a1, a2) = fw.new_grid(1, 2, "double", 68)
    a1.grid(axis="y", zorder=0, alpha=0.8)
    a1.bar(edges[:-1], counts, width=width, align="edge", color=BLUE, alpha=0.72, edgecolor="#FFFFFF", lw=0.5, zorder=2)
    a1.plot(xs, dens, color="#1F2937", lw=1.0, ls="--", label=P["normal"], zorder=3)
    a1.axvline(0, color="#6B7280", lw=0.7, ls=":", zorder=2.5)
    a1.set_xlabel(N.with_unit(P["resid"], t))
    a1.set_ylabel(P["count"])
    leg1 = a1.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.88, edgecolor="#E5E7EB",
                     loc="upper left", fontsize=fw.p["legend_size_pt"])
    bar_pts_x = np.r_[np.repeat(edges[:-1], 3) + np.tile([0, 0.5, 1.0], nb) * width, xs]
    bar_pts_y = np.r_[np.repeat(counts, 3), dens]
    _text_clear(fig, a1, leg1, bar_pts_x, bar_pts_y)
    a2.grid(True, zorder=0, alpha=0.8)
    if np.isfinite(sd) and sd > 0:
        a2.axhspan(-sd, sd, color="#6B7280", alpha=0.08, lw=0, zorder=1)
    pt_s = 11 if len(res) > 150 else 16
    pt_a = 0.60 if len(res) > 150 else 0.82
    a2.scatter(p, res, s=pt_s, color=BLUE, alpha=pt_a, edgecolors="#FFFFFF", linewidths=0.35, zorder=3)
    a2.axhline(0, color="#374151", lw=0.85, ls="--", zorder=2)
    a2.set_xlabel(N.with_unit(P["oof"], t))
    a2.set_ylabel(N.with_unit(P["resid"], t))
    us = _u(N, t)
    txt = a2.text(0.97, 0.97, f"N = {len(res)}\n{'均值' if ctx.lang == 'zh' else 'Mean'} = {_nf(mu)}{us}\n"
                  f"{'标准差' if ctx.lang == 'zh' else 's.d.'} = {_nf(sd)}{us}", transform=a2.transAxes,
                  ha="right", va="top", fontsize=fw.p["tick_size_pt"], linespacing=1.3,
                  bbox=dict(boxstyle="round,pad=0.32", fc="#FFFFFF", ec="#D1D5DB", lw=0.45, alpha=0.92))
    _text_clear(fig, a2, txt, p, res)
    pts = pd.DataFrame({"layer": "point", "row": ctx.oof["row"], "actual": y, "oof_pred": p, "residual": res,
                        "bin_left": np.nan, "bin_right": np.nan, "count": np.nan, "x": np.nan, "density": np.nan})
    hist = pd.DataFrame({"layer": "hist_bin", "bin_left": edges[:-1], "bin_right": edges[1:], "count": counts})
    curve = pd.DataFrame({"layer": "normal_curve", "x": xs, "density": dens})
    data = pd.concat([pts, hist, curve], ignore_index=True)

    def _r(d):
        return d.loc[d["layer"] == "point", "residual"].to_numpy(float)
    verify = [("残差均值", mu, lambda d: float(np.mean(_r(d)))), ("残差标准差", sd, lambda d: _sd(_r(d))),
              ("残差偏度", sk, lambda d: float(st.skew(_r(d), bias=False))),
              ("样品数", float(len(res)), lambda d: float(len(_r(d)))),
              ("直方图计数之和 = 样品数", float(len(res)), lambda d: float(d.loc[d["layer"] == "hist_bin", "count"].sum())),
              ("残差 = 实测 − 预测（最大偏差）", 0.0, lambda d: float(np.max(np.abs(
                  _r(d) - (d.loc[d["layer"] == "point", "actual"] - d.loc[d["layer"] == "point", "oof_pred"])))))]
    parts = PV.caption4(ctx.T, P["c_res_m"].format(b=nb),
                        P["c_res_r"].format(m=_nf(mu), s=_nf(sd), sk=f"{sk:.2f}", n=len(res), u=us),
                        P["c_res_i"], P["c_res_n"])
    return fw.save(fig, a1, f"p2_residual_{_s(t)}", "P2 残差诊断", data, parts["method"], len(data), target=t,
                   verify=verify, parts=parts, panels=[a1, a2], extra={"part": PART1})


# ---------------------------------------------------------------- P3 交叉验证各折表现
def fig_cv_folds(fw, ctx: Ctx, cfg):
    P, N, t, r = ctx.P, ctx.names, ctx.t, ctx.r
    if ctx.task != "regression":
        raise Skip("分类任务的各折表现图尚未实现（V3.2 只做回归）")
    if ctx.oof is None or ctx.split is None:
        raise Skip("缺少折外预测或划分表")
    sp = ctx.split
    reps = ctx.reps if ctx.reps is not None else ctx.oof["oof"].to_numpy(float)[:, None]
    y = ctx.y
    base = ctx.oof["baseline"].to_numpy(float) if "baseline" in ctx.oof else None
    R = reps.shape[1]
    us = _u(N, t)
    lim = int(cfg["loocv_max_n"])
    fold_sizes = sp[sp["repeat"] == 0].groupby("fold").size()
    loocv = bool((fold_sizes == 1).all())
    loo_ref = (r.get("loo_reference") or {})
    final = (r.get("decision") or {}).get("final")
    ref_rmse = ((loo_ref.get("models") or {}).get(final) or {}).get("RMSE") if final != "ensemble" else None
    if loocv:
        sub = sp[sp["repeat"] == 0].sort_values("row")
        rows_ = sub["row"].to_numpy(int)
        err = np.abs(y[rows_] - reps[rows_, 0])
        data = pd.DataFrame({"repeat": 1, "fold": sub["fold"].to_numpy() + 1, "row": rows_, "n_val": 1,
                             "abs_err": err, "baseline_abs_err": np.abs(y[rows_] - base[rows_]) if base is not None
                             else np.nan, "loo_reference_rmse": ref_rmse if ref_rmse is not None else np.nan})
        fig, ax = fw.new("double", 65)
        ax.bar(np.arange(len(err)), err, color=BLUE, width=0.7)
        if base is not None:
            ax.scatter(np.arange(len(err)), data["baseline_abs_err"], marker="x", color=GREY, s=10, lw=0.6,
                       label=P["base_x"], zorder=3)
            ax.legend(frameon=False, loc="upper right")
        ax.set_xlabel(P["sample"])
        ax.set_ylabel(N.with_unit(P["abs_err"], t))
        ax.set_xticks(np.arange(len(err)))
        ax.set_xticklabels([str(int(x)) for x in rows_], fontsize=5)
        v = _rmse(y[rows_], reps[rows_, 0])
        bv = _rmse(y[rows_], base[rows_]) if base is not None else float("nan")
        verify = [("LOOCV RMSE", v, lambda d: float(np.sqrt(np.mean(d["abs_err"] ** 2)))),
                  ("朴素基线 LOOCV RMSE", bv, lambda d: float(np.sqrt(np.mean(d["baseline_abs_err"] ** 2))))]
        ax.text(0.01, 0.97, f"LOOCV RMSE = {_nf(v)}{us}", transform=ax.transAxes, va="top",
                fontsize=fw.p["tick_size_pt"])
        result = P["c_cv_r_loo"].format(v=_nf(v), n=len(err), b=_nf(bv), u=us)
        method = P["c_cv_m_loo"].format(split=r.get("split", ""))
        panels, a0 = None, ax
    else:
        recs = []
        for rr in range(min(R, int(sp["repeat"].max()) + 1)):
            s = sp[sp["repeat"] == rr]
            for k, g in s.groupby("fold"):
                va = g["row"].to_numpy(int)
                yy, pp = y[va], reps[va, rr]
                r2 = float(1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2)) if len(va) >= 3 and \
                    np.var(yy) > 0 else np.nan
                recs.append({"repeat": rr + 1, "fold": int(k) + 1, "n_val": len(va), "rmse": _rmse(yy, pp),
                             "r2": r2, "baseline_rmse": _rmse(yy, base[va]) if (base is not None and rr == 0)
                             else np.nan})
        data = pd.DataFrame(recs)
        data["loo_reference_rmse"] = ref_rmse if ref_rmse is not None else np.nan
        fig, (a1, a2) = fw.new_grid(1, 2, "double", 70)
        markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
        # 剔除白底难辨认的亮黄色 #F0E442，保留高对比度色盲安全色板
        oi = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
        K = int(data["fold"].max())
        a1.grid(axis="y", zorder=0, alpha=0.8)
        a2.grid(axis="y", zorder=0, alpha=0.8)
        fmean_rm = data.groupby("fold")["rmse"].mean()
        a1.bar(fmean_rm.index, fmean_rm.values, width=0.58, color="#E5E7EB", alpha=0.55, edgecolor="none", zorder=1)
        series = []
        for rr in sorted(data["repeat"].unique()):
            d = data[data["repeat"] == rr]
            off = (rr - (R + 1) / 2) * 0.1
            col, mk = oi[(rr - 1) % len(oi)], markers[(rr - 1) % len(markers)]
            a1.scatter(d["fold"] + off, d["rmse"], s=18, color=col, marker=mk,
                       edgecolors="#FFFFFF", linewidths=0.35, alpha=0.90, zorder=3, label=P["repeat"].format(r=rr))
            a2.scatter(d["fold"] + off, d["r2"], s=18, color=col, marker=mk,
                       edgecolors="#FFFFFF", linewidths=0.35, alpha=0.90, zorder=3)
            series.append({"color": col, "marker": mk})
        if base is not None:
            d0 = data[data["repeat"] == 1]
            a1.scatter(d0["fold"], d0["baseline_rmse"], marker="x", color="#6B7280", s=16, lw=0.8,
                       zorder=2.5, label=P["base_x"])
        mrm, srm = float(data["rmse"].mean()), _sd(data["rmse"])
        mr2 = float(np.nanmedian(data["r2"])) if data["r2"].notna().any() else float("nan")
        a1.axhline(mrm, color="#1F2937", lw=0.9, ls="-", zorder=2, label=P["fold_mean"])
        if data["r2"].notna().any():
            a2.axhline(float(data["r2"].mean()), color="#1F2937", lw=0.9, ls="-", zorder=2)
        verify = [("逐折 RMSE 均值", mrm, lambda d: float(d["rmse"].mean())),
                  ("逐折 RMSE 标准差", srm, lambda d: _sd(d["rmse"])),
                  ("逐折 R² 中位数", mr2, lambda d: float(np.nanmedian(d["r2"]))),
                  ("折数", float(len(data)), lambda d: float(len(d)))]
        if ref_rmse is not None:
            a1.axhline(float(ref_rmse), color=GREEN, lw=0.85, ls="--",
                       label=P["loo_ref"].format(model=ctx.label(final)))
            verify.append(("留一法对照 RMSE", float(ref_rmse), lambda d: float(d["loo_reference_rmse"].iloc[0])))
        for a in (a1, a2):
            a.set_xlabel(P["fold"])
            a.set_xticks(range(1, K + 1))
        a1.set_ylabel(N.with_unit(P["fold_rmse"], t))
        a2.set_ylabel(P["fold_r2"])
        a1.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#E5E7EB",
                  fontsize=5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        pooled_rmse = (r.get("champion_metrics") or {}).get("RMSE")
        ann_lbl = ("逐折均值 RMSE" if ctx.lang == "zh" else "Mean fold RMSE")
        ann_txt = f"{ann_lbl} = {_nf(mrm)} ± {_nf(srm, 2)}{us}"
        if pooled_rmse is not None and np.isfinite(pooled_rmse):
            p_lbl = ("合并折外 RMSE" if ctx.lang == "zh" else "Pooled OOF RMSE")
            ann_txt += f"\n{p_lbl} = {_nf(float(pooled_rmse))}{us}"
        txt = a1.text(0.02, 0.97, ann_txt, transform=a1.transAxes, va="top", fontsize=fw.p["tick_size_pt"],
                      linespacing=1.3, bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#D1D5DB", lw=0.45, alpha=0.92))
        _text_clear(fig, a1, txt, np.r_[data["fold"], data["fold"]],
                    np.r_[data["rmse"], data["baseline_rmse"].fillna(data["rmse"])])
        result = P["c_cv_r"].format(m=_nf(mrm), s=_nf(srm, 2), nf=len(data), r2=f"{mr2:.3f}", u=us)
        d1 = data[(data["repeat"] == 1) & data["baseline_rmse"].notna()]
        if len(d1):
            kb = int((d1["rmse"] < d1["baseline_rmse"]).sum())
            result += P["c_cv_r_base"].format(k=kb, K=len(d1))
            verify.append(("第 1 次重复低于朴素基线的折数", float(kb), lambda d: float(
                ((d["repeat"] == 1) & d["baseline_rmse"].notna() & (d["rmse"] < d["baseline_rmse"])).sum())))
        if ref_rmse is not None:
            result += P["c_cv_r_ref"].format(v=_nf(float(ref_rmse)), u=us)
        method = P["c_cv_m"].format(split=r.get("split", ""), nf=len(data))
        panels, a0 = [a1, a2], a1
    n = ctx.n
    if n <= lim:
        note = P["c_cv_n_small"].format(n=n, lim=lim) if loocv else \
            P["c_cv_n_small2"].format(n=n, lim=lim, split=r.get("split", ""))
    else:
        note = P["c_cv_n"]
    parts = PV.caption4(ctx.T, method, result, P["c_cv_i"], note)
    return fw.save(fig, a0, f"p3_cv_folds_{_s(t)}", "P3 交叉验证各折表现", data, method, len(data),
                   series=None if loocv else series, target=t, verify=verify, parts=parts, panels=panels,
                   extra={"part": PART1, "loocv": loocv})


# ---------------------------------------------------------------- P4 学习曲线
def _clone_fold(fm):
    from sklearn.base import clone
    mem = getattr(fm, "members", None)
    if mem is not None:
        cl = [clone(x) for x in mem]
        return ("avg", cl)
    return ("one", clone(fm))


def _fit_predict(cl, Xtr, ytr, Xs):
    kind, est = cl
    if kind == "avg":
        for e in est:
            e.fit(Xtr, ytr)
        return [np.mean([e.predict(X) for e in est], axis=0) for X in Xs]
    est.fit(Xtr, ytr)
    return [np.asarray(est.predict(X), float) for X in Xs]


def fig_learning_curve(fw, ctx: Ctx, cfg):
    P, N, t = ctx.P, ctx.names, ctx.t
    n, G = ctx.n, int(ctx.r.get("G") or 0)
    mn, mg = int(cfg["learning_curve_min_n"]), int(cfg["learning_curve_min_groups"])
    if n < mn or G < mg:
        raise Skip(f"数据量不足：样品数 N = {n}（需 ≥ {mn}）、独立批次 G = {G}（需 ≥ {mg}）。学习曲线要把训练折再切成 "
                   f"{len(cfg['learning_curve_fractions'])} 档，样品太少时每档只有几个样品，曲线没有意义")
    if ctx.task != "regression":
        raise Skip("分类任务的学习曲线尚未实现（V3.2 只做回归）")
    fms = ctx.objs.get("cvplus_fold_models") if ctx.objs else None
    if not fms or ctx.fold_of is None or ctx.X is None:
        raise Skip("模型包中没有各折模型或训练数据矩阵")
    y, X = ctx.y, ctx.X
    groups = ctx.oof["group"].astype(str).to_numpy()
    labels = sorted(set(ctx.fold_of.tolist()))
    rng = np.random.default_rng(ctx.seed("learning_curve"))
    rows = []
    for k, fm in enumerate(fms):
        va = np.where(ctx.fold_of == labels[k])[0]
        tr = np.where(ctx.fold_of != labels[k])[0]
        ug = np.array(sorted(set(groups[tr].tolist())))
        order = rng.permutation(len(ug))
        for fr in cfg["learning_curve_fractions"]:
            take = set(ug[order[: max(2, int(math.ceil(fr * len(ug))))]].tolist())
            sub = tr[np.isin(groups[tr], list(take))]
            ptr, pva = _fit_predict(_clone_fold(fm), X.iloc[sub], y[sub], [X.iloc[sub], X.iloc[va]])
            rows.append({"fold": k + 1, "fraction": float(fr), "n_train": len(sub),
                         "train_rmse": _rmse(y[sub], ptr), "val_rmse": _rmse(y[va], pva)})
    data = pd.DataFrame(rows)
    g = data.groupby("fraction")
    fig, ax = fw.new("single", 72)
    ax.grid(True, zorder=0, alpha=0.8)
    xs = g["n_train"].mean()
    for col, c, ls, lab in (("train_rmse", BLUE, "-", P["train"]), ("val_rmse", VERM, "--", P["val"])):
        mu, sd = g[col].mean(), g[col].std(ddof=1)
        ax.plot(xs, mu, color=c, ls=ls, lw=1.3, marker="o", ms=3.8, mec="#FFFFFF", mew=0.45, zorder=3, label=lab)
        ax.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.14, lw=0, zorder=2)
    ax.set_xlabel(P["n_train"])
    ax.set_ylabel(N.with_unit("RMSE", t))
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.88, edgecolor="#E5E7EB")
    us = _u(N, t)
    K = len(labels)
    v = float(g["val_rmse"].mean().iloc[-1])
    tt = float(g["train_rmse"].mean().iloc[-1])
    verify = [("全部训练折验证 RMSE", v, lambda d: float(d.groupby("fraction")["val_rmse"].mean().iloc[-1])),
              ("全部训练折训练 RMSE", tt, lambda d: float(d.groupby("fraction")["train_rmse"].mean().iloc[-1]))]
    fr_txt = "、".join(f"{int(f * 100)}%" for f in cfg["learning_curve_fractions"]) if ctx.lang == "zh" else \
        ", ".join(f"{int(f * 100)}%" for f in cfg["learning_curve_fractions"])
    parts = PV.caption4(ctx.T, P["c_lc_m"].format(fr=fr_txt, K=K), P["c_lc_r"].format(v=_nf(v), t=_nf(tt),
                                                                                     K=K, u=us),
                        P["c_lc_i"], P["c_lc_n"].format(n=mn, g=mg))
    series = [{"color": BLUE, "linestyle": "solid"}, {"color": VERM, "linestyle": "dashed"}]
    return fw.save(fig, ax, f"p4_learning_curve_{_s(t)}", "P4 学习曲线", data, parts["method"], len(data),
                   series=series, target=t, verify=verify, parts=parts, extra={"part": PART1})


# ---------------------------------------------------------------- 树：节点表与绘制
def _sk_nodes(tree, fnames, scaler, n_num, regression=True):
    tr = tree.tree_
    nodes = {}
    for i in range(tr.node_count):
        leaf = tr.children_left[i] == -1
        j = int(tr.feature[i])
        thr = float(tr.threshold[i])
        if not leaf and scaler is not None and j < n_num:
            thr = thr * scaler[1][j] + scaler[0][j]
        val = tr.value[i]
        v = float(val[0][0]) if regression else float(np.argmax(val[0]))
        nodes[i] = {"leaf": bool(leaf), "left": int(tr.children_left[i]), "right": int(tr.children_right[i]),
                    "feature": None if leaf else fnames[j], "threshold": np.nan if leaf else thr,
                    "n": float(tr.n_node_samples[i]), "value": v}
    return nodes, 0, "≤"


def _xgb_nodes(model, idx, fnames, scaler, n_num):
    df = model.get_booster().trees_to_dataframe()
    df = df[df["Tree"] == idx]
    nodes = {}
    ids = {r["ID"]: int(r["Node"]) for _, r in df.iterrows()}
    for _, r in df.iterrows():
        leaf = r["Feature"] == "Leaf"
        j = None
        if not leaf:
            f = str(r["Feature"])
            j = int(f[1:]) if f.startswith("f") and f[1:].isdigit() else (fnames.index(f) if f in fnames else None)
        thr = float(r["Split"]) if not leaf else np.nan
        if not leaf and scaler is not None and j is not None and j < n_num:
            thr = thr * scaler[1][j] + scaler[0][j]
        nodes[int(r["Node"])] = {"leaf": bool(leaf), "left": ids.get(r["Yes"], -1) if not leaf else -1,
                                 "right": ids.get(r["No"], -1) if not leaf else -1,
                                 "feature": None if leaf else (fnames[j] if j is not None else str(r["Feature"])),
                                 "threshold": thr, "n": float(r["Cover"]),
                                 "value": float(r["Gain"]) if leaf else np.nan}
    return nodes, 0, "<"


def _hgb_nodes(model, idx, fnames, scaler, n_num):
    arr = model._predictors[idx][0].nodes
    nodes = {}
    for i in range(len(arr)):
        leaf = bool(arr["is_leaf"][i])
        j = int(arr["feature_idx"][i])
        thr = float(arr["num_threshold"][i])
        if not leaf and scaler is not None and j < n_num:
            thr = thr * scaler[1][j] + scaler[0][j]
        nodes[i] = {"leaf": leaf, "left": int(arr["left"][i]) if not leaf else -1,
                    "right": int(arr["right"][i]) if not leaf else -1, "feature": None if leaf else fnames[j],
                    "threshold": np.nan if leaf else thr, "n": float(arr["count"][i]),
                    "value": float(arr["value"][i]) if leaf else np.nan}
    return nodes, 0, "≤"


def _layout(nodes, root, maxd):
    pos, order = {}, []
    nxt = [0]

    def rec(i, d, parent, branch):
        nd = nodes[i]
        trunc = (not nd["leaf"]) and d >= maxd
        order.append((i, d, parent, branch, trunc))
        if nd["leaf"] or trunc:
            pos[i] = (float(nxt[0]), -float(d))
            nxt[0] += 1
            return pos[i][0]
        xl = rec(nd["left"], d + 1, i, "yes")
        xr = rec(nd["right"], d + 1, i, "no")
        pos[i] = ((xl + xr) / 2, -float(d))
        return pos[i][0]
    rec(root, 0, -1, "")
    return pos, order


def _draw_tree(fw, ctx, nodes, root, op, maxd, boost, fid, kind, method, note, sel, extra, nlab="n"):
    """nlab：节点样品量的标签。XGBoost 的节点量是 cover（行抽样后该节点训练样品的 Hessian 之和，
    平方误差下等于抽样后的样品数），不等于全部样品数，因此标「cover」而不是「n」。"""
    P, N, t = ctx.P, ctx.names, ctx.t
    pos, order = _layout(nodes, root, maxd)
    rows = []
    for i, d, parent, branch, trunc in order:
        nd = nodes[i]
        rows.append({"node_id": i, "depth": d, "parent": parent, "branch": branch,
                     "feature": nd["feature"] if not (nd["leaf"] or trunc) else "",
                     "op": op if not (nd["leaf"] or trunc) else "",
                     "threshold": nd["threshold"] if not (nd["leaf"] or trunc) else np.nan,
                     "n": nd["n"], "value": nd["value"], "is_leaf": nd["leaf"], "collapsed": trunc,
                     "x": pos[i][0], "y": pos[i][1], **sel})
    data = pd.DataFrame(rows)
    n_leaves = int((data["is_leaf"] | data["collapsed"]).sum())
    fig, ax = fw.new("double", max(58, 24 * (maxd + 1)))
    fs = 5
    us = _u(N, t)
    verify = []
    node_texts = {}
    wrap_w = 16 if n_leaves >= 7 else 20
    for _, rr in data.iterrows():
        x, yv = rr["x"], rr["y"]
        nid = int(rr["node_id"])
        if rr["collapsed"]:
            txt = P["more"].format(n=_nf(rr["n"], 4)).replace("n =", f"{nlab} =")
            fc = "#F2F2F2"
        elif rr["is_leaf"]:
            sym = "Δ" if boost else "ŷ"
            txt = f"{nlab} = {_nf(rr['n'], 4)}\n{sym} = {_nf(rr['value'])}"
            fc = "#FCE4D6"
            verify.append((f"节点 {nid} 值", float(rr["value"]),
                           lambda d, _i=nid: float(d.loc[d["node_id"] == _i, "value"].iloc[0])))
        else:
            fu = N.unit(rr["feature"]) if rr["feature"] in ctx.num else ""
            cond_line = PV._wrap_label(
                f"{N.name(rr['feature'])} {op} {_nf(rr['threshold'], 4)}{(' ' + fu) if fu else ''}",
                wrap_w,
            )
            txt = f"{cond_line}\n{nlab} = {_nf(rr['n'], 4)}"
            if not boost and np.isfinite(rr["value"]):
                txt += f"\nŷ = {_nf(rr['value'])}"
            fc = "#DCEBF7"
            verify.append((f"节点 {nid} 阈值", float(rr["threshold"]),
                           lambda d, _i=nid: float(d.loc[d["node_id"] == _i, "threshold"].iloc[0])))
        verify.append((f"节点 {nid} 样品数", float(rr["n"]),
                       lambda d, _i=nid: float(d.loc[d["node_id"] == _i, "n"].iloc[0])))
        node_texts[nid] = ax.text(x, yv, txt, fontsize=fs, ha="center", va="center", zorder=2,
                                  bbox={"boxstyle": "round,pad=0.28", "fc": fc, "ec": "#555555", "lw": 0.4})
    ax.set_xlim(-0.68, max(n_leaves - 0.32, 0.68))
    ax.set_ylim(-maxd - 0.65, 0.65)
    ax.axis("off")
    fig.tight_layout()
    fig.canvas.draw()
    inv_tr = ax.transData.inverted()
    node_boxes = {}
    for nid, tx in node_texts.items():
        bb = tx.get_bbox_patch().get_window_extent()
        (x0, y0), (x1, y1) = inv_tr.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        node_boxes[nid] = (x0, y0, x1, y1)
    for _, rr in data.iterrows():
        if rr["parent"] >= 0:
            pid = int(rr["parent"])
            cid = int(rr["node_id"])
            px, _ = pos[pid]
            cx, _ = rr["x"], rr["y"]
            py_bot = node_boxes[pid][1]
            cy_top = node_boxes[cid][3]
            ax.plot([px, cx], [py_bot, cy_top], color=GREY, lw=0.55, zorder=1)
            ax.text((px + cx) / 2, (py_bot + cy_top) / 2, P[rr["branch"]], fontsize=fs, color="#555555",
                    ha="center", va="center", zorder=1.5,
                    bbox={"boxstyle": "round,pad=0.1", "fc": "#FFFFFF", "ec": "none"})
    r0 = data.iloc[0]
    if r0["is_leaf"]:
        raise Skip("代表树只有一个叶节点（模型没有做任何分裂，常见于样品数小于 2 × 最小叶样品数），没有分裂可画")
    fu = N.unit(r0["feature"]) if r0["feature"] in ctx.num else ""
    result = P["c_tree_r"].format(f=N.name(r0["feature"]), op=op, thr=_nf(r0["threshold"], 4),
                                  fu=(" " + fu) if fu else "", n=_nf(r0["n"], 4)).replace("（n =", f"（{nlab} =") \
        .replace("(n =", f"({nlab} =")
    if nlab != "n":
        note += ("节点的 cover 为行抽样后落入该节点的训练样品的 Hessian 之和（平方误差下即抽样后的样品数）。"
                 if ctx.lang == "zh" else " Node 'cover' is the Hessian sum of the (row-subsampled) training samples "
                 "in the node, i.e. the subsampled sample count under squared error.")
    parts = PV.caption4(ctx.T, method, result, P["c_tree_i"], note)
    return fw.save(fig, ax, fid, kind, data, method, len(data), target=t, verify=verify, parts=parts,
                   extra={"part": PART1, **extra})


def fig_tree(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    """M1 决策树 / M2 代表树（森林：最接近整体预测；提升：增量方差最大）。"""
    P, N, t = ctx.P, ctx.names, ctx.t
    u = unwrap(m.final)
    kind = model_kind(m.final)
    if ctx.X is None:
        raise Skip("缺少训练数据矩阵：" + ctx.x_note)
    Xt = u.Xt(ctx.X)
    fnames = u.names(ctx.X)
    sc = _scaler(u.pre, ctx.num) if u.pre is not None else None
    nn = len(ctx.num)
    maxd = int(cfg["tree_max_depth_draw"])
    reg = ctx.task == "regression"
    name = type(u.model).__name__
    us = _u(N, t)
    log_note = (P["log_note"] if u.inv is not None else "")
    sfx = f"_{_s(m.cid)}" if multi else ""
    if kind == "tree":
        nodes, root, op = _sk_nodes(u.model, fnames, sc, nn, reg)
        return _draw_tree(fw, ctx, nodes, root, op, maxd, False, f"m1_tree_{_s(t)}{sfx}", "M1 决策树结构",
                          P["c_tree_m_dt"].format(d=maxd), P["c_tree_n_dt"].format(d=maxd) + log_note,
                          {"tree_index": 0, "selection_rule": "final_tree", "selection_score": np.nan},
                          {"model": m.cid})
    if kind == "forest":
        Ps = np.vstack([e.predict(Xt) for e in u.model.estimators_])
        if not reg:
            raise Skip("分类森林的代表树尚未实现（V3.2 只做回归）")
        full = Ps.mean(axis=0)
        score = np.sqrt(np.mean((Ps - full) ** 2, axis=1))
        i = int(np.argmin(score))
        nodes, root, op = _sk_nodes(u.model.estimators_[i], fnames, sc, nn, True)
        sel = {"tree_index": i + 1, "selection_rule": "min_rmse_to_forest", "selection_score": float(score[i])}
        method = P["c_tree_m_rf"].format(T=len(Ps), s=_nf(float(score[i])), u=us if u.inv is None else "",
                                         i=i + 1, d=maxd)
        note = P["c_tree_n_rf"].format(d=maxd) if getattr(u.model, "bootstrap", False) else \
            P["c_tree_n_dt"].format(d=maxd)
        return _draw_tree(fw, ctx, nodes, root, op, maxd, False, f"m2_rep_tree_{_s(t)}{sfx}", "M2 代表树", method,
                          note + log_note, sel, {"model": m.cid})
    if kind == "boost":
        if name not in ("XGBRegressor", "HistGradientBoostingRegressor"):
            raise Skip(f"{name} 的树结构暂不绘制（CatBoost 为对称树、LightGBM 等格式另行适配）")
        _, its, preds = staged(u.model, Xt, 10 ** 9)
        cum = np.vstack(preds)                       # 第 k 行 = 前 k 棵树（含初始常数）的预测
        # 第 1 棵树的增量 = cum[0] − 初始常数；常数不影响方差，因此直接用 cum[0]
        inc = np.diff(np.vstack([np.zeros(cum.shape[1]), cum]), axis=0)
        sd = inc.std(axis=1)
        i = int(np.argmax(sd))
        if name == "XGBRegressor":
            nodes, root, op = _xgb_nodes(u.model, i, fnames, sc, nn)
        else:
            nodes, root, op = _hgb_nodes(u.model, i, fnames, sc, nn)
        sel = {"tree_index": i + 1, "selection_rule": "max_sd_of_increment", "selection_score": float(sd[i])}
        method = P["c_tree_m_gb"].format(T=len(sd), s=_nf(float(sd[i])), u=us if u.inv is None else "", i=i + 1,
                                         d=maxd)
        return _draw_tree(fw, ctx, nodes, root, op, maxd, True, f"m2_rep_tree_{_s(t)}{sfx}", "M2 代表树", method,
                          P["c_tree_n_gb"].format(d=maxd) + log_note, sel, {"model": m.cid},
                          nlab="cover" if name == "XGBRegressor" else "n")
    raise Skip("不是树模型")


# ---------------------------------------------------------------- M3 内置特征重要性
def fig_native_importance(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    u = unwrap(m.final)
    name = type(u.model).__name__
    fnames = u.names(ctx.X)
    if name.startswith("CatBoost"):
        imp, how = np.asarray(u.model.get_feature_importance(), float), P["how_pvc"]
    elif hasattr(u.model, "feature_importances_"):
        imp = np.asarray(u.model.feature_importances_, float)
        how = P["how_gain"] if name.startswith("XGB") else (P["how_split"] if name.startswith("LGBM") else P["how_mdi"])
    else:
        raise Skip(f"{name} 没有内置特征重要性（直方图梯度提升不提供），请看 SHAP 蜂群图与图 ④ 置换重要性")
    if len(imp) != len(fnames) or not np.isfinite(imp).all() or imp.sum() <= 0:
        raise Skip("内置特征重要性与特征名对不上或全为 0")
    imp = imp / imp.sum()
    k = int(min(cfg["top_k_features"], len(imp)))
    order = np.argsort(-imp)[:k]
    data = pd.DataFrame({"rank": np.arange(1, k + 1), "feature": [fnames[i] for i in order],
                         "label": [N.name(fnames[i]) for i in order], "importance": imp[order],
                         "importance_type": how})
    ylabs = [PV._wrap_label(lb, 20) for lb in data["label"]]
    width_key = "onehalf" if any(len(x) > 14 for x in data["label"]) else "single"
    fig, ax = fw.new(width_key, max(58, 6.2 * k + 20))
    ax.grid(axis="x", zorder=0, alpha=0.8)
    bar_cols = [VERM if i == 0 else (BLUE if i < 3 else "#6B9AC4") for i in range(k)]
    ax.barh(range(k), data["importance"], color=bar_cols, height=0.60, edgecolor="#FFFFFF", lw=0.35, zorder=3)
    xmax = float(data["importance"].max()) or 1.0
    for i_b, v in enumerate(data["importance"]):
        ax.text(float(v) + 0.02 * xmax, i_b, f"{float(v) * 100:.1f}%", va="center", ha="left",
                fontsize=5, color="#374151")
    ax.set_xlim(0, xmax * 1.18)
    ax.set_yticks(range(k))
    ax.set_yticklabels(ylabs)
    ax.invert_yaxis()
    ax.set_xlabel(P["imp_x"].format(how=how))
    k3 = min(3, k)
    p1 = float(data["importance"].iloc[0])
    verify = [("第一名占比", p1, lambda d: float(d["importance"].iloc[0]))]
    sep = "、" if ctx.lang == "zh" else ", "
    parts = PV.caption4(ctx.T, P["c_imp_m"].format(how=how, k=k),
                        P["c_imp_r"].format(k=k3, names=sep.join(data["label"].head(k3)), p=f"{p1 * 100:.1f}"),
                        P["c_imp_i"], P["c_imp_n"])
    return fw.save(fig, ax, f"m3_native_importance_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""),
                   "M3 内置特征重要性", data, parts["method"], len(data), target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- M4 / M5 SHAP
def _shap(ctx, m, cfg):
    """返回 (Unwrapped, Xt, 行号, shap 值 n×p, 基准值, 模型输出, 特征名)；不满足可加性则 Skip。"""
    if ctx.task != "regression":
        raise Skip("分类任务的 SHAP 图尚未实现（V3.2 只做回归）")
    if ctx.X is None:
        raise Skip("缺少训练数据矩阵：" + ctx.x_note)
    try:
        import shap
    except Exception as e:  # noqa: BLE001
        raise Skip(f"未安装 shap：{type(e).__name__}") from None
    cache = getattr(ctx, "_shap_cache", {})
    if m.cid in cache:
        return cache[m.cid]
    u = unwrap(m.final)
    Xt = u.Xt(ctx.X)
    idx = np.arange(len(Xt))
    if len(idx) > int(cfg["shap_max_samples"]):
        idx = np.sort(np.random.default_rng(ctx.seed("shap", m.cid)).choice(len(Xt), int(cfg["shap_max_samples"]),
                                                                            replace=False))
    Xs = Xt[idx]
    try:
        ex = shap.TreeExplainer(u.model)
        sv = np.asarray(ex.shap_values(Xs, check_additivity=False), float)
        base = float(np.ravel(ex.expected_value)[0])
    except Exception as e:  # noqa: BLE001
        raise Skip(f"TreeExplainer 不支持该模型：{type(e).__name__}: {str(e)[:80]}") from None
    out = np.asarray(u.model.predict(Xs), float)
    dev = float(np.max(np.abs(base + sv.sum(axis=1) - out))) / max(float(np.max(np.abs(out))), 1e-300)
    if dev > 1e-4:
        raise PV.FigureDataError(f"SHAP 可加性核对未通过（最大相对偏差 {dev:.2e}）")
    res = (u, Xs, idx, sv, base, out, u.names(ctx.X), dev)
    cache[m.cid] = res
    ctx._shap_cache = cache
    return res


def _swarm(vals, nbins=60, width=0.38):
    vals = np.asarray(vals, float)
    n = len(vals)
    if n == 0:
        return vals
    q = np.round(nbins * (vals - vals.min()) / (np.ptp(vals) + 1e-12))
    order = np.argsort(vals, kind="mergesort")
    ys = np.zeros(n)
    layer, last = 0, None
    for i in order:
        if q[i] != last:
            layer = 0
        ys[i] = math.ceil(layer / 2) * ((layer % 2) * 2 - 1)
        layer += 1
        last = q[i]
    mx = np.max(np.abs(ys)) or 1.0
    return ys * width / mx


def _feat_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_orange", [BLUE, "#D9D9D9", VERM])


def fig_shap_beeswarm(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    u, Xs, idx, sv, base, out, fnames, dev = _shap(ctx, m, cfg)
    k = int(min(cfg["top_k_features"], sv.shape[1]))
    mabs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mabs)[:k]
    rows = []
    for rank, j in enumerate(order):
        fv = Xs[:, j]
        rk = pd.Series(fv).rank(pct=True).to_numpy() if np.ptp(fv) > 0 else np.full(len(fv), 0.5)
        jit = _swarm(sv[:, j])
        for i in range(len(idx)):
            rows.append({"rank": rank + 1, "feature": fnames[j], "label": N.name(fnames[j]), "row": int(idx[i]),
                         "shap": sv[i, j], "feature_value_model_space": fv[i], "color_rank": rk[i],
                         "y": rank + jit[i], "base_value": base, "model_output": out[i],
                         "row_shap_sum": float(sv[i].sum())})
    data = pd.DataFrame(rows)
    fig, ax = fw.new("onehalf", max(60, 6 * k + 22))
    cm = _feat_cmap()
    sc = ax.scatter(data["shap"], data["y"], c=data["color_rank"], cmap=cm, vmin=0, vmax=1, s=5, lw=0, zorder=3)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_yticks(range(k))
    ax.set_yticklabels([PV._wrap_label(N.name(fnames[j]), 15) for j in order])
    ax.set_ylim(k - 0.5, -0.5)
    u0 = N.unit(t) if u.inv is None else "log"
    ax.set_xlabel(P["shap_x"].format(u0=u0 or "—"))
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05, ticks=[0, 1])
    cb.ax.set_yticklabels([P["low"], P["high"]])
    cb.set_label(P["fv"])
    cb.outline.set_linewidth(0.4)
    f0, v0 = fnames[order[0]], float(mabs[order[0]])
    verify = [("平均 |SHAP| 最大值", v0, lambda d: float(d[d["rank"] == 1]["shap"].abs().mean())),
              ("可加性（基准值 + SHAP 之和 = 模型输出）", 1.0,
               lambda d: float(np.max(np.abs(d.groupby("row")["base_value"].first() + d.groupby("row")[
                   "row_shap_sum"].first() - d.groupby("row")["model_output"].first())) <= 1e-4 * max(
                   float(d["model_output"].abs().max()), 1e-300)))]
    us = _u(N, t) if u.inv is None else ""
    note = P["c_bee_n"] + (P["log_note"] if u.inv is not None else "")
    parts = PV.caption4(ctx.T, P["c_bee_m"].format(n=len(idx), k=k), P["c_bee_r"].format(f=N.name(f0), v=_nf(v0),
                                                                                       u=us),
                        P["c_bee_i"], note)
    return fw.save(fig, ax, f"m4_shap_beeswarm_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M4 SHAP 蜂群图", data,
                   parts["method"], len(data), target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid, "shap_additivity_max_rel_dev": dev})


def fig_shap_waterfall(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    u, Xs, idx, sv, base, out, fnames, dev = _shap(ctx, m, cfg)
    i = int(np.argmin(np.abs(out - np.median(out))))
    row = int(idx[i])
    contrib = sv[i]
    k = int(min(cfg["waterfall_top_k"], len(contrib)))
    order = np.argsort(-np.abs(contrib))
    top, rest = order[:k], order[k:]
    raw = ctx.X.iloc[row]
    items = []
    for j in top:
        f = fnames[j]
        val = raw[f] if f in raw.index else Xs[i, j]
        items.append({"feature": f, "label": N.name(f), "feature_value": float(val) if np.isscalar(val) and
                      pd.notna(val) and not isinstance(val, str) else np.nan, "shap": float(contrib[j])})
    if len(rest):
        items.append({"feature": "__rest__", "label": P["rest"].format(k=len(rest)), "feature_value": np.nan,
                      "shap": float(contrib[rest].sum())})
    d = pd.DataFrame(items)
    d = d.iloc[::-1].reset_index(drop=True)          # 自下而上：其余 → 贡献最大
    cum = base + np.concatenate([[0.0], np.cumsum(d["shap"].to_numpy())])
    d["start"] = cum[:-1]
    d["end"] = cum[1:]
    d["base_value"] = base
    d["model_output"] = float(out[i])
    d["row"] = row
    d["group"] = str(ctx.oof["group"].iloc[row])
    fig, ax = fw.new("onehalf", max(60, 6.5 * len(d) + 22))
    us = _u(N, t) if u.inv is None else ""
    span = float(np.ptp(np.r_[cum, base, out[i]])) or 1.0
    for yy, rr in d.iterrows():
        c = VERM if rr["shap"] >= 0 else BLUE
        ax.barh(yy, rr["shap"], left=rr["start"], color=c, height=0.6, hatch="" if rr["shap"] >= 0 else "////",
                edgecolor="#FFFFFF", lw=0.3)
        sgn = "+" if rr["shap"] >= 0 else "−"
        ax.text(max(rr["start"], rr["end"]) + 0.01 * span, yy, f"{sgn}{_nf(abs(rr['shap']))}", va="center",
                fontsize=5)
    labs = []
    for _, rr in d.iterrows():
        if rr["feature"] == "__rest__" or not np.isfinite(rr["feature_value"]):
            labs.append(rr["label"])
        else:
            fu = N.unit(rr["feature"]) if rr["feature"] in ctx.num else ""
            labs.append(f"{rr['label']} = {_nf(rr['feature_value'], 4)}{(' ' + fu) if fu else ''}")
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([PV._wrap_label(lb, 20) for lb in labs])
    ax.axvline(base, color=GREY, lw=0.6, ls="--")
    ax.axvline(float(out[i]), color="#000000", lw=0.6, ls=":")
    ax.set_ylim(-1.2, len(d) + 0.2)
    lbl = {"fontsize": 5, "ha": "center", "va": "center",
           "bbox": {"boxstyle": "round,pad=0.15", "fc": "#FFFFFF", "ec": "none"}}
    ax.text(base, -0.9, f"E[f(X)] = {_nf(base, 4)}", **lbl)
    ax.text(float(out[i]), len(d) - 0.35, f"f(x) = {_nf(float(out[i]), 4)}", **lbl)
    ax.set_xlim(min(cum.min(), base) - 0.08 * span, max(cum.max(), base) + 0.15 * span)
    u0 = N.unit(t) if u.inv is None else "log"
    ax.set_xlabel(P["wf_x"].format(u0=u0 or "—"))
    verify = [("E[f(X)]", base, lambda dd: float(dd["base_value"].iloc[0])),
              ("f(x)", float(out[i]), lambda dd: float(dd["model_output"].iloc[0])),
              # 可加性：E[f(X)] + 各贡献之和与 f(x) 的差不超过 SHAP 容差（树模型内部用 float32，差在 1e-6 量级）；
              # 成立时重算值取 CSV 中的 f(x)，不成立时为 NaN（必然对不上 → 报错）
              ("f(x) = E[f(X)] + 各贡献之和（容差 1e-4 × |f(x)|）", float(out[i]),
               lambda dd: float(dd["model_output"].iloc[0]) if abs(float(
                   dd["base_value"].iloc[0] + dd["shap"].sum()) - float(dd["model_output"].iloc[0])) <= 1e-4 * max(
                   abs(float(dd["model_output"].iloc[0])), 1e-300) else np.nan)]
    for _, rr in d.iterrows():
        verify.append((f"贡献 {rr['feature']}", float(rr["shap"]),
                       lambda dd, _f=str(rr["feature"]): float(dd.loc[dd["feature"].astype(str) == _f, "shap"].iloc[0])))
    fmax = d.iloc[-1]
    note = P["c_wf_n"].format(k=k) + (P["log_note"] if u.inv is not None else "")
    parts = PV.caption4(ctx.T, P["c_wf_m"].format(row=row, g=d["group"].iloc[0]),
                        P["c_wf_r"].format(b=_nf(base), fx=_nf(float(out[i])), f=fmax["label"],
                                           c=("+" if fmax["shap"] >= 0 else "−") + _nf(abs(float(fmax["shap"]))),
                                           u=us),
                        P["c_wf_i"], note)
    series = [{"color": VERM, "marker": "s", "linestyle": "solid"}, {"color": BLUE, "marker": "s", "linestyle": "////"}]
    return fw.save(fig, ax, f"m5_shap_waterfall_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M5 SHAP 瀑布图",
                   d, parts["method"], len(d), series=series, target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid, "explained_row": row})


# ---------------------------------------------------------------- M6 SVM 决策边界
def fig_svm(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression":
        raise Skip("分类 SVM 的决策边界图尚未实现（V3.2 只做回归）")
    if ctx.X is None:
        raise Skip("缺少训练数据矩阵：" + ctx.x_note)
    from sklearn.decomposition import PCA
    u = unwrap(m.final)
    Xt = u.Xt(ctx.X)
    if Xt.shape[1] < 2:
        raise Skip("特征少于 2 个，无法投影到二维")
    pca = PCA(n_components=2, svd_solver="full").fit(Xt)
    Z = pca.transform(Xt)
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    pad = 0.08 * (hi - lo)
    g = 80
    g1, g2 = np.linspace(lo[0] - pad[0], hi[0] + pad[0], g), np.linspace(lo[1] - pad[1], hi[1] + pad[1], g)
    G1, G2 = np.meshgrid(g1, g2)
    grid = np.column_stack([G1.ravel(), G2.ravel()])
    pred = u.out(u.model.predict(pca.inverse_transform(grid)))
    y = ctx.y
    sv = np.zeros(len(Xt), bool)
    sv[np.asarray(u.model.support_, int)] = True
    evr = pca.explained_variance_ratio_
    fig, ax = fw.new("single", 75)
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=float(min(pred.min(), y.min())), vmax=float(max(pred.max(), y.max())))
    cs = ax.contourf(G1, G2, pred.reshape(G1.shape), levels=12, cmap="viridis", norm=norm, alpha=0.85)
    ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="viridis", norm=norm, s=10, edgecolor="#FFFFFF", lw=0.4, zorder=3,
               label=P["train_pts"])
    ax.scatter(Z[sv, 0], Z[sv, 1], s=34, facecolor="none", edgecolor="#000000", lw=0.6, zorder=4, label=P["sv"])
    ax.set_xlabel(P["pc"].format(i=1, v=f"{evr[0] * 100:.1f}"))
    ax.set_ylabel(P["pc"].format(i=2, v=f"{evr[1] * 100:.1f}"))
    cb = fig.colorbar(cs, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(N.with_unit(ctx.T["pred_of"].format(name=N.name(t)), t))
    cb.outline.set_linewidth(0.4)
    ax.legend(frameon=False, loc="upper left", fontsize=5)
    gd = pd.DataFrame({"layer": "grid", "pc1": grid[:, 0], "pc2": grid[:, 1], "pred": pred})
    sd = pd.DataFrame({"layer": "sample", "row": ctx.oof["row"].to_numpy(), "pc1": Z[:, 0], "pc2": Z[:, 1],
                       "actual": y, "support_vector": sv})
    pd_ = pd.DataFrame({"layer": "pca", "component": [1, 2], "explained_variance_ratio": evr})
    data = pd.concat([gd, sd, pd_], ignore_index=True)
    k = int(sv.sum())
    verify = [("支持向量个数", float(k), lambda d: float(d.loc[d["layer"] == "sample", "support_vector"].astype(bool).sum())),
              ("样品数", float(len(Xt)), lambda d: float((d["layer"] == "sample").sum())),
              ("PC1 解释方差", float(evr[0]), lambda d: float(d.loc[d["layer"] == "pca", "explained_variance_ratio"].iloc[0])),
              ("PC2 解释方差", float(evr[1]), lambda d: float(d.loc[d["layer"] == "pca", "explained_variance_ratio"].iloc[1]))]
    parts = PV.caption4(ctx.T, P["c_svm_m"].format(p=Xt.shape[1]),
                        P["c_svm_r"].format(k=k, n=len(Xt), a=f"{evr[0] * 100:.1f}", b=f"{evr[1] * 100:.1f}"),
                        P["c_svm_i"], P["c_svm_n"].format(p=Xt.shape[1]))
    series = [{"color": "#21918C", "marker": "o"}, {"color": "#000000", "marker": "o-open"}]
    return fw.save(fig, ax, f"m6_svm_boundary_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M6 SVM 决策边界",
                   data, parts["method"], len(data), series=series, target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- M7 高斯过程
def _top_numeric(ctx, k, min_unique: int = 1):
    out = [rr["feature"] for rr in (ctx.r.get("importance") or []) if rr["feature"] in ctx.num]
    for c in ctx.num:
        if c not in out:
            out.append(c)
    if min_unique > 1 and ctx.X is not None:
        cont = [c for c in out if c in ctx.X.columns and int(ctx.X[c].nunique(dropna=True)) >= min_unique]
        rest = [c for c in out if c not in cont]
        out = cont + rest
    return out[:k]


def _profile_frame(ctx, f, grid):
    base = {}
    for c in ctx.num:
        base[c] = float(np.nanmedian(ctx.X[c].to_numpy(float)))
    for c in ctx.cat:
        md = ctx.X[c].dropna().mode()
        base[c] = md.iloc[0] if len(md) else np.nan
    F = pd.DataFrame([base] * len(grid))
    F[f] = grid
    return F[ctx.num + ctx.cat]


def fig_gp(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    from .core import models as M
    from . import model_zoo as zoo
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression" or ctx.X is None:
        raise Skip("需要回归任务与训练数据矩阵")
    if unwrap(m.final).inv is not None:
        raise Skip("目标取对数建模时 σ 在对数尺度上，不画置信带")
    spec = zoo.get(m.key)
    feats = _top_numeric(ctx, 1)
    if not feats:
        raise Skip("没有数值特征")
    f = feats[0]
    x = ctx.X[f].to_numpy(float)
    grid = np.linspace(np.nanmin(x), np.nanmax(x), int(cfg["gp_grid"]))
    F = _profile_frame(ctx, f, grid)
    mu = np.asarray(m.final.predict(F), float)
    sd = M.predict_std(spec, m.final, F)
    if sd is None:
        raise Skip("该模型不提供预测标准差")
    z = float(cfg["gp_band_z"])
    lo, hi = mu - z * sd, mu + z * sd
    oof_s, std_s = _stage_oof(ctx.run_dir, t, m.cid)
    two = std_s is not None and oof_s is not None
    if two:
        fig, (a1, a2) = fw.new_grid(1, 2, "double", 65)
    else:
        fig, a1 = fw.new("single", 70)
        a2 = None
    a1.fill_between(grid, lo, hi, color=SKY, alpha=0.35, lw=0, label=P["gp_band"])
    a1.plot(grid, mu, color=BLUE, lw=1.0, label=P["gp_mean"])
    a1.scatter(x, ctx.y, s=6, color=GREY, zorder=3, label=P["gp_obs"])
    a1.set_xlabel(N.axis(f))
    a1.set_ylabel(N.with_unit(ctx.T["pred_of"].format(name=N.name(t)), t))
    a1.legend(frameon=False, fontsize=5, loc="best")
    prof = pd.DataFrame({"layer": "profile", "x": grid, "mean": mu, "sd": sd, "lower": lo, "upper": hi})
    obs = pd.DataFrame({"layer": "observed", "x": x, "actual": ctx.y})
    parts_df = [prof, obs]
    us = _u(N, t)
    h = float(np.mean((hi - lo) / 2))
    verify = [("剖面 95% 带平均半宽", h, lambda d: float(np.mean((d.loc[d["layer"] == "profile", "upper"]
                                                              - d.loc[d["layer"] == "profile", "lower"]) / 2)))]
    result = P["c_gp_r"].format(h=_nf(h), u=us)
    if two:
        mo, so = oof_s[0], std_s[0]
        order = np.argsort(mo)
        lo2, hi2 = mo - z * so, mo + z * so
        inside = (ctx.y >= lo2) & (ctx.y <= hi2)
        rk = np.arange(1, len(mo) + 1)
        a2.fill_between(rk, lo2[order], hi2[order], color=SKY, alpha=0.35, lw=0, step="mid")
        a2.plot(rk, mo[order], color=BLUE, lw=1.0)
        a2.scatter(rk, ctx.y[order], s=6, color="#000000", zorder=3)
        a2.set_xlabel(P["rank"])
        a2.set_ylabel(N.with_unit(ctx.T["oof"], t))
        parts_df.append(pd.DataFrame({"layer": "oof", "rank": rk, "row": ctx.oof["row"].to_numpy()[order],
                                      "mean": mo[order], "sd": so[order], "lower": lo2[order], "upper": hi2[order],
                                      "actual": ctx.y[order], "inside": inside[order]}))
        c = float(inside.mean())
        verify += [("折外 95% 带覆盖比例", c, lambda d: float(d.loc[d["layer"] == "oof", "inside"].astype(bool).mean())),
                   ("折外落在带内个数", float(inside.sum()),
                    lambda d: float(d.loc[d["layer"] == "oof", "inside"].astype(bool).sum()))]
        if not PV._same(mo, ctx.oof["oof"].to_numpy(float)) and len(ctx.members) == 1:
            raise PV.FigureDataError("高斯过程 S5 检查点的折外预测与 oof 文件不一致")
        result += P["c_gp_r2"].format(c=f"{c * 100:.1f}", k=int(inside.sum()), n=len(mo))
    data = pd.concat(parts_df, ignore_index=True)
    method = (P["c_gp_m"] if two else P["c_gp_m1"]).format(f=N.name(f), z=f"{z:.2f}")
    parts = PV.caption4(ctx.T, method, result + ("。" if ctx.lang == "zh" else "."), P["c_gp_i"], P["c_gp_n"])
    return fw.save(fig, a1, f"m7_gp_band_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M7 高斯过程均值与置信带",
                   data, method, len(data), target=t, verify=verify, parts=parts, panels=[a1, a2] if two else None,
                   extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- M8 线性系数
def _linear_coef(u, Xt):
    """返回 (系数, 截距)；用训练样品复算预测核对，对不上返回 None。"""
    mdl = u.model
    name = type(mdl).__name__
    cand = []
    if name == "PLS1":
        inner = mdl.model_
        coef = np.ravel(inner.coef_)
        icp = float(np.ravel(inner.intercept_)[0]) if hasattr(inner, "intercept_") else 0.0
        xm = getattr(inner, "_x_mean", None)
        cand.append((coef, icp, None))
        if xm is not None:
            cand.append((coef, icp - float(np.dot(np.asarray(xm, float), coef)), None))
    elif hasattr(mdl, "coef_"):
        coef = np.asarray(mdl.coef_, float)
        if coef.ndim == 2:
            if coef.shape[0] != 1:
                return None
            coef = coef[0]
        icp = float(np.ravel(getattr(mdl, "intercept_", 0.0))[0]) if np.size(getattr(mdl, "intercept_", 0.0)) else 0.0
        cand.append((coef, icp, None))
    target = mdl.decision_function(Xt) if hasattr(mdl, "decision_function") and name == "LogisticRegression" \
        else mdl.predict(Xt)
    target = np.asarray(target, float).ravel()
    scale = max(float(np.max(np.abs(target))), 1e-300)
    for coef, icp, _ in cand:
        if len(coef) == Xt.shape[1]:
            pred = Xt @ coef + icp
            if float(np.max(np.abs(pred - target))) / scale < 1e-8:
                return coef, icp
    return None


def fig_coefficients(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.X is None:
        raise Skip("缺少训练数据矩阵：" + ctx.x_note)
    u = unwrap(m.final)
    Xt = u.Xt(ctx.X)
    got = _linear_coef(u, Xt)
    if got is None:
        raise Skip(f"{type(u.model).__name__} 的系数无法复算训练样品的预测（多分类或内部变换），不画系数图")
    coef, icp = got
    fnames = u.names(ctx.X)
    sc = _scaler(u.pre, ctx.num) if u.pre is not None else None
    raw = coef.copy()
    if sc is not None:
        nn = len(ctx.num)
        raw[:nn] = coef[:nn] / sc[1]
    k = int(min(cfg["top_k_features"], len(coef)))
    order = np.argsort(-np.abs(coef))[:k]
    data = pd.DataFrame({"rank": np.arange(1, k + 1), "feature": [fnames[j] for j in order],
                         "label": [N.name(fnames[j]) for j in order], "coef": coef[order], "coef_raw": raw[order],
                         "intercept": icp, "standardized": sc is not None})
    ylabs = [PV._wrap_label(lb, 20) for lb in data["label"]]
    n_lines = sum(x.count("\n") + 1 for x in ylabs)
    width_key = "onehalf" if any(len(x) > 14 for x in data["label"]) else "single"
    fig, ax = fw.new(width_key, max(62, 6.2 * n_lines + 22))
    ax.grid(axis="x", zorder=0, alpha=0.8)
    # 正系数用暖橙红 (#D95F02, L*≈55)，负系数用深海蓝 (#1B4F72, L*≈32)，亮度差 ≥ 20，无需刺眼斜线即可通过灰度检查
    pos_c, neg_c = "#D95F02", "#1B4F72"
    for yy, rr in data.iterrows():
        c = pos_c if rr["coef"] >= 0 else neg_c
        ax.barh(yy, rr["coef"], color=c, height=0.60, edgecolor="#FFFFFF", lw=0.35, zorder=3)
    span = float(np.max(np.abs(data["coef"]))) or 1.0
    for yy, rr in data.iterrows():
        ax.text(rr["coef"] + (0.025 if rr["coef"] >= 0 else -0.025) * span, yy, _nf(rr["coef"]), va="center",
                ha="left" if rr["coef"] >= 0 else "right", fontsize=5, color="#374151")
    ax.axvline(0, color="#374151", lw=0.75, zorder=2.5)
    ax.set_xlim(-1.38 * span if (data["coef"] < 0).any() else -0.06 * span,
                1.38 * span if (data["coef"] > 0).any() else 0.06 * span)
    ax.set_yticks(range(k))
    ax.set_yticklabels(ylabs)
    ax.invert_yaxis()
    is_log = u.inv is not None
    u0 = "log" if is_log else (N.unit(t) or "—")
    ax.set_xlabel((P["coef_x"] if sc is not None else P["coef_x_raw"]).format(u0=u0))
    us = "" if is_log else _u(N, t)
    verify = [("截距", icp, lambda d: float(d["intercept"].iloc[0]))]
    for _, rr in data.iterrows():
        verify.append((f"系数 {rr['feature']}", float(rr["coef"]),
                       lambda d, _f=str(rr["feature"]): float(d.loc[d["feature"].astype(str) == _f, "coef"].iloc[0])))
    note = P["c_coef_n"] + (P["log_note"] if is_log else "")
    method = (P["c_coef_m"] if sc is not None else P["c_coef_m_raw"]).format(model=m.label)
    parts = PV.caption4(ctx.T, method, P["c_coef_r"].format(b=_nf(icp), f=data["label"].iloc[0],
                                                            c=_nf(float(data["coef"].iloc[0])), u=us),
                        P["c_coef_i"], note)
    series = [{"color": pos_c, "marker": "s", "linestyle": "solid"}, {"color": neg_c, "marker": "s", "linestyle": "solid"}]
    return fw.save(fig, ax, f"m8_coefficients_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M8 线性模型系数",
                   data, method, len(data), series=series, target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- M10 PINN 物理约束满足情况
def fig_physics_check(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    """PINN 训练后在 1024 个未参与训练的 Sobol 检查点上逐条检验已声明的物理规律（模型 physics_report_）。"""
    P, t = ctx.P, ctx.t
    model = unwrap(m.final).model
    rep = getattr(model, "physics_report_", None)
    if not rep:
        raise Skip("模型没有 physics_report_（没有声明适用的物理规律）")
    data = pd.DataFrame(rep)
    for c in ("satisfied_share", "rms_normalized", "tolerance"):
        if c not in data:
            data[c] = np.nan
    data["satisfied_pct"] = data["satisfied_share"] * 100
    sh = data[data["satisfied_share"].notna()].reset_index(drop=True)
    if sh.empty:
        raise Skip("已声明的规律都是等式（方程 / 边界值），没有可按满足比例检验的条目；残差 RMS 见模型包")
    fig, ax = fw.new("single", max(45, 7 * len(sh) + 24))
    for yy, rr in sh.iterrows():
        ax.barh(yy, rr["satisfied_pct"], color=BLUE if rr["kind"] in ("monotone", "curvature", "equation") else SKY,
                height=0.6, edgecolor="#FFFFFF", lw=0.3,
                hatch="" if rr["kind"] in ("monotone", "curvature", "equation") else "////")
        ax.text(min(rr["satisfied_pct"], 100) - 1.5, yy, _nf(round(float(rr["satisfied_pct"]), 1)) + "%",
                va="center", ha="right", fontsize=5, color="#FFFFFF")
    ax.set_yticks(range(len(sh)))
    ax.set_yticklabels([f"{a}\n{b}" for a, b in zip(sh["id"], sh["rule"])], fontsize=5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(P["phys_x"])
    worst = sh.loc[sh["satisfied_pct"].idxmin()]
    n_chk = int(sh["n_points"].max())
    verify = [(f"满足比例 {rr['id']}", float(rr["satisfied_pct"]),
               lambda d, _i=str(rr["id"]), _r=str(rr["rule"]): float(
                   d.loc[(d["id"].astype(str) == _i) & (d["rule"].astype(str) == _r), "satisfied_pct"].iloc[0]))
              for _, rr in sh.iterrows()]
    verify.append(("最低满足比例", float(worst["satisfied_pct"]), lambda d: float(d["satisfied_pct"].min())))
    rms = data[data["rms_normalized"].notna()]
    note = P["c_phys_n"].format(tol=_nf(float(sh["tolerance"].dropna().iloc[0])) if sh["tolerance"].notna().any() else "—")
    if len(rms):
        note += P["c_phys_rms"].format(items="；".join(f"{a} = {_nf(round(float(b), 4))}"
                                                       for a, b in zip(rms["id"], rms["rms_normalized"])))
    parts = PV.caption4(ctx.T, P["c_phys_m"].format(model=m.label, n=n_chk),
                        P["c_phys_r"].format(k=len(sh), w=worst["id"], wp=_nf(round(float(worst["satisfied_pct"]), 1))),
                        P["c_phys_i"], note)
    series = [{"color": BLUE, "marker": "s", "linestyle": "solid"}, {"color": SKY, "marker": "s", "linestyle": "////"}]
    return fw.save(fig, ax, f"m10_physics_check_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M10 PINN 物理约束满足情况",
                   data, parts["method"], len(data), series=series, target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- M9 KNN
def fig_knn(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression" or ctx.X is None:
        raise Skip("需要回归任务与训练数据矩阵")
    u = unwrap(m.final)
    if u.inv is not None:
        raise Skip("目标取对数建模时邻居平均在对数尺度上，不画邻居示意")
    from sklearn.decomposition import PCA
    Xt = u.Xt(ctx.X)
    q = _profile_frame(ctx, ctx.num[0], [float(np.nanmedian(ctx.X[ctx.num[0]].to_numpy(float)))]) if ctx.num else None
    if q is None:
        raise Skip("没有数值特征")
    qt = u.Xt(q)
    k = int(u.model.n_neighbors)
    dist, ind = u.model.kneighbors(qt, n_neighbors=k)
    dist, ind = dist[0], ind[0]
    y_fit = np.asarray(u.model._y, float).ravel()
    pred = float(np.ravel(m.final.predict(q))[0])
    w_mode = u.model.weights
    pca = PCA(n_components=min(2, Xt.shape[1]), svd_solver="full").fit(Xt)
    Z, Zq = pca.transform(Xt), pca.transform(qt)
    if Z.shape[1] == 1:
        Z, Zq = np.column_stack([Z, np.zeros(len(Z))]), np.column_stack([Zq, np.zeros(1)])
    nb = np.zeros(len(Xt), bool)
    nb[ind] = True
    fig, ax = fw.new("single", 75)
    ax.scatter(Z[~nb, 0], Z[~nb, 1], s=8, color="#BBBBBB", label=P["train_pts"], zorder=2)
    for j in ind:
        ax.plot([Zq[0, 0], Z[j, 0]], [Zq[0, 1], Z[j, 1]], color=VERM, lw=0.5, zorder=1)
    ax.scatter(Z[nb, 0], Z[nb, 1], s=16, color=VERM, marker="s", label=P["neighbors"].format(k=k), zorder=3)
    ax.scatter(Zq[0, 0], Zq[0, 1], s=60, color="#000000", marker="*", label=P["query"], zorder=4)
    evr = pca.explained_variance_ratio_
    ax.set_xlabel(P["pc"].format(i=1, v=f"{evr[0] * 100:.1f}"))
    ax.set_ylabel(P["pc"].format(i=2, v=f"{evr[1] * 100:.1f}" if len(evr) > 1 else "0.0"))
    ax.legend(frameon=False, fontsize=5, loc="best")
    us = _u(N, t)
    ax.text(0.98, 0.02, f"ŷ = {_nf(pred)}{us}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=fw.p["tick_size_pt"])
    nd = pd.DataFrame({"layer": "neighbor", "neighbor_rank": np.arange(1, k + 1), "row": ind, "distance": dist,
                       "y": y_fit[ind], "pc1": Z[ind, 0], "pc2": Z[ind, 1], "weights": w_mode})
    sd = pd.DataFrame({"layer": "sample", "row": np.arange(len(Xt)), "pc1": Z[:, 0], "pc2": Z[:, 1], "y": y_fit})
    qd = pd.DataFrame({"layer": "query", "pc1": Zq[:, 0], "pc2": Zq[:, 1], "prediction": [pred], "weights": w_mode})
    qv = pd.DataFrame([{"layer": "query_feature", "feature": c, "value": q[c].iloc[0]} for c in ctx.num + ctx.cat])
    data = pd.concat([nd, sd, qd, qv], ignore_index=True)

    def _recompute(d):
        nn_ = d[d["layer"] == "neighbor"]
        dd, yy = nn_["distance"].to_numpy(float), nn_["y"].to_numpy(float)
        if str(nn_["weights"].iloc[0]) == "distance":
            if (dd == 0).any():
                return float(yy[dd == 0].mean())
            return float(np.sum(yy / dd) / np.sum(1 / dd))
        return float(yy.mean())
    verify = [("新样本预测值（由邻居重算）", pred, _recompute),
              ("最近邻距离", float(dist.min()), lambda d: float(d.loc[d["layer"] == "neighbor", "distance"].min())),
              ("邻居数", float(k), lambda d: float((d["layer"] == "neighbor").sum()))]
    parts = PV.caption4(ctx.T, P["c_knn_m"].format(k=k),
                        P["c_knn_r"].format(p=_nf(pred), u=us, k=k,
                                            w=P["w_dist"] if w_mode == "distance" else P["w_unif"],
                                            d=_nf(float(dist.min()))),
                        P["c_knn_i"], P["c_knn_n"].format(p=Xt.shape[1]))
    series = [{"color": "#BBBBBB", "marker": "o"}, {"color": VERM, "marker": "s"}, {"color": "#000000", "marker": "*"}]
    return fw.save(fig, ax, f"m9_knn_neighbors_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "M9 KNN 邻居示意",
                   data, parts["method"], len(data), series=series, target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid})


# ---------------------------------------------------------------- G1 验证曲线
def _final_param_value(model, param):
    if param == "alphas" and hasattr(model, "alpha_"):
        return float(model.alpha_)
    if param == "n_components" and hasattr(model, "k_"):          # PLS1：成分数由内层交叉验证选定
        return int(model.k_)
    bp = getattr(model, "best_params_", None)
    if isinstance(bp, dict) and param in bp and bp[param] is not None:
        return bp[param]
    try:
        v = model.get_params()[param]
    except Exception:  # noqa: BLE001
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        return float(v[0]) if len(v) == 1 else None
    return v


def fig_validation_curve(fw, ctx: Ctx, cfg, m: Member, multi: bool):
    from sklearn.base import clone
    from . import model_zoo as zoo
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression":
        raise Skip("分类任务的验证曲线尚未实现（V3.2 只做回归）")
    if ctx.n < int(cfg["validation_curve_min_n"]):
        raise Skip(f"样品数 N = {ctx.n} < {cfg['validation_curve_min_n']}")
    spec = zoo.get(m.key)
    space = dict(spec.search_space or {})
    if not space:
        inner = unwrap(m.final).model if m.final is not None else None
        if inner is not None and hasattr(inner, "mse_path_") and hasattr(inner, "alphas_"):
            return _internal_cv_curve(fw, ctx, m, inner, multi)
        raise Skip(f"{m.label} 没有声明可调超参数（有界调参空间为空），也没有内部交叉验证路径，不画验证曲线")
    if not m.folds or ctx.fold_of is None or ctx.X is None:
        raise Skip("模型包中没有各折模型或训练数据矩阵")
    param, values = next(iter(space.items()))
    pname = next((k for k in m.folds[0].get_params() if k.endswith("model__" + param)), None)
    if pname is None:
        raise Skip(f"各折模型中找不到超参数 {param}")
    y, X = ctx.y, ctx.X
    labels = sorted(set(ctx.fold_of.tolist()))
    min_tr = min(int((ctx.fold_of != lb).sum()) for lb in labels)
    if param == "n_neighbors":
        values = [v for v in values if int(v) <= min_tr]
        if not values:
            raise Skip(f"单折训练样品数不足（min={min_tr}），无法绘制 KNN 验证曲线")
    rows = []
    for vi, v in enumerate(values):
        xv = v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v
        for k, fm in enumerate(m.folds):
            va = ctx.fold_of == labels[k]
            tr = ~va
            est = clone(fm)
            set_kw = {pname: v}
            bp = getattr(unwrap(fm).model, "best_params_", None)
            if isinstance(bp, dict):
                prefix = pname[: -len(param)]
                for bk, bv in bp.items():
                    if bk != param and (prefix + bk) in est.get_params():
                        set_kw[prefix + bk] = bv
            est.set_params(**set_kw)
            est.fit(X[tr], y[tr])
            rows.append({"value_index": vi, "value": str(xv), "x": float(xv) if isinstance(xv, (int, float))
                         else float(vi), "fold": k + 1, "train_rmse": _rmse(y[tr], est.predict(X[tr])),
                         "val_rmse": _rmse(y[va], est.predict(X[va]))})
    data = pd.DataFrame(rows)
    numeric = all(isinstance((v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v), (int, float))
                  for v in values)
    g = data.groupby("value_index")
    xs = g["x"].first()
    fig, ax = fw.new("single", 72)
    ax.grid(True, zorder=0, alpha=0.8)
    for col, c, ls, lab in (("train_rmse", BLUE, "-", P["train"]), ("val_rmse", VERM, "--", P["val"])):
        mu, sd = g[col].mean(), g[col].std(ddof=1)
        ax.plot(xs, mu, color=c, ls=ls, lw=1.3, marker="o", ms=3.8, mec="#FFFFFF", mew=0.45, zorder=3, label=lab)
        ax.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.14, lw=0, zorder=2)
    if numeric and min(xs) > 0 and max(xs) / min(xs) > 50:
        ax.set_xscale("log")
    elif numeric and all(float(x).is_integer() for x in xs):
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(int(x)) for x in xs])
    if not numeric:
        ax.set_xticks(list(xs))
        ax.set_xticklabels(list(g["value"].first()))
    fv = _final_param_value(unwrap(m.final).model, param)
    best_i = int(g["val_rmse"].mean().idxmin())
    best_v = g["value"].first().iloc[best_i]
    best_r = float(g["val_rmse"].mean().min())
    if fv is not None and numeric and isinstance(fv, (int, float)):
        ax.axvline(float(fv), color=GREY, lw=0.6, ls=":", label=P["final_val"])
    ax.set_xlabel(P["param"].format(p=param))
    ax.set_ylabel(N.with_unit("RMSE", t))
    ax.legend(frameon=False, fontsize=5)
    data["final_model_value"] = str(fv) if fv is not None else ""
    us = _u(N, t)
    K = len(labels)
    verify = [("验证 RMSE 最低值", best_r, lambda d: float(d.groupby("value_index")["val_rmse"].mean().min())),
              ("验证 RMSE 最低处取值序号", float(best_i),
               lambda d: float(d.groupby("value_index")["val_rmse"].mean().idxmin()))]
    if fv is not None and isinstance(fv, (int, float)):
        verify.append(("最终模型取值", float(fv), lambda d: float(d["final_model_value"].iloc[0])))
    result = P["c_vc_r"].format(p=param, v=best_v, r=_nf(best_r), u=us) + \
        (P["c_vc_r2"].format(fv=_nf(float(fv), 4) if isinstance(fv, (int, float)) else fv) if fv is not None else "")
    parts = PV.caption4(ctx.T, P["c_vc_m"].format(p=param, K=K, model=m.label),
                        result + ("。" if ctx.lang == "zh" else "."), P["c_vc_i"], P["c_vc_n"])
    series = [{"color": BLUE, "linestyle": "solid"}, {"color": VERM, "linestyle": "dashed"}]
    return fw.save(fig, ax, f"g1_validation_curve_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""), "G1 验证曲线", data,
                   parts["method"], len(data), series=series, target=t, verify=verify, parts=parts,
                   extra={"part": PART1, "model": m.cid, "param": param})


def _internal_cv_curve(fw, ctx, m, inner, multi):
    """ElasticNetCV / LassoCV：模型自身选正则强度 α 时的内部交叉验证路径（最终模型，全数据）。"""
    P, N, t = ctx.P, ctx.names, ctx.t
    mse = np.asarray(inner.mse_path_, float)
    alphas = np.asarray(inner.alphas_, float)
    if mse.ndim == 3:                                   # (l1_ratio, alpha, fold)：取选定的 l1_ratio
        l1s = np.atleast_1d(inner.l1_ratio)
        li = int(np.argmin(np.abs(l1s - float(inner.l1_ratio_))))
        mse, alphas = mse[li], alphas[li]
    is_log = unwrap(m.final).inv is not None
    fold_rmse = np.sqrt(mse)                            # (alpha, fold)
    rows = [{"alpha": a, "fold": k + 1, "fold_rmse": fold_rmse[i, k], "mean_mse": float(mse[i].mean())}
            for i, a in enumerate(alphas) for k in range(mse.shape[1])]
    data = pd.DataFrame(rows)
    data["final_alpha"] = float(inner.alpha_)
    data["l1_ratio"] = float(getattr(inner, "l1_ratio_", np.nan))
    curve = np.sqrt(mse.mean(axis=1))
    sdv = fold_rmse.std(axis=1, ddof=1)
    fig, ax = fw.new("single", 70)
    ax.fill_between(alphas, curve - sdv, curve + sdv, color=VERM, alpha=0.15, lw=0)
    ax.plot(alphas, curve, color=VERM, ls="--", lw=1.0, label=P["val"])
    ax.axvline(float(inner.alpha_), color=GREY, lw=0.6, ls=":", label=P["final_val"])
    ax.set_xscale("log")
    ax.set_xlabel(P["param"].format(p="α"))
    ax.set_ylabel(N.with_unit("RMSE", t) if not is_log else "RMSE (log)")
    ax.legend(frameon=False, fontsize=5)
    best = float(curve.min())
    us = "" if is_log else _u(N, t)
    verify = [("内部 CV 最低 RMSE", best,
               lambda d: float(np.sqrt(d.groupby("alpha")["mean_mse"].first().min()))),
              ("最终模型 α", float(inner.alpha_), lambda d: float(d["final_alpha"].iloc[0]))]
    zh = ctx.lang == "zh"
    l1_attr = getattr(inner, "l1_ratio_", None)
    l1_zh = f"（l1_ratio = {_nf(float(l1_attr), 2)}）" if l1_attr is not None else ""
    l1_en = f" (l1_ratio = {_nf(float(l1_attr), 2)})" if l1_attr is not None else ""
    method = (f"最终模型（{m.label}，全数据训练）自身选择正则强度 α 时的内部 {mse.shape[1]} 折交叉验证路径"
              f"{l1_zh}：虚线为各 α 下验证 RMSE（√平均 MSE），阴影为各折 ±1 标准差。"
              if zh else
              f"Internal {mse.shape[1]}-fold cross-validation path used by the final model ({m.label}, trained on all "
              f"data) to choose the regularisation strength α{l1_en}; "
              f"dashed line: validation RMSE (√mean MSE), band: ±1 s.d. across folds.")
    result = (f"内部验证 RMSE 最低 = {_nf(best)}{us}；最终模型选定 α = {_nf(float(inner.alpha_))}。" if zh else
              f"Lowest internal validation RMSE = {_nf(best)}{us}; the final model chose α = "
              f"{_nf(float(inner.alpha_))}.")
    note = ("这是模型内部的普通 K 折（不按批次分组），只说明模型如何选 α；平台的分组交叉验证结果见 P3。" if zh else
            "This is the model's internal ordinary K-fold (not grouped by batch) and only shows how α was chosen; "
            "the platform's grouped cross-validation is in P3.")
    interp = ("α 越大正则越强、模型越简单；模型取内部验证误差最低处的 α（竖点线）。若最低点附近曲线很平，说明结果对 α 不敏感；"
              "大 α 处误差上升表示正则过强、欠拟合。" if zh else
              "Larger α means stronger regularisation and a simpler model; the model takes the α with the lowest "
              "internal validation error (dotted line). A flat curve near the minimum means the result is insensitive "
              "to α; rising error at large α indicates over-regularisation (underfitting).")
    parts = PV.caption4(ctx.T, method, result, interp, note)
    return fw.save(fig, ax, f"g1_validation_curve_{_s(t)}" + (f"_{_s(m.cid)}" if multi else ""),
                   "G1 验证曲线（模型内部交叉验证路径）", data, method, len(data), target=t, verify=verify,
                   parts=parts, extra={"part": PART1, "model": m.cid, "param": "alpha"})


# ---------------------------------------------------------------- G2 部分依赖
def fig_pdp(fw, ctx: Ctx, cfg):
    from .core import models as M
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.X is None or ctx.final is None:
        raise Skip("缺少训练数据矩阵或最终模型：" + (ctx.x_note or ctx.load_note))
    feats = _top_numeric(ctx, int(cfg["pdp_top_k"]))
    if not feats:
        raise Skip("没有数值特征")
    X = ctx.X
    reg = ctx.task == "regression"
    nc = len((ctx.pkg_man or {}).get("classes") or [])

    def pred(F):
        if reg:
            return np.asarray(ctx.final.predict(F), float)
        return M.predict_proba_full(ctx.final, F, nc)[:, -1]
    rng = np.random.default_rng(ctx.seed("pdp"))
    ice_rows = np.sort(rng.choice(len(X), min(len(X), int(cfg["pdp_ice_lines"])), replace=False))
    rows = []
    fig, axes = fw.new_grid(1, len(feats), "double" if len(feats) > 1 else "single", 62, sharey=True)
    us = _u(N, t)
    res_parts, verify = [], []
    for ax, f in zip(axes, feats):
        x = X[f].to_numpy(float)
        grid = np.linspace(np.nanmin(x), np.nanmax(x), int(cfg["pdp_grid"]))
        pdv, ice = [], []
        n_x = len(X)
        step = max(1, 4096 // max(n_x, 1))
        for s in range(0, len(grid), step):
            chunk_g = grid[s:s + step]
            frames = []
            for v in chunk_g:
                F = X.copy()
                F[f] = v
                frames.append(F)
            pb = pred(pd.concat(frames, ignore_index=True))
            for gi in range(len(chunk_g)):
                p = pb[gi * n_x: (gi + 1) * n_x]
                pdv.append(float(p.mean()))
                ice.append(p[ice_rows])
        ice = np.array(ice)
        for j, rr in enumerate(ice_rows):
            ax.plot(grid, ice[:, j], color=SKY, lw=0.3, alpha=0.6)
            rows += [{"feature": f, "layer": "ice", "row": int(rr), "x": gx, "y": float(gy)}
                     for gx, gy in zip(grid, ice[:, j])]
        ax.plot(grid, pdv, color=BLUE, lw=1.4)
        rug_y = float(np.min(ice)) if ice.size else float(min(pdv))
        ax.plot(x, np.full_like(x, rug_y), "|", color="#555555", ms=4, alpha=0.5)
        rows += [{"feature": f, "layer": "pd", "row": np.nan, "x": gx, "y": gy} for gx, gy in zip(grid, pdv)]
        rows += [{"feature": f, "layer": "data", "row": i, "x": xv, "y": rug_y} for i, xv in enumerate(x)]
        ax.set_xlabel(N.axis(f))
        res_parts.append(P["c_pd_r1"].format(f=N.name(f), a=_nf(pdv[0]), b=_nf(pdv[-1]), u=us if reg else ""))
        verify += [(f"{f} 部分依赖起点", pdv[0],
                    lambda d, _f=str(f): float(d[(d["feature"].astype(str) == _f) & (d["layer"] == "pd")]["y"].iloc[0])),
                   (f"{f} 部分依赖终点", pdv[-1],
                    lambda d, _f=str(f): float(d[(d["feature"].astype(str) == _f) & (d["layer"] == "pd")]["y"].iloc[-1]))]
    axes[0].set_ylabel(N.with_unit(P["pd_y"].format(name=N.name(t)), t) if reg else P["pd_y"].format(name=N.name(t)))
    from matplotlib.lines import Line2D
    axes[-1].legend(handles=[Line2D([], [], color=BLUE, lw=1.4, label=P["pd"]),
                             Line2D([], [], color=SKY, lw=0.6, label=P["ice"])], frameon=False, fontsize=5)
    data = pd.DataFrame(rows)
    sep = "；" if ctx.lang == "zh" else "; "
    parts = PV.caption4(ctx.T, P["c_pd_m"].format(g=int(cfg["pdp_grid"]), m=len(ice_rows)),
                        sep.join(res_parts) + ("。" if ctx.lang == "zh" else "."), P["c_pd_i"], P["c_pd_n"])
    series = [{"color": BLUE, "linestyle": "solid"}, {"color": SKY, "linestyle": "thin"}]
    return fw.save(fig, axes[0], f"g2_pdp_{_s(t)}", "G2 部分依赖图", data, parts["method"], len(data),
                   series=series, target=t, verify=verify, parts=parts,
                   panels=axes if len(axes) > 1 else None, extra={"part": PART1})


# ---------------------------------------------------------------- ⑬ 预测场 / 等值线图（02_结果图）
def fig_field(fw, ctx: Ctx, cfg):
    P, N, t = ctx.P, ctx.names, ctx.t
    if ctx.task != "regression":
        raise Skip("分类任务不画预测场")
    if ctx.X is None or ctx.final is None:
        raise Skip("缺少训练数据矩阵或最终模型：" + (ctx.x_note or ctx.load_note))
    feats = _top_numeric(ctx, 2, min_unique=4)
    if len(feats) < 2:
        raise Skip("数值特征少于 2 个，无法画二维预测场")
    f1, f2 = feats
    g = int(cfg["field_grid"])
    x1, x2 = ctx.X[f1].to_numpy(float), ctx.X[f2].to_numpy(float)
    g1, g2 = np.linspace(np.nanmin(x1), np.nanmax(x1), g), np.linspace(np.nanmin(x2), np.nanmax(x2), g)
    G1, G2 = np.meshgrid(g1, g2)
    F = _profile_frame(ctx, f1, G1.ravel())
    F[f2] = G2.ravel()
    pred = np.asarray(ctx.final.predict(F), float)
    dom = ctx.objs.get("domain")
    status = dom.assess(F)["status"].to_numpy() if dom is not None else np.array(["域内"] * len(F))
    extrap = (status == "外推").astype(float)
    fig, ax = fw.new("onehalf", 82)
    cs = ax.contourf(G1, G2, pred.reshape(G1.shape), levels=20, cmap="viridis")
    ax.contour(G1, G2, pred.reshape(G1.shape), levels=cs.levels[::2], colors="#FFFFFF", linewidths=0.35, alpha=0.45)
    if extrap.any():
        ax.contourf(G1, G2, extrap.reshape(G1.shape), levels=[0.5, 1.5], colors=["#FFFFFF"], alpha=0.45, zorder=2)
        hc = ax.contourf(G1, G2, extrap.reshape(G1.shape), levels=[0.5, 1.5], colors="none", hatches=["///"], zorder=2.2)
        # Matplotlib 3.10+ 中 QuadContourSet 本身即 Artist（不再使用 .collections）
        if hasattr(hc, "set_edgecolor"):
            hc.set_edgecolor("#6B7280")
            hc.set_linewidth(0.3)
        for coll in getattr(hc, "collections", []):
            coll.set_edgecolor("#6B7280")
            coll.set_linewidth(0.3)
    pt_s = 9 if len(x1) > 150 else 15
    ax.scatter(x1, x2, s=pt_s, color="#111827", edgecolor="#FFFFFF", linewidths=0.4, alpha=0.78,
               zorder=3, label=P["train_pts2"], clip_on=False)
    ax.set_xlabel(N.axis(f1))
    ax.set_ylabel(N.axis(f2))
    cb = fig.colorbar(cs, ax=ax, pad=0.03, fraction=0.046)
    cb.set_label(N.with_unit(P["field_cb"].format(name=N.name(t)), t))
    cb.outline.set_linewidth(0.4)
    if extrap.any():                        # 图例只列图中真正出现的元素
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor="#F3F4F6", edgecolor="#6B7280", hatch="///", lw=0.4, label=P["extrap"])],
                  frameon=True, facecolor="#FFFFFF", framealpha=0.88, edgecolor="#E5E7EB", fontsize=5.5, loc="upper right")
    others = [c for c in ctx.num if c not in (f1, f2)] + ctx.cat
    gd = pd.DataFrame({"layer": "grid", "x1": G1.ravel(), "x2": G2.ravel(), "pred": pred, "domain": status})
    dd = pd.DataFrame({"layer": "data", "x1": x1, "x2": x2, "actual": ctx.y})
    fx = pd.DataFrame([{"layer": "fixed", "feature": c, "value": F[c].iloc[0]} for c in others])
    data = pd.concat([gd, dd, fx], ignore_index=True)
    data.insert(1, "x1_feature", f1)
    data.insert(2, "x2_feature", f2)
    lo, hi = float(pred.min()), float(pred.max())
    pin = float((status != "外推").mean())
    verify = [("网格预测最小值", lo, lambda d: float(d.loc[d["layer"] == "grid", "pred"].min())),
              ("网格预测最大值", hi, lambda d: float(d.loc[d["layer"] == "grid", "pred"].max())),
              ("域内（含边缘）占比", pin, lambda d: float((d.loc[d["layer"] == "grid", "domain"] != "外推").mean()))]
    fixed_txt = []
    for c in others:
        v = F[c].iloc[0]
        if c in ctx.num:
            verify.append((f"固定值 {c}", float(v), lambda d, _c=str(c): float(d.loc[(d["layer"] == "fixed") &
                                                                                     (d["feature"].astype(str) == _c), "value"].iloc[0])))
            fixed_txt.append(f"{N.name(c)} = {_nf(float(v), 4)}{(' ' + N.unit(c)) if N.unit(c) else ''}")
        else:
            fixed_txt.append(f"{N.name(c)} = {v}")
    sep = "，" if ctx.lang == "zh" else ", "
    us = _u(N, t)
    parts = PV.caption4(ctx.T, P["c_fd_m"].format(f1=N.name(f1), f2=N.name(f2), g=g, fixed=sep.join(fixed_txt) or "—"),
                        P["c_fd_r"].format(lo=_nf(lo), hi=_nf(hi), u=us, p=f"{pin * 100:.1f}"),
                        P["c_fd_i"], P["c_fd_n"])
    return fw.save(fig, ax, f"fig13_field_{_s(t)}", "⑬预测场等值线", data, parts["method"], len(data), target=t,
                   verify=verify, parts=parts, extra={"part": PART2})


# ---------------------------------------------------------------- P5 PINN 网络结构图
def load_pinn_design(path) -> dict:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for k in ("inputs", "hidden", "outputs"):
        if not d.get(k):
            raise ValueError(f"PINN 设计文件缺少 {k}")
    return d


def _pretty_pinn_sym(s: str) -> str:
    """将常见下标写法（如 I_1、Q_{Ar}、L_PDE）格式化为紧凑易读符号，避免生硬花括号或长英文列名挤破节点圆圈。"""
    import re
    t = str(s or "").strip()
    sub_map = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
    t = re.sub(r"_\{(\d+)\}", lambda m: m.group(1).translate(sub_map), t)
    t = re.sub(r"_(\d+)\b", lambda m: m.group(1).translate(sub_map), t)
    t = re.sub(r"_\{([A-Za-z0-9_\\]+)\}", lambda m: "(" + m.group(1).replace("\\mathrm", "").strip("{}") + ")", t)
    return t


def _arch_layout(design, max_nodes=6):
    """节点与连线坐标（matplotlib 与 TikZ 共用同一套坐标，保证两种输出一致）。"""
    layers = [("input", [str(x.get("symbol") or x["name"]) for x in design["inputs"]])]
    for i, w in enumerate(design["hidden"]):
        layers.append((f"hidden{i + 1}", int(w)))
    layers.append(("output", [str(x.get("symbol") or x["name"]) for x in design["outputs"]]))
    nodes, edges = [], []
    for li, (lname, spec) in enumerate(layers):
        if isinstance(spec, list):
            labels, width = spec, len(spec)
        else:
            width = spec
            labels = [""] * min(spec, max_nodes)
        n_draw = len(labels)
        # 当输入/输出节点超过 6 个时自动压缩层内垂直间距，确保顶底高度与隐藏层 [-2.0, +2.0] 对齐且绝不削顶
        step_y = min(0.8, 4.0 / max(n_draw - 1, 1)) if n_draw > 1 else 0.8
        ys = np.linspace((n_draw - 1) / 2, -(n_draw - 1) / 2, n_draw) * step_y
        for k, yv in enumerate(ys):
            nodes.append({"element": "node", "layer": lname, "layer_index": li, "index": k, "label": labels[k],
                          "width": width, "x": li * 1.6, "y": float(yv), "omitted": (not isinstance(spec, list)) and
                          spec > max_nodes})
    by = {}
    for nd in nodes:
        by.setdefault(nd["layer_index"], []).append(nd)
    for li in range(len(layers) - 1):
        for a in by[li]:
            for b in by[li + 1]:
                edges.append({"element": "edge", "layer": f"{a['layer']}->{b['layer']}", "x": a["x"], "y": a["y"],
                              "x_end": b["x"], "y_end": b["y"]})
    return layers, nodes, edges


def draw_pinn_architecture(fw, design: dict, fid="p5_pinn_architecture", target="", source="design"):
    from matplotlib.patches import FancyBboxPatch
    lang = fw.lang
    P = PT[lang]
    layers, nodes, edges = _arch_layout(design)
    losses = list(design.get("losses") or [{"key": "pde", "label": P["pinn_pde"]}, {"key": "bc", "label": P["pinn_bc"]},
                                           {"key": "data", "label": P["pinn_data"]}])
    fig, ax = fw.new("double", 80)
    for e in edges:
        ax.plot([e["x"], e["x_end"]], [e["y"], e["y_end"]], color="#BBBBBB", lw=0.3, zorder=1)
    colors_ = {"input": SKY, "output": ORANGE}
    left_label_texts = []
    for nd in nodes:
        c = colors_.get(nd["layer"], "#FFFFFF")
        ax.scatter(nd["x"], nd["y"], s=74, facecolor=c, edgecolor="#333333", lw=0.6, zorder=3)
        if nd["label"]:
            disp_lbl = _pretty_pinn_sym(nd["label"])
            # 单/双短字符（如 x, r, t, T, u, I₁）置入圆心；多字符符号（如 Q(Ar) 或列名）外置到圆圈左侧防止刺穿圆周
            if nd["layer"] == "input" and len(disp_lbl) > 2:
                lt = ax.text(nd["x"] - 0.22, nd["y"], disp_lbl, ha="right", va="center", fontsize=5.5, zorder=4)
                left_label_texts.append(lt)
            elif nd["layer"] == "output" and len(disp_lbl) > 2:
                ax.text(nd["x"], nd["y"] + 0.28, disp_lbl, ha="center", va="bottom", fontsize=5.5, zorder=4)
            else:
                ax.text(nd["x"], nd["y"], disp_lbl, ha="center", va="center", fontsize=5.8, zorder=4)
    xmax = max(nd["x"] for nd in nodes)
    ymin = min(nd["y"] for nd in nodes)
    for li, (lname, spec) in enumerate(layers):
        lx = li * 1.6
        if lname == "input":
            title = P["arch_in"]
        elif lname == "output":
            title = P["arch_out"]
        else:
            title = P["arch_hidden"].format(i=li) + f"\n({spec})"
            if spec > 6:
                ax.text(lx, ymin - 0.45, "⋮", ha="center", va="center", fontsize=8)
        ax.text(lx, ymin - 0.95, title, ha="center", va="top", fontsize=6)
    # 物理损失项：统一列宽矩形框，消除自适应文字框左右锯齿参差，并补齐输出层到扇出汇合点的连线
    bx = xmax + 2.55
    lys = np.linspace(0.95, -1.10, len(losses))
    y_tot = float(lys[-1]) - 1.38
    ax.set_xlim(-1.45 if left_label_texts else -0.65, bx + 3.65)
    ax.set_ylim(min(ymin - 1.65, y_tot - 0.72), 2.95)
    ax.axis("off")
    ad_txt = P["arch_ad"] + "\n" + str(design.get("autodiff") or "∂/∂x, ∂/∂t, ∇²")
    t_ad = ax.text(bx, 2.25, ad_txt, ha="center", va="center", fontsize=5.8, zorder=4)
    loss_rows, t_loss = [], []
    short = {"pde": "PDE", "bc": "BC", "data": "Data"}
    for (ly, L) in zip(lys, losses):
        txt = str(L.get("label") or L["key"])
        if L.get("expression"):
            txt += "\n" + str(L["expression"])
        t_loss.append(ax.text(bx, ly, txt, ha="center", va="center", fontsize=5.5, zorder=4))
        loss_rows.append({"element": "loss", "layer": "loss", "label": str(L.get("label") or L["key"]),
                          "key": L["key"], "weight": L.get("weight"), "expression": L.get("expression", ""),
                          "x": bx, "y": float(ly)})
    tot = " + ".join((f"λ_{short.get(L['key'], L['key'])}" if L.get("weight") is None else
                      _nf(float(L["weight"]))) + f"·L_{short.get(L['key'], L['key'])}" for L in losses)
    t_tot = ax.text(bx, y_tot, f"{P['arch_total']}\nL = {tot}", ha="center", va="center", fontsize=5.5, zorder=4)
    fig.tight_layout()
    fig.canvas.draw()
    inv = ax.transData.inverted()

    def text_ext(tx):
        bb = tx.get_window_extent()
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        return x0, y0, x1, y1

    raw_ad = text_ext(t_ad)
    raw_losses = [text_ext(tx) for tx in t_loss]
    raw_tot = text_ext(t_tot)
    pad_x, pad_y = 0.20, 0.16
    # 自动微分框与各分项损失框统一使用对齐的列宽 col_half_w，左右边缘严格竖直成列
    col_half_w = max([(e[2] - e[0]) / 2 for e in [raw_ad, *raw_losses]]) + pad_x

    def add_aligned_box(y_center, raw_e, half_w, fc, ec, lw=0.55):
        h_half = (raw_e[3] - raw_e[1]) / 2 + pad_y
        x0, y0 = bx - half_w, y_center - h_half
        patch = FancyBboxPatch((x0, y0), 2 * half_w, 2 * h_half,
                               boxstyle="round,pad=0.02,rounding_size=0.10",
                               facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2.5)
        ax.add_patch(patch)
        return (x0, y0, bx + half_w, y_center + h_half)

    a0, a1_, a2_, a3 = add_aligned_box(2.25, raw_ad, col_half_w, "#F2F2F2", "#555555", 0.5)
    exts = [add_aligned_box(float(ly), re, col_half_w, "#FCE4D6", VERM, 0.55) for ly, re in zip(lys, raw_losses)]
    tot_half_w = max(col_half_w, (raw_tot[2] - raw_tot[0]) / 2 + pad_x)
    tx0, ty0, tx1, ty1 = add_aligned_box(y_tot, raw_tot, tot_half_w, "#FFFFFF", "#000000", 0.6)

    # 输出层各神经元汇聚到扇出节点 src，再整齐投向自动微分框与各损失分项框
    out_nodes = [nd for nd in nodes if nd["layer"] == "output"]
    y_hub = float(np.mean([nd["y"] for nd in out_nodes])) if out_nodes else 0.0
    src = (xmax + 0.48, y_hub)
    for ond in out_nodes:
        ax.plot([ond["x"] + 0.13, src[0]], [ond["y"], src[1]], color="#777777", lw=0.5, zorder=2)
    ax.scatter([src[0]], [src[1]], s=8, facecolor="#777777", edgecolor="none", zorder=3)

    arrow = {"arrowstyle": "-|>", "lw": 0.55, "color": "#777777", "mutation_scale": 6, "shrinkA": 0, "shrinkB": 1}
    ax.annotate("", xy=(a0, (a1_ + a3) / 2), xytext=src, arrowprops=arrow)
    for (x0, y0, x1, y1), L in zip(exts, losses):
        ax.annotate("", xy=(x0, (y0 + y1) / 2), xytext=src, arrowprops=arrow)
        if L["key"] == "pde":                      # 方程残差用到自动微分
            ax.annotate("", xy=(bx, y1), xytext=(bx, a1_),
                        arrowprops={**arrow, "color": "#333333"})
    bus = max([e[2] for e in exts] + [tx1]) + 0.30
    for x0, y0, x1, y1 in exts:
        ax.plot([x1, bus], [(y0 + y1) / 2] * 2, color="#333333", lw=0.55)
    ax.plot([bus, bus], [(exts[0][1] + exts[0][3]) / 2, (ty0 + ty1) / 2], color="#333333", lw=0.55)
    ax.annotate("", xy=(tx1, (ty0 + ty1) / 2), xytext=(bus, (ty0 + ty1) / 2),
                arrowprops={**arrow, "color": "#333333"})
    x_left_lim = -0.65
    if left_label_texts:
        x_left_lim = min(-0.85, min(text_ext(lt)[0] for lt in left_label_texts) - 0.18)
    ax.set_xlim(x_left_lim, bus + 0.32)
    data = pd.concat([pd.DataFrame(nodes), pd.DataFrame(edges), pd.DataFrame(loss_rows)], ignore_index=True)
    hidden = design["hidden"]
    sep = "、" if lang == "zh" else ", "
    verify = [("输入数", float(len(design["inputs"])), lambda d: float(((d["element"] == "node") & (d["layer"] == "input")).sum())),
              ("输出数", float(len(design["outputs"])), lambda d: float(((d["element"] == "node") & (d["layer"] == "output")).sum())),
              ("隐藏层数", float(len(hidden)), lambda d: float(d.loc[d["element"] == "node", "layer"].astype(str)
                                                          .str.startswith("hidden").groupby(d["layer"]).any().sum()))]
    for i, w in enumerate(hidden):
        verify.append((f"隐藏层 {i + 1} 宽度", float(w), lambda d, _l=f"hidden{i + 1}": float(
            d.loc[(d["element"] == "node") & (d["layer"] == _l), "width"].iloc[0])))
    T = PV.TXT[lang]
    parts = PV.caption4(T, P["c_arch_m"].format(h=len(hidden)),
                        P["c_arch_r"].format(i=len(design["inputs"]), inames=sep.join(
                            str(x.get("label") or x["name"]) for x in design["inputs"]),
                            hidden=" × ".join(str(int(w)) for w in hidden), o=len(design["outputs"]),
                            onames=sep.join(str(x.get("label") or x["name"]) for x in design["outputs"]),
                            act=design.get("activation", "—")),
                        P["c_arch_i"], P["c_arch_n"].format(src=source))
    md = fw.save(fig, ax, fid, "P5 PINN 网络结构", data, parts["method"], len(data), target=target, verify=verify,
                 parts=parts, extra={"part": PART1})
    tex = pinn_tikz(design, layers, nodes, edges, losses)
    tex_path = Path(fw.out) / f"{fid}.tex"
    tex_path.write_text(tex, encoding="utf-8")
    md["tikz"] = tex_path.name
    Path(fw.out, f"{fid}.json").write_text(json.dumps(md, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return md


def pinn_tikz(design, layers, nodes, edges, losses) -> str:
    """PlotNeuralNet 风格的独立 TikZ 源文件（坐标与 SVG 相同；xelatex / lualatex 可直接编译）。"""
    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    L = [r"% PINN 网络结构图（V3.2 自动生成；坐标与同名 SVG 一致）", r"\documentclass[border=4pt]{standalone}",
         r"\usepackage{tikz}", r"\usepackage{fontspec}", r"\setmainfont{Arial}",
         r"\usetikzlibrary{positioning,arrows.meta}", r"\begin{document}",
         r"\begin{tikzpicture}[x=1.4cm,y=1.0cm,font=\scriptsize,"
         r"neuron/.style={circle,draw=black!80,line width=0.4pt,minimum size=5mm,inner sep=0pt},"
         r"inp/.style={neuron,fill=cyan!25},hid/.style={neuron,fill=white},out/.style={neuron,fill=orange!35},"
         r"loss/.style={rounded corners,draw=red!60!black,fill=orange!15,align=center,inner sep=2pt}]"]
    for e in edges:
        L.append(rf"\draw[black!25,line width=0.2pt] ({e['x']:.3f},{e['y']:.3f}) -- ({e['x_end']:.3f},{e['y_end']:.3f});")
    for nd in nodes:
        st = "inp" if nd["layer"] == "input" else ("out" if nd["layer"] == "output" else "hid")
        L.append(rf"\node[{st}] at ({nd['x']:.3f},{nd['y']:.3f}) {{{esc(nd['label'])}}};")
    ymin = min(nd["y"] for nd in nodes)
    for li, (lname, spec) in enumerate(layers):
        title = {"input": "Input", "output": "Output"}.get(lname, f"Hidden {li} ({spec})")
        L.append(rf"\node[anchor=north] at ({li * 1.6:.3f},{ymin - 0.95:.3f}) {{{esc(title)}}};")
    bx = max(nd["x"] for nd in nodes) + 2.0
    for ly, Lo in zip(np.linspace(0.9, -1.1, len(losses)), losses):
        L.append(rf"\node[loss] at ({bx:.3f},{ly:.3f}) {{{esc(Lo.get('label') or Lo['key'])}}};")
    L += [r"\end{tikzpicture}", r"\end{document}", ""]
    return "\n".join(L)


def pinn_design_of(model) -> dict | None:
    d = getattr(model, "architecture_", None) or getattr(model, "pinn_design_", None)
    return d if isinstance(d, dict) and d.get("inputs") and d.get("hidden") else None


# ---------------------------------------------------------------- 总控
def _run(fn, log, part, target, kind, *a, **kw):
    try:
        md = fn(*a, **kw)
    except Skip as e:
        log.skip(part, target, kind, e)
        return None
    except PV.FigureDataError as e:
        log.skip(part, target, kind, f"数字核对未通过，已跳过：{e}", status="错误")
        plt.close("all")
        return None
    except Exception as e:  # noqa: BLE001 —— 过程图失败不中断结果包
        log.skip(part, target, kind, f"{type(e).__name__}: {str(e)[:200]}", status="错误")
        plt.close("all")
        return None
    if md is not None:
        log.ok(part, target, md)
    return md


def process_figures_for_target(fw, ctx: Ctx, cfg, log: FigureLog) -> list:
    """一个放行目标的全部 01_过程图。返回生成的元数据列表。"""
    t = ctx.t
    out = []
    multi = len(ctx.members) > 1
    if ctx.load_note:
        log.skip(PART1, t, "需要模型包的过程图", ctx.load_note)
    elif ctx.X is None:
        log.skip(PART1, t, "需要训练数据矩阵的过程图", ctx.x_note)
    # 1. 训练过程
    if ctx.members:
        for m in ctx.members:
            out.append(_run(fig_loss, log, PART1, t, f"P1 损失曲线（{m.label}）", fw, ctx, cfg, m, multi))
    else:
        log.skip(PART1, t, "P1 损失曲线", ctx.load_note or "没有模型")
    out.append(_run(fig_residual_diag, log, PART1, t, "P2 残差诊断", fw, ctx, cfg))
    out.append(_run(fig_cv_folds, log, PART1, t, "P3 交叉验证各折表现", fw, ctx, cfg))
    out.append(_run(fig_learning_curve, log, PART1, t, "P4 学习曲线", fw, ctx, cfg))
    # 2. 按模型类型的思考过程图
    fns = {"M1 决策树结构": fig_tree, "M2 代表树": fig_tree, "M3 内置特征重要性": fig_native_importance,
           "M4 SHAP 蜂群图": fig_shap_beeswarm, "M5 SHAP 瀑布图": fig_shap_waterfall, "M6 SVM 决策边界": fig_svm,
           "M7 高斯过程均值与置信带": fig_gp, "M8 线性模型系数": fig_coefficients, "M9 KNN 邻居示意": fig_knn,
           "M10 PINN 物理约束满足情况": fig_physics_check}
    for m in ctx.members:
        if m.final is None:
            continue
        kind = model_kind(m.final)
        want = THINKING[kind]
        for kk, fn in fns.items():
            if kk in want and not (kk == "M1 决策树结构" and kind != "tree") and not (kk == "M2 代表树" and kind == "tree"):
                out.append(_run(fn, log, PART1, t, f"{kk}（{m.label}）", fw, ctx, cfg, m, multi))
        if kind == "other":
            log.skip(PART1, t, f"模型专属思考过程图（{m.label}）",
                     f"{type(unwrap(m.final).model).__name__} 不属于决策树 / 森林 / 提升树 / SVM / 高斯过程 / 线性 / KNN，"
                     f"只出通用图（验证曲线、部分依赖）")
        else:
            skipped = [k for k in fns if k not in want]
            log.skip(PART1, t, f"其余模型专属图（{m.label}）",
                     f"模型类型为「{KIND_ZH[kind]}」，以下图不适用：" + "、".join(skipped), status="不适用")
        out.append(_run(fig_validation_curve, log, PART1, t, f"G1 验证曲线（{m.label}）", fw, ctx, cfg, m, multi))
    out.append(_run(fig_pdp, log, PART1, t, "G2 部分依赖图", fw, ctx, cfg))
    # 3. PINN 网络结构（只取决于网络设计）
    pinn = [m for m in ctx.members if m.final is not None and pinn_design_of(unwrap(m.final).model)]
    pinn_multi = len(pinn) > 1 or multi
    for m in pinn:
        d = pinn_design_of(unwrap(m.final).model)
        fid_p5 = f"p5_pinn_architecture_{_s(t)}" + (f"_{_s(m.cid)}" if pinn_multi else "")
        out.append(_run(draw_pinn_architecture, log, PART1, t, f"P5 PINN 网络结构（{m.label}）", fw, d,
                        fid_p5, t, source=f"模型 {m.cid} 的 architecture_" +
                        (f"；网络为{d['skip']}，图中只画神经网络部分" if d.get("skip") else "")))
    return [x for x in out if x]
