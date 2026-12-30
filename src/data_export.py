# -*- coding: utf-8 -*-
"""源数据 Excel 导出：把当前数据、模型评价与优化结果整理成一个工作簿，便于用 Origin /
Prism / matplotlib 等软件自行重绘论文图。

只读取已有结果（当前数据、已训练模型 bundle、已保存的 Pareto 与校准文件），
不重新训练、不改变任何模型或数据；某张表缺少来源时写入一行说明，不编造数值。
本模块顶层不 import streamlit。
"""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .ui_labels import zh

STAGE_NAMES = {"stage1": "一级：射流与粒子状态", "stage15": "Stage 1.5：颗粒熔融与沉积",
               "stage2": "二级：涂层缺陷网络", "stage3": "三级：涂层性能"}


def _note(text: str) -> pd.DataFrame:
    return pd.DataFrame({"说明": [text]})


def _metrics_table(bundle) -> pd.DataFrame:
    cv = (bundle or {}).get("chain_cv") or {}
    rows = []
    for stage, items in (cv.get("metrics") or {}).items():
        for target, met in (items or {}).items():
            row = {"模型层级": STAGE_NAMES.get(stage, stage), "目标变量": target, "目标（中文）": zh(target)}
            for k, v in (met or {}).items():
                if isinstance(v, (int, float, np.floating, np.integer)):
                    row[k] = float(v)
            row["交叉验证方式"] = cv.get("method") or ""
            rows.append(row)
    return pd.DataFrame(rows) if rows else _note("当前模型没有全链交叉验证记录（旧版模型），请重新训练后导出。")


def _oof_table(bundle, df) -> pd.DataFrame:
    cv = (bundle or {}).get("chain_cv") or {}
    oof = cv.get("oof_predictions") or {}
    if df is None or not oof:
        return _note("当前模型没有逐行折外（OOF）预测记录，请重新训练后导出。")
    frames = []
    for stage, table in oof.items():
        if not isinstance(table, pd.DataFrame):
            continue
        for target in table.columns:
            pred = table[target].dropna()
            if pred.empty or target not in df.columns:
                continue
            if not pred.index.isin(df.index).all():
                return _note("模型的折外预测与当前数据不匹配（数据已更换），请重新训练后导出。")
            actual = df.loc[pred.index, target]
            part = pd.DataFrame({
                "数据行号": [int(i) + 1 for i in pred.index],
                "实验编号": df.loc[pred.index, "experiment_id"].values if "experiment_id" in df.columns else "",
                "喷涂批次": df.loc[pred.index, "batch_id"].values if "batch_id" in df.columns else "",
                "模型层级": STAGE_NAMES.get(stage, stage), "目标变量": target, "目标（中文）": zh(target),
                "实测值": pd.to_numeric(actual, errors="coerce").values,
                "折外预测值": pd.to_numeric(pred, errors="coerce").values,
            })
            part["残差（实测−预测）"] = part["实测值"] - part["折外预测值"]
            frames.append(part)
    return pd.concat(frames, ignore_index=True) if frames else _note("没有可对照的折外预测。")


def _importance_table(bundle) -> pd.DataFrame:
    rows = []
    for stage in ("stage1", "stage2", "stage15"):
        models = (bundle or {}).get(f"{stage}_models") or {}
        feats = (bundle or {}).get(f"{stage}_features") or []
        for target, pipe in models.items():
            core = getattr(pipe, "named_steps", {}).get("model") if hasattr(pipe, "named_steps") else None
            values = getattr(core, "feature_importances_", None)
            if values is None or len(values) != len(feats):
                continue
            order = np.argsort(values)[::-1]
            for rank, i in enumerate(order, start=1):
                rows.append({"模型层级": STAGE_NAMES.get(stage, stage), "目标变量": target,
                             "目标（中文）": zh(target), "排名": rank, "特征": feats[i],
                             "特征（中文）": zh(feats[i]), "重要性": float(values[i])})
    return pd.DataFrame(rows) if rows else _note("当前学习器不提供特征重要性。")


def _fold_table(bundle) -> pd.DataFrame:
    folds = ((bundle or {}).get("chain_cv") or {}).get("fold_info") or []
    rows = []
    for i, f in enumerate(folds, start=1):
        row = {"折": i}
        for k, v in (f or {}).items():
            if isinstance(v, (int, float, str, np.integer, np.floating)):
                row[k] = v
            elif isinstance(v, (list, tuple)) and len(v) <= 50:
                row[k] = "、".join(str(x) for x in v)
        rows.append(row)
    return pd.DataFrame(rows) if rows else _note("当前模型没有逐折记录。")


def _domain_table(bundle) -> pd.DataFrame:
    dom = (bundle or {}).get("training_domain") or {}
    rows = [{"变量": k, "变量（中文）": zh(k), **{kk: vv for kk, vv in (v or {}).items()
                                                if isinstance(vv, (int, float, np.integer, np.floating))}}
            for k, v in dom.items()]
    return pd.DataFrame(rows) if rows else _note("当前模型没有训练数据范围记录。")


def _calibration_table(calib_path: Path | None) -> pd.DataFrame:
    if not calib_path or not Path(calib_path).exists():
        return _note("尚未运行 L1 不确定度校准（③ 模型训练 → L1）。")
    try:
        data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _note("校准文件无法读取。")
    targets = data.get("targets") if isinstance(data, dict) else None
    if isinstance(targets, dict) and targets:
        return pd.DataFrame([{"目标变量": t, "目标（中文）": zh(t),
                              **{k: v for k, v in (info or {}).items() if not isinstance(v, (dict, list))}}
                             for t, info in targets.items()])
    flat = {k: v for k, v in (data or {}).items() if not isinstance(v, (dict, list))}
    return pd.DataFrame([flat]) if flat else _note("校准文件中没有逐目标记录。")


def build_workbook(df, bundle, *, context: dict | None = None, pareto_path: Path | None = None,
                   calib_path: Path | None = None, demo: bool = False) -> bytes:
    """生成源数据工作簿（xlsx 字节）。各表互相独立，某表失败只影响该表。"""
    ctx = context or {}
    sheets = {
        "说明": pd.DataFrame({
            "项目": ["导出时间", "研究模式", "数据来源", "数据版本", "模型版本", "交叉验证方式", "数据性质", "用途"],
            "内容": [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ctx.get("research_mode_label") or "",
                   ctx.get("data_source") or "", ctx.get("dataset_version") or "", ctx.get("model_version") or "",
                   ctx.get("validation_method") or "",
                   "模拟演示数据，不得用于科研结论" if demo else "实测 / 文献数据",
                   "各表为平台图表的原始数值，可直接用于重新绘图；指标均为折外（OOF）交叉验证结果，非训练集拟合值。"]}),
    }
    builders = [
        ("数据集", lambda: df if df is not None else _note("当前没有加载数据。")),
        ("交叉验证指标", lambda: _metrics_table(bundle)),
        ("折外预测_实测对照", lambda: _oof_table(bundle, df)),
        ("特征重要性", lambda: _importance_table(bundle)),
        ("逐折记录", lambda: _fold_table(bundle)),
        ("训练数据范围", lambda: _domain_table(bundle)),
        ("Pareto方案", lambda: pd.read_excel(pareto_path) if pareto_path and Path(pareto_path).exists()
         else _note("尚未运行逆向设计（⑦ 逆向设计 → 开始多目标逆向寻优）。")),
        ("不确定度校准", lambda: _calibration_table(calib_path)),
    ]
    for name, fn in builders:
        try:
            sheets[name] = fn()
        except Exception as e:  # noqa: BLE001 —— 单表失败写明原因，不影响其他表
            sheets[name] = _note(f"该表生成失败：{type(e).__name__}: {e}")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, table in sheets.items():
            table.to_excel(w, sheet_name=name[:31], index=False)
            ws = w.sheets[name[:31]]
            for col in ws.columns:          # 列宽按内容自适应（上限 48 字符）
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(48, max(10, width + 2))
            ws.freeze_panes = "A2"
    return buf.getvalue()


SHEET_NAMES = ("说明", "数据集", "交叉验证指标", "折外预测_实测对照", "特征重要性", "逐折记录",
               "训练数据范围", "Pareto方案", "不确定度校准")
