# -*- coding: utf-8 -*-
"""研究阶段配置（V1.10 · T5）——把「不同阶段用不同方法」落到界面上。

原则：只做推荐，不自动切换；当前阶段由研究者在界面选择，显示在侧边栏，
并写入 bundle 与结果包元数据。文献模型与实测模型严格隔离（V1.9.1 B5）。
"""
import yaml

from .config import ROOT

CONFIG = ROOT / "config" / "research_stage.yaml"
STAGE_KEY = "research_stage"

STAGES = ("literature", "experimental_early", "experimental_rich")


def load_config():
    if CONFIG.exists():
        return yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    return {"stages": {}, "auto_suggest": {}}


def stage_cfg(stage):
    return (load_config().get("stages") or {}).get(stage) or {}


def suggest_stage(df):
    """按 data_origin 统计自动建议阶段。

    规则（config/research_stage.yaml auto_suggest）：
    - 无 experimental 行 → literature；
    - 有 experimental 但行数 < 60 或批次 < 10 → experimental_early；
    - 否则 → experimental_rich。
    """
    cfg = load_config()
    thr = (cfg.get("auto_suggest") or {}).get("experimental_early") or {}
    min_rows = int(thr.get("min_experimental_rows", 60))
    min_batches = int(thr.get("min_batches", 10))
    if df is None or "data_origin" not in df.columns:
        return "literature", {"reason": "数据缺少 data_origin 列（默认文献阶段建议）"}
    origin = df["data_origin"].astype(str).str.strip().str.lower()
    n_exp = int(origin.eq("experimental").sum())
    if n_exp == 0:
        return "literature", {"reason": f"无实测行（experimental=0 / {len(df)}）"}
    n_batch = int(df.loc[origin.eq("experimental"), "batch_id"].nunique()) \
        if "batch_id" in df.columns else 0
    if n_exp < min_rows or n_batch < min_batches:
        return "experimental_early", {"reason": f"实测行 {n_exp}（阈值 {min_rows}）、"
                                                f"实测批次 {n_batch}（阈值 {min_batches}）"}
    return "experimental_rich", {"reason": f"实测行 {n_exp} ≥ {min_rows} 且批次 {n_batch} ≥ {min_batches}"}


def recommendations(stage):
    """阶段推荐设置（用于界面展示与 bundle 元数据）。"""
    c = stage_cfg(stage).get("recommend") or {}
    return {"evaluation": c.get("evaluation"),
            "model_comparison": c.get("model_comparison"),
            "monotone": c.get("monotone"),
            "derived_features": c.get("derived_features"),
            "note": stage_cfg(stage).get("note")}


def attach_to_bundle(bundle, stage):
    """把当前研究阶段与推荐设置写入 bundle 元数据（幂等）。"""
    bundle["research_stage"] = {"stage": stage,
                                "label": stage_cfg(stage).get("label", stage),
                                "recommendations": recommendations(stage)}
    return bundle


def stage_transition_notice(from_stage, to_stage):
    """阶段切换提示（文献 → 实测：文献模型只能作先验参照）。"""
    if from_stage == "literature" and to_stage in ("experimental_early",
                                                   "experimental_rich"):
        return ("阶段切换：文献阶段训练的模型此后只能作为交叉反证中的「先验参照」"
                "（输出标注「模型推断（文献阶段模型）」），永不自动并入实测训练集；"
                "实测模型将用独立数据重新训练（见 V1.9.1 B5 切换流程）。")
    return None
