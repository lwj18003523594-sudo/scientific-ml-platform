# -*- coding: utf-8 -*-
"""V1.4 通用文献数据测试模式：工作表选择、运行时 Schema 构建、熔融字段映射建议。

原则（spec 二十九）：平台只提出"建议映射"，最终由用户确认；
不得完全自动猜测，不得人为制造 batch_id。
"""
import pandas as pd
import yaml

from .config import ROOT
from .paper_labels import unit_from_header

# 文献数据中常见的熔融字段别名（仅用于"建议映射"，最终由用户确认）
MELTING_ALIAS_SUGGESTIONS = {
    "melting_state_class": ["melting_state", "melting_state_class", "particle_melting_state",
                            "splat_type", "molten_state"],
    "melting_fraction_pct": ["melting_fraction", "melt_fraction", "molten_fraction",
                             "melting_degree_pct", "particle_melting_fraction", "melt_ratio_pct"],
    "melting_index": ["melting_index", "melting_degree", "particle_melting", "melt_index",
                      "melting_degree_index"],
    "spread_factor": ["spread_factor", "flattening_ratio", "splat_spread_factor"],
    "splat_state_class": ["splat_type", "splat_state", "splat_morphology"],
    "overheating_risk": ["overheating_risk", "overheat_risk"],
    "thermal_margin_C": ["thermal_margin_C", "superheat_C", "temperature_margin_C"],
}

SKIP_SHEET_KEYWORDS = ["readme", "使用说明", "说明", "usage", "guide", "read_me", "字典", "字段"]


def list_sheets(file_or_path):
    """列出 Excel 全部工作表名（CSV 视为单表）。"""
    name = str(getattr(file_or_path, "name", file_or_path)).lower()
    if name.endswith(".csv"):
        return ["CSV"]
    xl = pd.ExcelFile(file_or_path)
    return list(xl.sheet_names)


def pick_default_sheet(sheet_names):
    """多工作表默认选择：跳过 README/说明类工作表，取第一个数据表；无则第一个。"""
    for sn in sheet_names:
        low = str(sn).lower()
        if not any(k in low for k in SKIP_SHEET_KEYWORDS):
            return sn
    return sheet_names[0] if sheet_names else None


def load_sheet(file_or_path, sheet_name):
    """读取指定工作表（sheet_name=None 时用默认选择逻辑）。"""
    name = str(getattr(file_or_path, "name", file_or_path)).lower()
    if name.endswith(".csv"):
        return pd.read_csv(file_or_path)
    if sheet_name is None:
        sheet_name = pick_default_sheet(list_sheets(file_or_path))
    return pd.read_excel(file_or_path, sheet_name=sheet_name)


def suggest_melting_mapping(columns):
    """对文献数据列名提出熔融字段"建议映射"（spec 二十九）。

    返回 {melting_field: matched_column}；仅建议，必须经用户确认后生效。
    """
    suggestions = {}
    cols = [str(c) for c in columns]
    low_cols = {c.lower().strip(): c for c in cols}
    for field, aliases in MELTING_ALIAS_SUGGESTIONS.items():
        for a in aliases:
            if a in low_cols:
                suggestions[field] = low_cols[a]
                break
    return suggestions


def build_runtime_schema(df, selection):
    """根据用户变量选择构建运行时 Schema。

    selection: {"x": [...], "states": [...], "melting": [...],
                "defects": [...], "performance": [...],
                "objectives": {col: "minimize"/"maximize"}}
    数值列自动获得数据驱动 min/max（用于界面输入控件与优化范围）；
    分类列进入 schema 但训练时自动剔除；不人为制造 batch_id。
    """
    def _spec_for(col):
        s = df[col]
        if pd.api.types.is_numeric_dtype(pd.to_numeric(s, errors="coerce")):
            v = pd.to_numeric(s, errors="coerce").dropna()
            if v.empty:
                return {"unit": "-", "required": False}
            lo, hi = float(v.min()), float(v.max())
            if hi <= lo:
                hi = lo + 1.0
            pad = (hi - lo) * 0.05
            return {"unit": "-", "min": lo - pad, "max": hi + pad, "optimizable": True, "required": False}
        return {"unit": "-", "categorical": True, "required": False}

    schema = {
        "meta": {"experiment_id": {"unit": "-", "required": False},
                 "batch_id": {"unit": "-", "required": False}},
        "structure_inputs": {},
        "process_inputs": {},
        "process_states": {},
        "defect_network": {},
        "performance_outputs": {},
    }
    for col in selection.get("x", []):
        if col in df.columns:
            schema["process_inputs"][col] = _spec_for(col)
    for col in selection.get("states", []):
        if col in df.columns:
            # V1.8.1：单位尽量从列名括号中提取（如 粒子温度(°C) → °C），供
            # Parity/Residual 图 y 轴与统计框使用；提取失败保持 "-"。
            schema["process_states"][col] = {"unit": unit_from_header(col) or "-",
                                             "required": False}
    for col in selection.get("defects", []):
        if col in df.columns:
            schema["defect_network"][col] = {"unit": unit_from_header(col) or "-",
                                             "required": False}
    for col in selection.get("performance", []):
        if col in df.columns:
            schema["performance_outputs"][col] = {"unit": unit_from_header(col) or "-",
                                                  "required": False}
    # 熔融层：用户确认映射后写入 melting_states
    schema["melting_states"] = {}
    for field, col in (selection.get("melting_map") or {}).items():
        if col and col in df.columns:
            schema["melting_states"][field] = {"unit": "-", "required": False}
    schema["material_inputs"] = {}
    for col in selection.get("material", []):
        if col in df.columns:
            schema["material_inputs"][col] = _spec_for(col)
    # 优化目标
    schema["objectives"] = {col: d for col, d in (selection.get("objectives") or {}).items()
                            if col in df.columns}
    return schema


def default_objectives_for(df, schema):
    """文献模式默认优化目标建议（若用户选了孔隙/结合强度等常见列则自动预选，可修改）。"""
    prefs = [("porosity_pct", "minimize"), ("bond_strength_MPa", "maximize"),
             ("coupled_damage_rate", "minimize"), ("hardness_HV", "maximize")]
    out = {}
    perf = list((schema.get("performance_outputs") or {}).keys())
    for col, d in prefs:
        if col in perf:
            out[col] = d
    if not out and perf:
        out[perf[0]] = "maximize"
    return out


# ================= V1.9.1（B3）文献数据阶段：录入溯源 / 单位归一化 / 物理筛查 =================
# 原则（任务书 D 组与红线）：source_id 永不写入 batch_id（含临时副本）；不编造文献与数据点；
# 单位换算只用显式表，无法确证的一律拒绝自动换算并要求人工确认。

from pathlib import Path as _Path

CONFIG_DIR = _Path(__file__).resolve().parents[1] / "config"
LITERATURE_STAGE_CONFIG = CONFIG_DIR / "literature_stage.yaml"

# —— B3.1 文献元数据字段（role: metadata；不进入模型特征，仅用于溯源与阶段护栏）——
LITERATURE_META_FIELDS = {
    "source_id": {"required": True, "allowed": None,
                  "desc": "文献内部编号（必填；同一文献的多行数据共用同一编号；"
                          "仅作溯源与逐篇评价分组，永不写入 batch_id）"},
    "source_ref": {"required": False, "allowed": None,
                   "desc": "DOI 或完整引用（由研究者填写，平台绝不自动生成）"},
    "source_location": {"required": False, "allowed": None,
                        "desc": "表号 / 图号（数据在原文献中的位置）"},
    "extraction_method": {"required": False,
                          "allowed": ["table", "text", "digitized_plot", "author_supplied"],
                          "desc": "数据提取方式"},
    "torch_architecture": {"required": False,
                           "allowed": ["dual_anode", "conventional_aps", "cascade", "other"],
                           "desc": "喷枪架构（跨模式混用防护依据）"},
    "original_unit_note": {"required": False, "allowed": None,
                           "desc": "原文献单位备注（列名未注明的单位在此说明）"},
    "extraction_note": {"required": False, "allowed": None,
                        "desc": "提取过程备注"},
}


def validate_literature_meta(df):
    """B3.1：文献元数据校验。返回 (issues, warnings)——issues 为阻断项，warnings 仅提示。

    仅当数据提供任一文献元数据字段时才启用校验；完全没有元数据列的数据
    （例如 Demo 合成数据）返回空结果，不影响既有流程（不变量安全）。
    """
    issues, warnings = [], []
    present = [f for f in LITERATURE_META_FIELDS if f in df.columns]
    if not present:
        return issues, warnings
    if "source_id" in present:
        sid = df["source_id"]
        n_empty = int(sid.isna().sum() + (sid.astype(str).str.strip() == "").sum())
        if n_empty:
            issues.append(f"source_id 为必填字段，但有 {n_empty} 行缺失/为空（文献逐篇溯源必需）")
        elif sid.nunique(dropna=True) < 1:
            issues.append("source_id 全部为空，无法按文献溯源")
    else:
        issues.append("提供了文献元数据字段但缺少 source_id（必填）——"
                      "无法按文献逐篇溯源，请补充后重新导入")
    for f in ("extraction_method", "torch_architecture"):
        if f in df.columns:
            allowed = LITERATURE_META_FIELDS[f]["allowed"]
            bad = df[f].dropna().astype(str).str.strip()
            bad = bad[~bad.isin(allowed)]
            if len(bad):
                issues.append(f"{f} 含未知取值：{sorted(set(bad))[:5]}"
                              f"（允许：{allowed}）")
    if "extraction_method" in df.columns and "digitized_plot" in \
            set(df["extraction_method"].dropna().astype(str)):
        warnings.extend(digitizing_uncertainty_issues(df))
    return issues, warnings


def enforce_literature_origin(df):
    """B3.1：文献阶段数据 data_origin 自动置为 literature（已有值不覆盖）。"""
    out = df.copy()
    if "data_origin" not in out.columns or out["data_origin"].isna().all() \
            or (out["data_origin"].astype(str).str.strip() == "").all():
        out["data_origin"] = "literature"
    else:
        out["data_origin"] = out["data_origin"].where(
            out["data_origin"].astype(str).str.strip().ne(""), "literature")
    return out


def check_torch_architecture(df, expected="dual_anode"):
    """B3.5：喷枪架构匹配。返回 (ok, bad_rows)——torch_architecture≠expected 的行默认拒绝。"""
    if "torch_architecture" not in df.columns:
        return True, df.iloc[0:0]
    bad_mask = (df["torch_architecture"].astype(str).str.strip().str.lower()
                != str(expected).lower())
    # 空值不算违规（未注明架构的行提示但不强制拒绝）
    empty_mask = df["torch_architecture"].isna() | \
        (df["torch_architecture"].astype(str).str.strip() == "")
    bad_mask = bad_mask & ~empty_mask
    return (not bad_mask.any()), df.loc[bad_mask]


# —— B3.3 显式单位换算表：只做同维、可确证的换算；表之外一律拒绝自动换算 ——
UNIT_CONVERSIONS = {
    ("temperature", "K"): ("°C", lambda v: v - 273.15,
                           "开尔文 → 摄氏度（T_°C = T_K − 273.15）"),
    ("temperature", "°C"): ("°C", None, "已是平台单位，无需换算"),
    ("power", "kW"): ("W", lambda v: v * 1000.0, "千瓦 → 瓦（1 kW = 1000 W）"),
    ("power", "W"): ("W", None, "已是平台单位，无需换算"),
    ("length", "m"): ("mm", lambda v: v * 1000.0, "米 → 毫米（1 m = 1000 mm）"),
    ("length", "mm"): ("mm", None, "已是平台单位，无需换算"),
    ("fraction", "%"): ("fraction", lambda v: v / 100.0, "百分数 → 小数"),
    ("fraction", "fraction"): ("fraction", None, "已是平台单位，无需换算"),
}
# 已知但明确拒绝自动换算的（需要人工确认原文献语义后处理）
UNIT_REJECT_HINTS = {
    "psi": "psi 为压力单位，与气体流量（slpm）分属不同物理量，拒绝自动换算；"
           "请人工确认原文献单位后修改列名或手工换算。",
    "g/s": "供粉速率 g/min 与 g/s 未注明时拒绝自动换算；请人工确认后统一为 g/min。",
    "g_s": "供粉速率 g/min 与 g/s 未注明时拒绝自动换算；请人工确认后统一为 g/min。",
}
# 列名后缀 → (维度族, 来源单位)；长后缀优先匹配（_mm 先于 _m）
_UNIT_SUFFIX_DETECT = [
    ("_kw", "power", "kW"), ("_w", "power", "W"),
    ("_mm", "length", "mm"), ("_m", "length", "m"),
    ("_psi", "pressure", "psi"), ("_g_s", "feed_rate", "g/s"),
    ("_k", "temperature", "K"), ("_c", "temperature", "°C"),
    ("_pct", "fraction", "%"), ("_percent", "fraction", "%"),
]


def _detect_source_unit(col_name):
    low = str(col_name).strip().lower()
    if low.endswith("_pct") or "(%)" in low or "%" in low:
        return "fraction", "%"
    for suf, fam, unit in _UNIT_SUFFIX_DETECT:
        if low.endswith(suf):
            return fam, unit
    return None, None


def normalize_units(df, schema=None):
    """B3.3：单位归一化（只用显式换算表）。

    返回 (df_out, conversions, rejections)：
      conversions = [{column, family, from_unit, to_unit, formula}]（已换算，写 Run 元数据）
      rejections  = [{column, detected_unit, reason}]（拒绝自动换算，要求人工确认）
    未检测到来源单位的列保持原样（不做任何猜测式换算）。
    """
    out = df.copy()
    conversions, rejections = [], []
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(pd.to_numeric(out[col], errors="coerce")):
            continue
        fam, src_unit = _detect_source_unit(col)
        if fam is None:
            continue
        if fam == "pressure" or fam == "feed_rate":
            rejections.append({"column": str(col), "detected_unit": src_unit,
                               "reason": UNIT_REJECT_HINTS.get(
                                   src_unit.lower(), UNIT_REJECT_HINTS["psi"])})
            continue
        conv = UNIT_CONVERSIONS.get((fam, src_unit))
        if conv is None:
            rejections.append({"column": str(col), "detected_unit": src_unit,
                               "reason": f"维度 {fam} 的单位 {src_unit} 不在显式换算表内，"
                                         "拒绝自动换算（需人工确认）"})
            continue
        to_unit, fn, formula = conv
        if fn is None:
            continue  # 已是目标单位
        v = pd.to_numeric(out[col], errors="coerce")
        out[col] = v.where(v.isna(), fn(v))
        conversions.append({"column": str(col), "family": fam, "from_unit": src_unit,
                            "to_unit": to_unit, "formula": formula})
    return out, conversions, rejections


def digitizing_uncertainty_issues(df):
    """B3.2：extraction_method=digitized_plot 的数据未提供不确定度时的提示。

    不确定度规则在 config/literature_stage.yaml 的 digitizing_uncertainty 中配置；
    默认留空（不得预设数值）——未配置时交叉反证中这类数据标记「不确定度未知」。
    """
    issues = []
    if "extraction_method" not in df.columns:
        return issues
    is_dig = df["extraction_method"].astype(str).str.strip() == "digitized_plot"
    if not is_dig.any():
        return issues
    std_cols = [c for c in df.columns if c.endswith("_std")]
    if not std_cols:
        issues.append(f"数字化数据（digitized_plot）共 {int(is_dig.sum())} 行，"
                      "但未提供任何 <目标>_std 不确定度列；"
                      "请在 config/literature_stage.yaml 的 digitizing_uncertainty 中配置"
                      "数字化不确定度规则（默认留空，不得预设数值），"
                      "或补充实测标准差；交叉反证中这些数据将标记「不确定度未知」")
    return issues


def load_literature_stage_config():
    """读取 config/literature_stage.yaml（不存在时返回默认空配置）。"""
    if LITERATURE_STAGE_CONFIG.exists():
        cfg = yaml.safe_load(LITERATURE_STAGE_CONFIG.read_text(encoding="utf-8")) or {}
        return cfg if isinstance(cfg, dict) else {}
    return {"digitizing_uncertainty": {}}


def literature_screen_report(df, mode_id, schema, out_dir):
    """B3.4：导入即物理筛查——按 source_id 汇总「文献数据物理筛查报告」（md + xlsx）。

    每篇文献的行数 / 硬违反数 / 软违反数 / 主要违反约束与说明；缺 source_id 的行
    归入「（未提供 source_id）」组并提示补录。不删除、不改写任何数据行。
    """
    from .physics_guard import load_guard
    from .physics_guard.engine import ROW_REJECTED, ROW_FLAGGED, ROW_PROJECTED
    out_dir = _Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = load_guard(mode_id if mode_id in ("dual_anode", "conventional_aps",
                                              "cascade", "literature") else "literature",
                       schema=schema)
    frame = df.copy()
    if "data_origin" in frame.columns:
        frame["_src_norm"] = frame["data_origin"].map(
            lambda v: str(v).strip().lower())  # 逐行来源信息仅用于说明列
    _, status, notes, _, _ = guard.guard_frame(frame, source="literature")
    sid = df["source_id"].astype(str).str.strip() if "source_id" in df.columns \
        else pd.Series(["（未提供 source_id）"] * len(df), index=df.index)
    sid = sid.where(sid.ne("") & sid.ne("nan"), "（未提供 source_id）")
    rows = []
    for s, grp in status.groupby(sid):
        hard = int((grp == ROW_REJECTED).sum())
        soft = int((grp == ROW_FLAGGED).sum())
        proj = int((grp == ROW_PROJECTED).sum())
        # 主要违反约束：从 notes（每行已是"；"拼接字符串）中提取（按频次取前 3）
        from collections import Counter
        cnt = Counter()
        for i in grp.index:
            for n in str(notes.at[i] or "").split("；"):
                if n.strip():
                    cnt[n.strip()[:70]] += 1
        top_notes = "；".join(f"{k}（{v} 行）" for k, v in cnt.most_common(3))
        rows.append({"source_id": s, "行数": int(len(grp)),
                     "硬违反行数": hard, "软违反行数": soft, "投影行数": proj,
                     "主要违反约束/说明": top_notes or "—",
                     "可能原因提示": ("数值疑似超出物理边界（单位错误 / 提取错误 / 原文献特殊工况），"
                                     "请人工复核原文" if hard else
                                     ("个别软约束异常，建议复核" if soft else "未见异常"))})
    rep = pd.DataFrame(rows).sort_values(["硬违反行数", "行数"], ascending=False)
    xlsx_path = out_dir / "文献数据物理筛查报告.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        rep.to_excel(w, sheet_name="按文献汇总", index=False)
        detail = df.copy()
        detail["物理边界状态"] = status.map({ROW_REJECTED: "硬违反", ROW_FLAGGED: "软违反",
                                             ROW_PROJECTED: "已投影"})
        detail["物理审查说明"] = notes
        detail.to_excel(w, sheet_name="逐行明细", index=False)
    n_sid = rep["source_id"].nunique()
    md = ["# 文献数据物理筛查报告（SYNTHETIC 测试场景下由平台自动生成）", "",
          f"- 数据行数：{len(df)}；文献篇数（按 source_id）：{n_sid}",
          f"- 硬违反行合计：{int(rep['硬违反行数'].sum())}；软违反行合计：{int(rep['软违反行数'].sum())}",
          "- 说明：物理筛查只标记，不删除、不改写任何数据行；违反项请对照原文献人工复核。",
          "- 本报告为导入期筛查，不构成对文献研究质量的评价。", ""]
    for _, r in rep.iterrows():
        md.append(f"## {r['source_id']}")
        md.append(f"- 行数 {r['行数']}；硬违反 {r['硬违反行数']}；软违反 {r['软违反行数']}；"
                  f"投影 {r['投影行数']}")
        if r["主要违反约束/说明"] != "—":
            md.append(f"- 主要违反：{r['主要违反约束/说明']}")
        md.append("")
    md_path = out_dir / "文献数据物理筛查报告.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    return md_path, xlsx_path
