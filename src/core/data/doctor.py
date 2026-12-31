# -*- coding: utf-8 -*-
"""数据医生（规范第 3.7 节）：建模前把能自动发现的录入与单位问题全部列出，并给出一键修复。

级别：must = 必须处理（修复或逐条确认前不能开始运行）；should = 建议处理；info = 提示。
每条问题都写三句话：发生了什么、意味着什么、怎么做（CLAUDE.md）。
修复只生成新数据集版本并附变更清单，原始数据永不改动。
数据医生只能发现「看得出来」的问题；抄错但恰好合理的数值只能靠双人录入或回查原文。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .units import parse_numeric_text, unit_of

_SUBTOTAL = re.compile(r"^(合计|小计|总计|平均|均值|total|subtotal|sum|mean|average)$", re.I)
_CAT_SYNONYM = {"铝": "al", "铁": "fe", "铜": "cu", "钛": "ti", "镍": "ni", "锌": "zn", "镁": "mg",
                "铬": "cr", "钴": "co", "钨": "w", "氧化铝": "al2o3", "氧化锆": "zro2", "硅": "si"}


@dataclass
class Issue:
    code: str
    level: str                    # must / should / info
    check: str                    # 检查类别
    column: str | None
    rows: list
    what: str                     # 发生了什么
    meaning: str                  # 意味着什么
    action: str                   # 怎么做
    fix: dict | None = None       # 一键修复描述（None = 只能人工确认）
    values: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @property
    def text(self):
        return f"{self.what}{self.meaning}{self.action}"


@dataclass
class DoctorReport:
    issues: list
    n_rows: int
    n_cols: int
    censored: dict = field(default_factory=dict)       # 列 → 行号列表

    @property
    def must(self):
        return [i for i in self.issues if i.level == "must"]

    @property
    def blocking(self) -> bool:
        return bool(self.must)

    def by_check(self):
        out = {}
        for i in self.issues:
            out.setdefault(i.check, []).append(i)
        return out

    def to_frame(self) -> pd.DataFrame:
        lv = {"must": "必须处理", "should": "建议处理", "info": "提示"}
        return pd.DataFrame([{"级别": lv[i.level], "代码": i.code, "检查": i.check, "列": i.column,
                              "行(前10)": ", ".join(map(str, i.rows[:10])),
                              "说明": i.text, "可一键修复": "是" if i.fix else "否"} for i in self.issues])

    def to_dict(self):
        return {"n_rows": self.n_rows, "n_cols": self.n_cols, "censored": self.censored,
                "issues": [i.to_dict() for i in self.issues]}


def _excel_row(idx) -> int:
    """DataFrame 行号 → Excel 行号（含表头）。"""
    return int(idx) + 2


# ---------------------------------------------------------------- 各项检查
def _check_structure(df, issues):
    blank = df.index[df.isna().all(axis=1)].tolist()
    if blank:
        issues.append(Issue("E-DOC-001", "must", "表格结构", None, blank,
                            f"有 {len(blank)} 个整行为空的行。", "空行会被当作缺失样品。",
                            "一键删除空行（生成新数据集版本）。", {"op": "drop_rows", "rows": blank}))
    first = df.columns[0]
    sub = [i for i, v in df[first].items() if isinstance(v, str) and _SUBTOTAL.match(v.strip())]
    if sub:
        issues.append(Issue("E-DOC-002", "must", "表格结构", str(first), sub,
                            f"第一列有 {len(sub)} 行像小计 / 合计行。", "汇总行不是独立样品，混入会扭曲模型。",
                            "一键删除这些汇总行。", {"op": "drop_rows", "rows": sub}))
    hdr = [i for i, row in df.iterrows()
           if sum(str(v).strip() == str(c).strip() for c, v in row.items()) >= max(2, df.shape[1] // 2)]
    if hdr:
        issues.append(Issue("E-DOC-003", "must", "表格结构", None, hdr,
                            f"有 {len(hdr)} 行重复了表头（多行表头或分段粘贴）。", "这些行会被当作数据。",
                            "一键删除重复的表头行。", {"op": "drop_rows", "rows": hdr}))


def _check_text_numbers(df, numeric_like, issues, censored):
    for c in numeric_like:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            continue
        groups = {}
        for i, v in s.items():
            if pd.isna(v):
                continue
            val, kind, extra = parse_numeric_text(v)
            if kind == "number" and not isinstance(v, str):
                continue
            if kind == "number" and isinstance(v, str) and str(v).strip() == str(val):
                continue
            groups.setdefault(kind, []).append((i, v, val, extra))
        for kind, items in groups.items():
            rows = [i for i, *_ in items]
            raw = [str(v) for _, v, *_ in items]
            if kind in ("censored_low", "censored_high"):
                censored.setdefault(c, []).extend(rows)
                issues.append(Issue("E-DOC-010", "must", "删失值", c, rows,
                                    f"列「{c}」有 {len(rows)} 个删失值（如 {raw[0]}，低于检出限或超量程）。",
                                    "删失值不是确切数值，绝不能静默当作该数值使用。",
                                    "一键标记为删失：原文保留在 <列>__raw，数值置空；训练该目标时排除并提示。",
                                    {"op": "censor", "column": c, "rows": rows}, raw[:10]))
            elif kind == "text":
                issues.append(Issue("E-DOC-011", "must", "文本型数字", c, rows,
                                    f"列「{c}」有 {len(rows)} 个单元格不是数值（如「{raw[0]}」）。",
                                    "这些格会被当作缺失，静默丢失信息。",
                                    "请逐条改为数值，或确认按缺失处理。", None, raw[:10]))
            elif kind == "na":
                continue
            else:
                desc = {"approx": "带「约」等字样", "pm": "写成「数值±误差」", "thousands": "带千分位逗号",
                        "number": "全角或带空格的数字"}.get(kind, kind)
                fix = {"op": "parse_numbers", "column": c, "rows": rows}
                issues.append(Issue("E-DOC-012", "should", "文本型数字", c, rows,
                                    f"列「{c}」有 {len(rows)} 个单元格{desc}（如「{raw[0]}」）。",
                                    "它们目前不是数值，不能参与建模。",
                                    "一键解析为数值并保留原文" + ("；±后的数值拆入 <列>_std 列" if kind == "pm" else "") + "。",
                                    fix, raw[:10]))


def _robust_z(v: pd.Series) -> pd.Series:
    med = v.median()
    mad = (v - med).abs().median() * 1.4826
    if not mad or not np.isfinite(mad):
        sd = v.std()
        mad = sd if sd and np.isfinite(sd) else 1.0
    return (v - med) / mad


_CELSIUS = {"°c", "c", "degc", "deg_c", "celsius", "℃"}


def _kelvin_issue(c, rows, vals, where):
    if len(rows) == 1:
        what = f"列「{c}」声明为 °C，第 {_excel_row(rows[0])} 行的 {vals[0]:g} 减去 273.15 后与{where}一致。"
    else:
        ex = "、".join(f"第 {_excel_row(r)} 行({v:g})" for r, v in zip(rows[:3], vals[:3]))
        what = f"列「{c}」声明为 °C，有 {len(rows)} 行（如 {ex}）减去 273.15 后与{where}一致。"
    return Issue("E-DOC-020", "must", "单位与表头", c, list(rows),
                 what,
                 "这些数值很可能误填成了开尔文（K）。",
                 "请核对原始记录：确认后改为 °C 数值（或确认保留这些行）。", None, list(vals[:10]))


def _replicate_groups(df, group_key, min_size: int = 3):
    """按分组键返回至少 min_size 行的行索引组。"""
    if not group_key or group_key not in df.columns:
        return []
    return [idx for _, idx in df.groupby(group_key, dropna=True).groups.items() if len(idx) >= min_size]


def _check_units(df, numeric_cols, bounds, issues, policy_z, units_decl, group_key=None,
                 batch_key=None, cat_cols=None):
    groups = _replicate_groups(df, group_key, min_size=3)
    batch_groups = _replicate_groups(df, batch_key, min_size=5) if batch_key and batch_key != group_key else []
    cat_groups = []
    if cat_cols:
        valid_cats = [cc for cc in cat_cols if cc in df.columns]
        if valid_cats:
            cg = [idx for _, idx in df.groupby(valid_cats, dropna=False).groups.items() if len(idx) >= 5]
            if len(cg) >= 2:
                cat_groups = cg
    for c in numeric_cols:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() < 5:
            continue
        unit = units_decl.get(c) or unit_of(c)
        raw_lo, raw_hi = (bounds.get(c) or {}).get("min"), (bounds.get(c) or {}).get("max")
        lo = float(raw_lo) if raw_lo is not None else None
        hi = float(raw_hi) if raw_hi is not None else None
        z = _robust_z(v)
        flagged = set()
        # ① 温度：°C 列里出现开尔文值（减 273.15 后与同组/同列其他值一致；按列汇总为一条，避免多材质/多批次误报刷屏）
        if str(unit or "").strip().lower() in _CELSIUS:
            kelvin_rows, kelvin_vals = [], []
            kelvin_where = "同列其他值"
            # ①a 同一样品的重复测量之间比较（优先，精度最高）
            if groups:
                resid = []
                for idx in groups:
                    g = v.loc[idx].dropna()
                    resid += (g - g.median()).tolist()
                spread = float(pd.Series(resid).abs().median() * 1.4826) if resid else 0.0
                if spread > 0 and np.isfinite(spread):
                    for idx in groups:
                        g = v.loc[idx].dropna()
                        if len(g) < 3:
                            continue
                        for i, x in g.items():
                            if i in flagged:
                                continue
                            med = g.drop(index=i).median()
                            if abs(x - med) / spread > 5.0 and abs(x - 273.15 - med) / spread < 2.0:
                                flagged.add(i)
                                kelvin_rows.append(i)
                                kelvin_vals.append(float(x))
                                kelvin_where = "同一样品的其他重复测量"
            # 已有足够的同样品对照时，跨工况统计不应推翻更直接的重复测量证据。
            reliable_repeats = {i for idx in groups for i in idx if len(v.loc[idx].dropna())>=3} if groups else set()
            # ①b 有独立批次或类别分组时在同组内检查，避免多材料/多工况双峰分布把真实高温材料误判为开尔文
            strata = batch_groups if len(batch_groups) >= 2 else (cat_groups if len(cat_groups) >= 2 else [])
            if strata:
                where_s = "同批次其他值" if strata is batch_groups else "同类工况其他值"
                for idx in strata:
                    g = v.loc[idx].dropna()
                    if len(g) < 5:
                        continue
                    for i, x in g.items():
                        if i in flagged or i in reliable_repeats:
                            continue
                        others = g.drop(index=i)
                        zo = _robust_z(pd.concat([others, pd.Series([x])])).iloc[-1]
                        zc = _robust_z(pd.concat([others, pd.Series([x - 273.15])])).iloc[-1]
                        if abs(zo) > 3.5 and abs(zc) < 1.5:
                            # 若同组内已有更高的非开尔文实测值，说明 x 处于连续温度梯度内部而非 +273.15 K 误填
                            higher = others[others > x]
                            if len(higher) and any(
                                abs(_robust_z(pd.concat([others, pd.Series([h - 273.15])])).iloc[-1]) >= 2.0
                                for h in higher
                            ):
                                continue
                            flagged.add(i)
                            kelvin_rows.append(i)
                            kelvin_vals.append(float(x))
                            kelvin_where = where_s
            else:
                for i, x in v.items():
                    if pd.isna(x) or i in flagged or i in reliable_repeats:
                        continue
                    others = v.drop(index=i).dropna()
                    zo = _robust_z(pd.concat([others, pd.Series([x])])).iloc[-1]
                    zc = _robust_z(pd.concat([others, pd.Series([x - 273.15])])).iloc[-1]
                    if abs(zo) > 2.5 and abs(zc) < 1.5:
                        flagged.add(i)
                        kelvin_rows.append(i)
                        kelvin_vals.append(float(x))
            if kelvin_rows:
                issues.append(_kelvin_issue(c, kelvin_rows, kelvin_vals, kelvin_where))
        # ② 越出配置上下界：判断是否像单位或位数错误
        for i, x in v.items():
            if pd.isna(x) or i in flagged:
                continue
            out_lo = lo is not None and x < lo
            out_hi = hi is not None and x > hi
            if not (out_lo or out_hi):
                continue
            hint = ""
            if lo is not None and hi is not None:
                if lo <= x * 1000 <= hi:
                    hint = "数值约为合理值的 1/1000，疑似把 mm 填成了 m（应 ×1000）。"
                elif lo <= x / 10 <= hi:
                    hint = "数值约为合理值的 10 倍，疑似多打了一位数字。"
                elif lo <= x - 273.15 <= hi:
                    hint = "减去 273.15 后落入合理范围，疑似误填成开尔文。"
            flagged.add(i)
            issues.append(Issue("E-DOC-021", "must", "物理边界与关系", c, [i],
                                f"列「{c}」第 {_excel_row(i)} 行的 {x:g} 超出配置范围 [{lo}, {hi}]。" + hint,
                                "超出物理合理范围的值会把模型带偏。",
                                "请回查原始记录并更正，或逐条确认该值真实。", None, [x]))
        # ③ 表头单位与取值量级不符（整列）
        if unit == "mm" and lo is None and v.dropna().between(0, 1).mean() > 0.8 and v.max() < 1:
            issues.append(Issue("E-DOC-022", "must", "单位与表头", c, [],
                                f"列「{c}」表头写 mm，但取值全部在 0–1 之间。", "整列可能是以 m 为单位录入的。",
                                "请确认原始单位；若为 m，可在白名单内换算为 mm。", None))
        # ④ 稳健 z 分数 > 阈值：只标出、不删除
        big = [i for i, zz in z.items() if abs(zz) > policy_z and i not in flagged]
        if big:
            issues.append(Issue("E-DOC-023", "info", "异常值", c, big,
                                f"列「{c}」有 {len(big)} 个值的稳健 z 分数大于 {policy_z:g}。",
                                "它们可能是真实的极端工况，也可能是录入错误。",
                                "请核对；平台只标出，不会自动删除。", None,
                                [float(v[i]) for i in big[:10]]))


def _check_physics(df, guard, issues):
    if guard is None:
        return None
    try:
        rep = guard.evaluate(df)
    except Exception as e:  # noqa: BLE001
        issues.append(Issue("E-DOC-030", "must", "物理边界与关系", None, [],
                            f"物理守卫判定失败（{type(e).__name__}）。", "无法确认数据是否物理合理。",
                            "请检查物理约束配置后重试。", None))
        return None
    vl = rep.violations_long()
    if vl.empty:
        return rep
    for (cid, strength), grp in vl.groupby(["约束编号", "强度"], sort=False):
        rows = grp["行"].tolist()
        hard = strength == "硬"
        issues.append(Issue("E-DOC-031" if hard else "E-DOC-032", "must" if hard else "should",
                            "物理边界与关系", cid, rows,
                            f"{len(rows)} 行违反{'硬' if hard else '软'}约束 {cid}（{grp['名称'].iloc[0]}：{grp['约束表达'].iloc[0]}）。",
                            "硬约束违反的行物理上不可能，会被隔离留档，不进入训练。" if hard
                            else "软约束违反可能是录入问题，也可能是少见的真实工况。",
                            "请回查原始记录修正；修正前这些行隔离留档。" if hard else "请复核这些行。",
                            {"op": "quarantine", "rows": rows} if hard else None))
    return rep


def _check_keys(df, batch_key, require_batch, issues):
    if not batch_key:
        if require_batch:
            issues.append(Issue("E-DOC-040", "must", "层级", None, [],
                                "领域模板要求批次列，但数据中没有批次列。",
                                "没有批次就无法按独立批次做交叉验证，结果会虚高。",
                                "请补充 batch_id 列后重新导入。", None))
        return
    miss = df.index[df[batch_key].isna()].tolist()
    if miss:
        issues.append(Issue("E-DOC-041", "must", "层级", batch_key, miss,
                            f"有 {len(miss)} 行缺批次号（第 {', '.join(str(_excel_row(i)) for i in miss[:5])} 行）。",
                            "这些行不能参与按批次分组；若来自合并单元格，向下填充即可恢复。",
                            "请补填批次号；确认是合并单元格时可一键向下填充。",
                            {"op": "ffill", "column": batch_key, "rows": miss}))


def _check_categories(df, cat_cols, issues):
    for c in cat_cols:
        vals = df[c].dropna().astype(str)
        if vals.empty:
            continue
        norm = {}
        for v in vals.unique():
            k = unicodedata.normalize("NFKC", v).strip().casefold()
            k = _CAT_SYNONYM.get(k, k)
            norm.setdefault(k, []).append(v)
        multi = {k: vs for k, vs in norm.items() if len(vs) > 1}
        if multi:
            ex = "；".join(" / ".join(vs) for vs in list(multi.values())[:3])
            mapping = {v: vs[0] for vs in multi.values() for v in vs}
            issues.append(Issue("E-DOC-050", "should", "类别写法", c,
                                df.index[df[c].astype(str).isin(mapping)].tolist(),
                                f"列「{c}」中有写法不同但可能相同的类别：{ex}。",
                                "不同写法会被当成不同类别。",
                                "一键合并为同一写法（可在预览中逐项修改）。",
                                {"op": "map", "column": c, "mapping": mapping}))


def _check_duplicates(df, id_key, source_key, feature_cols, target_cols, issues):
    dup = df.duplicated(keep=False)
    if dup.any():
        rows = df.index[dup].tolist()
        pairs = df[dup].groupby(list(df.columns), dropna=False).apply(lambda g: list(g.index)).tolist() \
            if df.shape[1] <= 60 else [rows]
        desc = "；".join("第 " + " 与 ".join(str(_excel_row(i)) for i in p) + " 行" for p in pairs[:3])
        issues.append(Issue("E-DOC-060", "should", "重复录入", None, rows,
                            f"有完全相同的整行：{desc}。", "重复录入会让该样品权重加倍。",
                            "确认是重复录入后一键删除重复行（保留第一条）。",
                            {"op": "drop_duplicates"}))
    if id_key and id_key in df:
        d2 = df[id_key].duplicated(keep=False) & df[id_key].notna() & ~dup
        if d2.any():
            issues.append(Issue("E-DOC-061", "should", "重复录入", id_key, df.index[d2].tolist(),
                                f"「{id_key}」有 {int(d2.sum())} 行编号重复但内容不同。",
                                "编号重复会让追溯出错。", "请核对编号。", None))
    if source_key and source_key in df and feature_cols and target_cols:
        cols = [c for c in feature_cols + target_cols if c in df]
        k = df[cols].astype("string").fillna("<NA>").agg("\x1f".join, axis=1)
        same = k.duplicated(keep=False)
        cross = [g for _, g in df[same].groupby(k[same]) if g[source_key].nunique() > 1]
        if cross:
            rows = [i for g in cross for i in g.index]
            issues.append(Issue("E-DOC-062", "should", "重复录入", source_key, rows,
                                f"不同来源中出现 {len(cross)} 组输入和输出完全相同的记录。",
                                "可能是同一数据被两篇文献重复报道或被重复抄录。",
                                "请核对来源，确认后只保留一条。", None))


def _check_source_shift(df, source_key, feature_cols, target_cols, issues, z_thr):
    if not source_key or source_key not in df or df[source_key].nunique() < 2:
        return
    from sklearn.linear_model import RidgeCV
    num = [c for c in feature_cols if c in df and pd.api.types.is_numeric_dtype(df[c])]
    if not num:
        return
    for t in target_cols:
        if t not in df:
            continue
        y = pd.to_numeric(df[t], errors="coerce")
        m = y.notna() & df[num].notna().all(axis=1)
        if m.sum() < 10:
            continue
        X = df.loc[m, num].to_numpy(float)
        Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        src = df.loc[m, source_key].astype(str)
        # 留一来源：用其余来源的简单模型预测本来源，看残差是否整体偏移
        for s in src.unique():
            tr, te = (src != s).to_numpy(), (src == s).to_numpy()
            if tr.sum() < 5 or te.sum() < 3:
                continue
            mdl = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xs[tr], y[m].to_numpy()[tr])
            r_tr = y[m].to_numpy()[tr] - mdl.predict(Xs[tr])
            r = y[m].to_numpy()[te] - mdl.predict(Xs[te])
            sd = r_tr.std(ddof=1) or 1.0
            zz = r.mean() / (sd / np.sqrt(len(r)))
            if abs(zz) > z_thr and abs(r.mean()) > sd:
                issues.append(Issue("E-DOC-070", "info", "来源偏移", t,
                                    df.index[m][te].tolist(),
                                    f"来源「{s}」的「{t}」整体比其他来源{'偏高' if r.mean() > 0 else '偏低'}约 {abs(r.mean()):.4g}。",
                                    "可能是设备、测量方法或单位口径不同。",
                                    "请核对该来源的测量口径；必要时把口径差异作为一列特征或分组。", None))


# ---------------------------------------------------------------- 入口
def examine(df: pd.DataFrame, roles: dict, *, bounds: dict | None = None, guard=None,
            require_batch: bool = False, units: dict | None = None, policy=None,
            literature: bool = False) -> DoctorReport:
    issues: list[Issue] = []
    censored: dict = {}
    bounds = bounds or {}
    z_thr = float(policy.get_path("data.robust_z", 5.0)) if policy else 5.0
    shift_z = float(policy.get_path("data.source_shift_z", 3.0)) if policy else 3.0
    feat = [c for c, r in roles.items() if r == "feature"]
    tgt = [c for c, r in roles.items() if r == "target"]
    batch_key = next((c for c, r in roles.items() if r == "batch"), None)
    id_key = next((c for c, r in roles.items() if r == "experiment"), None)
    source_key = next((c for c, r in roles.items() if r == "source"), None)
    modelled = feat + tgt
    numeric_like = []
    for c in modelled:
        v = df[c].dropna()
        if len(v) and (pd.api.types.is_numeric_dtype(v) or
                       v.map(lambda x: parse_numeric_text(x)[1] != "text").mean() >= 0.5):
            numeric_like.append(c)
    cat_cols = [c for c in feat if c not in numeric_like]
    _check_structure(df, issues)
    _check_text_numbers(df, numeric_like, issues, censored)
    _check_keys(df, batch_key, require_batch, issues)
    sample_key = next((c for c, r in roles.items() if r == "sample"), None)
    _check_units(df, numeric_like, bounds, issues, z_thr, units or {}, sample_key,
                 batch_key=batch_key, cat_cols=cat_cols)
    _check_physics(df, guard, issues)
    _check_categories(df, cat_cols, issues)
    _check_duplicates(df, id_key, source_key, feat, tgt, issues)
    _check_source_shift(df, source_key, [c for c in feat if c in numeric_like], tgt, issues, shift_z)
    if literature:
        try:
            from ...literature import validate_literature_meta
            errors, warnings = validate_literature_meta(df)
            for msg in warnings:
                issues.append(Issue("W-DOC-080", "should", "文献元数据", None, [], str(msg),
                                    "请检查来源与提取方式。", "按原文逐一核实。"))
            for msg in errors:
                issues.append(Issue("E-DOC-080", "must", "文献元数据", None, [], str(msg),
                                    "缺少来源、提取方式或喷枪架构的文献行不能参与训练。",
                                    "请补全 source_id、extraction_method、torch_architecture。", None))
        except Exception as exc:
            issues.append(Issue("E-DOC-081","must","文献元数据",None,[],str(exc),
                                "未能完成元数据验证。","请核对列名和数据类型。"))
    return DoctorReport(issues=issues, n_rows=int(len(df)), n_cols=int(df.shape[1]), censored=censored)


def apply_fixes(df: pd.DataFrame, report: DoctorReport, accept: list | None = None):
    """应用一键修复，返回 (新 DataFrame, 变更清单)。accept=None 表示采用全部可修复项。"""
    out = df.copy()
    changes = []
    drop = set()
    quarantine = set()
    for i, issue in enumerate(report.issues):
        if issue.fix is None or (accept is not None and issue.code not in accept and i not in accept):
            continue
        f = issue.fix
        op = f["op"]
        if op == "drop_rows":
            drop.update(f["rows"])
            changes.append({"op": op, "rows": [int(r) for r in f["rows"]], "reason": issue.what})
        elif op == "quarantine":
            quarantine.update(f["rows"])
        elif op == "parse_numbers":
            c = f["column"]
            raw = out[c].copy()
            target_rows = set(f["rows"])
            if f"{c}__raw" not in out:
                out[f"{c}__raw"] = raw.astype("string")
            new_vals = list(out[c])
            std = list(out[f"{c}_std"]) if f"{c}_std" in out else [np.nan] * len(out)
            has_unparsed_other = False
            for pos_i, (idx_r, v) in enumerate(raw.items()):
                if idx_r in target_rows:
                    val, kind, extra = parse_numeric_text(v)
                    new_vals[pos_i] = val
                    if kind == "pm":
                        std[pos_i] = extra
                elif pd.notna(v):
                    num_v = pd.to_numeric(v, errors="coerce")
                    if pd.notna(num_v):
                        new_vals[pos_i] = float(num_v)
                    else:
                        # 保留同列未获授权处理的 must 级文本（E-DOC-011）或未勾选检出限（E-DOC-010），绝不静默抹成 NaN
                        has_unparsed_other = True
                        new_vals[pos_i] = v
            out[c] = pd.Series(new_vals, index=out.index) if has_unparsed_other else pd.to_numeric(
                pd.Series(new_vals, index=out.index), errors="coerce"
            )
            if np.isfinite(np.asarray(std, dtype=float)).any():
                out[f"{c}_std"] = std
            changes.append({"op": op, "column": c, "rows": [int(r) for r in f["rows"]]})
        elif op == "censor":
            c = f["column"]
            if f"{c}__raw" not in out:
                out[f"{c}__raw"] = out[c].astype("string")
            if f"{c}__censored" not in out:
                out[f"{c}__censored"] = False
            out.loc[f["rows"], f"{c}__censored"] = True
            # 若同列还含 ± 误差项，一并保留 _std 不被覆盖
            parsed_c, std_c = [], []
            for idx_r, v in out[c].items():
                if idx_r in f["rows"]:
                    parsed_c.append(np.nan)
                    std_c.append(np.nan)
                else:
                    val, kind, extra = parse_numeric_text(v)
                    parsed_c.append(val)
                    std_c.append(extra if kind == "pm" else np.nan)
            out[c] = pd.to_numeric(pd.Series(parsed_c, index=out.index), errors="coerce")
            if f"{c}_std" not in out and np.isfinite(np.asarray(std_c, dtype=float)).any():
                out[f"{c}_std"] = std_c
            changes.append({"op": op, "column": c, "rows": [int(r) for r in f["rows"]]})
        elif op == "ffill":
            c = f["column"]
            out[c] = out[c].ffill()
            changes.append({"op": op, "column": c, "rows": [int(r) for r in f["rows"]]})
        elif op == "map":
            c = f["column"]
            out[c] = out[c].map(lambda v: f["mapping"].get(str(v), v) if pd.notna(v) else v)
            changes.append({"op": op, "column": c, "mapping": f["mapping"]})
        elif op == "drop_duplicates":
            before = len(out)
            out = out.drop_duplicates(keep="first")
            changes.append({"op": op, "removed": int(before - len(out))})
    if drop:
        out = out.drop(index=[r for r in drop if r in out.index])
    q = out.loc[[r for r in quarantine if r in out.index]].copy()
    if len(q):
        out = out.drop(index=q.index)
        changes.append({"op": "quarantine", "rows": [int(r) for r in q.index]})
    return out, changes, q


def merge_datasets(frames: dict, contexts: dict, context_column: str | None = None) -> pd.DataFrame:
    """合并数据集（规范第 3.8 节）：口径完全一致才允许直接合并；否则必须把差异变成一列。

    frames：{名称: DataFrame}；contexts：{名称: {torch, powder, data_origin, ...}}。
    """
    keys = list(frames)
    ctx = [tuple(sorted((contexts.get(k) or {}).items())) for k in keys]
    origins = {(contexts.get(k) or {}).get("data_origin") for k in keys}
    if ({"cfd", "experimental"} <= origins) or ({"model"} & origins):
        raise ValueError("E-DATA-030：仿真数据与实验数据绝不静默合并（model 来源的行永不进入训练）。"
                         "这意味着两类数据需要分别建项目；多保真度结合属于 V3.2。")
    if len(set(ctx)) > 1 and not context_column:
        raise ValueError("E-DATA-031：这些数据集的口径不同（如喷枪、粉末或仪器不同），"
                         "直接合并会混淆差异。请指定一列口径名称，平台会把差异写成该列作为特征或分组。")
    parts = []
    for k in keys:
        f = frames[k].copy()
        if context_column:
            f[context_column] = k
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def compare_double_entry(a: pd.DataFrame, b: pd.DataFrame, key: str | None = None) -> pd.DataFrame:
    """双人录入核对：逐单元格比对，列出不一致处。"""
    if key and key in a and key in b:
        a, b = a.set_index(key), b.set_index(key)
    a, b = a.align(b, join="outer")
    recs = []
    for c in a.columns:
        for i in a.index:
            x, y = a.at[i, c], b.at[i, c]
            if (pd.isna(x) and pd.isna(y)):
                continue
            xn, yn = parse_numeric_text(x)[0], parse_numeric_text(y)[0]
            same = (np.isfinite(xn) and np.isfinite(yn) and abs(xn - yn) < 1e-9) or str(x) == str(y)
            if not same:
                recs.append({"行": i, "列": c, "录入一": x, "录入二": y})
    return pd.DataFrame(recs, columns=["行", "列", "录入一", "录入二"])
