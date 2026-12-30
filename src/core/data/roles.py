# -*- coding: utf-8 -*-
"""S2 列角色识别（规范第 3.2 节）。列名沿用 V2.1。

角色：feature / target / batch / sample / replicate / experiment / source / origin /
sigma / covariate / order / id / ignore。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .units import parse_numeric_text

_BATCH = re.compile(r"^(batch(_?id)?|lot(_?id)?|run_?id|heat|炉次|批次(号|编号)?|group(_?id)?|分组)$", re.I)
_SOURCE = re.compile(r"^(source(_?id)?|doi|paper(_?id)?|reference|ref|文献|来源|文献来源)$", re.I)
_SAMPLE = re.compile(r"^(sample(_?id)?|specimen(_?id)?|样品(号|编号)?|试样(号|编号)?)$", re.I)
_REPL = re.compile(r"^(replicate(_?id)?|rep(eat)?(_?id)?|重复(号|编号|次数)?|测点)$", re.I)
_EXP = re.compile(r"^(experiment(_?id)?|exp(_?id)?|run|no\.?|序号|编号|实验(号|编号)|id)$", re.I)
_ORIGIN = re.compile(r"^(data_origin|origin|数据来源类型)$", re.I)
_ORDER = re.compile(r"(date|time|日期|时间|order|顺序)", re.I)
_TARGET_HINT = re.compile(
    r"(particle_temperature|particle_velocity|particle_diameter|particle_size|particle_flow|"
    r"melting_fraction|melting_index|spread_factor|overheating_risk|splash_fragmentation|"
    r"porosity|hardness|strength|wear|corrosion|coating_thickness|splat_thickness|"
    r"(?<!substrate_)roughness|thermal_conductivity_coating|unmelted|oxide_(content|pct|fraction)|"
    r"cavitation|deposition|efficiency|crack|connectivity|damage|target|^y$|^y_\d+$|output|response|"
    r"粒子温度|粒子速度|粒子直径|粒径|颗粒流量|熔融|铺展|孔隙率|硬度|强度|磨损|腐蚀|涂层厚度|粗糙度|涂层导热|"
    r"空蚀|沉积|效率|未熔|氧化物|结果|输出|响应|目标|性能)", re.I)

META_ROLES = ("batch", "sample", "replicate", "experiment", "source", "origin", "sigma",
              "covariate", "order", "id", "ignore")


def _numeric_share(s: pd.Series) -> float:
    v = s.dropna()
    if not len(v):
        return 0.0
    if pd.api.types.is_numeric_dtype(v):
        return 1.0
    parsed = v.map(lambda x: parse_numeric_text(x)[0])
    return float(pd.notna(parsed).mean())


def infer_roles(df: pd.DataFrame, domain: dict | None = None) -> dict:
    """返回 {列名: 角色}。domain 可给出 schema 角色（喷涂模板）与 covariates。"""
    roles: dict[str, str] = {}
    domain = domain or {}
    schema_roles = domain.get("column_roles") or {}
    covariates = set(domain.get("covariates") or [])
    sigma_suffix = domain.get("sigma_suffix", "_std")
    cols = [str(c) for c in df.columns]
    for c in cols:
        lc = c.strip()
        if c in schema_roles:
            roles[c] = schema_roles[c]
        elif c in covariates:
            roles[c] = "covariate"
        elif _BATCH.match(lc):
            roles[c] = "batch"
        elif _SOURCE.match(lc):
            roles[c] = "source"
        elif _SAMPLE.match(lc):
            roles[c] = "sample"
        elif _REPL.match(lc):
            roles[c] = "replicate"
        elif _ORIGIN.match(lc):
            roles[c] = "origin"
        elif _EXP.match(lc):
            roles[c] = "experiment"
        elif lc.endswith(sigma_suffix) and lc[: -len(sigma_suffix)] in cols:
            roles[c] = "sigma"
        elif lc.endswith("__sd") or lc.endswith("__n"):
            roles[c] = "ignore"
        elif _ORDER.search(lc) and not pd.api.types.is_numeric_dtype(df[c]):
            roles[c] = "order"
        else:
            s = df[c]
            nun = s.nunique(dropna=True)
            if _numeric_share(s) < 0.5:
                # 文本：唯一值几乎每行不同 → id；否则类别特征
                roles[c] = "id" if nun >= 0.9 * max(len(s.dropna()), 1) and nun > 20 else "feature"
            elif nun <= 1:
                roles[c] = "ignore"
            else:
                roles[c] = "feature"
    # 目标：schema 已给出则沿用；否则按名字线索把数值列提为目标
    if not any(r == "target" for r in roles.values()):
        for c in cols:
            if roles[c] == "feature" and _TARGET_HINT.search(c) and _numeric_share(df[c]) >= 0.5:
                roles[c] = "target"
    if not any(r == "target" for r in roles.values()):
        nums = [c for c in cols if roles[c] == "feature" and _numeric_share(df[c]) >= 0.5]
        if nums:
            roles[nums[-1]] = "target"      # 最后一列数值列（常见表格习惯），标为待确认
    return roles


def role_lists(roles: dict) -> dict:
    out = {r: [] for r in ("feature", "target", *META_ROLES)}
    for c, r in roles.items():
        out.setdefault(r, []).append(c)
    return out


def key_of(roles: dict, role: str):
    cols = [c for c, r in roles.items() if r == role]
    return cols[0] if cols else None


def ambiguous_target(df: pd.DataFrame, roles: dict) -> bool:
    """目标列是否确有歧义（L2 全自动模式下唯一允许问的问题）。"""
    return sum(1 for r in roles.values() if r == "target") == 0


def is_classification(y: pd.Series) -> bool:
    """与 V2.1 ``general_ml.infer_task`` 完全相同：非数值（数值占比 < 95%）或只有两个取值 → 分类。"""
    v = y.dropna()
    if len(v) == 0:
        return False
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().mean() < 0.95:
        return True
    return num.dropna().nunique() <= 2
