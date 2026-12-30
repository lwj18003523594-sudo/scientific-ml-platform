# -*- coding: utf-8 -*-
"""单位与量纲（规范第 3.2、3.5 节）。

- 单位来源：schema 字段的 unit；通用表头解析（复用 ``paper_labels.unit_from_header``，
  另识别 V2.1 列名后缀如 ``_C``、``_mm``、``_m_s``）。
- 换算只用显式白名单（复用 ``literature.UNIT_CONVERSIONS``），白名单外一律拒绝。
- 量纲：SI 七维向量 [L, M, T, I, Θ, N, J]；派生特征表达式按 AST 推算量纲：
  加减两侧量纲必须相同，log / exp / sqrt 以外函数的参数必须无量纲（sqrt 量纲减半）。
- 文本型数字解析（复用 ``image_import.parse_number``）并识别删失值「<0.1」「>1000」。
"""
from __future__ import annotations

import ast
import re
import unicodedata

import numpy as np
import pandas as pd

from ...literature import UNIT_CONVERSIONS
from ...paper_labels import unit_from_header
from ...physics_guard.expr import Expr, ExprError

# ---------------------------------------------------------------- 量纲
DIMLESS = (0, 0, 0, 0, 0, 0, 0)
UNIT_DIMS = {
    "-": DIMLESS, "": DIMLESS, "%": DIMLESS, "fraction": DIMLESS, "ratio": DIMLESS,
    "deg": DIMLESS, "°": DIMLESS, "rad": DIMLESS,
    "m": (1, 0, 0, 0, 0, 0, 0), "mm": (1, 0, 0, 0, 0, 0, 0), "um": (1, 0, 0, 0, 0, 0, 0),
    "μm": (1, 0, 0, 0, 0, 0, 0), "cm": (1, 0, 0, 0, 0, 0, 0),
    "kg": (0, 1, 0, 0, 0, 0, 0), "g": (0, 1, 0, 0, 0, 0, 0), "mg": (0, 1, 0, 0, 0, 0, 0),
    "s": (0, 0, 1, 0, 0, 0, 0), "min": (0, 0, 1, 0, 0, 0, 0),
    "A": (0, 0, 0, 1, 0, 0, 0), "K": (0, 0, 0, 0, 1, 0, 0), "°C": (0, 0, 0, 0, 1, 0, 0),
    "C": (0, 0, 0, 0, 1, 0, 0),
    "V": (2, 1, -3, -1, 0, 0, 0), "W": (2, 1, -3, 0, 0, 0, 0), "kW": (2, 1, -3, 0, 0, 0, 0), "MW": (2, 1, -3, 0, 0, 0, 0),
    "W/m2": (0, 1, -3, 0, 0, 0, 0), "W/m²": (0, 1, -3, 0, 0, 0, 0), "W/m^2": (0, 1, -3, 0, 0, 0, 0),
    "MW/m2": (0, 1, -3, 0, 0, 0, 0), "MW/m²": (0, 1, -3, 0, 0, 0, 0), "MW/m^2": (0, 1, -3, 0, 0, 0, 0),
    "Pa": (-1, 1, -2, 0, 0, 0, 0), "kPa": (-1, 1, -2, 0, 0, 0, 0), "MPa": (-1, 1, -2, 0, 0, 0, 0), "bar": (-1, 1, -2, 0, 0, 0, 0),
    "mm2": (2, 0, 0, 0, 0, 0, 0), "m2": (2, 0, 0, 0, 0, 0, 0),
    "kg/s": (0, 1, -1, 0, 0, 0, 0), "kg_s": (0, 1, -1, 0, 0, 0, 0),
    "m/s": (1, 0, -1, 0, 0, 0, 0), "m_s": (1, 0, -1, 0, 0, 0, 0), "mm/s": (1, 0, -1, 0, 0, 0, 0),
    "mm_s": (1, 0, -1, 0, 0, 0, 0),
    "slpm": (3, 0, -1, 0, 0, 0, 0), "L/min": (3, 0, -1, 0, 0, 0, 0),
    "g/min": (0, 1, -1, 0, 0, 0, 0), "g_min": (0, 1, -1, 0, 0, 0, 0),
    "kg/m3": (-3, 1, 0, 0, 0, 0, 0), "kg_m3": (-3, 1, 0, 0, 0, 0, 0),
    "Pa·s": (-1, 1, -1, 0, 0, 0, 0), "Pa_s": (-1, 1, -1, 0, 0, 0, 0),
    "J/kg": (2, 0, -2, 0, 0, 0, 0), "J_kg": (2, 0, -2, 0, 0, 0, 0),
    "MJ/kg": (2, 0, -2, 0, 0, 0, 0), "MJ_kg": (2, 0, -2, 0, 0, 0, 0),
    "J/kgK": (2, 0, -2, 0, -1, 0, 0), "J_kgK": (2, 0, -2, 0, -1, 0, 0),
    "HV": (-1, 1, -2, 0, 0, 0, 0),
}
_SUFFIX_UNITS = [  # V2.1/V4.2 列名后缀 → 单位（按长度优先匹配）
    ("_uA_cm2", "uA/cm2"), ("_mw_m2", "MW/m2"), ("_MW_m2", "MW/m2"), ("_W_m2", "W/m2"),
    ("_mg_m", "mg/m"), ("_mm_mm2", "mm/mm2"), ("_MJ_kg", "MJ/kg"), ("_kg_s", "kg/s"),
    ("_m_s", "m/s"), ("_mm_s", "mm/s"), ("_g_min", "g/min"), ("_slpm", "slpm"), ("_pct", "%"), ("_deg", "deg"),
    ("_kPa", "kPa"), ("_kpa", "kPa"), ("_MPa", "MPa"), ("_mpa", "MPa"), ("_mm2", "mm2"), ("_mm", "mm"), ("_um", "um"), ("_mg", "mg"), ("_HV", "HV"),
    ("_kW", "kW"), ("_W", "W"), ("_V", "V"), ("_A", "A"), ("_K", "K"), ("_k", "K"), ("_C", "°C"),
]
TEMP_FAMILY = {"K": "temperature", "°C": "temperature", "C": "temperature"}


def unit_of(column: str, schema_unit: str | None = None) -> str | None:
    """列的单位：schema 优先；其次表头括号；再次 V2.1 后缀；未知返回 None。"""
    if schema_unit:
        return schema_unit
    u = unit_from_header(column)
    if u:
        return u
    s = str(column)
    m = re.search(r"[_\s]([A-Za-zμ°%/]+)$", s)
    for suf, unit in _SUFFIX_UNITS:
        if s.endswith(suf):
            return unit
    if m and m.group(1) in UNIT_DIMS:
        return m.group(1)
    return None


def dims_of_unit(unit: str | None):
    if unit is None:
        return None
    return UNIT_DIMS.get(unit.strip())


def parse_dims(spec) -> tuple:
    if spec in (None, "dimensionless", "-", ""):
        return DIMLESS
    if isinstance(spec, (list, tuple)) and len(spec) == 7:
        return tuple(int(x) for x in spec)
    if isinstance(spec, str) and spec in UNIT_DIMS:
        return UNIT_DIMS[spec]
    raise ValueError(f"无法识别的量纲声明：{spec!r}")


class DimensionError(ValueError):
    pass


def infer_dims(expr_text: str, var_dims: dict, constants: dict | None = None) -> tuple:
    """按 AST 推算表达式量纲；量纲不符抛 DimensionError，非法语法抛 ExprError（不执行）。"""
    e = Expr(expr_text, constants or {})            # 白名单校验（禁止属性访问、导入等）
    consts = set((constants or {}).keys())

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            return None                       # 纯数字：量纲自由（与任意量纲相容）
        if isinstance(node, ast.Name):
            if node.id in consts:
                return var_dims.get(node.id, None)
            if node.id not in var_dims or var_dims[node.id] is None:
                raise DimensionError(f"变量 {node.id} 没有量纲信息（单位不明）")
            return tuple(var_dims[node.id])
        if isinstance(node, ast.UnaryOp):
            return walk(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if a is not None and b is not None and a != b:
                    raise DimensionError(f"加减两侧量纲不同：{ast.unparse(node)}（{a} 对 {b}）")
                return a if a is not None else b
            if isinstance(node.op, ast.Mult):
                if a is None or b is None:
                    return a if b is None else b
                return tuple(x + y for x, y in zip(a, b))
            if isinstance(node.op, ast.Div):
                if a is None and b is None:
                    return None
                a = a or DIMLESS
                b = b or DIMLESS
                return tuple(x - y for x, y in zip(a, b))
            if isinstance(node.op, ast.Pow):
                exp_val = None
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    exp_val = float(node.right.value)
                elif (isinstance(node.right, ast.UnaryOp)
                      and isinstance(node.right.op, (ast.USub, ast.UAdd))
                      and isinstance(node.right.operand, ast.Constant)
                      and isinstance(node.right.operand.value, (int, float))):
                    exp_val = float(node.right.operand.value) * (-1.0 if isinstance(node.right.op, ast.USub) else 1.0)
                if exp_val is None:
                    if a not in (None, DIMLESS):
                        raise DimensionError("有量纲量的指数必须是常数")
                    if b not in (None, DIMLESS):
                        raise DimensionError("指数必须无量纲")
                    return a
                if a is None:
                    return None
                out = tuple(x * exp_val for x in a)
                if any(abs(v - round(v)) > 1e-9 for v in out):
                    raise DimensionError("乘方后量纲不是整数")
                return tuple(int(round(v)) for v in out)
        if isinstance(node, ast.Call):
            fn = node.func.id
            args = [walk(a) for a in node.args]
            if fn in ("log", "log10", "exp"):
                if any(a not in (None, DIMLESS) for a in args):
                    raise DimensionError(f"{fn}() 的参数必须无量纲：{ast.unparse(node)}")
                return DIMLESS
            if fn == "sqrt":
                a = args[0]
                if a is None:
                    return None
                if any(v % 2 for v in a):
                    raise DimensionError("sqrt() 的参数量纲不是平方")
                return tuple(v // 2 for v in a)
            if fn in ("min", "max"):
                ref = [a for a in args if a is not None]
                if ref and any(a != ref[0] for a in ref):
                    raise DimensionError(f"{fn}() 各参数量纲不同")
                return ref[0] if ref else None
            if fn == "abs":
                return args[0]
        raise DimensionError(f"无法推算量纲：{ast.unparse(node)}")

    out = walk(e.tree)
    return DIMLESS if out is None else out


# ---------------------------------------------------------------- 换算（显式白名单）
_UNIT_FAMILY = {"K": "temperature", "°C": "temperature", "kW": "power", "W": "power",
                "m": "length", "mm": "length", "%": "fraction", "fraction": "fraction"}
EXTRA_CONVERSIONS: dict = {}     # 领域配置可增补（键同 literature.UNIT_CONVERSIONS）


def convert(values, from_unit: str, to_unit: str):
    """只换算白名单中的单位对；否则抛 ValueError（拒绝并提示）。"""
    if from_unit == to_unit:
        return values
    fam = _UNIT_FAMILY.get(from_unit)
    table = {**UNIT_CONVERSIONS, **EXTRA_CONVERSIONS}
    conv = table.get((fam, from_unit))
    if conv is None or conv[0] != to_unit:
        # 反向（°C → K、W → kW、mm → m、小数 → %）也只在白名单对上成立
        rev = table.get((fam, to_unit))
        if rev is not None and rev[0] == from_unit and rev[1] is not None:
            inverse = {("temperature", "K"): lambda v: v + 273.15, ("power", "kW"): lambda v: v / 1000.0,
                       ("length", "m"): lambda v: v / 1000.0, ("fraction", "%"): lambda v: v * 100.0}
            fn = inverse.get((fam, to_unit))
            if fn is not None:
                return fn(np.asarray(values, dtype=float))
        raise ValueError(f"E-UNIT-001：{from_unit} → {to_unit} 不在显式换算白名单内，拒绝自动换算。"
                         "这意味着该列不会被改动；请确认原始单位后手工换算，或在领域配置中增补换算规则。")
    if conv[1] is None:
        return values
    return conv[1](np.asarray(values, dtype=float))


# ---------------------------------------------------------------- 文本型数字
_FULLWIDTH = str.maketrans("０１２３４５６７８９．，－＋＜＞～", "0123456789.,-+<>~")
_APPROX = re.compile(r"^(约|大约|approx\.?|about|~|≈|ca\.?)\s*", re.I)
_PM = re.compile(r"^([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
_CENSOR = re.compile(r"^(<=?|>=?|＜|＞|≤|≥)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
_NA = {"na", "n/a", "nan", "null", "none", "<na>", "-", "--", "—", "/", "缺失", "无", "未测", ""}


def parse_numeric_text(x):
    """返回 (value, kind, extra)：kind ∈ number / approx / pm / censored_low / censored_high / na / text。

    extra：pm → 标准差；censored → 检出限。绝不把删失值静默当作数值。
    """
    if x is None:
        return (np.nan, "na", None)
    try:
        if pd.isna(x):
            return (np.nan, "na", None)
    except (TypeError, ValueError):
        pass
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)):
        return (float(x), "number", None)
    s = unicodedata.normalize("NFKC", str(x)).translate(_FULLWIDTH).strip()
    if s.lower() in _NA:
        return (np.nan, "na", None)
    kind = "number"
    m = _APPROX.match(s)
    if m:
        s, kind = s[m.end():].strip(), "approx"
    m = _CENSOR.match(s)
    if m:
        op = m.group(1)
        return (np.nan, "censored_low" if op in ("<", "<=", "＜", "≤") else "censored_high",
                float(m.group(2)))
    m = _PM.match(s)
    if m:
        return (float(m.group(1)), "pm", float(m.group(2)))
    s2 = s.replace(",", "") if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", s) else s
    try:
        return (float(s2), kind if kind == "approx" else ("thousands" if s2 != s else "number"), None)
    except ValueError:
        return (np.nan, "text", None)
