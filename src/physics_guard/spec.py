# -*- coding: utf-8 -*-
"""物理约束的数据结构与逐行判定。

四类约束（kind）：
  bound     变量上下界          例：0 <= porosity_pct <= 100
  relation  不等式关系          例：particle_temperature_C + KELVIN <= jet_temperature_K
  identity  恒等式（带容差）     例：electrical_power_W == arc_voltage_V * total_current_A
  monotonic 单调方向（规律层）   例：anode1_current_A ↑ → jet_temperature_K ↑
前三类是「逐行可判」的约束，由 Constraint.evaluate() 给出逐行状态；
monotonic 是「模型/数据整体规律」，由 engine.audit_monotonic() 做敏感性检验。

每条约束都带：severity（hard 硬约束 / soft 软约束）、evidence_level（first_principles
第一性原理 / engineering_rule 工程经验 / empirical_hypothesis 经验假设）、basis（物理依据
文字）、applies_to（适用证据来源）、on_prediction（模型预测越界时的处置）。
平台铁律：basis 只写物理原理表述，不编造文献引用；工程阈值必须标注为可调。
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .expr import Expr, MissingVariable

PASS, VIOLATE, UNTESTABLE = 1, 0, -1
STATUS_ZH = {PASS: "满足", VIOLATE: "违反", UNTESTABLE: "不可检验"}

KINDS = ("bound", "relation", "identity", "monotonic")
SEVERITIES = ("hard", "soft")
EVIDENCE_LEVELS = ("first_principles", "engineering_rule", "empirical_hypothesis")
EVIDENCE_ZH = {"first_principles": "第一性原理", "engineering_rule": "工程经验（可调）",
               "empirical_hypothesis": "经验假设（待数据检验）"}
SOURCES = ("experimental", "literature", "cfd", "model")
ON_PREDICTION = ("project", "reject", "flag")
LAYERS = ("input", "state", "melting", "defect", "performance", "cross")


@dataclass
class Constraint:
    id: str
    kind: str
    name: str = ""
    severity: str = "hard"
    layer: str = "cross"
    evidence_level: str = "first_principles"
    basis: str = ""
    applies_to: tuple = SOURCES
    modes: tuple = ("*",)
    when: Optional[str] = None
    # bound
    var: Optional[str] = None
    min: Optional[float] = None
    max: Optional[float] = None
    # relation / identity
    expr: Optional[str] = None
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    # 预测处置
    on_prediction: str = "flag"
    max_projection_sigma: float = 0.25
    # monotonic
    x: Optional[str] = None
    y: Optional[str] = None
    dir: Optional[int] = None
    features: tuple = ()
    enforce_in_training: bool = False
    max_violation_rate: float = 0.10
    constants: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------ 编译
    def compile(self):
        """解析公式，返回该约束涉及的变量集合（配置错误时抛 ExprError）。"""
        self._when = Expr(self.when, self.constants) if self.when else None
        if self.kind == "bound":
            self._vars = {self.var}
        elif self.kind in ("relation", "identity"):
            e = Expr(self.expr, self.constants)
            self._lhs, self._op, self._rhs = e.split_comparison()
            if self.kind == "identity" and self._op != "==":
                from .expr import ExprError
                raise ExprError(f"identity 约束必须使用 ==：{self.expr!r}")
            self._vars = e.variables
        else:
            self._vars = {self.x, self.y}
        if self._when is not None:
            self._vars = set(self._vars) | self._when.variables
        return set(self._vars)

    @property
    def variables(self):
        return set(getattr(self, "_vars", set()))

    def applies(self, mode_id):
        return "*" in self.modes or mode_id in self.modes

    def describe(self):
        if self.kind == "bound":
            lo = "-∞" if self.min is None else f"{self.min:g}"
            hi = "+∞" if self.max is None else f"{self.max:g}"
            core = f"{lo} ≤ {self.var} ≤ {hi}"
        elif self.kind in ("relation", "identity"):
            tol = []
            if self.abs_tol:
                tol.append(f"±{self.abs_tol:g}")
            if self.rel_tol:
                tol.append(f"±{self.rel_tol * 100:g}%")
            core = self.expr + (f"（容差 {' / '.join(tol)}）" if tol else "")
        else:
            core = f"{self.x} ↑ → {self.y} {'↑' if self.dir > 0 else '↓'}"
        return core + (f"  [当 {self.when}]" if self.when else "")

    # ------------------------------------------------------------ 逐行判定
    def evaluate(self, df):
        """返回 dict(status, margin, value)：

        status: int 数组（1 满足 / 0 违反 / -1 不可检验）
        margin: 违反量（>0 表示越界多少，满足时为 0；不可检验为 NaN），单位同约束变量
        value : bound 约束时为该变量原值（供投影），其余为 None
        """
        n = len(df)
        status = np.full(n, UNTESTABLE, dtype=int)
        margin = np.full(n, np.nan)
        value = None
        if self.kind == "monotonic" or n == 0:
            return {"status": status, "margin": margin, "value": value}
        try:
            active = np.ones(n, dtype=bool)
            if self._when is not None:
                w_ok = self._when.valid_mask(df)
                w = np.asarray(self._when.evaluate(df), dtype=bool)
                active = w_ok & w
            if self.kind == "bound":
                if self.var not in df.columns:
                    raise MissingVariable([self.var])
                v = pd.to_numeric(df[self.var], errors="coerce").to_numpy(float)
                value = v
                ok = np.isfinite(v) & active
                over = np.zeros(n)
                with np.errstate(invalid="ignore"):
                    if self.min is not None:
                        over = np.maximum(over, np.where(ok, self.min - v, 0.0))
                    if self.max is not None:
                        over = np.maximum(over, np.where(ok, v - self.max, 0.0))
                tol = self.abs_tol
                status[ok] = np.where(over[ok] > tol, VIOLATE, PASS)
                margin[ok] = np.where(over[ok] > tol, over[ok], 0.0)
            else:
                ok = self._lhs.valid_mask(df) & self._rhs.valid_mask(df) & active
                a = np.asarray(self._lhs.evaluate(df), dtype=float)
                b = np.asarray(self._rhs.evaluate(df), dtype=float)
                tol = self.abs_tol + self.rel_tol * np.maximum(np.abs(a), np.abs(b))
                with np.errstate(invalid="ignore"):
                    if self._op in ("<", "<="):
                        over = a - b
                    elif self._op in (">", ">="):
                        over = b - a
                    else:  # == / identity
                        over = np.abs(a - b)
                ok &= np.isfinite(over)
                strict = self._op in ("<", ">")
                viol = (over > tol) | ((over >= tol) & strict & (tol == 0))
                status[ok] = np.where(viol[ok], VIOLATE, PASS)
                margin[ok] = np.where(viol[ok], np.maximum(over[ok] - tol[ok], 0.0), 0.0)
        except MissingVariable:
            pass
        return {"status": status, "margin": margin, "value": value}


def _as_tuple(v, default):
    if v is None:
        return default
    if isinstance(v, str):
        return (v,)
    return tuple(v)


def constraint_from_dict(d, constants, defaults=None):
    """YAML 条目 → Constraint（字段缺省时取 defaults）。"""
    d = {**(defaults or {}), **d}
    dir_raw = d.get("dir")
    dir_map = {"正": 1, "负": -1, "+": 1, "-": -1, "positive": 1, "negative": -1, 1: 1, -1: -1}
    return Constraint(
        id=str(d["id"]), kind=str(d.get("kind", "bound")), name=str(d.get("name", "")),
        severity=str(d.get("severity", "hard")), layer=str(d.get("layer", "cross")),
        evidence_level=str(d.get("evidence_level", "first_principles")),
        basis=str(d.get("basis", "")),
        applies_to=_as_tuple(d.get("applies_to"), SOURCES),
        modes=_as_tuple(d.get("modes"), ("*",)),
        when=d.get("when"), var=d.get("var"),
        min=None if d.get("min") is None else float(d["min"]),
        max=None if d.get("max") is None else float(d["max"]),
        expr=d.get("expr"), abs_tol=float(d.get("abs_tol", 0.0) or 0.0),
        rel_tol=float(d.get("rel_tol", 0.0) or 0.0),
        on_prediction=str(d.get("on_prediction", "flag")),
        max_projection_sigma=float(d.get("max_projection_sigma", 0.25)),
        x=d.get("x"), y=d.get("y"),
        dir=dir_map.get(str(dir_raw).strip().lower() if isinstance(dir_raw, str) else dir_raw),
        features=_as_tuple(d.get("features"), ()),
        enforce_in_training=bool(d.get("enforce_in_training", False)),
        max_violation_rate=float(d.get("max_violation_rate", 0.10)),
        constants=dict(constants),
    )
