# -*- coding: utf-8 -*-
"""安全表达式求值器（物理约束的「公式语言」）。

约束配置里的公式（如 ``particle_temperature_C + KELVIN <= jet_temperature_K``）
在这里被解析为 AST 并**白名单**求值：只允许四则运算、乘方、比较、布尔与/或、
少量数学函数和配置中声明的常量；禁止属性访问、下标、lambda、导入等任何可执行
代码，因此 YAML 中的公式不可能变成代码注入入口（不使用 eval）。

求值对象是 DataFrame：变量名 = 列名，逐行向量化计算；缺列 → MissingVariable，
由上层判为「不可检验」而不是「违反」；单元格缺失（NaN）同理逐行判为不可检验。
"""
import ast

import numpy as np
import pandas as pd

_FUNCS = {
    "abs": np.abs, "sqrt": np.sqrt, "log": np.log, "log10": np.log10, "exp": np.exp,
    "min": np.minimum, "max": np.maximum,
}
_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


class ExprError(ValueError):
    """公式语法 / 白名单校验错误（配置错误，应在加载时暴露）。"""


class MissingVariable(KeyError):
    """数据中缺少公式所需列（→ 不可检验，而非违反）。"""


def _check_node(node, constants):
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.USub, ast.UAdd, ast.Name,
               ast.Load, ast.Constant, ast.Call, ast.Compare, ast.BoolOp, ast.And, ast.Or,
               *tuple(_BINOPS), *tuple(_CMP))
    for n in ast.walk(node):
        if not isinstance(n, allowed):
            raise ExprError(f"不允许的语法元素：{type(n).__name__}")
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in _FUNCS or n.keywords:
                raise ExprError(f"不允许的函数调用（仅限 {sorted(_FUNCS)}）")
        if isinstance(n, ast.Constant) and not isinstance(n.value, (int, float, str)):
            raise ExprError(f"不允许的常量类型：{type(n.value).__name__}")


def _names(node, constants):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id not in _FUNCS and n.id not in constants:
            out.add(n.id)
    return out


class Expr:
    """已解析、已白名单校验的公式。"""

    def __init__(self, text, constants=None):
        self.text = str(text).strip()
        self.constants = dict(constants or {})
        try:
            self.tree = ast.parse(self.text, mode="eval")
        except SyntaxError as e:
            raise ExprError(f"公式语法错误：{self.text!r}（{e.msg}）") from None
        _check_node(self.tree, self.constants)
        self.variables = _names(self.tree, self.constants)

    # ---------------------------------------------------------------
    def is_comparison(self):
        b = self.tree.body
        return isinstance(b, ast.Compare) and len(b.ops) == 1

    def split_comparison(self):
        """'lhs OP rhs' → (Expr(lhs), op, Expr(rhs))；非单一比较抛 ExprError。"""
        if not self.is_comparison():
            raise ExprError(f"关系约束必须是单一比较式：{self.text!r}")
        b = self.tree.body
        op = _CMP[type(b.ops[0])]
        lhs = Expr(ast.unparse(b.left), self.constants)
        rhs = Expr(ast.unparse(b.comparators[0]), self.constants)
        return lhs, op, rhs

    def evaluate(self, df):
        """逐行求值 → numpy 数组（数值或布尔；布尔结果中 NaN 行由 valid_mask 区分）。"""
        missing = [v for v in self.variables if v not in df.columns]
        if missing:
            raise MissingVariable(missing)
        n = len(df)
        return self._ev(self.tree.body, df, n)

    def valid_mask(self, df):
        """参与公式的数值列在该行全部非缺失 → True。"""
        missing = [v for v in self.variables if v not in df.columns]
        if missing:
            raise MissingVariable(missing)
        m = np.ones(len(df), dtype=bool)
        for v in self.variables:
            col = df[v]
            num = pd.to_numeric(col, errors="coerce")
            # 字符型列（分类变量）按非空判定
            if num.notna().sum() == 0 and col.notna().any():
                m &= col.notna().to_numpy()
            else:
                m &= num.notna().to_numpy()
        return m

    # ---------------------------------------------------------------
    def _ev(self, node, df, n):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.constants:
                return float(self.constants[node.id])
            col = df[node.id]
            num = pd.to_numeric(col, errors="coerce")
            if num.notna().sum() == 0 and col.notna().any():
                return col.astype(object).to_numpy()          # 分类列
            return num.to_numpy(dtype=float)
        if isinstance(node, ast.UnaryOp):
            v = self._ev(node.operand, df, n)
            return -np.asarray(v, dtype=float) if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a = np.asarray(self._ev(node.left, df, n), dtype=float)
            b = np.asarray(self._ev(node.right, df, n), dtype=float)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.Call):
            args = [np.asarray(self._ev(a, df, n), dtype=float) for a in node.args]
            with np.errstate(divide="ignore", invalid="ignore"):
                return _FUNCS[node.func.id](*args)
        if isinstance(node, ast.BoolOp):
            vals = [np.asarray(self._ev(v, df, n), dtype=bool) for v in node.values]
            out = vals[0]
            for v in vals[1:]:
                out = (out & v) if isinstance(node.op, ast.And) else (out | v)
            return out
        if isinstance(node, ast.Compare):
            left = self._ev(node.left, df, n)
            out = np.ones(n, dtype=bool)
            for op, comp in zip(node.ops, node.comparators):
                right = self._ev(comp, df, n)
                out &= _compare(left, _CMP[type(op)], right)
                left = right
            return out
        raise ExprError(f"无法求值的节点：{type(node).__name__}")


def _compare(a, op, b):
    if isinstance(a, str) or isinstance(b, str) or \
            (isinstance(a, np.ndarray) and a.dtype == object) or \
            (isinstance(b, np.ndarray) and b.dtype == object):
        a = np.asarray(a, dtype=object).astype(str) if not isinstance(a, str) else a
        b = np.asarray(b, dtype=object).astype(str) if not isinstance(b, str) else b
        if op == "==":
            return np.asarray(a == b)
        if op == "!=":
            return np.asarray(a != b)
        raise ExprError("分类变量只支持 == / != 比较")
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b,
                "==": a == b, "!=": a != b}[op]
