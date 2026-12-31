# -*- coding: utf-8 -*-
"""内核的估计器构造（规范第 4.2 节「折内流水线」、第 9.1 节）。

折内流水线：缺失填补（数值中位数、类别众数）→ 标准化（按插件声明）→ 独热编码
（handle_unknown='ignore'）→ 可选目标变换（对数）。结构与 V2.1 ``general_ml.build_pipeline``
完全相同，保证兼容协议逐值一致。学习器、单调约束、种子一律显式传入（缺陷 D3）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .. import model_zoo as zoo

REG, CLF = "regression", "classification"


def as_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def prepare_X(df: pd.DataFrame, num: list, cat: list) -> pd.DataFrame:
    """与 V2.1 ``general_ml._prepare_X`` 相同。"""
    X = pd.DataFrame(index=df.index)
    for c in num:
        X[c] = as_numeric(df[c])
    for c in cat:
        X[c] = df[c].astype("string").astype(object).where(df[c].notna(), np.nan)
    return X


def split_types(df: pd.DataFrame, features: list) -> tuple[list, list]:
    """与 V2.1 ``general_ml._split_types`` 相同（column_kind == numeric 判为数值）。"""
    num, cat = [], []
    for f in features:
        s = df[f]
        nonnull = s.dropna()
        is_num = (not nonnull.empty and nonnull.nunique() > 1 and
                  not pd.api.types.is_datetime64_any_dtype(s) and
                  as_numeric(nonnull).notna().mean() >= 0.95)
        if nonnull.empty or nonnull.nunique() == 1:
            # V2.1 中常数 / 全空列 kind != numeric → 归入类别
            is_num = False
        (num if is_num else cat).append(f)
    return num, cat


def preprocessor(spec, num: list, cat: list) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if spec.scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_steps), list(num)))
    if cat:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(cat)))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def monotone_vector(spec, num: list, cat: list, monotone: dict | None):
    """把 {特征: ±1} 对齐为预处理后的约束向量；有类别特征时宁可不约束（沿用 V2.1 规则）。"""
    if not monotone or "monotone" not in spec.capabilities:
        return None, ([] if not monotone else [f"{spec.key} 不支持单调约束"])
    if cat:
        return None, ["存在类别特征，特征对不齐，宁可不施加单调约束"]
    vec = [int(monotone.get(c, 0)) for c in num]
    if not any(vec):
        return None, []
    return vec, []


def build(spec, task: str, num: list, cat: list, seed: int, *, params=None, monotone=None,
          log_target: bool = False):
    """返回 (未拟合 Pipeline, 说明)。"""
    mvec, notes = monotone_vector(spec, num, cat, monotone)
    est, n2 = zoo.call_factory(spec, task, seed, monotone=mvec, params=params)
    notes += n2
    pipe = Pipeline([("pre", preprocessor(spec, num, cat)), ("model", est)])
    if log_target and task == REG:
        pipe = TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp,
                                          check_inverse=False)
    return pipe, notes


def predict_std(spec, est, X):
    if spec.predict_std is None:
        return None
    try:
        inner = est.regressor_ if isinstance(est, TransformedTargetRegressor) else est
        if isinstance(est, TransformedTargetRegressor):
            return None          # 对数空间的 σ 不直接可用
        return np.asarray(spec.predict_std(inner, X), float)
    except Exception:  # noqa: BLE001
        return None


def fit(est, X, y, sample_weight=None, spec=None, sigma=None):
    if sigma is not None and spec is not None and "sigma_alpha" in spec.capabilities and not isinstance(est, TransformedTargetRegressor):
        try:
            s_arr = np.asarray(sigma, float)
            if len(s_arr) == len(y) and np.isfinite(s_arr).all() and (s_arr > 0).all():
                y_arr = np.asarray(y, float)
                y_sd = float(np.std(y_arr))
                inner = est.named_steps["model"] if isinstance(est, Pipeline) and "model" in est.named_steps else est
                scale = y_sd if (getattr(inner, "normalize_y", False) and y_sd > 1e-12) else 1.0
                alpha_vec = np.clip((s_arr / scale) ** 2, 1e-8, 10.0)
                inner.set_params(alpha=alpha_vec)
        except Exception:  # noqa: BLE001
            pass
    if sample_weight is not None and spec is not None and "sample_weight" in spec.capabilities:
        try:
            if isinstance(est, TransformedTargetRegressor):
                return est.fit(X, y, model__sample_weight=sample_weight)
            return est.fit(X, y, model__sample_weight=sample_weight)
        except TypeError:
            pass
    return est.fit(X, y)


def predict_proba_full(est, X, n_classes: int) -> np.ndarray:
    """返回 n×K 概率矩阵（按编码 0..K-1 对齐；缺失类别列为 0）。"""
    P = np.zeros((len(X), n_classes))
    if hasattr(est, "predict_proba"):
        pr = est.predict_proba(X)
        cls = list(est.classes_) if hasattr(est, "classes_") else list(range(pr.shape[1]))
        for j, c in enumerate(cls):
            P[:, int(c)] = pr[:, j]
    else:
        pred = est.predict(X).astype(int)
        P[np.arange(len(X)), pred] = 1.0
    return P
