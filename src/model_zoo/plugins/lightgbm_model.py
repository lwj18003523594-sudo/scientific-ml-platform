# -*- coding: utf-8 -*-
"""LightGBM —— 基于直方图与按叶生长的梯度提升树（插件，V2.1 加入）

与 XGBoost 同属梯度提升树，训练更快、内存更省，在中大样本表格数据上是常用强基线。
小样本（< 100 行）时容易过拟合，平台默认不放进候选集（V3：规划器在样品 ≥ 100 时才让它上场）。

参考文献：Ke G. et al. LightGBM: A highly efficient gradient boosting decision tree. NeurIPS 2017.
"""
from ...core.gpu_guard import sanitize_booster_gpu_params
from .. import ModelSpec, register


def _kw(base, params):
    out = dict(base)
    if params:
        clean_p, _ = sanitize_booster_gpu_params("lightgbm", params)
        out.update(clean_p)
    return out


def make_reg(seed=42, *, monotone=None, params=None):
    from lightgbm import LGBMRegressor
    kw = _kw(dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                  subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                  random_state=seed, n_jobs=1, verbose=-1), params)
    if monotone is not None:
        kw["monotone_constraints"] = [int(v) for v in monotone]
    return LGBMRegressor(**kw)


def make_clf(seed=42, *, params=None):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**_kw(dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                                     subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
                                     class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1), params))


register(ModelSpec(
    "lgbm", "LightGBM 梯度提升树", "树集成", make_reg, make_clf, en_name="LightGBM",
    requires=("lightgbm",), install="pip install lightgbm",
    note="训练快、内存省，中大样本的强基线；小样本易过拟合",
    reference="Ke et al., NeurIPS 2017", since="V2.1",
    complexity_tier=4, cost_hint=2, capabilities=frozenset({"sample_weight", "monotone", "native_missing"}),
    search_space={"num_leaves": [7, 15, 31], "learning_rate": [0.03, 0.1]}, weights_license="MIT（代码）"))
