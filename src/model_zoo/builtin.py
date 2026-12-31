# -*- coding: utf-8 -*-
"""内置模型（scikit-learn / XGBoost），默认参数与 V2.0 通用工作区完全一致。

工厂函数均为模块级函数：保存的模型文件只引用估计器类，不引用本文件中的函数。
V3：工厂签名扩展为 make(seed, *, monotone=None, params=None)（第 9.1 节）；
不传新参数时构造出的估计器与 V2.1 逐参数相同（兼容协议 compat_v21 的前提）。
"""
import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

from dataclasses import replace

from . import CLF, REG, ModelSpec, register


def _kw(base, params):
    out = dict(base)
    out.update(params or {})
    return out


def xgb_reg(seed=42, *, monotone=None, params=None):
    from xgboost import XGBRegressor
    clean_p = params
    if params and ("device" in params or "tree_method" in params):
        from ..core.gpu_guard import sanitize_booster_gpu_params
        clean_p, _ = sanitize_booster_gpu_params("xgboost", params)
    kw = _kw(dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.85,
                  colsample_bytree=0.85, random_state=seed, n_jobs=-1), clean_p)
    if monotone is not None:
        kw["monotone_constraints"] = "(" + ",".join(str(int(v)) for v in monotone) + ")"
    return XGBRegressor(**kw)


def xgb_clf(seed=42, *, params=None):
    from xgboost import XGBClassifier
    clean_p = params
    if params and ("device" in params or "tree_method" in params):
        from ..core.gpu_guard import sanitize_booster_gpu_params
        clean_p, _ = sanitize_booster_gpu_params("xgboost", params)
    return XGBClassifier(**_kw(dict(n_estimators=300, max_depth=4, learning_rate=0.06, subsample=0.85,
                                    colsample_bytree=0.85, random_state=seed, n_jobs=-1,
                                    eval_metric="mlogloss"), clean_p))


def rf_reg(seed=42, *, params=None):
    return RandomForestRegressor(**_kw(dict(n_estimators=400, min_samples_leaf=2, random_state=seed,
                                            n_jobs=-1), params))


def rf_clf(seed=42, *, params=None):
    return RandomForestClassifier(**_kw(dict(n_estimators=400, random_state=seed, n_jobs=-1,
                                             class_weight="balanced"), params))


def et_reg(seed=42, *, params=None):
    return ExtraTreesRegressor(**_kw(dict(n_estimators=400, min_samples_leaf=2, random_state=seed,
                                          n_jobs=-1), params))


def et_clf(seed=42, *, params=None):
    return ExtraTreesClassifier(**_kw(dict(n_estimators=400, random_state=seed, n_jobs=-1,
                                           class_weight="balanced"), params))


def hgb_reg(seed=42, *, monotone=None, params=None):
    kw = _kw(dict(max_iter=300, learning_rate=0.06, random_state=seed), params)
    if monotone is not None:
        kw["monotonic_cst"] = [int(v) for v in monotone]
    return HistGradientBoostingRegressor(**kw)


def hgb_clf(seed=42, *, params=None):
    return HistGradientBoostingClassifier(**_kw(dict(max_iter=300, learning_rate=0.06,
                                                     random_state=seed), params))


def ridge_reg(seed=42, *, params=None):
    return RidgeCV(**_kw(dict(alphas=np.logspace(-3, 3, 13)), params))


def logit_clf(seed=42, *, params=None):
    return LogisticRegression(**_kw(dict(max_iter=3000, C=1.0, class_weight="balanced"), params))


def svr_reg(seed=42, *, params=None):
    return SVR(**_kw(dict(C=3.0, epsilon=0.05), params))


def svc_clf(seed=42, *, params=None):
    return SVC(**_kw(dict(C=3.0, probability=True, class_weight="balanced", random_state=seed), params))


def knn_reg(seed=42, *, params=None):
    return KNeighborsRegressor(**_kw(dict(n_neighbors=5, weights="distance"), params))


def knn_clf(seed=42, *, params=None):
    return KNeighborsClassifier(**_kw(dict(n_neighbors=7, weights="distance"), params))


def gp_reg(seed=42, *, params=None):
    k = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-2)
    return GaussianProcessRegressor(**_kw(dict(kernel=k, normalize_y=True, random_state=seed,
                                               n_restarts_optimizer=1), params))


def gp_std(est, X):
    """高斯过程的预测标准差（est 为已拟合的 Pipeline 或估计器）。"""
    from sklearn.pipeline import Pipeline
    if isinstance(est, Pipeline):
        Xt = est[:-1].transform(X)
        return est[-1].predict(Xt, return_std=True)[1]
    return est.predict(X, return_std=True)[1]


def sample_weight_kwargs(sigma_y, sample_weight):
    return {"model__sample_weight": sample_weight} if sample_weight is not None else {}


register(ModelSpec("xgb", "XGBoost 梯度提升树", "树集成", xgb_reg, xgb_clf, default_for=(REG, CLF),
                   note="非线性与交互强，表格数据的强基线；样本较多时通常最好",
                   reference="Chen & Guestrin, KDD 2016"))
register(ModelSpec("rf", "随机森林", "树集成", rf_reg, rf_clf, default_for=(REG, CLF),
                   note="稳健、少调参，对异常值不敏感", reference="Breiman, Mach. Learn. 2001"))
register(ModelSpec("et", "极端随机树", "树集成", et_reg, et_clf, default_for=(REG,),
                   note="方差比随机森林更小，小样本时常有优势", reference="Geurts et al., Mach. Learn. 2006"))
register(ModelSpec("hgb", "直方图梯度提升", "树集成", hgb_reg, hgb_clf,
                   note="速度快，适合数万行以上数据，原生处理缺失", reference="Ke et al., NeurIPS 2017（LightGBM 思路）"))
register(ModelSpec("ridge", "岭回归（线性基线）", "线性", ridge_reg, None, scale=True, default_for=(REG,),
                   note="线性基线、系数可解释", reference="Hoerl & Kennard, Technometrics 1970"))
register(ModelSpec("logit", "逻辑回归（线性基线）", "线性", None, logit_clf, scale=True, default_for=(CLF,),
                   note="线性分类基线、系数可解释", reference="Cox, JRSS-B 1958"))
register(ModelSpec("svr", "支持向量回归", "核方法", svr_reg, None, scale=True,
                   note="中小样本、特征已标准化时效果好", reference="Drucker et al., NeurIPS 1997"))
register(ModelSpec("svc", "支持向量机", "核方法", None, svc_clf, scale=True, default_for=(CLF,),
                   note="中小样本分类", reference="Cortes & Vapnik, Mach. Learn. 1995"))
register(ModelSpec("knn", "K 近邻", "近邻", knn_reg, knn_clf, scale=True,
                   note="基于相似样本，适合低维、分布连续的数据", reference="Cover & Hart, IEEE TIT 1967"))
register(ModelSpec("gp", "高斯过程（小样本）", "概率模型", gp_reg, None, scale=True, max_n=600,
                   default_for=(REG,), small_data=True,
                   note="小样本首选之一，平滑且自带不确定度", reference="Rasmussen & Williams, MIT Press 2006"))

_EN = {"xgb": "XGBoost", "rf": "RandomForest", "et": "ExtraTrees", "hgb": "HistGradientBoosting",
       "ridge": "Ridge", "logit": "LogisticRegression", "svr": "SVR", "svc": "SVC",
       "knn": "KNeighbors", "gp": "GaussianProcess"}
# V3 字段（第 9.1、9.2 节）：复杂度档、能力、有界调参空间（≤ 20 组）
_V3 = {
    "ridge": dict(complexity_tier=1, cost_hint=1, capabilities=frozenset({"sample_weight"}),
                  search_space={"alphas": [[a] for a in np.logspace(-3, 3, 7).tolist()]}),
    "logit": dict(complexity_tier=1, cost_hint=1, capabilities=frozenset({"sample_weight"}),
                  search_space={"C": [0.01, 0.1, 1.0, 10.0, 100.0]}),
    "svr": dict(complexity_tier=2, cost_hint=1, capabilities=frozenset({"sample_weight"}),
                search_space={"C": [0.3, 1.0, 3.0, 10.0, 30.0], "epsilon": [0.01, 0.05, 0.2]}),
    "svc": dict(complexity_tier=2, cost_hint=2, capabilities=frozenset({"sample_weight"}),
                search_space={"C": [0.3, 1.0, 3.0, 10.0, 30.0]}),
    "knn": dict(complexity_tier=2, cost_hint=1, stores_training_data=True,
                search_space={"n_neighbors": [3, 5, 7, 9, 15]}),
    "gp": dict(complexity_tier=2, cost_hint=2, stores_training_data=True,
               capabilities=frozenset({"predict_std", "sigma_alpha"}), predict_std=gp_std),
    "rf": dict(complexity_tier=3, cost_hint=2, capabilities=frozenset({"sample_weight"}),
               search_space={"min_samples_leaf": [1, 2, 4, 8], "max_features": [1.0, 0.5, "sqrt"]}),
    "et": dict(complexity_tier=3, cost_hint=2, capabilities=frozenset({"sample_weight"}),
               search_space={"min_samples_leaf": [1, 2, 4, 8], "max_features": [1.0, 0.5, "sqrt"]}),
    "hgb": dict(complexity_tier=4, cost_hint=2,
                capabilities=frozenset({"sample_weight", "monotone", "native_missing"}),
                search_space={"learning_rate": [0.03, 0.06, 0.1], "max_leaf_nodes": [7, 15, 31],
                              "min_samples_leaf": [5, 20]}),
    "xgb": dict(complexity_tier=4, cost_hint=2,
                capabilities=frozenset({"sample_weight", "monotone", "native_missing"}),
                search_space={"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.05, 0.1],
                              "min_child_weight": [1, 5]}),
}
from . import _REGISTRY  # noqa: E402
for _k, _en in _EN.items():
    register(replace(_REGISTRY[_k], en_name=_en, **_V3.get(_k, {})))
