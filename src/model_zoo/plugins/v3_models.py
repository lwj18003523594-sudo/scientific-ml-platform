# -*- coding: utf-8 -*-
"""V3.0 新增模型插件（规范第 9.2 节）：enet、ard、pls、ebm、catboost、ngboost。

准入声明（第 9.5 节）全部写在 ModelSpec 字段上；正式池插件 network=False。
工厂签名 make(seed, *, monotone=None, params=None)。
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ARDRegression, ElasticNetCV, LogisticRegression

from .. import CLF, REG, ModelSpec, register


def _kw(base, params):
    out = dict(base)
    out.update(params or {})
    return out


# ---------------------------------------------------------------- 线性族
def _enet_grid_kw(n=30):
    # scikit-learn 1.7 起 n_alphas 弃用，改为 alphas=<int>；两种版本都要能构造
    import inspect
    if "n_alphas" in inspect.signature(ElasticNetCV.__init__).parameters:
        try:
            import sklearn
            major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
            if (major, minor) < (1, 7):
                return {"n_alphas": n}
        except Exception:  # noqa: BLE001
            return {"n_alphas": n}
    return {"alphas": n}


def enet_reg(seed=42, *, params=None):
    return ElasticNetCV(**_kw(dict(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=3, max_iter=20000,
                                   random_state=seed, **_enet_grid_kw()), params))


def enet_clf(seed=42, *, params=None):
    return LogisticRegression(**_kw(dict(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                                         max_iter=5000, class_weight="balanced", random_state=seed), params))


def ard_reg(seed=42, *, params=None):
    return ARDRegression(**_kw(dict(max_iter=500), params))


def ard_std(est, X):
    from sklearn.pipeline import Pipeline
    if isinstance(est, Pipeline):
        return est[-1].predict(est[:-1].transform(X), return_std=True)[1]
    return est.predict(X, return_std=True)[1]


class PLS1(RegressorMixin, BaseEstimator):
    """单目标 PLS：成分数按 3 折内层交叉验证在 1..min(5, p) 中选（有界、确定性）。"""

    def __init__(self, max_components: int = 5, n_components: int | None = None, random_state: int = 42):
        self.max_components = max_components
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        p = X.shape[1]
        kmax = max(1, min(self.max_components, p, len(y) - 2))
        if self.n_components:
            k = min(self.n_components, kmax)
        else:
            from sklearn.model_selection import KFold
            best, k = np.inf, 1
            kf = KFold(3, shuffle=True, random_state=self.random_state)
            for c in range(1, kmax + 1):
                err = 0.0
                for tr, va in kf.split(X):
                    m = PLSRegression(n_components=min(c, len(tr) - 1, p)).fit(X[tr], y[tr])
                    err += float(np.sum((m.predict(X[va]).ravel() - y[va]) ** 2))
                if err < best - 1e-12:
                    best, k = err, c
        self.k_ = k
        self.model_ = PLSRegression(n_components=k).fit(X, y)
        self.n_features_in_ = p
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float)).ravel()


def pls_reg(seed=42, *, params=None):
    return PLS1(**_kw(dict(random_state=seed), params))


register(ModelSpec("enet", "弹性网络", "线性", enet_reg, enet_clf, scale=True, en_name="ElasticNet",
                   complexity_tier=1, cost_hint=1, capabilities=frozenset({"sample_weight"}),
                   note="自动筛掉冗余特征；强共线或宽数据时有用", reference="Zou & Hastie, JRSS-B 2005",
                   since="V3.0"))
register(ModelSpec("ard", "ARD 稀疏贝叶斯回归", "线性", ard_reg, None, scale=True, en_name="ARDRegression",
                   complexity_tier=1, cost_hint=1, capabilities=frozenset({"predict_std"}), predict_std=ard_std,
                   note="自动相关性判定，输出预测标准差", reference="MacKay 1994; Tipping, JMLR 2001", since="V3.0"))
register(ModelSpec("pls", "偏最小二乘 PLS", "线性", pls_reg, None, scale=True, en_name="PLS",
                   complexity_tier=1, cost_hint=1, search_space={"n_components": [1, 2, 3, 4, 5]},
                   note="强共线、小样本；材料与化学计量学常用", reference="Wold et al., Chemometr. Intell. Lab. 2001",
                   since="V3.0"))


# ---------------------------------------------------------------- EBM
def _ebm_ok():
    try:
        import interpret.glassbox  # noqa: F401
        return True, "可用"
    except Exception as e:  # noqa: BLE001
        return False, f"未安装（需要 pip install interpret-core）：{type(e).__name__}"


def ebm_reg(seed=42, *, params=None):
    from interpret.glassbox import ExplainableBoostingRegressor
    return ExplainableBoostingRegressor(**_kw(dict(random_state=seed, n_jobs=1, outer_bags=4,
                                                   max_rounds=1000, interactions=0), params))


def ebm_clf(seed=42, *, params=None):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(**_kw(dict(random_state=seed, n_jobs=1, outer_bags=4,
                                                    max_rounds=1000, interactions=0), params))


register(ModelSpec("ebm", "可解释提升机 EBM", "加性模型", ebm_reg, ebm_clf, en_name="EBM",
                   requires=("interpret",), install="pip install interpret-core", check=_ebm_ok,
                   complexity_tier=3, cost_hint=3, min_groups=15, capabilities=frozenset({"sample_weight"}),
                   weights_license="MIT（代码）",
                   note="玻璃盒加性模型，每个特征一条可读曲线；G ≥ 15", reference="Lou et al., KDD 2013; Nori et al. 2019",
                   since="V3.0"))


# ---------------------------------------------------------------- CatBoost
def cat_reg(seed=42, *, monotone=None, params=None):
    from catboost import CatBoostRegressor
    clean_p = params
    if params and "task_type" in params:
        from ...core.gpu_guard import sanitize_booster_gpu_params
        clean_p, _ = sanitize_booster_gpu_params("catboost", params)
    kw = _kw(dict(iterations=500, depth=4, learning_rate=0.05, random_seed=seed, verbose=0,
                  allow_writing_files=False, thread_count=4), clean_p)
    if monotone is not None:
        kw["monotone_constraints"] = [int(v) for v in monotone]
    return CatBoostRegressor(**kw)


def cat_clf(seed=42, *, params=None):
    from catboost import CatBoostClassifier
    clean_p = params
    if params and "task_type" in params:
        from ...core.gpu_guard import sanitize_booster_gpu_params
        clean_p, _ = sanitize_booster_gpu_params("catboost", params)
    return CatBoostClassifier(**_kw(dict(iterations=400, depth=4, learning_rate=0.06, random_seed=seed,
                                         verbose=0, allow_writing_files=False, thread_count=4,
                                         auto_class_weights="Balanced"), clean_p))


register(ModelSpec("catboost", "CatBoost", "树集成", cat_reg, cat_clf, en_name="CatBoost",
                   requires=("catboost",), install="pip install catboost",
                   complexity_tier=4, cost_hint=3,
                   capabilities=frozenset({"sample_weight", "monotone", "native_missing"}),
                   search_space={"depth": [3, 4, 6], "learning_rate": [0.03, 0.1]},
                   weights_license="Apache-2.0（代码）",
                   note="类别特征强；支持单调约束", reference="Prokhorenkova et al., NeurIPS 2018", since="V3.0"))


# ---------------------------------------------------------------- NGBoost
def _ngb_ok():
    try:
        import ngboost  # noqa: F401
        return True, "可用"
    except Exception as e:  # noqa: BLE001
        return False, f"不可用（{type(e).__name__}: {str(e)[:60]}）"


def ngb_reg(seed=42, *, params=None):
    from ngboost import NGBRegressor
    return NGBRegressor(**_kw(dict(n_estimators=200, learning_rate=0.05, random_state=seed, verbose=False), params))


def ngb_std(est, X):
    from sklearn.pipeline import Pipeline
    if isinstance(est, Pipeline):
        Xt = est[:-1].transform(X)
        return est[-1].pred_dist(Xt).params["scale"]
    return est.pred_dist(X).params["scale"]


register(ModelSpec("ngboost", "NGBoost 概率提升", "概率模型", ngb_reg, None, en_name="NGBoost",
                   requires=("ngboost",), install="pip install ngboost", check=_ngb_ok,
                   complexity_tier=4, cost_hint=3, capabilities=frozenset({"predict_std", "sample_weight"}),
                   predict_std=ngb_std, weights_license="Apache-2.0（代码）",
                   note="直接输出预测分布（均值与标准差）", reference="Duan et al., ICML 2020", since="V3.0"))


# ---------------------------------------------------------------- 目标标准化自适应 SVR（V3.4）
class SVRYRegressor(RegressorMixin, BaseEstimator):
    """折内标准化目标 y 并用 3 折内层 CV 自适应选择 (C, epsilon, gamma) 的核回归。

    内置 SVR(C=3, epsilon=0.05) 在大物理量纲目标（如 2500 °C、200 m/s）上会严重欠拟合；
    本插件在折内对 y 标准化后再拟合（并还原预测值），同时保持内置 SVR 逐位兼容 V2.1。
    """

    def __init__(self, C: float | None = None, epsilon: float | None = None, gamma: str | float | None = None,
                 random_state: int = 42):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        from sklearn.model_selection import KFold
        from sklearn.svm import SVR
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        self.y_mean_ = float(np.mean(y))
        sd = float(np.std(y))
        self.y_std_ = sd if sd > 1e-12 else 1.0
        yz = (y - self.y_mean_) / self.y_std_
        sw = None if sample_weight is None else np.asarray(sample_weight, float)
        if self.C is not None or self.epsilon is not None or self.gamma is not None:
            kw = dict(C=3.0 if self.C is None else self.C,
                      epsilon=0.05 if self.epsilon is None else self.epsilon,
                      gamma="scale" if self.gamma is None else self.gamma)
            self.best_params_ = kw
        elif len(y) < 12:
            self.best_params_ = dict(C=3.0, epsilon=0.05, gamma="scale")
        else:
            splits = list(KFold(min(3, len(y)), shuffle=True, random_state=self.random_state).split(X))
            best_loss, best_kw = np.inf, dict(C=3.0, epsilon=0.05, gamma="scale")
            for C in (0.5, 2.0, 10.0, 30.0):
                for eps in (0.02, 0.1):
                    for gm in ("scale", 0.05):
                        err = 0.0
                        for tr, va in splits:
                            m = SVR(C=C, epsilon=eps, gamma=gm)
                            if sw is not None:
                                m.fit(X[tr], yz[tr], sample_weight=sw[tr])
                            else:
                                m.fit(X[tr], yz[tr])
                            d = m.predict(X[va]) - yz[va]
                            err += float(np.dot(d, d))
                        if err < best_loss - 1e-12:
                            best_loss = err
                            best_kw = dict(C=C, epsilon=eps, gamma=gm)
            self.best_params_ = best_kw
        self.model_ = SVR(**self.best_params_)
        if sw is not None:
            self.model_.fit(X, yz, sample_weight=sw)
        else:
            self.model_.fit(X, yz)
        self.n_features_in_ = X.shape[1]
        return self

    @property
    def support_(self):
        return self.model_.support_

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float)) * self.y_std_ + self.y_mean_


def svr_y_reg(seed=42, *, params=None):
    return SVRYRegressor(**_kw(dict(random_state=seed), params))


register(ModelSpec("svr_y", "自适应核回归 SVR+", "核方法", svr_y_reg, None, scale=True, en_name="SVR (scaled-y)",
                   complexity_tier=2, cost_hint=1, max_n=2000, capabilities=frozenset({"sample_weight"}),
                   search_space={"C": [0.5, 2.0, 10.0, 30.0], "epsilon": [0.02, 0.05, 0.1]},
                   note="折内自动标准化目标 y 并自选核参数，解决高量纲目标欠拟合、速度快且泛化稳健",
                   reference="Drucker et al., NeurIPS 1997", since="V3.4"))
