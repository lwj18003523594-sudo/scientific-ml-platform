# -*- coding: utf-8 -*-
"""学习器注册表（V1.10 · T3，R-AMEND-1 运行期注入）

设计约束（任务书 T3.1）：
- 全部估计器为**模块级类/工厂函数**，保证 joblib 在注入上下文之外正常加载
  （禁止 lambda / 局部类进入 Pipeline）；
- ``xgb`` / ``xgb_clf`` 与 model_chain._base_xgb / _base_xgb_clf 超参数**完全一致**；
- ``auto_gp_rf``（Stage 3 默认规则）保持现有逻辑：样本 ≤450 且特征 ≤45 用 GP，
  否则随机森林 —— 该规则写在 model_chain._fit_performance_model 内，注入层
  遇到 auto_gp_rf 时**不替换** Stage 3（沿用原函数）。
"""
import numpy as np

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

__all__ = ["REGRESSORS", "CLASSIFIERS", "STAGE3_KINDS",
           "make_regressor", "make_classifier", "make_stage3",
           "learner_description"]

# ---------------------------------------------------------------- 回归学习器
def _xgb(seed=42):
    """与 model_chain._base_xgb 超参数完全一致。"""
    from xgboost import XGBRegressor
    return XGBRegressor(
        n_estimators=350, max_depth=4, learning_rate=0.035,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, objective="reg:squarederror",
        random_state=seed, n_jobs=-1
    )


def _rf(seed=42):
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                 random_state=seed, n_jobs=-1)


def _gp(seed=42):
    kernel = (ConstantKernel(1.0, (1e-2, 1e2))
              * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-3))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    random_state=seed, n_restarts_optimizer=0)


def _ridge_phys(seed=42):
    """标准化后的 RidgeCV —— 可解释的线性基线（系数绝对值即特征重要性）。"""
    alphas = np.logspace(-3, 3, 13)
    return RidgeCV(alphas=alphas)


REGRESSORS = {
    "xgb": _xgb,
    "rf": _rf,
    "gp": _gp,
    "ridge_phys": _ridge_phys,
}

# ---------------------------------------------------------------- 分类学习器（Stage 1.5）
def _xgb_clf(seed=42):
    """与 model_chain._base_xgb_clf 超参数完全一致。"""
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, random_state=seed, n_jobs=-1,
        eval_metric="mlogloss",
    )


def _rf_clf(seed=42):
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                  random_state=seed, n_jobs=-1)


def _logistic(seed=42):
    return LogisticRegression(max_iter=2000, random_state=seed)


CLASSIFIERS = {
    "xgb_clf": _xgb_clf,
    "rf_clf": _rf_clf,
    "logistic": _logistic,
}

# ---------------------------------------------------------------- Stage 3
STAGE3_KINDS = {
    "xgb": "XGBoost",
    "rf": "RandomForest",
    "gp": "GaussianProcess",
    "ridge_phys": "Ridge",
    "auto_gp_rf": "auto_gp_rf",   # 保持 model_chain 原有规则（不注入替换）
}


# ---------------------------------------------------------------- V2.1 统一模型库
# 上面的内置学习器保持 V1.10 原样（C0–C4 逐值不变）；其余名称从 src/model_zoo 查找，
# 因此 config/learners.yaml 的预设可以直接写模型库中的任何注册名（如 tabpfn、et、hgb、svr、knn）。
def _zoo_spec(name, task):
    from .. import model_zoo
    try:
        spec = model_zoo.get(name)
    except KeyError:
        return None
    return spec if task in spec.tasks else None


def zoo_names(task):
    """模型库中支持该任务的全部注册名（含未安装的，界面会标注状态）。"""
    from .. import model_zoo
    return sorted(s.key for s in model_zoo.all_specs() if task in s.tasks)


def make_regressor(name, seed=42):
    """按注册名构造回归学习器（不带流水线；流水线由注入层按原结构组装）。"""
    if name in REGRESSORS:
        return REGRESSORS[name](seed)
    if _zoo_spec(name, "regression") is not None:
        from .. import model_zoo
        return model_zoo.make(name, "regression", seed)
    raise KeyError(f"未知回归学习器：{name}（可选：{sorted(REGRESSORS) + zoo_names('regression')}）")


def make_classifier(name, seed=42):
    if name in CLASSIFIERS:
        return CLASSIFIERS[name](seed)
    if _zoo_spec(name, "classification") is not None:
        from .. import model_zoo
        return model_zoo.make(name, "classification", seed)
    raise KeyError(f"未知分类学习器：{name}（可选：{sorted(CLASSIFIERS) + zoo_names('classification')}）")


def make_stage3(name, seed=42):
    """构造 Stage 3 学习器，返回 (pipeline, kind)。

    Pipeline 结构与 model_chain._fit_performance_model 的两个原生分支保持一致：
    - gp：imputer -> scale -> model（predict_chain 的 GP std 分支依赖
      named_steps["imputer"]/["scale"]/["model"]）；
    - rf：imputer -> model（RF std 分支依赖 named_steps["imputer"]/["model"]）；
    - xgb / ridge_phys：imputer -> model（无不确定度，predict_chain 不产出 std）。
    """
    if name == "auto_gp_rf":
        raise ValueError("auto_gp_rf 由 model_chain 原函数处理，注入层不得替换")
    if name == "gp":
        model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler()),
                          ("model", _gp(seed))])
        return model, "GaussianProcess"
    if name == "rf":
        model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("model", _rf(seed))])
        return model, "RandomForest"
    if name == "xgb":
        model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("model", _xgb(seed))])
        return model, "XGBoost"
    if name == "ridge_phys":
        model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler()),
                          ("model", _ridge_phys(seed))])
        return model, "Ridge"
    spec = _zoo_spec(name, "regression")
    if spec is not None:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if spec.scale:
            steps.append(("scale", StandardScaler()))
        steps.append(("model", make_regressor(name, seed)))
        return Pipeline(steps), stage3_kind(name)
    raise KeyError(f"未知 Stage 3 学习器：{name}（可选：{sorted(STAGE3_KINDS)}）")


def stage3_kind(name):
    """Stage 3 学习器的类型名（写入模型与论文方法描述）；模型库模型用其英文名。"""
    if name in STAGE3_KINDS:
        return STAGE3_KINDS[name]
    spec = _zoo_spec(name, "regression")
    return spec.en if spec is not None else name


_ZH_DESC = {
    "xgb": "XGBoost（梯度提升树）", "xgb_clf": "XGBoost（梯度提升树分类）",
    "rf": "随机森林", "rf_clf": "随机森林分类",
    "gp": "高斯过程（Matern ν=1.5 + WhiteKernel，提供预测标准差）",
    "ridge_phys": "岭回归（标准化系数，可解释线性基线，不提供不确定度）",
    "logistic": "逻辑回归（线性分类基线）",
    "auto_gp_rf": "自动规则：样本 ≤450 且特征 ≤45 用高斯过程，否则随机森林",
}


def learner_description(name):
    if name in _ZH_DESC:
        return _ZH_DESC[name]
    from .. import model_zoo
    try:
        return model_zoo.get(name).label
    except KeyError:
        return name
