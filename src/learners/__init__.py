# -*- coding: utf-8 -*-
"""学习器运行期注入（V1.10 · T3，R-AMEND-1）

红线条件（任务书 1.2）：
(a) 不改 src/model_chain.py；
(b) 默认配置 = 现有学习器；默认路径（不进入本上下文管理器）Demo 8 工况 136 个
    预测值与 V1.9.1 逐值相同；
(c) 非默认配置须经界面二次确认，并在模型历史记录原因；
(d) 输出中的方法描述与实际使用的学习器一致（见 method_labels）。

注入方式与 V1.9 的 inject_monotone 相同：运行期替换 ``model_chain`` 模块的
``_base_xgb`` / ``_base_xgb_clf`` / ``_fit_performance_model`` 模块属性；
全链交叉验证每折重训经过同一查找点，故自动生效。退出即恢复。

单调约束组合守卫：monotone 训练策略（inject_monotone）仅支持 XGBoost——
非 xgb 的回归级学习器与 monotone 组合时直接拒绝并说明原因（双向拦截）。
"""
import contextvars
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from .. import model_chain as mc
from . import registry

__all__ = ["inject_learners", "current_usage", "record_learner_config",
           "method_labels", "resolve_config", "PRESETS"]

# 本次（或嵌套）注入期间实际使用的配置与逐目标估计器类名。
# 未注入 = 空字典（C0 默认路径）。
_USAGE = contextvars.ContextVar("learners_usage_current", default=None)

PRESETS = {
    "C0": {"stage1": "xgb", "stage1_clf": "xgb_clf", "stage15": "xgb",
           "stage15_clf": "xgb_clf", "stage2": "xgb", "stage3": "auto_gp_rf"},
    "C1": {"stage1": "rf", "stage1_clf": "rf_clf", "stage15": "rf",
           "stage15_clf": "rf_clf", "stage2": "rf", "stage3": "rf"},
    "C2": {"stage1": "xgb", "stage1_clf": "xgb_clf", "stage15": "xgb",
           "stage15_clf": "xgb_clf", "stage2": "xgb", "stage3": "xgb"},
    "C3": {"stage1": "ridge_phys", "stage1_clf": "logistic", "stage15": "ridge_phys",
           "stage15_clf": "logistic", "stage2": "ridge_phys", "stage3": "ridge_phys"},
    "C4": {"stage1": "rf", "stage1_clf": "rf_clf", "stage15": "rf",
           "stage15_clf": "rf_clf", "stage2": "rf", "stage3": "gp"},
    # V2.1：表格基础模型 TabPFN（小样本专长；需安装 tabpfn，未安装时选择会提示）
    "C5": {"stage1": "tabpfn", "stage1_clf": "tabpfn", "stage15": "tabpfn",
           "stage15_clf": "tabpfn", "stage2": "tabpfn", "stage3": "tabpfn"},
}


def load_yaml_presets(path=None):
    """从 config/learners.yaml 读取自定义预设并与内置 PRESETS 合并（幂等）。"""
    import yaml
    from ..config import ROOT
    p = Path(path) if path else ROOT / "config" / "learners.yaml"
    if not p.exists():
        return dict(PRESETS)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    merged = dict(PRESETS)
    for name, cfg in (data.get("presets") or {}).items():
        if isinstance(cfg, dict) and cfg:
            merged[name] = dict(cfg)
    return merged


def resolve_config(config):
    """解析配置：预设名（内置 C0–C4 或 yaml 自定义）或逐级 dict；返回规范 dict。"""
    if config is None:
        return dict(PRESETS["C0"])
    if isinstance(config, str):
        presets = load_yaml_presets()
        if config not in presets:
            raise KeyError(f"未知学习器预设：{config}（可选：{sorted(presets)}）")
        return dict(presets[config])
    if isinstance(config, dict):
        base = dict(PRESETS["C0"])
        unknown = set(config) - set(base)
        if unknown:
            raise KeyError(f"未知学习器配置键：{sorted(unknown)}（可选：{sorted(base)}）")
        base.update(config)
        return base
    raise TypeError(f"学习器配置类型不支持：{type(config).__name__}")


def _mark_monotone_wrapper(fn):
    fn._is_monotone_wrapper = True
    return fn


@contextmanager
def inject_learners(config):
    """运行期替换 model_chain 的学习器构造点；退出即恢复。

    config：预设名（C0–C4）、逐级 dict 或 None（=C0，等价于不注入）。
    C0（默认）时本上下文管理器**不替换任何东西**，行为与 V1.9.1 逐值一致。
    """
    cfg = resolve_config(config)
    if cfg == PRESETS["C0"]:
        # C0：不注入（保持原函数），仅记录 usage 供 bundle 记录
        token = _USAGE.set({"preset": "C0", "config": dict(cfg),
                            "estimators": {}, "injected": False})
        try:
            yield cfg
        finally:
            _USAGE.reset(token)
        return

    # 单调约束组合守卫（双向）：
    # ① monotone 已在外层注入时，非 xgb 回归级组合必须拒绝；
    # ② xgb 之外的 Stage3 虽不影响 _fit_one_oof，但 monotone spec 只约束
    #    Stage1 的 XGBoost —— stage1/stage15/stage2 任一回归级非 xgb 即拒绝。
    if getattr(mc._base_xgb, "_is_monotone_wrapper", False) or \
            getattr(mc._fit_one_oof, "_is_monotone_wrapper", False):
        if any(cfg[k] != "xgb" for k in ("stage1", "stage15", "stage2")):
            raise ValueError(
                "单调约束训练策略（monotone）仅支持 XGBoost 学习器：当前配置 "
                f"{cfg} 与 monotone 组合不被支持。请将回归级学习器改为 xgb，"
                "或关闭 monotone 策略后再使用其他学习器。")

    orig_base_xgb = mc._base_xgb
    orig_base_clf = mc._base_xgb_clf
    orig_perf = mc._fit_performance_model

    estimators = {}

    def _stage3_factory():
        name = cfg["stage3"]
        if name == "auto_gp_rf":
            return orig_perf  # 保持原规则（不替换）

        def _perf(X, y, seed=42):
            mask = pd.notna(y)
            Xv = X.loc[mask]
            yv = pd.Series(y).loc[mask].astype(float)
            model, kind = registry.make_stage3(name, seed=seed)
            model.fit(Xv, yv)
            estimators.setdefault("stage3", type(model.named_steps["model"]).__name__)
            return model, kind
        return _perf

    def _base_xgb_wrapper(seed=42):
        core = registry.make_regressor(cfg["stage1"], seed)
        estimators.setdefault("stage1", type(core).__name__)
        return core
    _base_xgb_wrapper._is_learner_injection = True

    def _base_clf_wrapper(seed=42):
        core = registry.make_classifier(cfg["stage1_clf"], seed)
        estimators.setdefault("stage1_clf", type(core).__name__)
        return core

    mc._base_xgb = _base_xgb_wrapper
    mc._base_xgb_clf = _base_clf_wrapper
    mc._fit_performance_model = _stage3_factory()
    token = _USAGE.set({"preset": None, "config": dict(cfg),
                        "estimators": estimators, "injected": True})
    try:
        yield cfg
    finally:
        mc._base_xgb = orig_base_xgb
        mc._base_xgb_clf = orig_base_clf
        mc._fit_performance_model = orig_perf
        _USAGE.reset(token)


def current_usage():
    """本次训练实际使用的学习器信息（未注入 = C0 默认描述）。"""
    u = _USAGE.get()
    if not u:
        cfg = dict(PRESETS["C0"])
        return {"preset": "C0", "config": cfg, "estimators": {}, "injected": False}
    return dict(u)


def record_learner_config(bundle):
    """把实际学习器配置写入 bundle（调用侧在训练完成后调用；幂等）。

    bundle 记录：preset、逐级配置、实际估计器类名；manifest 侧由
    paper_output 的 model_hyperparameters 段读取本字段。
    """
    u = current_usage()
    est = dict(u.get("estimators") or {})
    if not est:
        # C0：默认估计器类名（与 model_chain 原生一致，静态登记）
        est = {"stage1": "XGBRegressor", "stage1_clf": "XGBClassifier",
               "stage3": "GaussianProcessRegressor|RandomForestRegressor (auto)"}
    cfg = dict(u.get("config") or PRESETS["C0"])
    bundle["learner_config"] = {
        "preset": u.get("preset") or ("C0" if cfg == PRESETS["C0"] else "custom"),
        "config": cfg,
        "estimator_classes": est,
        "injected": bool(u.get("injected")),
        "descriptions": {k: registry.learner_description(v) for k, v in cfg.items()},
    }
    return bundle


def method_labels(bundle):
    """按 bundle 的实际学习器输出界面/论文可读的方法描述。

    返回 {"stage1": str, "stage2": str, "stage3": str, "fi_method": str,
          "shap_method": str, "uncertainty": str}。
    无 bundle 或默认配置时返回与 V1.9.1 文本一致的默认值。
    """
    lc = (bundle or {}).get("learner_config") or {}
    cfg = lc.get("config") or dict(PRESETS["C0"])
    desc = registry.learner_description
    stage3 = cfg.get("stage3", "auto_gp_rf")
    fi_by = {
        "xgb": "XGBoost 原生特征重要性（gain）",
        "rf": "随机森林原生特征重要性（不纯度）",
        "gp": "置换重要性（permutation importance）",
        "ridge_phys": "岭回归标准化系数绝对值",
        "auto_gp_rf": "模型原生特征重要性（GP 用置换重要性，RF 用不纯度）",
    }
    shap_by = {
        "xgb": "TreeExplainer（精确）", "rf": "TreeExplainer（精确）",
        "gp": "KernelExplainer（近似，背景样本 ≤50）",
        "ridge_phys": "KernelExplainer（近似，背景样本 ≤50）",
        "auto_gp_rf": "GP→KernelExplainer（近似）/ RF→TreeExplainer（精确）",
    }
    unc_by = {
        "gp": "高斯过程预测标准差（1σ/2σ）", "rf": "随机森林树间标准差",
        "xgb": "该学习器不提供不确定度", "ridge_phys": "该学习器不提供不确定度",
        "auto_gp_rf": "GP→预测标准差 / RF→树间标准差",
    }
    return {
        "stage1": desc(cfg.get("stage1", "xgb")),
        "stage2": desc(cfg.get("stage2", "xgb")),
        "stage3": desc(stage3),
        # 模型库中的其他模型（如 TabPFN）用与模型无关的方法：置换重要性 / KernelExplainer
        "fi_method": fi_by.get(stage3, "置换重要性（permutation importance）"),
        "shap_method": shap_by.get(stage3, "KernelExplainer（近似，背景样本 ≤50）"),
        "uncertainty": unc_by.get(stage3, "该学习器不提供不确定度"),
        "config": cfg,
        "preset": lc.get("preset", "C0"),
    }
