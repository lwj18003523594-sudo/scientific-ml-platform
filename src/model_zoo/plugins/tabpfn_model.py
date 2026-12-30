# -*- coding: utf-8 -*-
"""TabPFN —— 表格数据基础模型（V2.1 插件，V4.2 增强 Blackwell sm_120 实算核验与显存/算子异常自动回退 CPU）

TabPFN 在数百万个合成数据集上预训练：训练时不更新参数，而是把训练集作为「上下文」一次性读入
（上下文学习）。参考文献：Hollmann N. et al. Nature 637, 319–326 (2025).

V3/V4.2 关键机制：
① 只从本地路径加载权重：<工作区>/weights/tabpfn/ 下的检查点；缺权重时插件显示「未就绪」，运行时禁止自动下载。
② 精简包装器把 X_train_、y_train_ 存进模型、序列化时丢掉网络权重，声明 stores_training_data=True。
③ 设备选择统一经 src.core.gpu_guard.select_torch_device() 实算核验（拦截 RTX 50 系 sm_120 缺核函数与显存争用），
   且在 fit / predict / predict_proba 全链路内置 CUDA 异常自动清缓存回退 CPU 重试，保证 100% 稳定可用。
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from ...core.gpu_guard import clear_cuda_cache_safely, is_cuda_runtime_error, select_torch_device
from .. import CLF, REG, ModelSpec, register
from . import _weights

DEFAULT_N_ESTIMATORS = None
DEFAULT_VERSION = "v2"
EXPERT_IGNORE_LIMITS = os.environ.get("MLP_TABPFN_IGNORE_LIMITS") == "1"


def _version():
    try:
        import yaml
        from ...config import ROOT
        p = ROOT / "config" / "model_zoo.local.yaml"
        if p.exists():
            v = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("tabpfn_version")
            if v:
                return str(v)
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_VERSION


def _device(force_cpu: bool = False) -> str:
    if force_cpu:
        return "cpu"
    return select_torch_device(min_free_mib=1200.0)


def _check():
    import importlib.util
    if importlib.util.find_spec("tabpfn") is None or importlib.util.find_spec("torch") is None:
        return False, "未安装（需要 pip install tabpfn）"
    w = _weights.find("tabpfn", "reg")
    if w is None:
        return False, "未就绪：缺本地权重（运行 python scripts/install_models.py --tabpfn 一次性下载 TabPFN-2）"
    c = _weights.find("tabpfn", "clf")
    dev = _device()
    return True, f"可用（{dev.upper()} · 本地权重 {w.name}" + (f"、{c.name}）" if c else "；缺分类权重，只能做回归）")


def _new_model(kind: str, n_estimators: int, random_state: int, dev: str):
    _weights.offline_env()
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    cls = TabPFNRegressor if kind == "reg" else TabPFNClassifier
    path = _weights.find("tabpfn", kind)
    if path is None:
        raise RuntimeError("TabPFN 本地权重缺失，拒绝联网下载")
    ignore_limits = EXPERT_IGNORE_LIMITS or (os.environ.get("MLP_TABPFN_IGNORE_LIMITS") == "1")
    kw = dict(n_estimators=n_estimators, random_state=random_state, device=dev,
              ignore_pretraining_limits=ignore_limits, model_path=str(path))
    return cls(**kw)


class _TabPFNLite(BaseEstimator):
    _kind = "reg"

    def __init__(self, n_estimators: int = DEFAULT_N_ESTIMATORS, random_state: int = 42):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=np.float32)
        self.y_train_ = np.asarray(y)
        self.n_features_in_ = self.X_train_.shape[1]
        self._forced_cpu_ = False
        self._fit_inner(force_cpu=False)
        return self

    def _fit_inner(self, force_cpu: bool = False):
        import torch
        use_cpu = force_cpu or bool(getattr(self, "_forced_cpu_", False))
        dev = _device(force_cpu=use_cpu)
        if dev == "cpu":
            torch.set_num_threads(min(8, max(1, (os.cpu_count() or 4) // 2)))
        y = self.y_train_.astype(np.float32) if self._kind == "reg" else self.y_train_
        n_est = self.n_estimators or (8 if (dev == "cuda" or len(self.X_train_) <= 300) else 4)
        try:
            self.model_ = _new_model(self._kind, n_est, self.random_state, dev).fit(self.X_train_, y)
            self._active_device_ = dev
        except Exception as exc:
            if dev == "cuda" and is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self._forced_cpu_ = True
                torch.set_num_threads(min(8, max(1, (os.cpu_count() or 4) // 2)))
                n_cpu = self.n_estimators or (8 if len(self.X_train_) <= 300 else 4)
                self.model_ = _new_model(self._kind, n_cpu, self.random_state, "cpu").fit(self.X_train_, y)
                self._active_device_ = "cpu"
            else:
                raise
        if self._kind == "clf":
            self.classes_ = np.asarray(self.model_.classes_)

    def _ensure(self):
        if getattr(self, "model_", None) is None:
            self._fit_inner(force_cpu=bool(getattr(self, "_forced_cpu_", False)))

    def predict(self, X):
        self._ensure()
        X_arr = np.asarray(X, dtype=np.float32)
        try:
            return self.model_.predict(X_arr)
        except Exception as exc:
            if getattr(self, "_active_device_", "cpu") == "cuda" and is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self._forced_cpu_ = True
                self._fit_inner(force_cpu=True)
                return self.model_.predict(X_arr)
            raise

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("model_", None)
        state.pop("_active_device_", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.model_ = None


class TabPFNRegressorLite(RegressorMixin, _TabPFNLite):
    _kind = "reg"


class TabPFNClassifierLite(ClassifierMixin, _TabPFNLite):
    _kind = "clf"

    def predict_proba(self, X):
        self._ensure()
        X_arr = np.asarray(X, dtype=np.float32)
        try:
            return self.model_.predict_proba(X_arr)
        except Exception as exc:
            if getattr(self, "_active_device_", "cpu") == "cuda" and is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self._forced_cpu_ = True
                self._fit_inner(force_cpu=True)
                return self.model_.predict_proba(X_arr)
            raise


def make_reg(seed=42, *, params=None):
    return TabPFNRegressorLite(random_state=seed, **(params or {}))


def make_clf(seed=42, *, params=None):
    return TabPFNClassifierLite(random_state=seed, **(params or {}))


register(ModelSpec(
    "tabpfn", "TabPFN 表格基础模型", "表格基础模型", make_reg, make_clf,
    en_name="TabPFN", max_n=10000, max_features=500, max_classes=10,
    requires=("tabpfn", "torch"), install="pip install tabpfn", check=_check,
    slow=True, small_data=True, default_for=(REG, CLF),
    note="预训练 Transformer，上下文学习；小样本表现突出、几乎无需调参；模型文件含训练数据",
    reference="Hollmann et al., Nature 637, 319–326 (2025)", since="V2.1",
    complexity_tier=5, cost_hint=4, min_groups=6, is_foundation=True, stores_training_data=True,
    weights_license="TabPFN-2：Prior Labs License（Apache 2.0 + 署名）；2.5 及以上：非商用，需本人登录接受",
    requires_login=False, network=False))
