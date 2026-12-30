# -*- coding: utf-8 -*-
"""TabICLv2 —— 开放权重的表格基础模型（V3.0 新增，V4.2 增强 Blackwell sm_120 设备守卫与 CPU 自动回退）

只从本地检查点加载（<工作区>/weights/tabicl/*.ckpt），关闭自动下载；缺权重时「未就绪」。
模型文件含训练数据（上下文学习），stores_training_data=True。
许可证与离线可用性见 docs/MODEL_WATCHLIST.md。参考：Qu et al., arXiv:2602.11139 (2026)。
"""
from __future__ import annotations

import importlib.util
import inspect
import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from ...core.gpu_guard import clear_cuda_cache_safely, is_cuda_runtime_error, select_torch_device
from .. import ModelSpec, register
from . import _weights


def _check():
    if importlib.util.find_spec("tabicl") is None or importlib.util.find_spec("torch") is None:
        return False, "未安装（需要 pip install tabicl）"
    w = _weights.find("tabicl", "reg")
    if w is None:
        return False, "未就绪：缺本地检查点（运行 python scripts/install_models.py --tabicl 一次性下载）"
    c = _weights.find("tabicl", "clf")
    dev = select_torch_device(min_free_mib=1200.0)
    return True, f"可用（{dev.upper()} · 本地检查点 {w.name}" + (f"、{c.name}）" if c else "；缺分类检查点，只能做回归）")


_MODEL_CACHE: dict[tuple[str, str, str], tuple[object, dict, object]] = {}


def _make_cached_cls(base_cls, kind: str, dev: str):
    """按 (任务, 路径, 设备) 复用同一进程内已加载的冻结权重，防止 GPU/CPU 检查点混用并加速交叉验证。"""
    class _CachedTabICL(base_cls):
        def _load_model(self) -> None:
            key = (kind, str(self.model_path or ""), str(dev))
            hit = _MODEL_CACHE.get(key)
            if hit is not None:
                self.model_, self.model_config_, self.model_path_ = hit
                return
            super()._load_model()
            if getattr(self, "model_", None) is not None:
                _MODEL_CACHE[key] = (self.model_, getattr(self, "model_config_", None),
                                     getattr(self, "model_path_", None))
    _CachedTabICL.__name__ = base_cls.__name__
    return _CachedTabICL


class _TabICLLite(BaseEstimator):
    _kind = "reg"

    def __init__(self, random_state: int = 42, n_estimators: int | None = None):
        self.random_state = random_state
        self.n_estimators = n_estimators

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, np.float32)
        self.y_train_ = np.asarray(y)
        self.n_features_in_ = self.X_train_.shape[1]
        self._forced_cpu_ = False
        self._fit_inner(force_cpu=False)
        return self

    def _build_and_fit(self, dev: str):
        _weights.offline_env()
        import tabicl
        import torch
        if dev == "cpu":
            torch.set_num_threads(min(8, max(1, (os.cpu_count() or 4) // 2)))
        ck = _weights.find("tabicl", self._kind)
        if ck is None:
            raise RuntimeError("TabICLv2 本地检查点缺失，拒绝联网下载")
        base_cls = getattr(tabicl, "TabICLRegressor" if self._kind == "reg" else "TabICLClassifier")
        cls = _make_cached_cls(base_cls, self._kind, dev)
        n_est = self.n_estimators or (8 if (dev == "cuda" or len(self.X_train_) <= 300) else 4)
        kw = dict(random_state=self.random_state, n_estimators=n_est,
                  model_path=str(ck), allow_auto_download=False, kv_cache=True)
        try:
            sig = inspect.signature(base_cls.__init__).parameters
            if "device" in sig:
                kw["device"] = dev
        except (TypeError, ValueError):
            kw["device"] = dev
        try:
            est = cls(**kw)
        except TypeError:
            kw.pop("kv_cache", None)
            est = cls(**kw)
        est.fit(self.X_train_, self.y_train_)
        return est

    def _fit_inner(self, force_cpu: bool = False):
        use_cpu = force_cpu or bool(getattr(self, "_forced_cpu_", False))
        dev = "cpu" if use_cpu else select_torch_device(min_free_mib=1200.0)
        try:
            self.model_ = self._build_and_fit(dev)
            self._active_device_ = dev
        except Exception as exc:
            if dev == "cuda" and is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self._forced_cpu_ = True
                self.model_ = self._build_and_fit("cpu")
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
        X_arr = np.asarray(X, np.float32)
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


class TabICLRegressorLite(RegressorMixin, _TabICLLite):
    _kind = "reg"


class TabICLClassifierLite(ClassifierMixin, _TabICLLite):
    _kind = "clf"

    def predict_proba(self, X):
        self._ensure()
        X_arr = np.asarray(X, np.float32)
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
    return TabICLRegressorLite(random_state=seed, **(params or {}))


def make_clf(seed=42, *, params=None):
    return TabICLClassifierLite(random_state=seed, **(params or {}))


register(ModelSpec(
    "tabicl", "TabICLv2 表格基础模型", "表格基础模型", make_reg, make_clf, en_name="TabICLv2",
    requires=("tabicl", "torch"), install="pip install tabicl", check=_check, slow=True, small_data=True,
    max_n=50000, max_features=500, max_classes=10,
    note="开放权重的表格基础模型，免调参；默认基础模型；模型文件含训练数据",
    reference="Qu et al., arXiv:2602.11139 (2026)", since="V3.0",
    complexity_tier=5, cost_hint=4, min_groups=6, is_foundation=True, stores_training_data=True,
    capabilities=frozenset({"native_missing"}), weights_license="见 docs/MODEL_WATCHLIST.md（开放权重）",
    network=False))
