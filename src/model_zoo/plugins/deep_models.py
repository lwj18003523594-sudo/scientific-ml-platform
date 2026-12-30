# -*- coding: utf-8 -*-
"""深度表格模型 RealMLP、TabM（规范第 9.2 节）与实验插件 KAN（V4.2.0 全量实装 + Blackwell sm_120 守卫）。

核心加固：
1. RealMLP / TabM（pytabkit）：显式接入 ``select_torch_device()`` 实算核验设备，限制 ``n_threads=1`` 遵循单层并行规范，
   并在 fit / predict / predict_proba 全链路内置 CUDA 算子异常或显存不足自动切换 CPU 重试；序列化前统一迁回 CPU。
2. KAN（Kolmogorov–Arnold Network）：实装无外部脆弱依赖的样条基函数 + SiLU 残差边激活网络（支持回归与分类），
   训练自动使用经核验的 GPU/CPU，序列化仅保存纯 NumPy 权重数组（零 torch 对象入包，100% 通过受限反序列化）。
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from ...core.gpu_guard import clear_cuda_cache_safely, is_cuda_runtime_error, select_torch_device
from .. import ModelSpec, register


_SAFE_TORCH_DTYPES = ("float16", "float32", "float64", "bfloat16", "int8", "int16", "int32", "int64", "uint8", "bool")
_SAFE_TORCH_MATH_FNS = (
    "cos", "sin", "tan", "exp", "log", "log1p", "sqrt", "abs", " clamp", "clamp",
    "relu", "silu", "gelu", "tanh", "sigmoid", "mish", "selu", "elu", "softplus",
)
_SAFE_REHYDRATE_PREFIXES = ("pytabkit.", "torch.nn.modules.")


def _dehydrate_pytabkit(obj: Any, memo: dict[int, Any] | None = None) -> Any:
    """将 pytabkit 内部对象图中的 torch 张量/模块、嵌套类（如 HyperGetter）及 AttributeDict 纯净化为受限反序列化白名单结构。"""
    import functools
    import types
    import torch
    if memo is None:
        memo = {}
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, np.ndarray, np.generic)):
        return obj
    if isinstance(obj, functools.partial):
        return functools.partial(
            _dehydrate_pytabkit(obj.func, memo),
            *(_dehydrate_pytabkit(a, memo) for a in obj.args),
            **{k: _dehydrate_pytabkit(v, memo) for k, v in (obj.keywords or {}).items()},
        )
    if isinstance(obj, torch.device):
        return ("__ptk_device__", "cpu")
    if isinstance(obj, torch.dtype):
        dname = str(obj).split(".")[-1]
        return ("__ptk_dtype__", dname if dname in _SAFE_TORCH_DTYPES else "float32")
    if callable(obj) and not isinstance(obj, type):
        mod_n = str(getattr(obj, "__module__", "") or "")
        fn_n = str(getattr(obj, "__name__", "") or "")
        qual_n = str(getattr(obj, "__qualname__", "") or "")
        if ("torch" in mod_n or type(obj).__name__ == "builtin_function_or_method") and fn_n in _SAFE_TORCH_MATH_FNS:
            return ("__ptk_torch_fn__", fn_n)
        if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType)) and "." not in qual_n:
            return obj
    if isinstance(obj, type) and "." not in str(getattr(obj, "__qualname__", "") or ""):
        return obj

    oid = id(obj)
    if oid in memo:
        return memo[oid]

    if isinstance(obj, torch.nn.Parameter):
        res = ("__ptk_param__", obj.detach().cpu().numpy().copy(), bool(obj.requires_grad))
        memo[oid] = res
        return res
    if isinstance(obj, torch.Tensor):
        res = ("__ptk_tensor__", obj.detach().cpu().numpy().copy(), bool(obj.requires_grad))
        memo[oid] = res
        return res
    if isinstance(obj, tuple):
        return tuple(_dehydrate_pytabkit(v, memo) for v in obj)
    if isinstance(obj, list):
        out_l: list[Any] = []
        memo[oid] = out_l
        out_l.extend(_dehydrate_pytabkit(v, memo) for v in obj)
        return out_l
    if isinstance(obj, set):
        return {_dehydrate_pytabkit(v, memo) for v in obj}
    if isinstance(obj, dict):
        if type(obj) is dict:
            out_d: dict[Any, Any] = {}
            memo[oid] = out_d
            for k, v in obj.items():
                out_d[_dehydrate_pytabkit(k, memo)] = _dehydrate_pytabkit(v, memo)
            return out_d
        # AttributeDict / OrderedDict 子类：脱水为纯 dict 并在复水时还原键值与属性访问
        cls = type(obj)
        items = [(_dehydrate_pytabkit(k, memo), _dehydrate_pytabkit(v, memo)) for k, v in obj.items()]
        if cls.__module__ == "collections" and cls.__qualname__ == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict(items)
        return ("__ptk_attrdict__", items)

    cls = type(obj)
    mod_name = str(cls.__module__ or "")
    qual_name = str(cls.__qualname__ or cls.__name__)
    d = getattr(obj, "__dict__", None)
    # 嵌套类（qualname 含 '.' 会触发 pickle 生成被禁用的 builtins.getattr）或 torch.nn.modules.* 统一转为安全描述符
    if "." in qual_name or mod_name.startswith("torch.nn.modules."):
        state_box: dict[Any, Any] = {}
        res_inst = ("__ptk_inst__", mod_name, qual_name, state_box if isinstance(d, dict) else None)
        memo[oid] = res_inst
        if isinstance(d, dict):
            for k, v in d.items():
                state_box[_dehydrate_pytabkit(k, memo)] = _dehydrate_pytabkit(v, memo)
        return res_inst

    if isinstance(d, dict):
        try:
            clone = cls.__new__(cls)
        except TypeError:
            return obj
        memo[oid] = clone
        for k, v in d.items():
            clone.__dict__[k] = _dehydrate_pytabkit(v, memo)
        return clone
    return obj


class _AttrDictCompat(dict):
    """替代 lightning_fabric AttributeDict 的轻量纯 Python 兼容字典。"""
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _rehydrate_pytabkit(obj: Any, memo: dict[int, Any] | None = None) -> Any:
    """将脱水后的纯 NumPy/内置容器结构复原为可推理的 CPU 端 pytabkit 模型图。"""
    import functools
    import importlib
    import torch
    if memo is None:
        memo = {}
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, np.ndarray, np.generic)):
        return obj
    if isinstance(obj, functools.partial):
        return functools.partial(
            _rehydrate_pytabkit(obj.func, memo),
            *(_rehydrate_pytabkit(a, memo) for a in obj.args),
            **{k: _rehydrate_pytabkit(v, memo) for k, v in (obj.keywords or {}).items()},
        )
    oid = id(obj)
    if oid in memo:
        return memo[oid]

    if isinstance(obj, tuple) and len(obj) >= 2 and isinstance(obj[0], str) and obj[0].startswith("__ptk_"):
        tag = obj[0]
        if tag == "__ptk_device__":
            return torch.device("cpu")
        if tag == "__ptk_dtype__":
            dname = obj[1] if obj[1] in _SAFE_TORCH_DTYPES else "float32"
            return getattr(torch, dname)
        if tag == "__ptk_torch_fn__":
            fname = str(obj[1])
            if fname not in _SAFE_TORCH_MATH_FNS:
                raise ValueError(f"不允许的算子函数名：{fname}")
            return getattr(torch, fname, None) or getattr(torch.nn.functional, fname)
        if tag == "__ptk_param__":
            t = torch.from_numpy(np.asarray(obj[1]).copy())
            p = torch.nn.Parameter(t, requires_grad=bool(obj[2]))
            memo[oid] = p
            return p
        if tag == "__ptk_tensor__":
            t = torch.from_numpy(np.asarray(obj[1]).copy())
            if bool(obj[2]):
                t.requires_grad_(True)
            memo[oid] = t
            return t
        if tag == "__ptk_attrdict__":
            ad = _AttrDictCompat()
            memo[oid] = ad
            for k, v in obj[1]:
                ad[_rehydrate_pytabkit(k, memo)] = _rehydrate_pytabkit(v, memo)
            return ad
        if tag == "__ptk_inst__":
            _, mod_name, qual_name, state_d = obj
            if not any(str(mod_name).startswith(pfx) for pfx in _SAFE_REHYDRATE_PREFIXES):
                raise ValueError(f"拒绝复原非白名单模块类：{mod_name}.{qual_name}")
            cur: Any = importlib.import_module(mod_name)
            for part in str(qual_name).split("."):
                cur = getattr(cur, part)
            inst = cur.__new__(cur)
            memo[oid] = inst
            if isinstance(state_d, dict):
                for k, v in state_d.items():
                    inst.__dict__[k] = _rehydrate_pytabkit(v, memo)
            return inst

    if isinstance(obj, tuple):
        return tuple(_rehydrate_pytabkit(v, memo) for v in obj)
    if isinstance(obj, list):
        out_l: list[Any] = []
        memo[oid] = out_l
        out_l.extend(_rehydrate_pytabkit(v, memo) for v in obj)
        return out_l
    if isinstance(obj, set):
        return {_rehydrate_pytabkit(v, memo) for v in obj}
    if isinstance(obj, dict):
        if type(obj) is dict:
            out_d: dict[Any, Any] = {}
            memo[oid] = out_d
            for k, v in obj.items():
                out_d[_rehydrate_pytabkit(k, memo)] = _rehydrate_pytabkit(v, memo)
            return out_d
        from collections import OrderedDict
        if isinstance(obj, OrderedDict):
            od = OrderedDict()
            memo[oid] = od
            for k, v in obj.items():
                od[_rehydrate_pytabkit(k, memo)] = _rehydrate_pytabkit(v, memo)
            return od

    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        memo[oid] = obj
        for k, v in list(d.items()):
            d[k] = _rehydrate_pytabkit(v, memo)
    return obj


class _SafePyTabKitBase(BaseEstimator):
    """为 pytabkit 的 RealMLP / TabM 提供 GPU 算子核验、OOM 自动回退 CPU 与 CPU 安全序列化封装。"""
    _cls_name: str = ""
    _is_clf: bool = False

    def __init__(self, random_state: int = 42, **params: Any):
        self.random_state = random_state
        self.params = dict(params) if params else {}

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        out = {"random_state": self.random_state}
        out.update(self.params)
        return out

    def set_params(self, **params: Any):
        if "random_state" in params:
            self.random_state = params.pop("random_state")
        if "params" in params and isinstance(params["params"], dict):
            self.params = dict(params.pop("params"))
        self.params.update(params)
        return self

    def _make_inner(self, dev: str):
        import pytabkit
        cls = getattr(pytabkit, self._cls_name)
        kw = dict(self.params)
        kw.setdefault("random_state", self.random_state)
        kw.setdefault("n_threads", 1)
        kw["device"] = dev
        return cls(**kw)

    def fit(self, X, y):
        import pandas as pd
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y)
        self.n_features_in_ = X_df.shape[1]
        if self._is_clf:
            self.classes_ = np.unique(y_arr)
        dev = select_torch_device(min_free_mib=1500.0)
        try:
            est = self._make_inner(dev)
            est.fit(X_df, y_arr)
            self._active_device_ = dev
        except Exception as exc:
            if dev == "cuda" and is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                est = self._make_inner("cpu")
                est.fit(X_df, y_arr)
                self._active_device_ = "cpu"
            else:
                raise
        self.model_ = est
        return self

    def _to_df(self, X):
        import pandas as pd
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=np.float32))

    def _ensure_model(self):
        if getattr(self, "model_", None) is None and getattr(self, "_dehydrated_model_", None) is not None:
            self.model_ = _rehydrate_pytabkit(self._dehydrated_model_)
            self._dehydrated_model_ = None
        return self.model_

    def predict(self, X):
        est = self._ensure_model()
        X_df = self._to_df(X)
        try:
            return np.asarray(est.predict(X_df))
        except Exception as exc:
            if is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self.model_ = _rehydrate_pytabkit(_dehydrate_pytabkit(est))
                return np.asarray(self.model_.predict(X_df))
            raise

    def __getstate__(self):
        state = self.__dict__.copy()
        est = state.pop("model_", None)
        if est is not None:
            state["_dehydrated_model_"] = _dehydrate_pytabkit(est)
        state["_active_device_"] = "cpu"
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if getattr(self, "_dehydrated_model_", None) is not None:
            self.model_ = _rehydrate_pytabkit(self._dehydrated_model_)
            self._dehydrated_model_ = None


class SafeRealMLPRegressor(RegressorMixin, _SafePyTabKitBase):
    _cls_name = "RealMLP_TD_Regressor"
    _is_clf = False


class SafeRealMLPClassifier(ClassifierMixin, _SafePyTabKitBase):
    _cls_name = "RealMLP_TD_Classifier"
    _is_clf = True

    def predict_proba(self, X):
        est = self._ensure_model()
        X_df = self._to_df(X)
        try:
            return np.asarray(est.predict_proba(X_df), dtype=float)
        except Exception as exc:
            if is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self.model_ = _rehydrate_pytabkit(_dehydrate_pytabkit(est))
                return np.asarray(self.model_.predict_proba(X_df), dtype=float)
            raise


class SafeTabMRegressor(RegressorMixin, _SafePyTabKitBase):
    _cls_name = "TabM_D_Regressor"
    _is_clf = False


class SafeTabMClassifier(ClassifierMixin, _SafePyTabKitBase):
    _cls_name = "TabM_D_Classifier"
    _is_clf = True

    def predict_proba(self, X):
        est = self._ensure_model()
        X_df = self._to_df(X)
        try:
            return np.asarray(est.predict_proba(X_df), dtype=float)
        except Exception as exc:
            if is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self.model_ = _rehydrate_pytabkit(_dehydrate_pytabkit(est))
                return np.asarray(self.model_.predict_proba(X_df), dtype=float)
            raise


# ---------------------------------------------------------------- KAN（Kolmogorov–Arnold Network）
def _build_kan_module(torch, in_dim: int, out_dim: int, hidden: int, num_grids: int):
    """基于高斯径向样条基（RBF-Spline）+ SiLU 基函数的可微 Kolmogorov–Arnold 网络。"""

    class _KANLayer(torch.nn.Module):
        def __init__(self, d_in: int, d_out: int, n_grid: int):
            super().__init__()
            self.norm = torch.nn.LayerNorm(d_in)
            self.base_linear = torch.nn.Linear(d_in, d_out)
            grid = torch.linspace(-2.5, 2.5, n_grid, dtype=torch.float32)
            self.register_buffer("grid", grid)
            self.inv_denom = float((5.0 / max(n_grid - 1, 1)) ** 2)
            self.spline_weight = torch.nn.Parameter(torch.empty(d_out, d_in * n_grid, dtype=torch.float32))
            torch.nn.init.normal_(self.spline_weight, mean=0.0, std=0.05)

        def forward(self, x):
            xn = self.norm(x)
            base = self.base_linear(torch.nn.functional.silu(xn))
            diff = xn.unsqueeze(-1) - self.grid
            basis = torch.exp(-(diff * diff) / max(self.inv_denom, 1e-6)).reshape(x.shape[0], -1)
            return base + torch.nn.functional.linear(basis, self.spline_weight)

    class _KANNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = _KANLayer(in_dim, hidden, num_grids)
            self.l2 = _KANLayer(hidden, out_dim, num_grids)

        def forward(self, x):
            return self.l2(self.l1(x))

        def spline_l2(self):
            return torch.mean(self.l1.spline_weight ** 2) + torch.mean(self.l2.spline_weight ** 2)

    return _KANNet()


class _KANBase(BaseEstimator):
    _is_clf: bool = False

    def __init__(
        self,
        hidden: int = 24,
        num_grids: int = 8,
        epochs: int = 260,
        lr: float = 8e-3,
        weight_decay: float = 1e-3,
        spline_reg: float = 1e-3,
        random_state: int = 42,
    ):
        self.hidden = hidden
        self.num_grids = num_grids
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.spline_reg = spline_reg
        self.random_state = random_state

    def _fit_on_device(self, X: np.ndarray, y: np.ndarray, dev_str: str):
        import torch
        if dev_str == "cpu":
            torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 2)))
        rs = int(self.random_state) % (2 ** 31)
        torch.manual_seed(rs)
        if dev_str == "cuda":
            torch.cuda.manual_seed_all(rs)
        dev = torch.device(dev_str)

        n, p = X.shape
        self.n_features_in_ = p
        self.x_mean_ = X.mean(0).astype(np.float32)
        sx = X.std(0).astype(np.float32)
        sx[sx < 1e-8] = 1.0
        self.x_scale_ = sx
        Xs = ((X - self.x_mean_) / self.x_scale_).astype(np.float32)
        Xt = torch.tensor(Xs, dtype=torch.float32, device=dev)

        if self._is_clf:
            classes, y_idx = np.unique(y, return_inverse=True)
            self.classes_ = classes
            out_dim = len(classes)
            yt = torch.tensor(y_idx, dtype=torch.long, device=dev)
        else:
            self.y_mean_ = float(np.mean(y))
            self.y_scale_ = float(np.std(y)) or 1.0
            ys = ((y.astype(np.float64) - self.y_mean_) / self.y_scale_).astype(np.float32)
            out_dim = 1
            yt = torch.tensor(ys, dtype=torch.float32, device=dev)

        self.out_dim_ = int(out_dim)
        net = _build_kan_module(torch, p, out_dim, int(self.hidden), int(self.num_grids)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(self.epochs)))

        net.train()
        for _ in range(int(self.epochs)):
            opt.zero_grad()
            out = net(Xt)
            if self._is_clf:
                loss_data = torch.nn.functional.cross_entropy(out, yt)
            else:
                loss_data = torch.mean((out.squeeze(-1) - yt) ** 2)
            loss = loss_data + float(self.spline_reg) * net.spline_l2()
            loss.backward()
            opt.step()
            sched.step()

        net.eval()
        self.state_ = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        self._net = net.to("cpu")

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y).ravel()
        dev = select_torch_device(min_free_mib=512.0)
        try:
            self._fit_on_device(X_arr, y_arr, dev)
        except Exception as exc:
            if dev == "cuda" and is_cuda_runtime_error(exc):
                clear_cuda_cache_safely()
                self._fit_on_device(X_arr, y_arr, "cpu")
            else:
                raise
        return self

    def _ensure_cpu_net(self):
        if getattr(self, "_net", None) is None:
            import torch
            cpu_dev = torch.device("cpu")
            net = _build_kan_module(torch, self.n_features_in_, self.out_dim_, int(self.hidden), int(self.num_grids)).to(cpu_dev)
            net.load_state_dict({k: torch.tensor(v, device=cpu_dev) for k, v in self.state_.items()})
            net.eval()
            self._net = net
        return self._net

    def _forward_np(self, X) -> np.ndarray:
        import torch
        net = self._ensure_cpu_net()
        Xs = ((np.asarray(X, dtype=np.float32) - self.x_mean_) / self.x_scale_).astype(np.float32)
        with torch.no_grad():
            return net(torch.tensor(Xs, dtype=torch.float32, device=torch.device("cpu"))).cpu().numpy()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_net", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._net = None


class KANRegressor(RegressorMixin, _KANBase):
    _is_clf = False

    def predict(self, X):
        raw = self._forward_np(X).reshape(-1)
        return raw.astype(np.float64) * self.y_scale_ + self.y_mean_


class KANClassifier(ClassifierMixin, _KANBase):
    _is_clf = True

    def predict_proba(self, X):
        logits = self._forward_np(X).astype(np.float64)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def _realmlp_reg(seed=42, *, params=None):
    return SafeRealMLPRegressor(random_state=seed, **(params or {}))


def _realmlp_clf(seed=42, *, params=None):
    return SafeRealMLPClassifier(random_state=seed, **(params or {}))


def _tabm_reg(seed=42, *, params=None):
    return SafeTabMRegressor(random_state=seed, **(params or {}))


def _tabm_clf(seed=42, *, params=None):
    return SafeTabMClassifier(random_state=seed, **(params or {}))


def _kan_reg(seed=42, *, params=None):
    return KANRegressor(random_state=seed, **(params or {}))


def _kan_clf(seed=42, *, params=None):
    return KANClassifier(random_state=seed, **(params or {}))


register(ModelSpec("realmlp", "RealMLP 多层感知机", "深度表格模型", _realmlp_reg, _realmlp_clf, en_name="RealMLP",
                   requires=("pytabkit", "torch"), install="pip install pytabkit", slow=True,
                   note="默认参数强的多层感知机；样品 ≥ 200 且 G ≥ 50", reference="Holzmüller et al., NeurIPS 2024",
                   since="V3.0", complexity_tier=5, cost_hint=5, min_groups=50, weights_license="Apache-2.0（代码）"))
register(ModelSpec("tabm", "TabM", "深度表格模型", _tabm_reg, _tabm_clf, en_name="TabM",
                   requires=("pytabkit", "torch"), install="pip install pytabkit", slow=True,
                   note="新一代深度表格模型（参数高效集成）；样品 ≥ 200 且 G ≥ 50",
                   reference="Gorishniy et al., ICLR 2025", since="V3.0", complexity_tier=5, cost_hint=5,
                   min_groups=50, weights_license="Apache-2.0（代码）"))
register(ModelSpec("kan", "KAN（实验）", "实验插件", _kan_reg, _kan_clf, en_name="KAN", requires=("torch",),
                   install="pip install torch（运行 04 可选安装扩展大模型脚本即可）", experimental=True, since="V3.0",
                   complexity_tier=5, cost_hint=3, min_groups=6, stores_training_data=False, network=False,
                   weights_license="Apache-2.0（本平台自研 RBF-Spline 实现）",
                   note="Kolmogorov–Arnold 样条边激活网络；实验插件区，默认关闭，专家模式可开启",
                   reference="Liu et al., arXiv:2404.19756 (2024); ICLR 2025"))
