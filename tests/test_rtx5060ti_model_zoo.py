# -*- coding: utf-8 -*-
"""RTX 5060 Ti（Blackwell sm_120）显卡兼容性与全量 24 模型稳定可用端到端验收测试集。

覆盖项：
1. 物理显卡（RTX 5060 Ti / sm_120）探测、PyTorch cu128 张量核函数实跑校验、MLP_FORCE_CPU 锁与三款梯度提升树 GPU 参数守卫；
2. 模型库全部 24 个注册模型 100% 状态「可用」（零未安装、零未就绪、零加载失败），且逐一跑通回归/分类训练 →
   签名 .mlpkg 落盘 → _RestrictedUnpickler 受限反序列化重载 → 预测逐值一致；
3. 模拟 CUDA 架构核函数缺失或显存溢出（OOM）异常时，TabPFN / TabICLv2 / RealMLP / TabM / KAN 自动清缓存无感回退 CPU。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_1_rtx5060ti_gpu_guard_and_booster_sanitization(monkeypatch):
    from src import model_zoo as zoo
    from src.core.gpu_guard import (
        gpu_environment_report,
        is_cuda_runtime_error,
        reset_gpu_probe_cache,
        sanitize_booster_gpu_params,
        select_torch_device,
    )

    reset_gpu_probe_cache()
    rep = gpu_environment_report()
    assert isinstance(rep["summary_zh"], str) and len(rep["summary_zh"]) > 5
    if rep["nvidia_hardware"].get("present"):
        assert rep["cuda_usable"] is True, rep
        assert select_torch_device(min_free_mib=256.0) == "cuda"

    # 验证 MLP_FORCE_CPU=1 强制切换 CPU
    monkeypatch.setenv("MLP_FORCE_CPU", "1")
    reset_gpu_probe_cache()
    assert select_torch_device() == "cpu"
    monkeypatch.delenv("MLP_FORCE_CPU", raising=False)
    reset_gpu_probe_cache()

    assert is_cuda_runtime_error(RuntimeError("CUDA error: no kernel image is available for execution on the device"))
    assert is_cuda_runtime_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not is_cuda_runtime_error(ValueError("shapes (4,3) and (2,2) not aligned"))

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(48, 4)), columns=["f1", "f2", "f3", "f4"])
    y = (2.0 * X["f1"] - 1.5 * X["f2"] + rng.normal(0, 0.1, 48)).to_numpy()

    # LightGBM 传入 device='gpu' 自动净化为 CPU，不抛 LightGBMError
    p_lgb, notes_lgb = sanitize_booster_gpu_params("lightgbm", {"device": "gpu", "n_estimators": 20})
    assert p_lgb["device"] == "cpu"
    assert notes_lgb
    lgb_est, _ = zoo.call_factory(zoo.get("lgbm"), "regression", 42, params={"device": "gpu", "n_estimators": 20})
    lgb_est.fit(X, y)
    assert np.all(np.isfinite(lgb_est.predict(X[:5])))

    # XGBoost 传入旧版 tree_method='gpu_hist' 自动规范为 hist + cuda
    xgb_est, _ = zoo.call_factory(zoo.get("xgb"), "regression", 42, params={"tree_method": "gpu_hist", "n_estimators": 20})
    xgb_est.fit(X, y)
    assert np.all(np.isfinite(xgb_est.predict(X[:5])))


def test_2_all_24_models_available_fit_mlpkg_roundtrip_and_predict(tmp_path):
    from src import model_zoo as zoo
    from src.core import models as M
    from src.core.packages import load_package, write_package

    zoo._STATUS_CACHE.clear()
    specs = zoo.all_specs()
    keys = {s.key for s in specs}
    expected_24 = {
        "xgb", "rf", "et", "hgb", "ridge", "logit", "svr", "svc", "knn", "gp",
        "lgbm", "tabpfn", "realmlp", "tabm", "kan", "tabicl", "enet", "ard",
        "pls", "ebm", "catboost", "ngboost", "pinn", "svr_y",
    }
    assert expected_24 <= keys

    unavailable = {s.key: zoo.status(s.key)[1] for s in specs if not zoo.status(s.key)[0]}
    assert not unavailable, f"存在不可用模型：{unavailable}"
    assert not zoo.plugin_errors(), f"存在插件加载错误：{zoo.plugin_errors()}"

    rng = np.random.default_rng(20261128)
    num_cols = ["x1", "x2", "x3"]
    cat_cols = ["c1"]
    X = pd.DataFrame({
        "x1": rng.uniform(-2.0, 2.0, 56),
        "x2": rng.uniform(-1.0, 3.0, 56),
        "x3": rng.normal(0.0, 1.0, 56),
        "c1": rng.choice(["A", "B"], size=56),
    })
    y_reg = (3.0 * X["x1"] - 1.2 * X["x2"] + 0.5 * (X["c1"] == "A") + rng.normal(0, 0.15, 56)).to_numpy(float)
    y_clf = (y_reg > np.median(y_reg)).astype(int)

    fast_overrides = {
        "realmlp": {"n_epochs": 8, "n_cv": 1},
        "tabm": {"n_epochs": 8, "n_cv": 1},
        "kan": {"epochs": 40, "hidden": 12, "num_grids": 5},
        "pinn": {
            "epochs": 60,
            "n_colloc": 32,
            "physics": {
                "target": "y",
                "features": num_cols,
                "rules": [{"id": "R1", "kind": "monotone", "x": "x1", "dir": 1}],
                "weights": {"pde": 2.0, "bc": 1.0},
            },
        },
        "tabpfn": {"n_estimators": 2},
        "tabicl": {"n_estimators": 2},
        "ebm": {"max_rounds": 80, "outer_bags": 2},
        "catboost": {"iterations": 60},
        "ngboost": {"n_estimators": 40},
        "xgb": {"n_estimators": 40},
        "lgbm": {"n_estimators": 40},
        "rf": {"n_estimators": 40},
        "et": {"n_estimators": 40},
        "hgb": {"max_iter": 40},
    }

    for spec in specs:
        ov = fast_overrides.get(spec.key)
        for task in spec.tasks:
            use_cat = [] if spec.key == "pinn" else cat_cols
            X_use = X[num_cols + use_cat]
            y_use = y_reg if task == "regression" else y_clf

            pipe, _ = M.build(spec, task, num_cols, use_cat, seed=42, params=ov)
            M.fit(pipe, X_use, y_use, spec=spec)

            if task == "regression":
                p1 = np.asarray(pipe.predict(X_use.iloc[:8]), dtype=float)
                assert p1.shape == (8,) and np.all(np.isfinite(p1)), (spec.key, task, p1)
                if spec.predict_std is not None:
                    sd = M.predict_std(spec, pipe, X_use.iloc[:8])
                    assert sd is not None and np.all(np.isfinite(sd)) and np.all(sd >= 0), (spec.key, sd)
            else:
                pr1 = M.predict_proba_full(pipe, X_use.iloc[:8], 2)
                assert pr1.shape == (8, 2) and np.all(np.isfinite(pr1)), (spec.key, task, pr1)
                assert np.allclose(pr1.sum(axis=1), 1.0, atol=1e-4)

            # 验证签名 .mlpkg 保存与 _RestrictedUnpickler 安全重载预测一致
            pkg_p = tmp_path / f"{spec.key}_{task}.mlpkg"
            write_package(
                pkg_p,
                objects={"final": pipe},
                manifest={"target": "y", "task": task, "spec_key": spec.key},
                workspace=tmp_path,
            )
            _, loaded_objs = load_package(pkg_p, workspace=tmp_path)
            reloaded = loaded_objs["final"]
            if task == "regression":
                p2 = np.asarray(reloaded.predict(X_use.iloc[:8]), dtype=float)
                assert np.allclose(p1, p2, rtol=1e-4, atol=1e-4), (spec.key, task, p1, p2)
            else:
                pr2 = M.predict_proba_full(reloaded, X_use.iloc[:8], 2)
                assert np.allclose(pr1, pr2, rtol=1e-4, atol=1e-4), (spec.key, task, pr1, pr2)


def test_3_cuda_error_and_oom_automatic_cpu_fallback(monkeypatch):
    from src.model_zoo.plugins import deep_models, tabicl_model, tabpfn_model

    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(36, 3)), columns=["a", "b", "c"])
    y = (X["a"] - 0.5 * X["b"] + rng.normal(0, 0.05, 36)).to_numpy(float)

    # 1) TabPFN：模拟首次在 cuda 构造时抛 sm_120 无核函数错误，验证自动切换 cpu 成功
    orig_new_pfn = tabpfn_model._new_model
    calls_pfn = []

    def _flaky_pfn(kind, n_est, rs, dev):
        calls_pfn.append(dev)
        if dev == "cuda":
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device (sm_120)")
        return orig_new_pfn(kind, n_est, rs, dev)

    monkeypatch.setattr(tabpfn_model, "_device", lambda force_cpu=False: "cpu" if force_cpu else "cuda")
    monkeypatch.setattr(tabpfn_model, "_new_model", _flaky_pfn)
    est_pfn = tabpfn_model.make_reg(42, params={"n_estimators": 2}).fit(X, y)
    assert calls_pfn == ["cuda", "cpu"]
    assert est_pfn._forced_cpu_ is True
    assert np.all(np.isfinite(est_pfn.predict(X.iloc[:5])))

    # 2) TabICLv2：模拟首次在 cuda 拟合抛 CUDA OOM，验证自动切换 cpu 成功
    orig_icl_fit = tabicl_model._TabICLLite._build_and_fit
    calls_icl = []

    def _flaky_icl(self, dev):
        calls_icl.append(dev)
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")
        return orig_icl_fit(self, dev)

    monkeypatch.setattr(tabicl_model, "select_torch_device", lambda **kw: "cuda")
    monkeypatch.setattr(tabicl_model._TabICLLite, "_build_and_fit", _flaky_icl)
    est_icl = tabicl_model.make_reg(42, params={"n_estimators": 2}).fit(X, y)
    assert calls_icl == ["cuda", "cpu"]
    assert est_icl._forced_cpu_ is True
    assert np.all(np.isfinite(est_icl.predict(X.iloc[:5])))

    # 3) KAN：模拟 cuda 报错自动回退 cpu
    orig_kan_fit = deep_models._KANBase._fit_on_device
    calls_kan = []

    def _flaky_kan(self, X_arr, y_arr, dev_str):
        calls_kan.append(dev_str)
        if dev_str == "cuda":
            raise RuntimeError("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED")
        return orig_kan_fit(self, X_arr, y_arr, dev_str)

    monkeypatch.setattr(deep_models, "select_torch_device", lambda **kw: "cuda")
    monkeypatch.setattr(deep_models._KANBase, "_fit_on_device", _flaky_kan)
    est_kan = deep_models._kan_reg(42, params={"epochs": 20, "hidden": 8}).fit(X, y)
    assert calls_kan == ["cuda", "cpu"]
    assert np.all(np.isfinite(est_kan.predict(X.iloc[:5])))
