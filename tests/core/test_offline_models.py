# -*- coding: utf-8 -*-
"""E10（规范第 15 节）：断网；无本地权重时基础模型显示「未就绪」且平台照常运行；任何时候都不访问云端推理。

「有权重时 TabICLv2 与 TabPFN 正常」：V3.2.1 起本机已装 torch 与本地权重（scripts/install_models.py），
由 test_foundation_models_run_offline_with_local_weights 在断网条件下实测；没有权重的机器上该项自动跳过。
"""
import importlib.util
import re
from pathlib import Path

import pytest

import src.model_zoo as Z

ROOT = Path(__file__).resolve().parents[2]
FOUNDATION = ("tabicl", "tabpfn")


@pytest.fixture
def no_weights(tmp_path, monkeypatch):
    """假装 tabicl / tabpfn / torch 已安装，但权重目录为空。"""
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name in ("tabicl", "tabpfn", "torch") else real(name, *a, **k))
    (tmp_path / "w").mkdir()
    monkeypatch.setenv("MLP_WEIGHTS", str(tmp_path / "w"))
    monkeypatch.setattr(Z, "_STATUS_CACHE", {})
    return tmp_path / "w"


def test_e10_missing_weights_shows_not_ready(no_weights):
    for key in FOUNDATION:
        ok, why = Z.status(key)
        assert not ok, key
        assert why.startswith("未就绪"), (key, why)
        assert "install_models.py" in why                 # 引导到一次性下载脚本（用户确认后联网）


def test_e10_not_ready_models_are_left_out_and_others_remain(no_weights):
    keys = {s.key for s in Z.for_task(Z.REG)}
    assert not keys & set(FOUNDATION)
    assert {"ridge", "rf"} <= keys                          # 平台照常运行：其他模型仍在候选池


def test_e10_weights_found_locally_only(no_weights):
    from src.model_zoo.plugins import _weights
    (no_weights / "tabicl").mkdir()
    (no_weights / "tabicl" / "m.ckpt").write_bytes(b"0")
    assert _weights.find("tabicl") == no_weights / "tabicl" / "m.ckpt"
    Z._STATUS_CACHE.clear()
    assert Z.status("tabicl")[0]


def test_weights_find_picks_checkpoint_for_task(no_weights):
    """V3.2.1：回归与分类检查点同在一个目录时，按任务取对应的那个（原实现按文件名排序取第一个，回归会拿到分类权重）。"""
    from src.model_zoo.plugins import _weights
    d = no_weights / "tabpfn"
    d.mkdir()
    (d / "tabpfn-v2-classifier.ckpt").write_bytes(b"0")
    (d / "tabpfn-v2-regressor.ckpt").write_bytes(b"0")
    assert _weights.find("tabpfn", "reg").name == "tabpfn-v2-regressor.ckpt"
    assert _weights.find("tabpfn", "clf").name == "tabpfn-v2-classifier.ckpt"
    # install_models.py 的布局：weights/<模型>/reg/ 与 clf/ 子目录
    e = no_weights / "tabicl"
    (e / "reg").mkdir(parents=True)
    (e / "clf").mkdir()
    (e / "reg" / "a.ckpt").write_bytes(b"0")
    (e / "clf" / "b.ckpt").write_bytes(b"0")
    assert _weights.find("tabicl", "reg") == e / "reg" / "a.ckpt"
    assert _weights.find("tabicl", "clf") == e / "clf" / "b.ckpt"
    # 只有分类权重时，回归任务不得拿到它
    f = no_weights / "only_clf"
    f.mkdir()
    (f / "x-classifier.ckpt").write_bytes(b"0")
    assert _weights.find("only_clf", "reg") is None


def test_foundation_wrappers_do_not_pickle_network():
    """模型包只存训练数据，不存 torch 网络（torch 不在受限反序列化白名单内）。"""
    import pickle

    import numpy as np
    from src.model_zoo.plugins.tabicl_model import TabICLRegressorLite
    from src.model_zoo.plugins.tabpfn_model import TabPFNRegressorLite
    for cls in (TabICLRegressorLite, TabPFNRegressorLite):
        m = cls()
        m.X_train_, m.y_train_, m.model_ = np.zeros((3, 2), np.float32), np.zeros(3), object()
        back = pickle.loads(pickle.dumps(m))
        assert back.model_ is None and back.X_train_.shape == (3, 2)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="需要 torch 与本地权重")
def test_foundation_models_run_offline_with_local_weights(tmp_path, monkeypatch):
    """装好包与权重后（scripts/install_models.py）：断网（拦截所有套接字连接）下回归可训练、可存包、读回逐值一致。"""
    import socket

    import numpy as np
    from src.core import packages as P
    from src.model_zoo.plugins import _weights
    ready = [k for k in FOUNDATION if _weights.find(k, "reg") is not None]
    if not ready:
        pytest.skip("本机没有本地权重")

    def _blocked(*a, **k):
        raise AssertionError("基础模型运行时尝试联网")
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 4))
    y = X[:, 0] - X[:, 1]
    for k in ready:
        m = Z.get(k).make_reg(1).fit(X[:18], y[:18])
        p = m.predict(X[18:])
        info = P.write_package(tmp_path / f"{k}.mlpkg", objects={"m": m}, manifest={}, workspace=tmp_path)
        _, objs = P.load_package(info.path, workspace=tmp_path)
        assert np.array_equal(objs["m"].predict(X[18:]), p), k


def test_e10_no_model_uses_network_and_no_cloud_client():
    assert all(not s.network for s in Z.all_specs())
    src = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "src").rglob("*.py"))
    assert not re.search(r"^\s*(import|from)\s+tabpfn_client", src, re.M)   # 永不调用 tabpfn-client（云端推理）
