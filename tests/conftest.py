# -*- coding: utf-8 -*-
import os
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

ACC = ROOT / "data" / "acceptance"


def pytest_configure(config):
    config.addinivalue_line("markers", "legacy: V2.1 回归脚本包装（python scripts/run_all.py 的同一批测试）")
    config.addinivalue_line("markers", "slow: 运行时间较长的验收测试")
    config.addinivalue_line("markers", "ui: Streamlit AppTest 界面测试")


@pytest.fixture
def ws(tmp_path):
    """隔离的工作区（账本、运行目录、数据集都写到临时目录）。"""
    return str(tmp_path / "ws")


@pytest.fixture(scope="session")
def fast_policy():
    """测试用政策覆盖：减少换种与调参次数（判定规则不变）。"""
    return {"selection.stability_seeds": 2, "selection.tune_max_configs": 4, "sample_tiers.n_repeats": 2,
            "selection.loo_reference_max_n": 0,
            "planner.extra_default_reg": ["et", "knn", "enet", "pls"],
            "planner.extra_default_clf": ["et", "knn"]}


@pytest.fixture(scope="session")
def tiny_policy():
    """后台任务 / 模型包测试：只比较少量快速模型（判定规则不变）。"""
    return {"selection.stability_seeds": 0, "sample_tiers.n_repeats": 2, "selection.loo_reference_max_n": 0,
            "planner.baseline_reg": ["ridge", "rf", "knn"], "planner.extra_default_reg": ["et", "svr"],
            "planner.gp_max_rows": 0, "planner.baseline_clf": ["logit", "rf"], "planner.extra_default_clf": []}


def acc(name):
    return next(p for p in ACC.iterdir() if p.name.startswith(name))
