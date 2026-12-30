# -*- coding: utf-8 -*-
"""工作区（数据、账本、运行目录的根）。

V3.1：从 pipeline.py 挪到这个轻量模块。界面每一页都要用到工作区，而 pipeline 会连带导入 scikit-learn 与
全部模型（约 2 秒）；单独成模块后，首页第一次打开不必等这些重模块。pipeline 仍然导出 Workspace，
``from src.core.pipeline import Workspace`` 的写法照常可用。
"""
from __future__ import annotations

import os
from pathlib import Path

from .data.store import DatasetStore
from .ledger import Ledger
from .policy import ROOT


class Workspace:
    def __init__(self, root=None):
        self.root = Path(root) if root else Path(os.environ.get("MLP_WORKSPACE") or ROOT)
        self.ledger_path = self.root / "ledger" / "ledger.sqlite"
        self.runs = self.root / "runs"
        self.datasets = DatasetStore(self.root / "data" / "datasets")
        self.runs.mkdir(parents=True, exist_ok=True)

    def ledger(self) -> Ledger:
        return Ledger(self.ledger_path)
