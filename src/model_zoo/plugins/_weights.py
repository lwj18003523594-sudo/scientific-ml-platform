# -*- coding: utf-8 -*-
"""基础模型权重的本地查找（规范第 9.2、9.5 节）：只从本地加载，运行时不得静默联网。

权重目录：<仓库>/weights/<模型>/（或环境变量 MLP_WEIGHTS），由 scripts/install_models.py 一次性下载，
布局为 weights/<模型>/reg/*.ckpt 与 weights/<模型>/clf/*.ckpt。缺权重时插件显示「未就绪」。

V3.2.1：find() 增加 kind 参数。原实现只按文件名排序取第一个，回归与分类检查点放在同一目录时
（如 tabpfn-v2-classifier… 排在 tabpfn-v2-regressor… 前面）回归任务会拿到分类检查点。
"""
from __future__ import annotations

import os
from pathlib import Path

PATTERNS = ("*.ckpt", "*.pt", "*.pth", "*.safetensors", "*.bin")
_KIND_WORD = {"reg": "regressor", "clf": "classifier"}


def weights_root() -> Path:
    from ...config import ROOT
    return Path(os.environ.get("MLP_WEIGHTS") or (ROOT / "weights"))


def _hits(d: Path, patterns) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        out += sorted(p for p in d.rglob(pat) if ".cache" not in p.relative_to(d).parts)
    return out


def find(model: str, kind: str | None = None, patterns=PATTERNS) -> Path | None:
    """返回 <权重根>/<model> 下的检查点。kind = "reg" / "clf" 时只返回对应任务的检查点：
    先找 <model>/<kind>/ 子目录，再找文件名含 regressor / classifier（且不含另一个词）的文件；都没有时返回 None。"""
    d = weights_root() / model
    if not d.is_dir():
        return None
    if kind is None:
        hits = _hits(d, patterns)
        return hits[0] if hits else None
    sub = d / kind
    if sub.is_dir():
        hits = _hits(sub, patterns)
        if hits:
            return hits[0]
    want, other = _KIND_WORD[kind], _KIND_WORD["clf" if kind == "reg" else "reg"]
    hits = [p for p in _hits(d, patterns)
            if (kind == "reg" and "clf" not in p.relative_to(d).parts)
            or (kind == "clf" and "reg" not in p.relative_to(d).parts)]
    for p in hits:                                   # 文件名写明任务的优先
        name = p.name.lower()
        if want in name and other not in name:
            return p
    for p in hits:                                   # 用户自己放入、文件名不含任务词的检查点
        name = p.name.lower()
        if want not in name and other not in name:
            return p
    return None


def offline_env():
    """禁止第三方库在运行时下载（HuggingFace / TabPFN 自动下载）。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TABPFN_DISABLE_AUTO_DOWNLOAD"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
