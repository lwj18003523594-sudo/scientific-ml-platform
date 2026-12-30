# -*- coding: utf-8 -*-
"""界面文案与术语表（UI_DESIGN_SPEC 第 7 节）。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

HERE = Path(__file__).parent
# 文案禁用词（第 7 节）；figure_analysis 的禁用词表另在测试中一并检查
BANNED = ("强大", "完美", "极致", "颠覆", "！", "!")


@lru_cache(maxsize=1)
def _load() -> dict:
    return yaml.safe_load((HERE / "glossary.yaml").read_text(encoding="utf-8")) or {}


def terms() -> dict:
    return dict(_load().get("terms") or {})


def text(key: str, default=None):
    return (_load().get("copy") or {}).get(key, default if default is not None else key)
