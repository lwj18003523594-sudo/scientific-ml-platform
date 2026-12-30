# -*- coding: utf-8 -*-
"""主题注入（UI_DESIGN_SPEC 第 8.1 节）：每次页面渲染只在这里注入一次全局 CSS。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from . import tokens

HERE = Path(__file__).parent


@lru_cache(maxsize=4)
def build_css(mode: str = "system") -> str:
    base = (HERE / "tokens.css").read_text(encoding="utf-8")
    comp = (HERE / "components.css").read_text(encoding="utf-8")
    return base + "\n" + tokens.forced_css(mode) + "\n" + comp


def inject(mode: str = "system") -> None:
    import streamlit as st
    st.html(f"<style>{build_css(mode)}</style>")
