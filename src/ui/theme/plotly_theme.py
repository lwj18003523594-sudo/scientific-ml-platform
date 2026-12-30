# -*- coding: utf-8 -*-
"""交互图表（Plotly）主题：与 Mistral AI 界面令牌同源（UI_DESIGN_SPEC 第 4 节末）。论文图不使用本主题。"""
from __future__ import annotations

from . import tokens


def template(dark: bool = False) -> dict:
    p = tokens.DARK if dark else tokens.LIGHT
    font = {"family": tokens.FONT_TEXT, "size": tokens.TYPE["caption"][0], "color": p["text-2"]}
    title_font = {"family": tokens.FONT_TEXT, "size": tokens.TYPE["caption"][0], "color": p["text"]}
    axis = {
        "showgrid": True,
        "gridcolor": p["hairline"],
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": p["border-strong"],
        "ticks": "outside",
        "ticklen": 4,
        "tickcolor": p["border-strong"],
        "tickfont": font,
        "title": {"font": title_font, "standoff": 10},
    }
    return {"layout": {
        "font": font,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "colorway": [p["brand-blue"], p["ink-solid"], p["sakura"], p["ok"], p["warn"]],
        "xaxis": axis,
        "yaxis": axis,
        "margin": {"l": 52, "r": 20, "t": 26, "b": 46},
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": p["cream-soft"],
            "bordercolor": p["cream-border"],
            "font": {"family": tokens.FONT_TEXT, "size": tokens.UI_SCALE["ctl"], "color": p["text"]},
        },
        "legend": {"font": font, "bgcolor": "rgba(0,0,0,0)"},
    }}


def colors(dark: bool = False) -> dict:
    p = dict(tokens.DARK if dark else tokens.LIGHT)
    # 交互曲线主色采用 Mistral 日落橙，副色为暖金琥珀，兼顾科研辨识度与暖调视觉统一
    p["accent"] = p["brand-blue"]
    p["accent-soft"] = p["mist-soft"]
    return p
