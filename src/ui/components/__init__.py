# -*- coding: utf-8 -*-
"""界面组件（UI_DESIGN_SPEC 第 4 节）。页面只调用这里的函数，不写原始 CSS 或 HTML（第 8.2 节）。

本文件是全站唯一使用 ``st.html`` 的地方之一（另一处是 theme.inject 的全局样式）；
组件只拼接 tokens 里定义的类名，不出现颜色值和字号（U1）。
所有显示的结论文字和数字都由调用方从账本 / 内核结果传入，组件不生成描述（第 5.3 节、第 8.5 节）。
"""
from __future__ import annotations

import html
import numbers
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st

from ..copy import terms, text
from ..theme.tokens import GRADE_STATE

ASSETS = Path(__file__).resolve().parents[1] / "assets"
_E = html.escape


# ---------------------------------------------------------------- 基础
def _html(s: str) -> None:
    st.html(s)


def icon(name: str, cls: str = "") -> str:
    return f'<span class="mi {cls}" aria-hidden="true">{_E(name)}</span>'


def term(word: str, label: str | None = None) -> str:
    """专业词：虚下划线 + 悬停约一秒出现白话解释（浏览器原生提示）。"""
    tip = terms().get(word)
    shown = _E(label or word)
    return f'<abbr class="mlp-term" title="{_E(tip)}">{shown}</abbr>' if tip else shown


def with_terms(s: str) -> str:
    """把一句已转义的话中第一次出现的术语加上解释。"""
    # 先用占位符标记，最后统一替换：否则后面的术语会被替换进前一个术语解释的 title 属性里，破坏 HTML；
    # 长词优先，避免短词抢先命中长词的一部分
    out = _E(s)
    marks = []
    for w in sorted(terms(), key=len, reverse=True):
        ew = _E(w)
        if ew in out:
            out = out.replace(ew, f"\x00{len(marks)}\x00", 1)
            marks.append(term(w))
    for i, m in enumerate(marks):
        out = out.replace(f"\x00{i}\x00", m)
    return out


def page_header(
    title: str,
    lead: str | None = None,
    tooltip: str | None = None,
    inline: bool = False,
    eyebrow: str | None = None,
) -> None:
    tip = f' title="{_E(tooltip)}"' if tooltip else ""
    cls = "mlp-page-head inline" if inline else "mlp-page-head"
    eb = f'<div class="mlp-eyebrow">{_E(eyebrow)}</div>' if eyebrow else ""
    _html(f'<div class="{cls}">{eb}<h1 class="mlp-title"{tip}>{_E(title)}</h1>'
          + (f'<p class="mlp-lead">{with_terms(lead)}</p>' if lead else "") + "</div>")


def sunset_divider() -> None:
    """Mistral 标志性日落渐变收尾横带（纯令牌，无散落颜色）。"""
    _html('<div class="mlp-sunset-bar" aria-hidden="true"></div>')


def kpi_bar(items: list[tuple[str, str, str]]) -> None:
    """四列自适应暖奶油摘要指标条：[(标签, 核心值, 副说明), ...]。"""
    if not items:
        return
    cells = "".join(
        f'<div class="mlp-kpi-cell"><div class="kl">{_E(str(lbl))}</div>'
        f'<div class="kv">{_E(str(val))}</div>'
        + (f'<div class="ks">{_E(str(sub))}</div>' if sub else "")
        + "</div>"
        for lbl, val, sub in items
    )
    _html(f'<div class="mlp-kpi-bar">{cells}</div>')


def section(title: str, center: bool = False) -> None:
    cls = "mlp-title2 center" if center else "mlp-title2"
    _html(f'<h2 class="{cls}">{_E(title)}</h2>')


def heading(title: str, extra_html: str = "") -> None:
    """卡片标题（Headline）；extra_html 只接受本模块生成的片段（如 badge_html）。"""
    _html(f'<h3 class="mlp-headline">{_E(title)}</h3>{extra_html}')


def question(q: str, hint: str, step_text: str | None = None) -> None:
    """一键分析中的居中提问标题（第 5.2 节）。"""
    sp = f'<div class="mlp-q-step">{_E(step_text)}</div>' if step_text else ""
    _html(f'<div class="mlp-q-head">{sp}<h1 class="mlp-q-title">{_E(q)}</h1>'
          f'<p class="mlp-q-hint">{_E(hint)}</p></div>')


def caption(s: str) -> None:
    _html(f'<p class="mlp-caption">{with_terms(s)}</p>')


def body(s: str) -> None:
    _html(f'<p class="mlp-body">{with_terms(s)}</p>')


def bullets(items: list) -> None:
    """要点列表（建议、补测项）：一项一行，行距与正文一致。"""
    if items:
        _html('<ul class="mlp-list">' + "".join(f"<li>{with_terms(x)}</li>" for x in items) + "</ul>")


# ---------------------------------------------------------------- 按钮
def primary(label: str, key: str, **kw) -> bool:
    """主按钮：每屏只有一个（U2）；Ctrl+Enter 触发；执行中由调用方用 busy() 显示「正在分析…」。"""
    return st.button(label, key=key, type="primary", shortcut="ctrl+enter", **kw)


def secondary(label: str, key: str, **kw) -> bool:
    return st.button(label, key=key, type="secondary", **kw)


def param_slider_input(
    label: str,
    min_value: float | int,
    max_value: float | int,
    default: float | int,
    step: float | int = 1,
    *,
    key: str,
    fmt: str | None = None,
) -> float | int:
    """滑块 + 精确数值输入框双向同步组件：支持拖动实时预览，也支持直接键入精确数值。"""
    is_int = (
        isinstance(min_value, int)
        and isinstance(max_value, int)
        and isinstance(step, int)
    )

    def _cast(val):
        clamped = min(max(float(val), float(min_value)), float(max_value))
        return int(round(clamped)) if is_int else round(clamped, 6)

    sl_k = f"{key}__sl"
    num_k = f"{key}__num"
    if key not in st.session_state:
        init_v = _cast(default)
        st.session_state[key] = init_v
        st.session_state[sl_k] = init_v
        st.session_state[num_k] = init_v
    else:
        cur_v = _cast(st.session_state[key])
        st.session_state[key] = cur_v
        if st.session_state.get(sl_k) != cur_v:
            st.session_state[sl_k] = cur_v
        if st.session_state.get(num_k) != cur_v:
            st.session_state[num_k] = cur_v

    def _sync_from_sl():
        v = _cast(st.session_state[sl_k])
        st.session_state[key] = v
        st.session_state[num_k] = v

    def _sync_from_num():
        v = _cast(st.session_state[num_k])
        st.session_state[key] = v
        st.session_state[sl_k] = v

    if fmt is None:
        if is_int:
            num_fmt = "%d"
        else:
            import math
            dec = max(1, -math.floor(math.log10(max(float(step), 1e-6)) + 1e-9))
            num_fmt = f"%.{dec}f"
    else:
        num_fmt = fmt

    min_v = int(min_value) if is_int else float(min_value)
    max_v = int(max_value) if is_int else float(max_value)
    step_v = int(step) if is_int else float(step)

    with st.container(key=f"pctl_{key}"):
        c_lbl, c_num = st.columns([1.72, 0.88], vertical_alignment="center", gap="small")
        with c_lbl:
            _html(f'<div class="mlp-pctl-lbl" title="{_E(label)}">{_E(label)}</div>')
        with c_num:
            with st.container(key=f"pnum_{key}"):
                st.number_input(
                    label,
                    min_value=min_v,
                    max_value=max_v,
                    step=step_v,
                    format=num_fmt,
                    key=num_k,
                    label_visibility="collapsed",
                    on_change=_sync_from_num,
                )
        st.slider(
            label,
            min_value=min_v,
            max_value=max_v,
            step=step_v,
            format=num_fmt,
            key=sl_k,
            label_visibility="collapsed",
            on_change=_sync_from_sl,
        )
    return st.session_state[key]


def link(label: str, key: str, **kw) -> bool:
    return st.button(label, key=key, type="tertiary", **kw)


@contextmanager
def busy(label: str = "正在分析…"):
    with st.spinner(label, show_time=True):
        yield


def download_file(label: str, path, key: str, file_name: str | None = None, **kw) -> None:
    """下载按钮：文件内容在点击时才读取（V3.0 每次刷新都把整个结果包读进内存再发给浏览器，
    结果包几十 MB 时每一次点击都要卡几秒）；点击下载不触发页面重跑（V3.1）。"""
    p = Path(path)
    st.download_button(label, data=lambda: p.read_bytes(), file_name=file_name or p.name, key=key,
                       on_click="ignore", **kw)


# ---------------------------------------------------------------- 首页
@lru_cache(maxsize=8)
def _asset(name: str) -> str:
    """仓库内的静态 SVG，进程内只读一次盘（V3.1）。"""
    return (ASSETS / name).read_text(encoding="utf-8")


def first_time(key: str) -> bool:
    """本次会话里第一次出现返回 True（之后返回 False）：入场动画只播一次（V3.1）。"""
    seen = st.session_state.setdefault("_mlp_seen", set())
    if key in seen:
        return False
    seen.add(key)
    return True


def hero(animate: bool = True) -> None:
    svg = _asset("hero.svg")
    # st.html 会净化掉 SVG；主视觉用 markdown 的 HTML 通道（内容是仓库内的静态 SVG，不含用户输入）
    # 用 div 而不是 p：markdown 容器里 p 的正文字号规则优先级更高，会把 Display 压成正文字号
    cls = "mlp-hero" + ("" if animate else " mlp-static")
    st.markdown(
        f'<section class="{cls}"><div class="mlp-eyebrow">双阳极喷涂物理演化 · 科研机器学习工作台</div>'
        f'<div class="mlp-display" role="heading" aria-level="1">{_E(text("hero_title"))}</div>'
        f'<div class="mlp-lead">{_E(text("hero_sub"))}</div>{svg}</section>',
        unsafe_allow_html=True,
    )


def features(animate: bool = True) -> None:
    cards = "".join(f'<div class="mlp-card mlp-feature">{icon(i, "mi-lg")}<h3 class="mlp-headline">{_E(t)}</h3>'
                    f'<p>{_E(d)}</p></div>' for i, t, d in text("features", []))
    _html(f'<div class="mlp-grid3{"" if animate else " mlp-static"}">{cards}</div>')


def empty_state(message: str, button: str | None = None, key: str | None = None) -> bool:
    svg = _asset("empty.svg")
    # 插图是仓库内的静态 SVG；st.html 会净化掉 SVG，所以与首页主视觉一样走 markdown 通道。文字已转义
    st.markdown(f'<div class="mlp-empty">{svg}<div class="msg">{_E(message)}</div></div>', unsafe_allow_html=True)
    if button and key:
        c = st.columns([1, 1, 1])[1]
        with c:
            return primary(button, key, width="stretch")
    return False


def skeleton(lines: int = 4) -> None:
    rows = '<i class="big"></i>' + "".join(f'<i class="{"w80" if k % 2 else "w60"}"></i>' for k in range(lines))
    _html(f'<div class="mlp-card mlp-skel" aria-busy="true" aria-label="正在加载">{rows}</div>')


# ---------------------------------------------------------------- 提示（三句话）
_KIND_ICON = {"ok": "check_circle", "warn": "warning", "stop": "block", "info": "info"}


def notice(what: str, meaning: str = "", action: str = "", kind: str = "info") -> None:
    """页面内提示一律三句：发生了什么、意味着什么、怎么做（SPEC 第 8.9 节）。"""
    rest = " ".join(x for x in (meaning, action) if x)
    _html(f'<div class="mlp-notice {kind}" role="{"alert" if kind == "stop" else "status"}">'
          f'<div class="what">{icon(_KIND_ICON.get(kind, "info"))}<span>{with_terms(what)}</span></div>'
          + (f'<div class="rest">{with_terms(rest)}</div>' if rest else "") + "</div>")


def toast(msg: str) -> None:
    st.toast(msg)


# ---------------------------------------------------------------- 分步条
def stepper(steps: list, now: int) -> None:
    parts = []
    for i, s in enumerate(steps):
        cls = "done" if i < now else ("now" if i == now else "")
        dot = icon("check") if i < now else str(i + 1)
        parts.append(f'<span class="mlp-step {cls}" aria-current="{"step" if i == now else "false"}">'
                     f'<span class="dot">{dot}</span>{_E(s)}</span>')
    sep = '<span class="mlp-step-sep" aria-hidden="true"></span>'
    _html(f'<nav class="mlp-stepper" aria-label="一键分析步骤">{sep.join(parts)}</nav>')


# ---------------------------------------------------------------- 数据医生
_LEVEL = {"must": ("error", "stop", "必须处理"), "should": ("warning", "warn", "建议处理"), "info": ("info", "info", "供参考")}
_ORDER = {"must": 0, "should": 1, "info": 2}


def doctor_list(issues: list, row_to_excel=None, limit: int = 30) -> None:
    if not issues:
        _html(f'<div class="mlp-card"><div class="mlp-allgood">{icon("check_circle")}数据可以用了</div>'
              '<p class="mlp-caption">没有发现看得出来的问题。抄错但恰好合理的数值，只能靠双人录入或回查原文发现。</p></div>')
        return
    items = []
    for i in sorted(issues, key=lambda x: _ORDER.get(x.level, 3))[:limit]:
        ic, cls, lv = _LEVEL.get(i.level, _LEVEL["info"])
        loc = ""
        if i.rows and row_to_excel:
            rows = "、".join(str(row_to_excel(r)) for r in list(i.rows)[:5])
            extra = f"（共 {len(i.rows)} 行）" if len(i.rows) > 5 else ""
            loc = f'<div class="loc">{icon("my_location", "")} 第 {rows} 行{extra}' + (f" · {_E(str(i.column))} 列" if i.column else "") + "</div>"
        items.append(f'<li>{icon(ic, cls)}<div><div class="q"><span class="mlp-caption">{lv}</span> · {_E(i.what)}</div>'
                     f'<div class="a">{_E(i.action)}</div>{loc}</div></li>')
    more = f'<p class="mlp-caption">另有 {len(issues) - limit} 项未列出。</p>' if len(issues) > limit else ""
    _html(f'<div class="mlp-card"><ul class="mlp-doctor">{"".join(items)}</ul>{more}</div>')


# ---------------------------------------------------------------- 可信度徽章
def grade_state(g: dict) -> str:
    return GRADE_STATE.get((g or {}).get("grade", "D"), "stop")


def badge_html(g: dict | None) -> str:
    g = g or {}
    st_ = grade_state(g)
    ic = {"ok": "verified", "warn": "error", "stop": "block"}[st_]
    return f'<span class="mlp-badge {st_}">{icon(ic)}可信度 {_E(str(g.get("label", "—")))}</span>'


def badge(g: dict | None) -> None:
    _html(badge_html(g))


def status_pill(state: str, label: str) -> None:
    """轻量语义状态徽章（ok / warn / stop / info），严格复用令牌与 .mlp-badge 类（U1/U3）。"""
    st_ = state if state in ("ok", "warn", "stop", "info") else "info"
    ic = {"ok": "check_circle", "warn": "warning", "stop": "cancel", "info": "info"}[st_]
    _html(f'<span class="mlp-badge {st_}">{icon(ic)}{_E(str(label))}</span>')


def gate_badges(gates: dict | None) -> None:
    """CAE 物理门控 G1–G5 徽章条（绿 PASS / 红 FAIL / 灰未测），仅使用令牌类。"""
    if not gates:
        caption("暂无门控明细。")
        return
    pills = []
    for code, info in gates.items():
        if not isinstance(info, dict):
            continue
        passed = bool(info.get("pass"))
        st_txt = str(info.get("status") or ("pass" if passed else "fail")).upper()
        cls = "ok" if passed else ("warn" if st_txt == "MISSING" else "stop")
        ic = "check_circle" if passed else ("help" if cls == "warn" else "cancel")
        lbl = str(info.get("label_zh") or code)
        det = str(info.get("detail") or "")
        tip = f' title="{_E(det)}"' if det else ""
        pills.append(f'<span class="mlp-badge {cls}"{tip}>{icon(ic)}{_E(lbl)} · {_E(st_txt)}</span>')
    _html('<div class="mlp-row">' + " ".join(pills) + "</div>")


def run_row(g: dict | None, title: str, when: str) -> None:
    """「最近的项目」一行：徽章 + 标题 + 时间，同一行内对齐。"""
    _html(f'<div class="mlp-row">{badge_html(g)}<div class="txt"><div class="t">{_E(title)}</div>'
          f'<div class="mlp-caption">{_E(when)}</div></div></div>')


def grade_badge(g: dict | None, key: str, with_badge: bool = True) -> None:
    """徽章 + 「为什么是这一档」：列出决定等级的门判定（来自内核）。
    结论卡里已经有徽章时 with_badge=False，只放「为什么」入口，避免同一屏出现两个徽章。"""
    g = g or {}
    def _why():
        label = f"为什么是可信度 {g.get('label', '—')}" if not with_badge else "为什么是这一档"
        with st.popover(label, type="tertiary", icon=":material/help:", key=f"why_{key}"):
            st.write(g.get("text", ""))
            for r in g.get("reasons") or ["各道可靠门均已通过。"]:
                st.write("· " + r)
    if not with_badge:
        _why()
        return
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    with c1:
        _html(badge_html(g))
    with c2:
        _why()


# ---------------------------------------------------------------- 指标数字（滚动到终值）
def _odometer(s: str) -> str:
    out = []
    for ch in s:
        if ch.isdigit():
            digits = "".join(f"<i>{k}</i>" for k in range(10))
            out.append(f'<span class="mlp-odo" aria-hidden="true"><span style="--d:{ch}">{digits}</span></span>')
        else:
            out.append(f'<span aria-hidden="true">{_E(ch)}</span>')
    return "".join(out)


def metric_html(value: str, unit: str, label: str, compare: str = "", animate: bool = True) -> str:
    v = _odometer(value) if animate and re.search(r"\d", value or "") else _E(value or "—")
    return (f'<div class="mlp-metric"><div class="v" aria-label="{_E(label)} {_E(value)} {_E(unit)}">{v}'
            f'<span class="u">{_E(unit)}</span></div><div class="k">{with_terms(label)}'
            + (f" · {_E(compare)}" if compare else "") + "</div></div>")


def metric_grid(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(metric_html(v, u, k, animate=False) for v, u, k in items)
    _html(f'<div class="mlp-metrics">{cards}</div>')


def metric(value: str, unit: str, label: str, compare: str = "") -> None:
    """单个指标数字（预测页随滑块实时更新，不做滚动动画）。"""
    _html(f'<div class="mlp-metrics">{metric_html(value, unit, label, compare, animate=False)}</div>')


# ---------------------------------------------------------------- 结论卡（第 5.3 节）
def conclusion_card(g: dict, claim: str, alert: str | None, metrics: list, reason: list, nexts: list,
                    demo_line: str | None = None, animate: bool = True) -> None:
    """g：内核等级；claim / alert / reason / nexts：内核与账本里的原句；metrics：[(数值文本, 单位, 标签, 对比)]。
    C / D 档：顶部状态色条 + 明确的话，不播放揭晓动画（U6）。
    animate=False：同一张卡在本次会话里已经揭晓过，直接显示终态（V3.1，避免切换目标时反复等动画）。"""
    st_ = grade_state(g)
    letter = (g or {}).get("grade", "D")
    calm = letter in ("C", "D")
    animate = animate and not calm
    cls = f"mlp-conc {st_ if calm else ''} " + ("mlp-reveal" if animate else "")
    bar = '<div class="bar" aria-hidden="true"></div>' if calm else ""
    al = (f'<div class="alert l1" role="alert">{icon("warning" if letter == "C" else "block")}<span>{_E(alert)}</span></div>'
          if calm and alert else "")
    demo = f'<div class="alert l1">{icon("science")}<span>{_E(demo_line)}</span></div>' if demo_line else ""
    mets = "".join(metric_html(v, u, k, c, animate=animate) for v, u, k, c in metrics if v and v != "—")
    rs = "".join(f"<p>{with_terms(x)}</p>" for x in reason)
    nx = "".join(f"<li>{_E(x)}</li>" for x in nexts)
    _html(f'<article class="{cls.strip()}" data-grade="{_E(letter)}">{bar}{al}{demo}'
          f'<div class="head l1">{badge_html(g)}</div>'
          f'<p class="claim l1">{with_terms(claim)}</p>'
          + (f'<div class="mlp-metrics l2">{mets}</div>' if mets else "")
          + f'<div class="why l3"><div><h4>推荐的模型和原因</h4>{rs}</div><div><h4>下一步建议</h4><ul>{nx}</ul></div></div>'
          "</article>")


# ---------------------------------------------------------------- 时间线（S1–S8）
def timeline(stages: list, now: int, say: str | None = None) -> None:
    lis = []
    for i, (code, name, plain) in enumerate(stages):
        cls = "done" if i < now else ("now" if i == now else "")
        ic = "check_circle" if i < now else ("progress_activity" if i == now else "radio_button_unchecked")
        extra = f'<span class="say">{_E(say or plain)}</span>' if i == now else ""
        lis.append(f'<li class="{cls}">{icon(ic)}<div>{_E(code)} · {_E(name)}{extra}</div></li>')
    _html(f'<div class="mlp-card"><ol class="mlp-timeline" aria-live="polite">{"".join(lis)}</ol></div>')


# ---------------------------------------------------------------- 预测：范围刻度
def range_bar(vmin: float, vmax: float, lo: float, hi: float, value: float) -> None:
    span = (vmax - vmin) or 1.0
    a, b = (lo - vmin) / span * 100, (hi - vmin) / span * 100
    inside = lo <= value <= hi
    _html(f'<div class="mlp-range" aria-hidden="true"><span class="cov" style="left:{a:.1f}%;width:{b - a:.1f}%"></span></div>'
          + (f'<div class="mlp-range-note">已测范围 {lo:.4g} – {hi:.4g}</div>' if inside else
             f'<div class="mlp-range-note out">{icon("warning")} 超出已测范围 {lo:.4g} – {hi:.4g}</div>'))


def domain_dot(state: str, label: str) -> None:
    _html(f'<p class="mlp-caption"><span class="mlp-dot {state}" aria-hidden="true"></span>{_E(label)}</p>')


# ---------------------------------------------------------------- 表格
def table(df, key: str | None = None, select: bool = False, height: int | None = None, **kw):
    """无竖线、行高 44、数字右对齐等宽；超过 20 行默认折叠（第 4 节）。"""
    import pandas as pd
    df = pd.DataFrame(df)
    n = len(df)
    args = dict(hide_index=True, width="stretch", row_height=44, key=key, **kw)
    if select:
        args.update(on_select="rerun", selection_mode="single-row")
    data = df
    if n and df.isna().to_numpy().any():
        # Streamlit 把空值单元格显示成「None」。含空值的数字列改为文字列：空值写「—」、数字原样，
        # 并保持右对齐（只改显示，不改账本原值）
        data = df.copy()
        if data.columns.duplicated().any():
            seen_cols: dict[str, int] = {}
            dedup = []
            for c in data.columns:
                sc = str(c)
                k = seen_cols.get(sc, 0)
                seen_cols[sc] = k + 1
                dedup.append(sc if k == 0 else f"{sc} ({k + 1})")
            data.columns = dedup
        cfg = dict(args.pop("column_config", None) or {})
        for idx in range(data.shape[1]):
            c = data.columns[idx]
            col = data.iloc[:, idx]
            if not col.isna().any():
                continue
            vals = col.dropna()
            if len(vals) and all(isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) for v in vals):
                data.isetitem(idx, [("—" if pd.isna(v) else f"{v:.10g}") for v in col])
                cfg.setdefault(c, st.column_config.TextColumn(alignment="right"))
            else:
                data.isetitem(idx, col.astype(object).where(col.notna(), "—"))
        args["column_config"] = cfg
    if n > 20 and not select:
        with st.expander(f"共 {n} 行，展开查看"):
            return st.dataframe(data, **args)
    # 行数少时按行数定高，不留半行空白（表头 + 每行 44px + 上下边框）；可勾选大表封顶 600px
    default_h = min(44 * (n + 1) + 2, 600) if n else "auto"
    return st.dataframe(data, height=height or default_h, **args)


# ---------------------------------------------------------------- 布局容器
@contextmanager
def action_bar(why: str | None = None, lead: str | None = None, ratio: tuple[float, float] = (2.0, 1.0)):
    """底部浮动操作栏：只在有待执行操作时出现，放唯一主按钮；左侧写明为什么（lead 加粗，如「下一步」）。"""
    with st.container(key="actionbar"):
        c1, c2 = st.columns(list(ratio), vertical_alignment="center")
        with c1:
            if why:
                b = f"<b>{_E(lead)}</b>：" if lead else ""
                _html(f'<div class="mlp-why">{b}{with_terms(why)}</div>')
        with c2:
            yield


@contextmanager
def sheet(key: str):
    with st.container(key=f"sheet_{key}"):
        yield


@contextmanager
def drawer(name: str = "main"):
    """列表 + 右侧详情抽屉：详情从右侧滑入（250ms），不跳转页面；Esc 关闭。
    每个列表的抽屉用自己的键（V3.1：同一页两个列表同时打开详情时，V3.0 会因重复键出错）。"""
    with st.container(key=f"drawer_{name}"):
        yield


def glossary_grid(terms_dict: dict) -> None:
    """术语双栏卡片网格：消除整页单列靠左排布造成的右侧大面积留白。"""
    cards = "".join(
        f'<div class="mlp-gloss-item"><div class="gt">{_E(str(k))}</div>'
        f'<p class="gd">{_E(str(v))}</p></div>'
        for k, v in (terms_dict or {}).items()
    )
    _html(f'<div class="mlp-glossary">{cards}</div>')


def selection_view(raw_text: str) -> None:
    """把长段选择说明拆成「核心推荐摘要 + 其余候选模型双栏明细」，彻底解决密排文字墙问题。"""
    s = (raw_text or "").strip()
    if not s:
        body("本目标被拦截，没有进行模型选择。")
        return
    sents = [p.strip() for p in s.split("。") if p.strip()]
    lead_sents = []
    rejected = []
    for sent in sents:
        if sent.startswith("未选"):
            rest = sent[2:].strip()
            if "：" in rest:
                m_name, why = rest.split("：", 1)
                rejected.append((m_name.strip(), why.strip() + "。"))
            else:
                lead_sents.append(sent + "。")
        elif "未参与排名：" in sent:
            m_name, why = sent.split("未参与排名：", 1)
            rejected.append((m_name.strip(), "未参与排名：" + why.strip() + "。"))
        else:
            lead_sents.append(sent + "。")
    lead_html = f'<div class="mlp-sel-lead">{with_terms(" ".join(lead_sents))}</div>' if lead_sents else ""
    rej_html = ""
    if rejected:
        items = "".join(
            f'<div class="mlp-sel-item"><div class="sm">{_E(m)}</div><p class="sr">{_E(w)}</p></div>'
            for m, w in rejected
        )
        rej_html = f'<div class="mlp-sel-sub">其余候选模型未入选原因（共 {len(rejected)} 项）</div><div class="mlp-sel-grid">{items}</div>'
    _html(lead_html + rej_html)


def evo_flow_banner(items: list[tuple[str, str, str, str]]) -> None:
    """五阶段颗粒喷涂演化概览条：[(图标名, 阶段名, 核心指标值, 简短说明), ...]。"""
    cards = "".join(
        f'<div class="mlp-evo-step">{icon(ic)}<div class="et">{_E(title)}</div>'
        f'<div class="ev">{_E(val)}</div><p class="ed">{_E(desc)}</p></div>'
        for ic, title, val, desc in items
    )
    _html(f'<div class="mlp-evo-flow">{cards}</div>')


def splat_cards(cards_data: list[dict]) -> None:
    """细粉 d10 / 中位粉 d50 / 粗粉 d90 撞击基体与铺展形态三等分对比卡。"""
    state_map = {"disk": "ok", "semi_molten": "warn", "splashed": "warn", "unmelted": "stop", "overheated": "stop"}
    ic_map = {"ok": "verified", "warn": "warning", "stop": "block"}
    blocks = []
    for d in cards_data:
        st_ = state_map.get(d.get("regime_code", ""), "warn")
        bdg = f'<span class="mlp-badge {st_}">{icon(ic_map[st_])}{_E(str(d["splat_regime"]))}</span>'
        kpis = "".join(
            f'<div class="skpi"><b>{_E(str(v))}</b><span>{_E(str(k))}</span></div>'
            for k, v in d.get("kpis", [])
        )
        blocks.append(
            f'<div class="mlp-splat-card"><div class="sh">{_E(str(d["title"]))}</div>'
            f'{bdg}<div class="skpis">{kpis}</div></div>'
        )
    _html(f'<div class="mlp-splat-grid">{"".join(blocks)}</div>')


def spray_animation(sim: dict, dark: bool = False) -> None:
    """五阶段等离子喷涂（送粉/送丝）射流颗粒群飞行 + 7/8 球体核壳剖面 + 撞击层片三维实时交互视窗。"""
    import json
    from ..theme import tokens as T

    pal = T.DARK if dark else T.LIGHT
    n_tot = len(sim["z_mm"])
    idx_L = int(sim["idx_impact"])
    # 采样包含精确撞击截面 idx_impact，确保 z = L_mm 处 Tab ③ 与 Tab ④ 数值 100% 同源无插值偏差（X-1 / I-7）
    idxs = range(idx_L+1)
    z_sub = [float(sim["z_mm"][i]) for i in idxs]

    traj_payload = {}
    for k in ("d10", "d50", "d90"):
        tr = sim["trajectories"][k]
        tr_prof = tr.get("Tr_profile_C")
        traj_payload[k] = {
            "diam": [round(float(tr["diameter_um"][i]),4) for i in idxs],
            "Tp": [round(float(tr["Tp_C"][i]), 1) for i in idxs],
            "Tsurf": [round(float(tr["Tp_surf_C"][i]), 1) for i in idxs],
            "Tcore": [round(float(tr["Tp_core_C"][i]), 1) for i in idxs],
            "Tr": (
                [[round(float(v), 1) for v in tr_prof[i]] for i in idxs]
                if tr_prof is not None
                else []
            ),
            "Tg": [round(float(tr["Tg_C"][i]), 0) for i in idxs],
            "ug": [round(float(tr["ug_m_s"][i]), 1) for i in idxs],
            "Bi": [round(float(tr["Bi"][i]), 3) for i in idxs],
            "vp": [round(float(tr["vp_m_s"][i]), 1) for i in idxs],
            "y_mm": [round(float(tr["y_mm"][i]), 2) for i in idxs] if "y_mm" in tr else [0.0] * len(idxs),
            "fm": [round(float(tr["melt_fraction"][i]), 4) for i in idxs],
            "fm_m": [round(float(tr.get("melt_fraction_mass", tr["melt_fraction"])[i]), 4) for i in idxs],
            "core": [round(float(tr["core_ratio"][i]), 3) for i in idxs],
            "crust": [round(float(tr.get("crust_ratio", np.zeros(n_tot))[i]), 3) for i in idxs],
            "deg": [round(float(tr["deg_fraction"][i]), 3) for i in idxs],
            "fox": [round(float(tr.get("oxide_fraction", np.zeros(n_tot))[i]), 4) for i in idxs],
            "q_MW": [round(float(tr.get("q_net_MW_m2", np.zeros(n_tot))[i]), 2) for i in idxs],
            "vi": [round(float(tr.get("v_front_um_ms", np.zeros(n_tot))[i]), 2) for i in idxs],
            "sc": [str(tr.get("state_codes", ["S0"] * n_tot)[i]) for i in idxs],
            "t_ms": [round(float(tr["time_ms"][i]), 7) for i in idxs],
        }
    imp_payload = {}
    for k in ("d10", "d50", "d90"):
        im = sim["impacts"][k]
        tr_k = sim["trajectories"][k]
        imp_payload[k] = {
            "d_um": im["d_um"],
            "d_fin": im.get("d_final_um", im["d_um"]),
            "vn": im.get("impact_vn_m_s", im["impact_velocity_m_s"]),
            "vt": im.get("impact_vt_m_s", 0.0),
            "y_mm": im.get("impact_y_mm", 0.0),
            "Tsurf": im["surface_temp_C"],
            "Tunc": im.get("surface_temp_unc_C", 80),
            "Tcore": im["core_temp_C"],
            "xi": im["spread_factor"],
            "xi_liq": im.get("spread_factor_liquid", im["spread_factor"]),
            "xi_band": list(im.get("spread_factor_band", (im["spread_factor"], im["spread_factor"]))),
            "fm": im["melt_fraction_pct"] / 100.0,
            "fm_m": im.get("melt_fraction_mass_pct", im["melt_fraction_pct"]) / 100.0,
            "fm_band": list(im.get("melt_fraction_band_pct", (im["melt_fraction_pct"], im["melt_fraction_pct"]))),
            "core_r": im["unmelted_core_ratio_pct"] / 100.0,
            "crust_r": im.get("resolid_crust_ratio_pct", 0.0) / 100.0,
            "fox": im.get("oxide_mass_pct", 0.0) / 100.0,
            "D_um": im["splat_diameter_um"],
            "h_um": im["splat_thickness_um"],
            "Hc_um": im.get("center_height_um", im["splat_thickness_um"]),
            "K": im["Sommerfeld_K"],
            "Kc": im["critical_Kc"],
            "tsol_us": im["solidification_time_us"],
            "tsol_band": list(im.get("solidification_bounds_us", (im["solidification_time_us"], im["solidification_time_us"]))),
            "Tint_C": im.get("interface_temp_C", sim["substrate_temp_C"]),
            "Tmin_c_C": im.get("contact_temp_min_C", sim["substrate_temp_C"]),
            "bonded": bool(im.get("is_bonded", True)),
            "unresolved": bool(im.get("unresolved")),
            "deposits": im["deposition_possible"],
            "hits": bool(tr_k.get("hits_substrate", True)),
            "stokes": tr_k.get("stokes_impaction", 5.0),
            "regime": im["splat_regime"],
            "code": im["regime_code"],
        }
    meta = sim.get("metadata", {})
    inv = sim.get("invariants", {})
    pl = sim["plasma"]
    ct = sim["coating_tendency"]
    payload = {
        "meta": {
            "fidelity": meta.get("fidelity_level", "L0"),
            "radial": meta.get("radial_thermal_level", "R2"),
            "cal": meta.get("calibration_status", "文献基准"),
            "ver": meta.get("model_version", "v3.5"),
            "hash": meta.get("config_hash", ""),
            "inv_ok": bool(inv.get("all_passed", True)),
            "inv_txt": f"{inv.get('passed_count', 14)}/{inv.get('total_count', 14)}",
        },
        "powder_key": sim["powder"]["key"],
        "powder_name": sim["powder"]["name_zh"],
        "is_metal": sim["powder"]["category"] != "氧化物陶瓷",
        "Tm": sim["powder"]["melting_temp_C"],
        "Tdeg": sim["powder"]["degradation_temp_C"],
        "L_mm": sim["spray_distance_mm"],
        "Tsub_C": sim["substrate_temp_C"],
        "Tex_C": pl["exit_temp_C"],
        "P_gross_kW": pl["gross_power_kW"],
        "P_eff_kW": pl["effective_power_kW"],
        "eta": pl["thermal_efficiency"],
        "Ma_0": pl.get("exit_mach", 0.5),
        "restrike_kHz": pl.get("restrike_freq_kHz", 4.0),
        "restrike_amp": pl.get("restrike_amp_pct", 12.0) / 100.0,
        "q_jet_W_cm2": pl.get("substrate_jet_heat_flux_W_cm2", 120.0),
        "spot_y_mm": ct.get("spot_offset_y_mm", 0.0),
        "feed_mode": sim["feeding"]["key"],
        "is_wire": bool(sim.get("is_wire", False)),
        "wire_info": sim.get("wire_info"),
        "stages": pl.get("stage_balance"),
        "torch_label": sim["torch"]["label"],
        "torch_key":sim["torch"]["key"],
        "arch":sim["torch"]["arch"],
        "z_start":sim["feeding"]["z0_mm"],
        "bore":sim["torch"]["nozzle_mm"],
        "binder":sim["powder"]["category"]=="金属陶瓷",
        "win": None if ct.get("screen_blocked") else ct["recommended_distance_window_mm"],
        "win_note": ct.get("window_note", "normal"),
        "z_mm": z_sub,
        "traj": traj_payload,
        "impacts": imp_payload,
    }
    tpl = _asset("spray_anim.html")
    doc = (
        tpl.replace("__SURFACE__", pal["surface"])
        .replace("__SURFACE2__", pal["surface-2"])
        .replace("__HAIRLINE__", pal["hairline"])
        .replace("__TEXT__", pal["text"])
        .replace("__TEXT2__", pal["text-2"])
        .replace("__ACCENT__", pal["brand-blue"])
        .replace("__ACCENT_SOFT__", pal["mist-soft"])
        .replace("__ACCENT_TEXT__", pal["brand-blue-text"])
        .replace("__SIM_JSON__", json.dumps(payload, ensure_ascii=False).replace("<",r"\u003c"))
    )
    with st.container(key="spray_stage"):
        if hasattr(st, "iframe"):
            st.iframe(doc, height=718)
        else:
            import streamlit.components.v1 as stc
            stc.html(doc, height=718, scrolling=True)


def brand(version: str | None = None) -> None:
    ver = f'<span class="mlp-ver">V{_E(version)}</span>' if version else ""
    _html(f'<div class="mlp-brand"><span class="mlp-brand-mark" aria-hidden="true">{icon("insights")}</span>'
          f'<span>{_E(text("app_name"))}</span>{ver}</div>')


def job_ring(progress: float) -> str:
    return f'<span class="mlp-ring" style="--p:{max(0, min(100, int(progress * 100)))}" role="img" aria-label="后台任务进度 {int(progress * 100)}%"></span>'


def ring(progress: float) -> None:
    _html(job_ring(progress))


KEYS_JS = """
<script>
(function(){
  const doc = window.parent && window.parent.document ? window.parent.document : document;
  try { doc.documentElement.lang = 'zh-CN'; } catch (e) {}
  if (doc.__mlpKeys) return; doc.__mlpKeys = true;
  doc.addEventListener('keydown', function(e){
    const tag = (e.target && e.target.tagName || '').toLowerCase();
    const typing = tag === 'input' || tag === 'textarea' || (e.target && e.target.isContentEditable);
    if (e.key === '/' && !typing) {
      const s = Array.from(doc.querySelectorAll('[class*="st-key-search_"] input')).find(x => x.offsetParent !== null);
      if (s) { e.preventDefault(); s.focus(); }
    }
    if (e.key === 'Escape') {
      const c = Array.from(doc.querySelectorAll('[class*="st-key-drawerclose_"] button')).find(x => x.offsetParent !== null);
      if (c) { c.click(); }
    }
  });
  const EXACT = {
    'Rerun': '重新加载',
    'Settings': '界面设置',
    'Print': '打印页面',
    'Record a screencast': '录制屏幕',
    'About': '关于平台',
    'Clear cache': '清除缓存',
    'Deploy': '部署',
    'No results': '无匹配项',
    'Choose an option': '请选择',
    'Choose options': '请选择（可多选）',
    'Select...': '请选择',
    'Copy to clipboard': '复制内容',
    'Copied': '已复制',
    'Search': '搜索',
    'Download as CSV': '导出 CSV',
    'Fullscreen': '全屏查看',
    'Exit fullscreen': '退出全屏',
    'Drag and drop file here': '把 Excel 或 CSV 拖到这里',
    'Browse files': '或者选择文件',
    'Clear value': '清空已选',
    'Clear all': '清空全部',
    'Close': '关闭',
    'Appearance': '外观',
    'Wide mode': '宽屏模式',
    'Run on save': '保存后自动刷新',
    'Choose app theme, colors and fonts': '选择应用主题与外观',
    'Theme': '主题',
    'Use system setting': '跟随系统',
    'Light': '浅色',
    'Dark': '深色'
  };
  function localizeRoot(root){
    if (!root || !root.querySelectorAll) return;
    const sels = [
      '[data-testid="stMainMenuPopover"] span, [data-testid="stMainMenuPopover"] div',
      '[data-testid="stDialog"] h1, [data-testid="stDialog"] h2, [data-testid="stDialog"] h3, [data-testid="stDialog"] label, [data-testid="stDialog"] span, [data-testid="stDialog"] p',
      '[data-baseweb="popover"] li, [data-baseweb="popover"] div',
      '[data-testid="stBaseButton-headerNoPadding"]',
      '[data-testid="stCodeCopyButton"]',
      '[data-testid="stElementToolbarButton"]'
    ].join(',');
    root.querySelectorAll(sels).forEach(function(el){
      for (const attr of ['aria-label', 'title']) {
        const av = el.getAttribute(attr);
        if (av && EXACT[av.trim()]) el.setAttribute(attr, EXACT[av.trim()]);
      }
      if (el.childNodes.length === 1 && el.childNodes[0].nodeType === 3) {
        const t = el.textContent.trim();
        if (EXACT[t]) el.textContent = EXACT[t];
      }
    });
    root.querySelectorAll('input[placeholder]').forEach(function(inp){
      const ph = (inp.getAttribute('placeholder') || '').trim();
      if (EXACT[ph]) inp.setAttribute('placeholder', EXACT[ph]);
    });
  }
  let timer = null;
  function schedule(){
    if (timer) return;
    timer = setTimeout(function(){ timer = null; localizeRoot(doc.body); }, 60);
  }
  localizeRoot(doc.body);
  try {
    new MutationObserver(schedule).observe(doc.body, { childList: true, subtree: true });
  } catch (e) {}
})();
</script>
"""


def keyboard() -> None:
    """键盘：/ 聚焦搜索，Esc 关闭抽屉；Ctrl+Enter 由主按钮的 shortcut 处理（第 5.5 节）。"""
    st.html(KEYS_JS, unsafe_allow_javascript=True)
