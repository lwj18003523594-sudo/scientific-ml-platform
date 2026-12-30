# -*- coding: utf-8 -*-
"""界面退出门 U1–U4、U6（docs/UI_DESIGN_SPEC.md 第 9.1 节；AUTOPILOT 第 3.1 节，不可延后）。

U1 页面源码中没有令牌以外的颜色值和字号（静态扫描）
U2 每个页面最多一个主按钮（AppTest）
U3 所有文字与背景对比度达标（用令牌计算）
U4 prefers-reduced-motion 下没有位移动画（CSS 静态检查）
U6 可信度 C / D 时结论卡显示警告色条且不播放揭晓动画（组件测试）
U5、U7 用真实浏览器检查，见 test_ui_browser.py；U8 为截图自评，见 docs/ui_review/。
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "ui"
THEME = UI / "theme"
pytestmark = pytest.mark.ui

COLOR_RE = re.compile(r"#[0-9A-Fa-f]{3,8}\b|\brgba?\(|\bhsla?\(|\boklch\(")
NAMED_COLOR_RE = re.compile(r"(?<![-\w])(?:color|background|fill|stroke|border(?:-\w+)?)\s*:\s*"
                            r"(?:white|black|red|green|blue|gray|grey|orange|yellow)\b", re.I)
# 字号只能是 var(--fs-…)；0 用于隐藏 Streamlit 内置英文文案（上传区）
FONT_SIZE_RE = re.compile(r"font-size\s*:(?!\s*(?:var\(--fs-|0\s*[;}!]|0\s*$|inherit\b))\s*[^;}\"']+", re.I)
PY_FONT_SIZE_RE = re.compile(r"font-size\s*:\s*\d")


def _page_sources():
    """页面与组件源码（不含主题目录：令牌只能在那里定义）。"""
    files = [UI / "app_v3.py"] + sorted((UI / "pages").rglob("*.py")) + sorted((UI / "components").glob("*.py"))
    files += sorted((UI / "copy").glob("*")) + sorted((UI / "assets").glob("*.svg"))
    return [f for f in files if f.is_file()]


# ---------------------------------------------------------------- U1
def test_u1_no_raw_colors_or_font_sizes_in_pages():
    bad = []
    for f in _page_sources():
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            s = line
            if f.suffix == ".py":
                # 去掉 Python 注释，再查字符串里的颜色值与字号
                code = re.sub(r"(^|\s)#(?![0-9A-Fa-f]{3,8}\b).*$", "", line)
                if COLOR_RE.search(code) or NAMED_COLOR_RE.search(code) or PY_FONT_SIZE_RE.search(code):
                    bad.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
            else:
                if COLOR_RE.search(s) or NAMED_COLOR_RE.search(s) or FONT_SIZE_RE.search(s):
                    bad.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
    assert not bad, "页面里出现了令牌以外的颜色值或字号：\n" + "\n".join(bad)


def test_u1_component_css_uses_tokens_only():
    css = (THEME / "components.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    colors = COLOR_RE.findall(css) + NAMED_COLOR_RE.findall(css)
    sizes = FONT_SIZE_RE.findall(css)
    assert not colors, f"components.css 出现颜色值：{colors[:10]}"
    assert not sizes, f"components.css 出现令牌以外的字号：{sizes[:10]}"


def test_u1_tokens_css_is_generated_from_tokens_py():
    from src.ui.theme import tokens
    assert (THEME / "tokens.css").read_text(encoding="utf-8") == tokens.render_css(), \
        "tokens.css 与 tokens.py 不一致：运行 python -m src.ui.theme.tokens 重新生成"


def test_u1_spec_tokens_unchanged():
    """令牌取值与界面规范 2.1、2.2 节一致（补充的 accent-text / on-accent 见 OPEN_QUESTIONS Q-011）。"""
    from src.ui.theme import tokens as T
    spec_light = {"bg": "#F5F5F7", "surface": "#FFFFFF", "surface-2": "#FAFAFC", "text": "#1D1D1F",
                  "text-2": "#6E6E73", "text-3": "#86868B", "accent": "#0A6CFF", "ok": "#1F8A4C",
                  "warn": "#B25E00", "stop": "#C4291C"}
    spec_dark = {"bg": "#000000", "surface": "#1C1C1E", "surface-2": "#2C2C2E", "text": "#F5F5F7",
                 "text-2": "#A1A1A6", "text-3": "#6E6E73", "accent": "#3B8BFF", "ok": "#34C759",
                 "warn": "#FF9F0A", "stop": "#FF453A"}
    assert {k: T.LIGHT[k] for k in spec_light} == spec_light
    assert {k: T.DARK[k] for k in spec_dark} == spec_dark
    assert {k: v[:2] for k, v in T.TYPE.items() if k != "metric"} == {
        "display": (56, 600), "title1": (40, 600), "title2": (28, 600), "headline": (21, 600),
        "body": (17, 400), "callout": (15, 400), "caption": (13, 400)}
    assert 48 <= T.TYPE["metric"][0] <= 64


def test_unsafe_html_only_inside_components():
    """界面规范 8.2：直接写 unsafe_allow_html / 内联样式的地方限制在组件内部。"""
    offenders = []
    for f in [UI / "app_v3.py"] + sorted((UI / "pages").rglob("*.py")):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if "unsafe_allow_html" in line or "st.html(" in line or "style=" in line:
                offenders.append(f"{f.relative_to(ROOT)}:{i}")
    assert not offenders, offenders


# ---------------------------------------------------------------- U3
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_u3_contrast(scheme):
    from src.ui.theme import tokens as T
    p = T.LIGHT if scheme == "light" else T.DARK
    low = []
    for fg, bg in T.TEXT_PAIRS:
        c = T.contrast(p[fg], p[bg], p["bg"])
        if c < 4.5:
            low.append((fg, bg, round(c, 2)))
    for fg, bg, base in T.HOVER_PAIRS:
        c = T.contrast(p[fg], p[bg], p[base])
        if c < 4.5:
            low.append((fg, f"{bg} over {base}", round(c, 2)))
    for fg, bg in T.GRAPHIC_PAIRS:
        c = T.contrast(p[fg], p[bg], p["bg"])
        if c < 3.0:
            low.append((fg, bg, round(c, 2)))
    assert not low, f"{scheme} 对比度不足：{low}"


def test_u3_text_colors_in_css_are_checked_pairs():
    """CSS 里用作文字颜色的令牌，都在 U3 的检查清单里（--text-3 不得用于必须读懂的信息）。"""
    from src.ui.theme import tokens as T
    css = re.sub(r"/\*.*?\*/", "", (THEME / "components.css").read_text(encoding="utf-8"), flags=re.S)
    used = set(re.findall(r"(?<![-\w])color\s*:\s*var\(--([\w-]+)\)", css))
    checked = {fg for fg, _ in T.TEXT_PAIRS} | {fg for fg, _ in T.GRAPHIC_PAIRS}
    # 只给图标、色条上色的令牌按图形对象检查（≥ 3:1）；text-3 只用于图标与占位（第 2.1 节）
    graphic_only = {"ok", "warn", "stop", "accent", "text-3"}
    unchecked = used - checked - graphic_only
    assert not unchecked, f"这些文字颜色没有对比度检查：{unchecked}"
    # 强调色作文字时必须用 accent-text（Q-011）
    for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        sel, body = m.group(1), m.group(2)
        if re.search(r"(?<![-\w])color\s*:\s*var\(--accent\)", body):
            assert ".mi" in sel or "::before" in sel, f"强调色文字应使用 --accent-text：{sel.strip()[:80]}"


# ---------------------------------------------------------------- U4
def _reduced_block(css: str) -> str:
    i = css.index("@media (prefers-reduced-motion: reduce)")
    depth, j = 0, css.index("{", i)
    for k in range(j, len(css)):
        depth += {"{": 1, "}": -1}.get(css[k], 0)
        if depth == 0:
            return css[j + 1:k]
    raise AssertionError("减少动效块未闭合")


def test_u4_reduced_motion_has_no_movement():
    css = re.sub(r"/\*.*?\*/", "", (THEME / "components.css").read_text(encoding="utf-8"), flags=re.S)
    block = _reduced_block(css)
    # 所有元素的动画都改为纯淡入，时长减半，不延迟
    assert re.search(r"\*\s*,\s*\*::before\s*,\s*\*::after\s*\{[^}]*animation-name\s*:\s*mlp-fade\s*!important", block)
    assert re.search(r"animation-duration\s*:\s*125ms\s*!important", block)              # 250ms 的一半以内
    # 过渡不再包含 transform
    tp = re.search(r"transition-property\s*:\s*([^;!]+)", block).group(1)
    assert "transform" not in tp and "all" not in tp
    # 纯淡入关键帧只动 opacity
    fade = re.search(r"@keyframes\s+mlp-fade\s*\{(.*?)\}\s*\}", css, re.S).group(1)
    assert "transform" not in fade and "opacity" in fade
    # 悬停 / 按下的位移在减少动效下取消
    assert re.search(r":hover[^{]*\{[^}]*transform\s*:\s*none\s*!important", block)
    # 数字滚动直接显示终值
    assert re.search(r"\.mlp-odo\s*>\s*span[^{]*\{[^}]*animation\s*:\s*none\s*!important", block)


def test_u4_animations_only_move_transform_and_opacity():
    """第 2.4 节：只动 transform 与 opacity，不动宽高和布局属性。"""
    css = re.sub(r"/\*.*?\*/", "", (THEME / "components.css").read_text(encoding="utf-8"), flags=re.S)
    for name, body in re.findall(r"@keyframes\s+([\w-]+)\s*\{(.*?)\}\s*\}", css, re.S):
        props = set(re.findall(r"([\w-]+)\s*:", body))
        assert props <= {"opacity", "transform"}, (name, props)


# ---------------------------------------------------------------- U6
def _capture_card(monkeypatch, grade, alert):
    from src.ui import components as C
    out = []
    monkeypatch.setattr(C, "_html", out.append)
    g = {"grade": grade, "label": grade, "text": "等级说明", "reasons": ["批次只有 3 个"]}
    C.conclusion_card(g, "结论句", alert, [("43.1", "°C", "典型误差（±）", "")], ["原因"], ["下一步"])
    assert len(out) == 1
    return out[0]


@pytest.mark.parametrize("grade,cls", [("C", "warn"), ("D", "stop")])
def test_u6_cd_card_has_warning_bar_and_no_reveal(monkeypatch, grade, cls):
    h = _capture_card(monkeypatch, grade, "批次只有 3 个，这个结果只能作参考，不能写成结论。")
    assert f'class="mlp-conc {cls}' in h
    assert '<div class="bar"' in h                         # 顶部状态色条
    assert 'role="alert"' in h and "不能写成结论" in h      # 一句明确的话
    assert "mlp-reveal" not in h                            # 不播放揭晓动画
    assert "mlp-odo" not in h                               # 数字不滚动
    css = (THEME / "components.css").read_text(encoding="utf-8")
    assert re.search(rf"\.mlp-conc\.{cls}\s+\.bar\s*\{{[^}}]*background\s*:\s*var\(--{cls}\)", css)


@pytest.mark.parametrize("grade", ["A", "B"])
def test_u6_ab_card_reveals_without_bar(monkeypatch, grade):
    h = _capture_card(monkeypatch, grade, None)
    assert "mlp-reveal" in h and '<div class="bar"' not in h


def test_u6_results_page_passes_alert_for_cd(ui_ws):
    """结果页给 C / D 档传入那句明确的话（取自内核等级说明与原因，不由界面生成）。"""
    import json
    from src.ui.pages import results as R
    ws, runs, grades = ui_ws
    res = json.loads((ws / "runs" / runs["weak"] / "results.json").read_text(encoding="utf-8"))
    t, r = next(iter(res.items()))
    assert r["grade"]["grade"] in ("C", "D")
    g, claim, alert, *_ = R._card_parts(t, r, {})
    assert alert and r["grade"]["text"] in alert


# ---------------------------------------------------------------- U2
NOVICE = ["start", "data", "train", "predict", "results", "help"]
EXPERT = ["start", "data", "train", "predict", "explain", "insight", "evolution", "optimize", "results", "help"]


def _primary_count(at) -> int:
    return sum(1 for b in at.button if getattr(b.proto, "type", "") == "primary")


def test_u2_at_most_one_primary_button_per_page(ui_ws, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    ws, runs, _ = ui_ws
    app = str(UI / "app_v3.py")
    cases = [("novice", p, {}) for p in NOVICE] + [("expert", p, {}) for p in EXPERT]
    cases += [("novice", "results", {"run": runs["weak"]}), ("novice", "results", {"run": runs["mid"]}),
              ("novice", "start", {"flow": "0"}), ("novice", "start", {"flow": "1", "sample": "A_双阳极"})]
    over = []
    monkeypatch.setenv("MLP_NO_WARMUP", "1")
    for root in (ws, tmp_path / "empty_ws"):
        monkeypatch.setenv("MLP_WORKSPACE", str(root))
        for mode, page, extra in cases:
            at = AppTest.from_file(app, default_timeout=180)
            at.query_params.update({"mode": mode, "page": page, **extra})
            at.run()
            assert not at.exception, (mode, page, extra)
            n = _primary_count(at)
            if n > 1:
                over.append((str(root.name), mode, page, extra, n))
    assert not over, f"主按钮多于一个：{over}"


def test_evolution_3d_and_charts_zero_occlusion_layout(ui_ws, monkeypatch):
    """验证三维视窗文字/色标完全外置且四幅演化曲线无图内遮挡框，双模式渲染无异常。"""
    from streamlit.testing.v1 import AppTest

    html = (UI / "assets" / "spray_anim.html").read_text(encoding="utf-8")
    assert 'class="p-head"' in html and 'class="p-foot"' in html and 'class="sub-body"' in html
    assert "pillLabel(" not in html
    assert 'id="hudCore"' not in html and 'id="hudSplat"' not in html

    evo_src = (UI / "pages" / "evolution.py").read_text(encoding="utf-8")
    assert ".add_annotation(" not in evo_src

    ws, _, _ = ui_ws
    monkeypatch.setenv("MLP_WORKSPACE", str(ws))
    at = AppTest.from_file(str(UI / "app_v3.py"), default_timeout=180)
    at.query_params.update({"mode": "novice", "page": "predict"})
    at.session_state["pred_view"] = "evolution"
    at.run()
    assert not at.exception
    assert _primary_count(at) <= 1
    at.session_state["evo_feedstock_mode"] = "wire"
    at.run()
    assert not at.exception

    # 验证气体流量参考标准态包含国际多标准及自定义项，且滑块-数值框双向控件工作正常
    from src.core.spray_evolution import GAS_REF_STANDARDS
    assert len(GAS_REF_STANDARDS) >= 7 and "CUSTOM" in GAS_REF_STANDARDS
    assert any(n.key == "evo_I_w__num" for n in at.number_input)
    assert any(s.key == "evo_I_w__sl" for s in at.slider)

    # 验证专家模式训练页新增的「PINN 物理规则」标签页渲染正常且符合唯一主按钮规范
    at_exp = AppTest.from_file(str(UI / "app_v3.py"), default_timeout=180)
    at_exp.query_params.update({"mode": "expert", "page": "train"})
    at_exp.run()
    assert not at_exp.exception
    assert _primary_count(at_exp) <= 1
