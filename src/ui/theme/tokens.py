# -*- coding: utf-8 -*-
"""界面设计令牌（V4.2 Mistral AI 暖调编辑风体系 · 兼容 docs/UI_DESIGN_SPEC.md 第 2 节）。

``tokens.css`` 由本文件生成（``python -m src.ui.theme.tokens`` 重写；测试核对两者一致）。
页面与组件里不得出现散落的颜色值和字号（U1）。论文图不受本文件影响（第 4 节末）。
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- 2.1 颜色
# 保留 spec_light / spec_dark 基础令牌不变以维持 U1/U3 契约；
# V4.3 全站视觉主语言「曦光极光 · Aurora Dusk」：取自用户指定背景图（深海军蓝 → 天空蓝 → 冰晶白 → 蜜桃 → 落日橙）。
# 规则：橙色 = 行动与数值（主按钮、滑块、当前步骤）；蓝色 = 导航、选中与信息（标签页、胶囊、链接、焦点环）；
# 冰蓝玻璃面板承载内容，背景图透过毛玻璃柔和透出。
LIGHT = {
    "bg": "#F5F5F7", "surface": "#FFFFFF", "surface-2": "#FAFAFC",
    "page-bg": "#1D5FAE",
    "text": "#1D1D1F", "text-2": "#6E6E73", "text-3": "#86868B",
    "cream": "#EEF6FD", "cream-soft": "#F6FAFE", "cream-deep": "#DDEBF9", "cream-border": "#C6DAEE",
    "ink-solid": "#0C2A55", "on-ink": "#FFFFFF",
    "input-bg": "#FFFFFF", "input-text": "#1D1D1F", "input-text-muted": "#57534E",
    "code-bg": "#0B1B33", "code-text": "#F5F5F7",
    "hairline": "#E1EAF4",
    "border-strong": "#C3D4E6",
    "accent": "#0A6CFF", "accent-soft": "rgba(10,108,255,.09)", "on-accent": "#FFFFFF", "accent-text": "#0A5CE0",
    "brand-blue": "#1F74D1", "brand-blue-text": "#0F5AAE", "mist-soft": "rgba(31,116,209,.09)",
    "sakura": "#E9692C", "sakura-soft": "rgba(240,122,58,.16)", "sakura-border": "#F3C9AE",
    "sunset-deep": "#D24A14", "sunset-gold": "#F59A5E", "sunset-yellow": "#FBD3B0",
    "sunset-stripe": "linear-gradient(90deg, #0C2A55 0%, #1F74D1 22%, #5DB7F2 44%, #F6C7A6 62%, #F7803F 82%, #E8481A 100%)",
    "ok": "#1F8A4C", "warn": "#B25E00", "stop": "#C4291C",
    "ok-soft": "rgba(31,138,76,.09)", "warn-soft": "rgba(178,94,0,.10)", "stop-soft": "rgba(196,41,28,.08)",
    "skeleton": "rgba(198,218,238,.45)", "scrim": "rgba(8,22,46,.30)",
    "bg-ambient": "#FFFFFF",
    "grad-card": "#FFFFFF",
    "grad-cream": "linear-gradient(180deg, #F6FAFE 0%, #EEF6FD 100%)",
    "grad-hero": "linear-gradient(180deg, rgba(93,183,242,.20) 0%, rgba(255,255,255,.55) 46%, rgba(247,128,63,.16) 100%), #FFFFFF",
    "grad-tile": "#F4F9FE",
    "grad-tile-hover": "#E6F0FB",
    "grad-subtle": "#DDEBF9",
    "grad-primary": "linear-gradient(135deg, #F57B3B 0%, #E85A22 52%, #D2470F 100%)",
    "grad-brand": "linear-gradient(135deg, #0C2A55 0%, #1F74D1 42%, #5DB7F2 68%, #F7803F 100%)",
    "inner-glow": "inset 0 1px 0 rgba(255,255,255,.92)",
    "shadow-btn": "0 2px 6px rgba(210,71,15,.22), 0 8px 18px rgba(240,110,50,.18)",
    "shadow-brand": "0 2px 8px rgba(12,42,85,.24), inset 0 1px 0 rgba(255,255,255,.30)",
    "glass": "rgba(255,255,255,.82)",
    "glass-strong": "rgba(255,255,255,.90)",
    "glass-border": "rgba(255,255,255,.70)",
    "glass-shadow": "0 28px 70px rgba(6,32,79,.30), 0 2px 10px rgba(6,32,79,.12)",
    "bg-veil": "radial-gradient(120% 90% at 50% 42%, rgba(255,255,255,.14) 0%, rgba(255,255,255,0) 70%)",
}
DARK = {
    "bg": "#000000", "surface": "#1C1C1E", "surface-2": "#2C2C2E",
    "page-bg": "#061A3A",
    "text": "#F5F5F7", "text-2": "#A1A1A6", "text-3": "#6E6E73",
    "cream": "#0F2038", "cream-soft": "#0C1A2E", "cream-deep": "#16304F", "cream-border": "rgba(125,185,245,.24)",
    "ink-solid": "#EAF4FF", "on-ink": "#071A36",
    "input-bg": "#FFFFFF", "input-text": "#1D1D1F", "input-text-muted": "#57534E",
    "code-bg": "#050E1E", "code-text": "#F5F5F7",
    "hairline": "rgba(170,205,245,.12)",
    "border-strong": "rgba(125,185,245,.28)",
    "accent": "#3B8BFF", "accent-soft": "rgba(59,139,255,.17)", "on-accent": "#05070A", "accent-text": "#5C9EFF",
    "brand-blue": "#5AAEF2", "brand-blue-text": "#86C4F7", "mist-soft": "rgba(90,174,242,.15)",
    "sakura": "#F59055", "sakura-soft": "rgba(245,144,85,.16)", "sakura-border": "rgba(245,144,85,.30)",
    "sunset-deep": "#E0602A", "sunset-gold": "#F59A5E", "sunset-yellow": "#FBD3B0",
    "sunset-stripe": "linear-gradient(90deg, #1F74D1 0%, #5DB7F2 34%, #F6C7A6 60%, #F7803F 82%, #E8481A 100%)",
    "ok": "#34C759", "warn": "#FF9F0A", "stop": "#FF453A",
    "ok-soft": "rgba(52,199,89,.15)", "warn-soft": "rgba(255,159,10,.15)", "stop-soft": "rgba(255,69,58,.15)",
    "skeleton": "rgba(160,200,245,.09)", "scrim": "rgba(0,0,0,.56)",
    "bg-ambient": "#000000",
    "grad-card": "#0F1E35",
    "grad-cream": "linear-gradient(180deg, #10223B 0%, #0C1A2E 100%)",
    "grad-hero": "linear-gradient(180deg, rgba(93,183,242,.16) 0%, rgba(15,30,53,.40) 48%, rgba(247,128,63,.14) 100%), #0F1E35",
    "grad-tile": "#0F2038",
    "grad-tile-hover": "#16304F",
    "grad-subtle": "#16304F",
    "grad-primary": "linear-gradient(135deg, #F7884A 0%, #EC6A2E 55%, #DB5520 100%)",
    "grad-brand": "linear-gradient(135deg, #1F74D1 0%, #5DB7F2 48%, #F7803F 100%)",
    "inner-glow": "inset 0 1px 0 rgba(234,244,255,.06)",
    "shadow-btn": "0 2px 12px rgba(236,106,46,.30)",
    "shadow-brand": "0 3px 12px rgba(31,116,209,.30), inset 0 1px 0 rgba(234,244,255,.20)",
    "glass": "rgba(6,18,40,.80)",
    "glass-strong": "rgba(8,22,46,.88)",
    "glass-border": "rgba(140,190,245,.20)",
    "glass-shadow": "0 28px 70px rgba(0,0,0,.50), 0 2px 10px rgba(0,0,0,.30)",
    "bg-veil": "linear-gradient(180deg, rgba(3,10,24,.30) 0%, rgba(3,10,24,.18) 100%)",
}

# 必须读懂的文字与其背景（U3：正文 ≥ 4.5:1；status 色只用于图标与色条，按图形对象 ≥ 3:1）。
TEXT_PAIRS = [("text", "bg"), ("text", "surface"), ("text", "surface-2"), ("text", "cream"), ("text", "cream-soft"),
              ("text", "grad-card"), ("text-2", "grad-card"), ("brand-blue-text", "grad-card"),
              ("text", "cream-deep"), ("text-2", "cream-soft"), ("on-ink", "ink-solid"),
              ("text", "glass"), ("text-2", "glass"),
              ("text-2", "bg"), ("text-2", "surface"), ("text-2", "surface-2"), ("text-2", "cream"),
              ("accent-text", "bg"), ("accent-text", "surface"), ("accent-text", "surface-2"),
              ("brand-blue-text", "bg"), ("brand-blue-text", "surface"), ("brand-blue-text", "surface-2"),
              ("brand-blue-text", "cream"), ("brand-blue-text", "cream-deep"),
              ("on-accent", "accent"), ("on-ink", "ink-solid"), ("code-text", "code-bg"),
              ("input-text", "input-bg"), ("input-text-muted", "input-bg")]
# 悬停时文字按钮的底色是半透明的 accent-soft / mist-soft：(文字, 半透明底, 其下的不透明底)
HOVER_PAIRS = [("accent-text", "accent-soft", "bg"), ("accent-text", "accent-soft", "surface"),
               ("brand-blue-text", "mist-soft", "bg"), ("brand-blue-text", "mist-soft", "surface")]
GRAPHIC_PAIRS = [("ok", "surface"), ("warn", "surface"), ("stop", "surface"), ("accent", "bg"),
                 ("brand-blue", "surface"), ("brand-blue", "bg"),
                 ("ok", "bg"), ("warn", "bg"), ("stop", "bg")]

# ---------------------------------------------------------------- 2.2 字体
# 全站所有数字与英文字母（含拉丁科学符号与数学运算符）统一采用经光学基线校准的 Times New Roman（新罗马字体）：
# 通过 size-adjust 与 ascent/descent-override 与中文体（Noto Sans/Serif SC · 微软雅黑）严格对齐，避免混排高低错位。
TIMES_FONT_FACES = """\
@font-face {
  font-family: "MLP Times";
  src: local("Times New Roman"), local("TimesNewRomanPSMT");
  font-weight: 100 500;
  font-style: normal;
  font-display: swap;
  unicode-range: U+0020-007E, U+00A0-00FF, U+0370-03FF, U+2013-2014, U+2030-2037, U+2070-209F, U+2200-22FF;
  size-adjust: 108%;
  ascent-override: 92%;
  descent-override: 20%;
  line-gap-override: 0%;
}
@font-face {
  font-family: "MLP Times";
  src: local("Times New Roman Bold"), local("TimesNewRomanPS-BoldMT"), local("Times New Roman");
  font-weight: 600 900;
  font-style: normal;
  font-display: swap;
  unicode-range: U+0020-007E, U+00A0-00FF, U+0370-03FF, U+2013-2014, U+2030-2037, U+2070-209F, U+2200-22FF;
  size-adjust: 108%;
  ascent-override: 92%;
  descent-override: 20%;
  line-gap-override: 0%;
}
@font-face {
  font-family: "MLP Times";
  src: local("Times New Roman Italic"), local("TimesNewRomanPS-ItalicMT"), local("Times New Roman");
  font-weight: 100 500;
  font-style: italic;
  font-display: swap;
  unicode-range: U+0020-007E, U+00A0-00FF, U+0370-03FF, U+2013-2014, U+2030-2037, U+2070-209F, U+2200-22FF;
  size-adjust: 108%;
  ascent-override: 92%;
  descent-override: 20%;
  line-gap-override: 0%;
}
@font-face {
  font-family: "MLP Times";
  src: local("Times New Roman Bold Italic"), local("TimesNewRomanPS-BoldItalicMT"), local("Times New Roman");
  font-weight: 600 900;
  font-style: italic;
  font-display: swap;
  unicode-range: U+0020-007E, U+00A0-00FF, U+0370-03FF, U+2013-2014, U+2030-2037, U+2070-209F, U+2200-22FF;
  size-adjust: 108%;
  ascent-override: 92%;
  descent-override: 20%;
  line-gap-override: 0%;
}
"""
FONT_DISPLAY = ('"MLP Times", "Times New Roman", "Noto Serif SC", "Source Han Serif SC", '
                '"Songti SC", "STSong", "SimSun", serif')
FONT_TEXT = ('"MLP Times", "Times New Roman", "Noto Sans SC", "HarmonyOS Sans SC", "MiSans", '
             '"PingFang SC", "Hiragino Sans GB", "Source Han Sans SC", "Microsoft YaHei UI", sans-serif')
FONT_MONO = ('"SF Mono", "JetBrains Mono", "Cascadia Mono", "Menlo", "Monaco", "Consolas", '
             '"Noto Sans Mono CJK SC", "PingFang SC", "Microsoft YaHei UI", monospace')
TYPE = {  # 名称: (字号 px, 字重, 行高)
    "display": (56, 600, 1.15), "title1": (40, 600, 1.15), "title2": (28, 600, 1.25),
    "headline": (21, 600, 1.4), "body": (17, 400, 1.65), "callout": (15, 400, 1.6),
    "caption": (13, 400, 1.55), "metric": (48, 600, 1.05),
}
# Mistral 编辑风与科研数字符号光学协调字号梯度
UI_SCALE = {
    "hero": 36,        # 首页主视觉标题（衬线展示）
    "page": 26,        # 各子页面主标题
    "q": 22,           # 向导式提问标题
    "sec": 18,         # 分节小标题
    "card-title": 17,  # 卡片标题
    "claim": 16,       # 结论卡核心陈述句
    "ctl": 14,         # 导航胶囊、控件标签与次级按钮文字
    "num": 30,         # 指标卡核心数字
    "unit": 14,        # 指标单位
    "sub": 13.5,       # 辅助说明文字
    "badge": 12,       # 徽章、眉标与版本角标
}
MAX_TEXT_WIDTH = 740
ICON = {"icon": 20, "icon-sm": 16, "icon-brand": 18}

# ---------------------------------------------------------------- 2.3 间距、圆角、阴影
# 对齐 mistral.ai DESIGN.md：按钮 8px、卡片 12px、主面板 16px，克制利落的编辑几何感
SPACE = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96]
RADIUS = {"xs": 6, "sm": 8, "card": 12, "lg": 16, "xl": 24, "pill": 999}
SHADOW = {
    "1": "0 1px 2px rgba(10,34,70,.05), 0 4px 12px rgba(10,34,70,.05)",
    "2": "0 4px 14px rgba(10,34,70,.08), 0 12px 28px rgba(10,34,70,.09)",
}
# 用户指定的「曦光极光」全屏背景图（内联为 data URI，离线可用、不发外部请求）
BG_IMAGE = Path(__file__).with_name("bg_aurora.jpg")


def _bg_image_url() -> str:
    import base64
    if not BG_IMAGE.exists():
        return "none"
    return "url(data:image/jpeg;base64," + base64.b64encode(BG_IMAGE.read_bytes()).decode("ascii") + ")"
CONTENT_MAX = 1280

# ---------------------------------------------------------------- 2.4 动效
MOTION = {"fast": (160, "cubic-bezier(.22,1,.36,1)"), "base": (260, "cubic-bezier(.22,1,.36,1)"),
          "slow": (460, "cubic-bezier(.16,1,.3,1)"), "hero": (900, "cubic-bezier(.16,1,.3,1)")}

# 可信度 A–D 与状态色的对应（第 2.1 节）
GRADE_STATE = {"A": "ok", "B": "ok", "C": "warn", "D": "stop"}


def _vars(d: dict) -> str:
    return "\n".join(f"  --{k}: {v};" for k, v in d.items())


def render_css() -> str:
    static = {}
    static["font-display"] = FONT_DISPLAY
    static["font-text"] = FONT_TEXT
    static["font-mono"] = FONT_MONO
    for name, (size, weight, lh) in TYPE.items():
        static[f"fs-{name}"] = f"{size}px"
        static[f"fw-{name}"] = str(weight)
        static[f"lh-{name}"] = str(lh)
    for name, size in UI_SCALE.items():
        static[f"fs-{name}"] = f"{size}px"
    for k, v in ICON.items():
        static[f"fs-{k}"] = f"{v}px"
    for v in SPACE:
        static[f"s-{v}"] = f"{v}px"
    for k, v in RADIUS.items():
        static[f"r-{k}"] = f"{v}px"
    for k, v in SHADOW.items():
        static[f"shadow-{k}"] = v
    for k, (ms, curve) in MOTION.items():
        static[f"motion-{k}"] = f"{ms}ms"
        static[f"ease-{k}"] = curve
    static["content-max"] = f"{CONTENT_MAX}px"
    static["text-max"] = f"{MAX_TEXT_WIDTH}px"
    static["bg-image"] = _bg_image_url()
    dark_shadow = {"shadow-1": "none", "shadow-2": "none"}  # 深色模式不用阴影，改用略亮的 surface
    return (
        "/* 由 src/ui/theme/tokens.py 生成，请勿手改（python -m src.ui.theme.tokens） */\n"
        f"{TIMES_FONT_FACES}"
        f":root {{\n{_vars(static)}\n{_vars(LIGHT)}\n  color-scheme: light;\n}}\n"
        "@media (prefers-color-scheme: dark) {\n"
        f"  :root:not([data-mlp-theme=\"light\"]) {{\n{_vars(DARK)}\n{_vars(dark_shadow)}\n  color-scheme: dark;\n  }}\n}}\n"
    )


def forced_css(mode: str) -> str:
    """用户在设置里选了「浅色 / 深色」时追加的覆盖块（「跟随系统」时为空）。"""
    if mode == "dark":
        return ":root, :root:not([data-mlp-theme=\"light\"]) {\n" + _vars(DARK) + \
               "\n  --shadow-1: none;\n  --shadow-2: none;\n  color-scheme: dark;\n}\n"
    if mode == "light":
        return ":root, :root:not([data-mlp-theme=\"light\"]) {\n" + _vars(LIGHT) + \
               f"\n  --shadow-1: {SHADOW['1']};\n  --shadow-2: {SHADOW['2']};\n  color-scheme: light;\n}}\n"
    return ""


# ---------------------------------------------------------------- 对比度（U3）
def _channel(c: float) -> float:
    c = c / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def parse_color(s: str, over: str | None = None) -> tuple:
    s = s.strip()
    if s.startswith("#"):
        h = s[1:]
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    if s.startswith("rgba"):
        r, g, b, a = [float(x) for x in s[s.index("(") + 1:s.index(")")].split(",")]
        base = parse_color(over or "#FFFFFF")
        return tuple(round(a * c + (1 - a) * bc) for c, bc in zip((r, g, b), base))
    raise ValueError(s)


def luminance(rgb) -> float:
    r, g, b = (_channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg: str, bg: str, base: str | None = None) -> float:
    b = parse_color(bg, base)
    f = parse_color(fg, bg if bg.startswith("#") else None)
    l1, l2 = sorted((luminance(f), luminance(b)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


CSS_PATH = Path(__file__).with_name("tokens.css")

if __name__ == "__main__":
    CSS_PATH.write_text(render_css(), encoding="utf-8")
    print("written", CSS_PATH)
