# -*- coding: utf-8 -*-
"""UI 主题测试（V3.0：按 docs/UI_DESIGN_SPEC.md 第 8.8 节改为新令牌口径）

V2.1 版本检查的是 app.py + src/ui_theme.py 的 V1.11 设计系统；V3 起界面的颜色、字号、间距、圆角、阴影、动效
只在 src/ui/theme/ 定义（tokens.py 生成 tokens.css，.streamlit/config.toml 的原生主题与令牌同值）。
V2.1 的旧界面已冻结在 legacy/v2.1/ 快照里（只读入口，端口 8502），其原测试随快照保留。

检查：令牌单一来源、原生主题与令牌同值、字体与图标、按钮层级、深色模式、论文图隔离、交互图表主题。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tomllib

from src import plot_style as ps
from src.ui.theme import plotly_theme, tokens as T

THEME = ROOT / "src" / "ui" / "theme"
PAGES = sorted((ROOT / "src" / "ui" / "pages").glob("*.py"))
UI_SRC = "\n".join(p.read_text(encoding="utf-8") for p in
                   [ROOT / "src" / "ui" / "app_v3.py"] + PAGES
                   + sorted((ROOT / "src" / "ui" / "components").glob("*.py")))
CSS = (THEME / "components.css").read_text(encoding="utf-8")
TOKENS_CSS = (THEME / "tokens.css").read_text(encoding="utf-8")
PLOT_STYLE = (ROOT / "src" / "plot_style.py").read_text(encoding="utf-8")
PAPER_STYLE = (ROOT / "src" / "paper_style.py").read_text(encoding="utf-8")
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
FLAT = re.sub(r"\s+", " ", CSS)
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# 1. 字体：规范 2.2 节字体栈，不打包、不联网加载字体；不用通配符覆盖（否则图标字体失效）
check("1. 界面字体栈与规范 2.2 节一致", T.FONT_TEXT.startswith("-apple-system, BlinkMacSystemFont")
      and all(f in T.FONT_TEXT for f in ("Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans SC")))
check("1b. 原生主题下发同一字体族",
      all(f in CONFIG["theme"]["font"] for f in ("Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans SC")))
check("1c. 不打包字体文件、不联网加载字体", "@font-face" not in CSS + TOKENS_CSS
      and not re.search(r"url\(\s*['\"]?https?:", CSS + TOKENS_CSS) and "fonts.googleapis" not in UI_SRC)
check("1d. 不用通配选择器强制字体（会把 Material 图标字体盖掉）",
      not re.search(r"\.stApp \*[^{]*\{[^}]*font-family", CSS))
check("1e. 数字等宽对齐（tabular-nums）", "tabular-nums" in CSS)

# 2. 颜色令牌：令牌只定义在 tokens.py；tokens.css 由它生成；原生主题与令牌同值
check("2. tokens.css 由 tokens.py 生成且一致", TOKENS_CSS == T.render_css())
for scheme, pal in (("light", T.LIGHT), ("dark", T.DARK)):
    th = CONFIG["theme"][scheme]
    pairs = {"primaryColor": pal["accent"], "backgroundColor": pal["bg"], "secondaryBackgroundColor": pal["surface"],
             "textColor": pal["text"], "linkColor": pal["accent-text"], "greenColor": pal["ok"],
             "orangeColor": pal["warn"], "redColor": pal["stop"]}
    for key, token in pairs.items():
        check(f"2b. config.toml [{scheme}] {key} 与令牌一致", th[key].lower() == token.lower(), f"{th[key]} vs {token}")
ui_hex = sorted(set(re.findall(r"#[0-9A-Fa-f]{6}\b", UI_SRC + CSS)))
check("2c. 页面、组件与组件样式不含 hex（颜色经 CSS 变量引用）", not ui_hex, str(ui_hex))
check("2d. 深色模式跟随系统，并可在设置里强制浅色 / 深色",
      "prefers-color-scheme: dark" in TOKENS_CSS and bool(T.forced_css("dark")) and bool(T.forced_css("light"))
      and T.forced_css("system") == "")
check("2e. 深色模式不用阴影", "--shadow-1: none" in TOKENS_CSS)

# 3. 只有一个强调色；状态色只用于徽章、图标和色条（规范原则 4、2.1 节）
accents = {k for k in T.LIGHT if k.startswith("accent")}
check("3. 强调色只有一种色相（accent / accent-soft / accent-text 同属一蓝）",
      accents == {"accent", "accent-soft", "accent-text"})
fills = re.findall(r"([^{}]+)\{[^}]*background\s*:\s*var\(--(?:ok|warn|stop)\)", CSS)
check("3b. 状态色铺底只出现在色条与圆点上（不铺满卡片）",
      all(re.search(r"(\.bar|\.mlp-dot\.\w+|::before)\s*$", s.strip()) for s in fills), str([s.strip() for s in fills]))

# 4. 无高饱和霓虹 / 彩虹色与渐变背景（9.3 节不可做）
check("4. 无霓虹 / 彩虹色", not any(h in (CSS + TOKENS_CSS).lower()
                                  for h in ("#ff0000", "#00ff00", "#ff1493", "#00ffff", "rainbow")))
check("4b. 无渐变铺底（后台进度环的 conic-gradient 与遮罩除外）", not re.search(r"linear-gradient", CSS))

# 5. 按钮层级（规范第 4 节）：主按钮强调色实底胶囊、高 44；次按钮强调色字
check("5. 主按钮强调色实底、胶囊、高 44",
      re.search(r'stBaseButton-primary"\] \{[^}]*background: var\(--accent\); color: var\(--on-accent\);[^}]*'
                r'border-radius: var\(--r-pill\);[^}]*min-height: 44px', FLAT) is not None)
check("5b. 主按钮按下缩放到 0.98", 'stBaseButton-primary"]:active { transform: scale(.98); }' in FLAT)
check("5c. 次按钮 / 文字按钮用强调色文字（accent-text，满足 U3）",
      re.search(r'stBaseButton-secondary"\][^{]*\{[^}]*color: var\(--accent-text\)', FLAT) is not None
      and re.search(r'stBaseButton-tertiary"\][^{]*\{[^}]*color: var\(--accent-text\)', FLAT) is not None)
check("5d. 有键盘焦点环（2px 强调色 + 柔光）", ":focus-visible { outline: 2px solid var(--accent)" in FLAT
      and "var(--accent-soft)" in FLAT)
check("5e. 页面不直接创建主按钮（经组件 primary()，带 Ctrl+Enter）",
      'type="primary"' not in "\n".join(p.read_text(encoding="utf-8") for p in PAGES))

# 6. 论文图隔离：网页改版不进入论文导出（规范第 4 节末）
check("6. 论文图色板（V1.11 Nature 规范）独立于网页色板",
      ps.PAPER_CYCLE[0] == ps.PAPER_NAVY and ps.PAPER_STAGE["stage3"] == ps.PAPER_RED
      and ps.PAPER_NAVY.lower() not in {v.lower() for v in list(T.LIGHT.values()) + list(T.DARK.values())})
check("6b. blue_ramp 仍以论文主色为锚点（paper_style 引用）",
      ps.blue_ramp(1) == [ps.BLUE_SIGNAL] and "UI_PRIMARY" not in
      PLOT_STYLE[PLOT_STYLE.index("def blue_ramp"):PLOT_STYLE.index("# ---------------- Plotly Nature")])
check("6c. paper_style.py 独立管理论文图字体（Arial 无衬线 + 中文回退），不引用界面令牌",
      '"Arial"' in PAPER_STYLE and '"font.sans-serif"' in PAPER_STYLE and "UI_FONT" not in PAPER_STYLE
      and "src.ui" not in PAPER_STYLE)
check("6d. 网页字体设置不进入论文图（无 plotly 模板注入）", "pio.templates" not in PAPER_STYLE)

# 7. 交互图表（Plotly）跟随令牌：字体、坐标文字 text-2、强调色只给当前序列、悬停提示用卡片样式
for dark in (False, True):
    pal = T.DARK if dark else T.LIGHT
    lay = plotly_theme.template(dark)["layout"]
    check(f"7. 交互图表主题与令牌一致（{'深色' if dark else '浅色'}）",
          lay["font"]["family"] == T.FONT_TEXT and lay["font"]["color"] == pal["text-2"]
          and lay["colorway"][0] == pal["accent"] and lay["hoverlabel"]["bgcolor"] == pal["surface"])

print()
if failures:
    print(f"UI THEME TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("UI THEME TEST PASSED")
