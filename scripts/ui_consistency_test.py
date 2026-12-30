# -*- coding: utf-8 -*-
"""UI 一致性测试（V3.0：按 docs/UI_DESIGN_SPEC.md 第 8.8 节改为新令牌口径）

V2.1 版本检查 app.py 的八步标签页与 V1.11 样式；V3 起界面是 src/ui/app_v3.py 的顶部导航 + 组件库，
V2.1 旧界面冻结在 legacy/v2.1/（只读入口，端口 8502）。

检查：图标、字号阶梯、行长、间距与圆角、卡片、顶部导航、页面结构、组件转义、响应式与减少动效、文案。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from src.ui.theme import tokens as T

UI = ROOT / "src" / "ui"
PAGES = {p.stem: p.read_text(encoding="utf-8") for p in sorted((UI / "pages").glob("*.py"))}
APP = (UI / "app_v3.py").read_text(encoding="utf-8")
COMP = (UI / "components" / "__init__.py").read_text(encoding="utf-8")
SRC = APP + "\n".join(PAGES.values()) + COMP
CSS = (UI / "theme" / "components.css").read_text(encoding="utf-8")
TOKENS_CSS = (UI / "theme" / "tokens.css").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", CSS)
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# 1. 图标：只用 Streamlit 内置 Material Symbols，统一 20px；不用表情符号当图标（第 4 节）
check("1. 不全局隐藏 Material 图标", 'stIconMaterial"] { display: none' not in CSS)
check("1b. 图标统一 20px（行内小图标 16px）", T.ICON == {"icon": 20, "icon-sm": 16} and "font-size: var(--fs-icon)" in CSS)
emoji = re.findall(r"[\U0001F300-\U0001FAFF☀-➿]", SRC)
check("1c. 界面源码不含表情符号", not emoji, str(sorted(set(emoji))))
check("1d. 按钮图标用 :material/…: 写法", ":material/" in SRC)

# 2. 字号阶梯（第 2.2 节）
check("2. 字号阶梯与规范一致", {k: v[0] for k, v in T.TYPE.items() if k != "metric"} ==
      {"display": 56, "title1": 40, "title2": 28, "headline": 21, "body": 17, "callout": 15, "caption": 13}
      and 48 <= T.TYPE["metric"][0] <= 64)
check("2b. 中文行高 1.6、大标题行高 1.15", T.TYPE["body"][2] == 1.6 and T.TYPE["display"][2] == 1.15
      and T.TYPE["title1"][2] == 1.15)
check("2c. Display 全站最多一处（首页主标题）", SRC.count('class="mlp-display"') == 1)
check("2d. 大于 28px 的字收紧字距 -0.015em", ".mlp-display {" in FLAT and "letter-spacing: -0.015em" in FLAT)
sizes = set(re.findall(r"font-size\s*:\s*([^;}]+)", CSS))
check("2e. 组件样式只用令牌字号", all(s.strip().startswith("var(--fs-") or s.strip() == "0" for s in sizes),
      str(sorted(s for s in sizes if not s.strip().startswith("var(--fs-"))))
check("2f. 正文区最大宽度 720px", T.MAX_TEXT_WIDTH == 720 and "max-width: var(--text-max)" in CSS)

# 3. 间距、圆角、阴影（第 2.3 节）
check("3. 间距只用 4 的倍数", all(v % 4 == 0 for v in T.SPACE) and T.SPACE == [4, 8, 12, 16, 24, 32, 48, 64, 96])
px = [int(v) for v in re.findall(r"(?<![\w.-])(\d+)px", re.sub(r"[a-z-]*gradient\([^;]*", "", CSS))]  # 进度环遮罩半径不算间距
odd = sorted({v for v in px if v % 2})
check("3b. 组件样式里没有奇数像素的间距（边框 1px 除外）", set(odd) <= {1}, str(odd))
check("3c. 圆角：输入框 10、卡片 18、大卡片 24、主按钮胶囊", T.RADIUS == {"sm": 10, "card": 18, "lg": 24, "pill": 999})
check("3d. 阴影只有两档", set(T.SHADOW) == {"1", "2"} and "--shadow-3" not in TOKENS_CSS)
check("3e. 卡片 surface 底、圆角 18、shadow-1", ".mlp-card { background: var(--surface); border-radius: var(--r-card); box-shadow: var(--shadow-1);" in FLAT)
check("3f. 可点击卡片悬停上移 2px 并换 shadow-2", ".mlp-card--click:hover { transform: translateY(-2px); box-shadow: var(--shadow-2); }" in FLAT)

# 4. 布局与导航（第 3 节）
check("4. 内容最大宽度 1200px、左右留白 32px", T.CONTENT_MAX == 1200
      and "max-width: var(--content-max); padding: var(--s-16) var(--s-32)" in FLAT)
nov = re.search(r"NOVICE = \{([^}]*)\}", APP).group(1)
check("4b. 新手模式最多 4 个入口：开始、结果、预测、帮助", nov.count(":") == 4
      and all(w in nov for w in ("开始", "结果", "预测", "帮助")))
exp = re.search(r"EXPERT = \{([^}]*)\}", APP).group(1)
check("4c. 专家模式沿用 V2.1 八步 + 帮助", all(f"{c}" in exp for c in "①②③④⑤⑥⑦⑧") and "帮助" in exp)
check("4d. 顶部导航吸顶 + 毛玻璃（不支持时退回不透明）", ".st-key-topbar { position: sticky; top: 0;" in FLAT
      and "backdrop-filter: saturate(180%) blur(20px)" in FLAT and "@supports" in CSS)
check("4e. 侧边栏不放导航", "st.sidebar.radio" not in SRC and 'showSidebarNavigation = false' in
      (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
check("4f. 底部浮动操作栏吸底、放唯一主按钮", ".st-key-actionbar { position: sticky; bottom:" in FLAT
      and "def action_bar" in COMP)
check("4g. 后台任务指示在顶部导航右侧", "_job_indicator()" in APP and "def ring" in COMP)

# 5. 页面结构：标题与一句说明 → 主内容（第 3 节）
for name, src in PAGES.items():
    if name == "common":
        continue
    check(f"5. {name} 页有统一标题区", "C.page_header(" in src or "C.hero(" in src or "C.question(" in src)
check("5b. 页面只调用组件，不直接写 HTML（第 8.2 节）",
      not any("unsafe_allow_html" in s or "st.html(" in s for s in PAGES.values()) and "unsafe_allow_html" not in APP)

# 6. 组件转义：用户文件名、列名不能注入 HTML
from src.ui import components as C  # noqa: E402

out = []
C._html = out.append
C.body("<script>alert(1)</script>")
C.notice("<b>x</b>", "<img src=x onerror=1>")
C.run_row({"grade": "B", "label": "B"}, "<script>t</script>", "2026")
html_out = "".join(out)
check("6. 组件转义用户内容", "<script>" not in html_out and "&lt;script&gt;" in html_out and "<img" not in html_out)
check("6b. 术语解释不破坏 HTML（多个术语、解释里含其他术语）",
      C.with_terms("可靠门与账本里的数字，独立批次").count("<abbr") == C.with_terms("可靠门与账本里的数字，独立批次").count("</abbr>")
      and '">' not in re.sub(r"<abbr[^>]*>", "", C.with_terms("可靠门与账本里的数字")))

# 7. 响应式与减少动效（第 2.4 节）
check("7. 有窄屏断点", "@media (max-width: 900px)" in CSS)
check("7b. 减少动效：所有位移动画改为纯淡入、时长减半", "prefers-reduced-motion: reduce" in CSS
      and "animation-name: mlp-fade !important" in CSS)
check("7c. 只动 transform 与 opacity",
      all(set(re.findall(r"([\w-]+)\s*:", b)) <= {"opacity", "transform"}
          for b in re.findall(r"@keyframes\s+[\w-]+\s*\{(.*?)\}\s*\}", CSS, re.S)))
check("7d. 结论卡揭晓三层错开 150ms", ".mlp-reveal .l2 { animation: mlp-rise var(--motion-slow) var(--ease-slow) 150ms both; }" in FLAT
      and ".l3 { animation: mlp-rise var(--motion-slow) var(--ease-slow) 300ms both; }" in FLAT)

# 8. 文案（第 7 节）：术语表、禁用词、不用感叹号
gl = yaml.safe_load((UI / "copy" / "glossary.yaml").read_text(encoding="utf-8"))
check("8. 术语表存在且非空", bool(gl))
copy_text = yaml.safe_dump(gl, allow_unicode=True) + "".join(   # 只看文案取值，不看注释里的规则说明
    re.findall(r"[\"']([^\"'\n]*[一-鿿][^\"'\n]*)[\"']", SRC))
banned = [w for w in ("强大", "完美", "极致", "颠覆") if w in copy_text]
check("8b. 不用「强大」「完美」「极致」「颠覆」", not banned, str(banned))
check("8c. 不用感叹号", "！" not in copy_text)
from src import figure_analysis as FA  # noqa: E402  V2.1 禁用词表（第 7 节：同样适用于界面文案）

FA_BANNED = list(FA._FORBIDDEN_STAT) + list(FA._ABSOLUTE_WORDS)
hit = [w for w in FA_BANNED if w and w in copy_text]
check("8d. 界面文案不含 figure_analysis 禁用词", not hit, str(hit))
check("8e. 演示数据有醒目标注", "演示" in SRC and "demo_line" in COMP)

print()
if failures:
    print(f"UI CONSISTENCY TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("UI CONSISTENCY TEST PASSED")
