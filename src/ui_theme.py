# -*- coding: utf-8 -*-
"""平台界面设计系统：全局样式 + 通用 HTML 组件。

视觉与交互参照 Apple 官网：
- 画布与卡片：浅灰画布上放白色大圆角卡片，阴影极淡，靠留白分组；
- 字体：全站 7 级字号，正文 16px，中文用思源黑体（Noto Sans SC）/ 苹方，中文不加负字距；
  首页用居中的大标题首屏 + 黑色数据展示块；
- 操作：蓝色胶囊主按钮、蓝色描边次按钮，按下有轻微回弹；
- 导航：浅色侧边栏竖排导航，顶部状态行吸顶并做毛玻璃；
- 动效：内容滚入视野时淡入上浮（CSS 滚动驱动动画，浏览器不支持时直接显示），
  切页时内容渐显，悬停卡片轻微上浮，页面重算时的灰显被延后并减弱；
  全部尊重系统的「减少动态效果」设置。

分层：
- 颜色令牌唯一定义处 = src/plot_style.py 的 UI_*（hex 不散落），这里经 CSS 变量注入；
- Streamlit 原生主题 = .streamlit/config.toml（字体、圆角、语义色、侧边栏配色）；
- 本模块只补原生主题管不到的组件细节，不修改任何业务逻辑。

导航仍是一个 st.tabs：只用 CSS 把标签列固定到侧边栏位置。各页面的控件都保持渲染，
切页不丢输入（换成真正的按页渲染会让未显示页面的控件状态被 Streamlit 回收）。

本模块顶层不 import streamlit，便于测试与被脚本读取。
"""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

from . import plot_style as ps

ASSETS = Path(__file__).resolve().parents[1] / "assets"

RAIL_WIDTH = 256          # 侧边导航宽度
NAV_TOP = 76              # 导航起点（品牌区高度）
NAV_ITEM = 38             # 单个导航项高度
NAV_COUNT = 8
NAV_BOTTOM = NAV_TOP + NAV_COUNT * (NAV_ITEM + 2) + 14   # 导航之下才是工作区控件
EASE = "cubic-bezier(.2, .8, .2, 1)"                      # 统一缓动曲线

CSS_VARS = f"""
:root {{
  --rail-bg: {ps.UI_RAIL};
  --ink-900: {ps.UI_INK_900}; --ink-800: {ps.UI_INK_800}; --ink-700: {ps.UI_INK_700};
  --ink-text: {ps.UI_INK_TEXT}; --ink-muted: {ps.UI_INK_MUTED};
  --canvas: {ps.UI_CANVAS}; --surface: {ps.UI_SURFACE}; --subtle: {ps.UI_SUBTLE};
  --border: {ps.UI_BORDER}; --hairline: {ps.UI_HAIRLINE};
  --text: {ps.UI_TEXT}; --text-2: {ps.UI_TEXT_2}; --muted: {ps.UI_MUTED}; --tertiary: {ps.UI_TERTIARY};
  --action: {ps.UI_ACTION}; --action-hover: {ps.UI_ACTION_HOVER};
  --primary: {ps.UI_PRIMARY}; --primary-deep: {ps.UI_PRIMARY_DEEP};
  --primary-soft: {ps.UI_PRIMARY_SOFT}; --primary-line: {ps.UI_PRIMARY_LINE};
  --ember: {ps.UI_EMBER}; --ember-deep: {ps.UI_EMBER_DEEP}; --ember-bright: {ps.UI_EMBER_BRIGHT};
  --ember-soft: {ps.UI_EMBER_SOFT}; --ember-line: {ps.UI_EMBER_LINE};
  --good: {ps.UI_GOOD}; --good-deep: {ps.UI_GOOD_DEEP}; --good-soft: {ps.UI_GOOD_SOFT};
  --warn: {ps.UI_WARN}; --warn-deep: {ps.UI_WARN_DEEP}; --warn-soft: {ps.UI_WARN_SOFT};
  --bad: {ps.UI_BAD}; --bad-deep: {ps.UI_BAD_DEEP}; --bad-soft: {ps.UI_BAD_SOFT};
  --rail: {RAIL_WIDTH}px; --nav-top: {NAV_TOP}px; --nav-item: {NAV_ITEM}px; --nav-bottom: {NAV_BOTTOM}px;
  --ease: {EASE};
  --card-shadow: 0 2px 6px rgba(0, 0, 0, .03), 0 12px 32px rgba(0, 0, 0, .05);
  --card-shadow-hover: 0 4px 10px rgba(0, 0, 0, .04), 0 22px 48px rgba(0, 0, 0, .09);

  /* 兼容 V1.6 起的语义变量：src/evidence.py 等模块的徽标继续引用这些名字 */
  --gray-ink: {ps.UI_TEXT}; --gray-muted: {ps.UI_MUTED}; --gray-border: {ps.UI_HAIRLINE};
  --gray-paper: {ps.UI_SUBTLE}; --gray-ref: {ps.GRAY_REF};
  --blue-signal: {ps.UI_PRIMARY_DEEP}; --blue-mid: {ps.UI_PRIMARY};
  --blue-light: {ps.UI_PRIMARY_LINE}; --blue-faint: {ps.UI_PRIMARY_SOFT};
  --pink-accent: {ps.UI_EMBER_DEEP}; --pink-mid: {ps.UI_EMBER_LINE}; --pink-light: {ps.UI_EMBER_SOFT};
  --sem-good: {ps.UI_GOOD}; --sem-bad: {ps.UI_BAD};
}}
"""

CSS_BODY = """
/* ======================================================================
   排版规范（全站只用 7 级字号；中文不加负字距）
     12 微型：标签、角标        14 次要：说明、表单标签、按钮、表格
     16 正文：段落、输入框、展开项标题                19 引导：页面导语、卡片标题
     22 小节标题、普通数字      34 页面标题、首页大数字      首屏：clamp(40–64)
   行距：14→1.65  16→1.7  19→1.5  22→1.35  34→1.2  首屏→1.1
   行长：说明文字最多约 46 字一行，正文约 48 字一行，长段不再横贯整屏
   ====================================================================== */
html, body, .stApp { background: var(--canvas); color: var(--text); }
body { -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
  font-variant-numeric: tabular-nums; letter-spacing: .01em; }
footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stMain"] { scroll-behavior: smooth; }
[data-testid="stMainBlockContainer"] { max-width: 1080px; padding: 0 56px 140px; }

h1, h2, h3, h4 { letter-spacing: 0 !important; }
h1 { font-size: 34px !important; font-weight: 600 !important; line-height: 1.2; }
h2 { font-size: 34px !important; font-weight: 600 !important; line-height: 1.2; }
h3 { font-size: 19px !important; font-weight: 600 !important; line-height: 1.5; }
p, li, .stMarkdown { line-height: 1.7; text-align: left; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { font-size: 16px; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] > p { max-width: 48em; }
[data-testid="stCaptionContainer"], .stCaption, small {
  font-size: 14px !important; line-height: 1.65; color: var(--muted); }
[data-testid="stMain"] [data-testid="stCaptionContainer"] { max-width: 46em; }
[data-testid="stCaptionContainer"] p { font-size: 14px !important; }
[data-testid="stWidgetLabel"] p { font-size: 14px !important; font-weight: 500; color: var(--text-2); line-height: 1.5; }
[data-testid="stMainBlockContainer"] hr, hr { border: none; border-top: 1px solid var(--hairline); margin: 32px 0; }
[data-testid="stVerticalBlock"] { gap: 16px; }
a { transition: color .2s var(--ease); }

/* ---- 按钮：蓝色胶囊主按钮，蓝色描边次按钮，按下回弹 ---- */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
  min-height: 38px; padding: 0 20px; border-radius: 980px; font-weight: 400; box-shadow: none;
  transition: background .25s var(--ease), color .25s var(--ease), border-color .25s var(--ease),
              transform .15s var(--ease); }
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-secondary"] p,
[data-testid="stDownloadButton"] button p { font-size: 14px; letter-spacing: .02em; }
[data-testid="stBaseButton-primary"] {
  background: var(--action); color: #FFFFFF; border: 1px solid var(--action); }
[data-testid="stBaseButton-primary"]:hover {
  background: var(--action-hover); border-color: var(--action-hover); color: #FFFFFF; }
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {
  background: transparent; color: var(--primary-deep); border: 1px solid var(--primary); }
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
  background: var(--primary); border-color: var(--primary); color: #FFFFFF; }
[data-testid="stBaseButton-primary"]:active, [data-testid="stBaseButton-secondary"]:active,
[data-testid="stDownloadButton"] button:active { transform: scale(.97); }
[data-testid="stBaseButton-primary"]:disabled, [data-testid="stBaseButton-secondary"]:disabled { opacity: .4; }
button:focus-visible { outline: 3px solid var(--primary-line); outline-offset: 2px; }

/* ---- 卡片：白色大圆角，宽松内边距，悬停轻微上浮 ---- */
[class*="st-key-card_"] {
  background: var(--surface); border: 0 !important; border-radius: 22px; padding: 32px 36px;
  box-shadow: var(--card-shadow); transition: box-shadow .45s var(--ease), transform .45s var(--ease); }
[class*="st-key-card_"]:hover { box-shadow: var(--card-shadow-hover); transform: translateY(-2px); }
[class*="st-key-card_"] [data-testid="stVerticalBlock"] { gap: 14px; }
/* 卡片第一个元素是标题时去掉上边距（Streamlit 1.64 中卡片本身就是 stVerticalBlock，两种结构都匹配）；
   标题与下方内容之间留出呼吸空间，避免「上面一大片空白、下面挤在一起」 */
[class*="st-key-card_"] > [data-testid="stElementContainer"]:first-child .dap-section-title,
[class*="st-key-card_"] > div > [data-testid="stElementContainer"]:first-child .dap-section-title { margin-top: 0; }
[class*="st-key-card_"] .dap-section-title { margin-bottom: 8px; }
[data-testid="stPlotlyChart"] { background: var(--surface); border-radius: 22px; padding: 0; overflow: hidden;
  box-shadow: var(--card-shadow); }
[class*="st-key-card_"] [data-testid="stPlotlyChart"] { box-shadow: none; padding: 0; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stAlert"] p { font-size: 14px !important; line-height: 1.65; }

/* ---- 展开项：发丝线分隔的列表 ---- */
[data-testid="stExpander"] details { background: transparent; border: 0; border-radius: 0;
  border-top: 1px solid var(--hairline); box-shadow: none; }
[data-testid="stExpander"] summary { padding: 18px 2px; }
[data-testid="stExpander"] summary p { font-size: 16px !important; font-weight: 500; color: var(--text);
  transition: color .2s var(--ease); }
[data-testid="stExpander"] summary:hover p { color: var(--primary-deep); }
[data-testid="stExpanderDetails"] { padding: 4px 2px 28px; }

/* ---- 数字 ---- */
[data-testid="stMetric"] { background: transparent; border: 0; padding: 2px 0; min-width: 0; }
[data-testid="stMetricLabel"] p { font-size: 14px !important; font-weight: 400; color: var(--muted); }
[data-testid="stMetricValue"] { font-size: 22px !important; font-weight: 600; line-height: 1.35; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  overflow-wrap: anywhere; }

/* ---- 表单 ---- */
[data-testid="stFileUploaderDropzone"] { background: var(--surface); border: 1.5px dashed var(--border);
  border-radius: 16px; transition: border-color .25s var(--ease), background .25s var(--ease); }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--primary); background: var(--primary-soft); }
[data-testid="stTabs"] [role="tabpanel"] { padding-top: 0; }

/* ---- 顶部状态行：吸顶毛玻璃 ---- */
.st-key-dap_topbar { position: sticky; top: 0; z-index: 60; margin: 0 -56px 8px; padding: 10px 56px;
  width: calc(100% + 112px) !important; max-width: none; flex-wrap: nowrap;
  background: rgba(245, 245, 247, .72); -webkit-backdrop-filter: saturate(180%) blur(20px);
  backdrop-filter: saturate(180%) blur(20px); border-bottom: 1px solid rgba(0, 0, 0, .06); }
.st-key-dap_topbar [data-testid="stPopover"] button { min-height: 30px; border: 0; background: transparent;
  color: var(--muted); padding: 0 8px; white-space: nowrap; }
.st-key-dap_topbar [data-testid="stPopover"] button p { font-size: 14px; }
.st-key-dap_topbar [data-testid="stPopover"] button:hover { color: var(--primary-deep); background: transparent; }
.dap-top { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 18px; min-height: 28px;
  font-size: 12px; color: var(--muted); letter-spacing: .02em; }
.dap-crumb b { font-weight: 600; color: var(--text); }
.dap-crumb i { font-style: normal; margin: 0 6px; color: var(--tertiary); }
.dap-stats { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 4px 16px; }
.dap-stat { white-space: nowrap; }
.dap-stat::before { content: ""; display: inline-block; width: 6px; height: 6px; margin: 0 7px 1px 0;
  border-radius: 50%; background: var(--border); vertical-align: middle; }
.dap-stat.good::before { background: var(--good); }
.dap-stat.warn::before { background: var(--warn); }
.dap-flag { padding: 2px 10px; border-radius: 980px; font-size: 12px; font-weight: 500;
  color: var(--ember-deep); background: var(--ember-soft); white-space: nowrap; }

/* ---- 页面标题区 ---- */
.dap-page-head { margin: 40px 0 12px; animation: dap-rise .7s var(--ease) both; }
.dap-page-head h2 { margin: 0; padding: 0; color: var(--text); }
[data-testid="stMarkdownContainer"] .dap-page-head p { margin: 12px 0 0; color: var(--muted); font-size: 19px;
  line-height: 1.5; max-width: 34em; }
.dap-section-title { font-size: 22px; font-weight: 600; line-height: 1.35; color: var(--text); margin: 28px 0 0; }

/* ---- 首页首屏 ---- */
.dap-hero { text-align: center; padding: 72px 0 28px; animation: dap-rise .9s var(--ease) both; }
.dap-hero-icon { display: block; width: 108px; height: 108px; margin: 0 auto 28px; border-radius: 24px;
  box-shadow: 0 18px 40px rgba(0, 0, 0, .20), 0 4px 10px rgba(0, 0, 0, .10); }
.dap-hero-eyebrow { font-size: 19px; font-weight: 500; color: var(--ember); margin-bottom: 14px; }
.dap-hero h1 { margin: 0 auto; padding: 0; font-size: clamp(32px, 3.6vw, 44px) !important;
  line-height: 1.2; color: var(--text); text-wrap: balance; }
[data-testid="stMarkdownContainer"] .dap-hero p { margin: 14px auto 0; max-width: 30em; font-size: 19px;
  line-height: 1.55; color: var(--muted); text-align: center; }
.st-key-smart_hub { animation: dap-rise .9s var(--ease) .12s both; padding-bottom: 24px; }
.st-key-smart_hub [data-testid="stBaseButton-primary"],
.st-key-smart_hub [data-testid="stBaseButton-secondary"] { min-width: 172px; min-height: 46px; }
.st-key-smart_hub [data-testid="stBaseButton-primary"] p,
.st-key-smart_hub [data-testid="stBaseButton-secondary"] p { font-size: 16px; }
.st-key-smart_hub [data-testid="stCaptionContainer"] { text-align: center; margin: 0 auto; }

/* ---- 首页黑色数据展示块 ---- */
.st-key-home_overview { background: var(--ink-900); color: var(--ink-text); border-radius: 30px;
  padding: 48px 52px 44px; margin-top: 40px; }
.st-key-home_overview [data-testid="stVerticalBlock"] { gap: 20px; }
.st-key-home_overview .dap-section-title { color: #FFFFFF; font-size: 34px; line-height: 1.2; margin-top: 0; }
.st-key-home_overview [data-testid="stMetricLabel"] p { color: var(--ink-muted); }
.st-key-home_overview [data-testid="stMetricValue"],
.st-key-home_overview [data-testid="stMetricValue"] * { color: #FFFFFF; font-size: 34px !important; line-height: 1.2; }
.st-key-home_overview [data-testid="stCaptionContainer"], .st-key-home_overview p { color: var(--ink-muted); }
.st-key-home_overview .status-pill { display: block; padding: 16px 18px; border-radius: 16px; font-size: 14px;
  line-height: 1.5; text-align: left; font-weight: 500;
  background: rgba(255, 255, 255, .07) !important; color: #FFFFFF !important; }
.st-key-home_overview .status-pill small { display: block; margin-top: 4px; font-size: 12px; font-weight: 400;
  color: var(--ink-muted); }

/* ---- 三步指示器（只在运行中 / 完成 / 失败时出现） ---- */
.step-wrap { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 0; margin: 8px 0; }
.step-node { font-size: 14px; color: var(--tertiary); }
.step-arrow { flex: 0 0 24px; height: 1px; margin: 0 12px; background: var(--border); }
.step-node.active { color: var(--primary-deep); font-weight: 500; }
.step-node.done { color: var(--good); font-weight: 500; }
.step-node.fail { color: var(--bad); font-weight: 500; }
.step-msg { font-size: 14px; color: var(--muted); margin: 4px 0 8px; text-align: center; }

/* ---- 证据徽标：宽松的信息条，不再把整句塞进 12px 小胶囊 ---- */
.ev-badge { display: inline-block; padding: 7px 12px; border-radius: 10px; font-size: 14px;
  font-weight: 400; vertical-align: middle; max-width: 100%; white-space: normal; line-height: 1.6;
  border-width: 0 !important; }
.demo-banner { color: var(--warn-deep); font-size: 14px; margin: 2px 0; }
[data-testid="stMain"] .demo-banner { display: none; }   /* 顶部状态行已常驻标记演示数据 */
.status-pill { display: inline-block; padding: 3px 12px; border-radius: 980px; font-size: 12px; font-weight: 500; }
.chain-note { color: var(--muted); font-size: 14px; margin: 0; }

/* ---- 流程卡片：独立白色小卡 ---- */
.flow-wrap { display: flex; flex-wrap: wrap; align-items: stretch; gap: 16px; margin: 12px 0; }
.flow-card { flex: 1 1 200px; min-width: 0; padding: 24px 24px; text-align: left; background: var(--surface);
  border-radius: 22px; box-shadow: var(--card-shadow); transition: box-shadow .45s var(--ease), transform .45s var(--ease); }
.flow-card:hover { box-shadow: var(--card-shadow-hover); transform: translateY(-2px); }
.flow-card h4 { margin: 0 0 10px; padding: 0; font-size: 19px; font-weight: 600; color: var(--text);
  white-space: normal; word-break: break-word; line-height: 1.4; }
[data-testid="stMarkdownContainer"] .flow-card p { margin: 4px 0; font-size: 14px; color: var(--muted); line-height: 1.65; }
.flow-arrow { display: none; }
.flow-wrap.grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.flow-wrap.grid2 .flow-card { padding: 28px 30px; }
.flow-card dl { margin: 0; display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 10px 16px; }
.flow-card dt { font-size: 14px; font-weight: 500; color: var(--text-2); white-space: nowrap; line-height: 1.65; }
.flow-card dd { margin: 0; font-size: 14px; color: var(--muted); line-height: 1.65; }
.dap-meta { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px 24px; margin: 4px 0 6px; }
.dap-meta span { display: block; font-size: 12px; color: var(--tertiary); margin-bottom: 4px; }
.dap-meta b { display: block; font-size: 16px; font-weight: 500; color: var(--text); overflow-wrap: anywhere; }
.block-spacing { margin: 32px 0; }

/* ---- 侧边栏（浅色） ---- */
section[data-testid="stSidebar"] { background: var(--rail-bg); border-right: 1px solid var(--hairline); }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] .stCaption { color: var(--muted); font-size: 12px !important; max-width: none; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { font-size: 12px !important; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size: 12px !important; color: var(--tertiary); }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: 14px !important; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { font-size: 14px; }
.dap-brand { display: flex; align-items: center; gap: 10px; }
.dap-brand img { width: 32px; height: 32px; flex: 0 0 32px; border-radius: 8px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, .18); }
.dap-brand b { display: block; font-size: 16px; font-weight: 600; color: var(--text); line-height: 1.25; }
.dap-brand span { display: block; font-size: 12px; color: var(--tertiary); line-height: 1.3; }
.sb-group-title { font-size: 12px; font-weight: 500; color: var(--tertiary); margin: 12px 0 2px; }
section[data-testid="stSidebar"] .status-pill { padding: 0; background: transparent !important; font-size: 12px; }

/* ---- 宽屏：标签列固定到侧边栏，成为左侧竖排导航 ---- */
@media (min-width: 861px) {
  section[data-testid="stSidebar"] { width: var(--rail) !important; min-width: var(--rail) !important;
    max-width: var(--rail) !important; }
  [data-testid="stSidebarHeader"], [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
  [data-testid="stSidebarContent"] { overflow: hidden; }
  [data-testid="stSidebarUserContent"] { position: absolute; top: var(--nav-bottom); bottom: 0; left: 0; right: 0;
    padding: 14px 20px 24px; overflow-y: auto; border-top: 1px solid var(--hairline); scrollbar-width: thin; }
  .dap-brand { position: fixed; top: 0; left: 0; width: var(--rail); height: var(--nav-top);
    padding: 0 22px; z-index: 1000001; }
  [data-testid="stTabs"] [role="tablist"] { position: fixed; top: var(--nav-top); left: 12px;
    width: calc(var(--rail) - 24px); z-index: 1000001; display: flex; flex-direction: column;
    gap: 2px; height: auto; padding: 0; margin: 0; background: transparent; border: 0; box-shadow: none; }
  [data-testid="stTabs"] [role="tab"] { position: relative; width: 100%; height: var(--nav-item);
    padding: 0 12px; justify-content: flex-start; gap: 10px; border-radius: 10px; border: 0; background: transparent;
    color: var(--text); cursor: pointer; transition: background .25s var(--ease), color .25s var(--ease); }
  [data-testid="stTabs"] [role="tab"] p { font-size: 14px; margin: 0; color: inherit; font-weight: 400; }
  [data-testid="stTabs"] [role="tab"] [data-testid="stIconMaterial"] { font-size: 19px; color: var(--tertiary); }
  [data-testid="stTabs"] [role="tab"]:hover { background: rgba(0, 0, 0, .04); }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--primary-soft); color: var(--primary-deep); }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { font-weight: 600; }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] [data-testid="stIconMaterial"] { color: var(--primary); }
  [data-testid="stTabs"] .react-aria-SelectionIndicator,
  [data-testid="stTabs"] [role="tablist"]::after { display: none; }
}

/* ---- 窄屏：导航回到页内，横向换行 ---- */
@media (max-width: 860px) {
  [data-testid="stMainBlockContainer"] { padding: 0 16px 64px; }
  .st-key-dap_topbar { margin: 0 -16px 8px; padding: 10px 16px; width: calc(100% + 32px) !important; }
  [data-testid="stTabs"] [role="tablist"] { flex-wrap: wrap; height: auto; gap: 2px; }
  [data-testid="stTabs"] [role="tab"] { padding: 0 10px; height: 34px; border-radius: 980px; }
  [data-testid="stTabs"] [role="tab"] p { font-size: 14px; margin: 0; }
  .dap-hero { padding: 40px 0 20px; }
  .dap-hero-icon { width: 80px; height: 80px; border-radius: 18px; }
  .dap-page-head { margin: 32px 0 24px; }
  .st-key-home_overview { padding: 28px 22px; border-radius: 24px; }
  [class*="st-key-card_"] { padding: 22px 20px; }
  .flow-wrap.grid2 { grid-template-columns: minmax(0, 1fr); }
  .dap-brand { padding-bottom: 12px; }
}

/* ---- 动效 ---- */
@keyframes dap-rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
@keyframes dap-fade { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes dap-reveal { from { opacity: 0; transform: translateY(32px) scale(.985); } to { opacity: 1; transform: none; } }
/* 切页：新页面内容渐显 */
[data-testid="stTabs"] [role="tabpanel"] { animation: dap-fade .5s var(--ease) both; }
/* 页面重算：灰显延后 0.25s 并减弱，快速操作时不再整页闪一下 */
[data-testid="stElementContainer"][data-stale="true"] { opacity: .6 !important;
  transition: opacity .35s ease .25s !important; }
/* 滚动进入视野时淡入上浮（Chromium / Edge 支持；不支持的浏览器直接显示，不影响使用） */
@supports (animation-timeline: view()) {
  [class*="st-key-card_"], .st-key-home_overview, .flow-wrap {
    animation-name: dap-reveal; animation-duration: 1ms; animation-timing-function: linear;
    animation-fill-mode: both; animation-timeline: view(); animation-range: entry 0% entry 55%; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""


def build_css() -> str:
    return CSS_VARS + CSS_BODY


def inject(st) -> None:
    st.markdown("<style>" + build_css() + "</style>", unsafe_allow_html=True)


def _esc(v) -> str:
    return html.escape(str(v), quote=True)


def logo_data_uri() -> str:
    p = ASSETS / "platform_icon.png"
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def brand_html(version: str) -> str:
    uri = logo_data_uri()
    img = f'<img src="{uri}" alt="">' if uri else ""
    return f'<div class="dap-brand">{img}<div><b>科研机器学习平台</b><span>{_esc(version)}</span></div></div>'


def hero_html(eyebrow: str, title: str, sub: str) -> str:
    """首页首屏：应用图标 +（可选眉题）+ 平台名 + 一句话说明，居中。"""
    uri = logo_data_uri()
    icon = f'<img class="dap-hero-icon" src="{uri}" alt="">' if uri else ""
    eb = f'<div class="dap-hero-eyebrow">{_esc(eyebrow)}</div>' if eyebrow else ""
    return f'<div class="dap-hero">{icon}{eb}<h1>{_esc(title)}</h1><p>{_esc(sub)}</p></div>'


def _split_label(text: str, default: str) -> tuple[str, str]:
    """「方法：XGBoost …」→（方法, XGBoost …）；没有冒号时用默认标签。"""
    head, sep, tail = str(text).partition("：")
    return (head, tail) if sep and len(head) <= 6 else (default, str(text))


def spec_cards_html(cards) -> str:
    """规格卡片（2×2）：标题 + 「标签 / 内容」两列对齐，第一条为输入→输出链路。"""
    out = []
    for title, *items in cards:
        rows = [_split_label(items[0], "输入 → 输出")] + [_split_label(x, "说明") for x in items[1:]]
        dl = "".join(f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in rows)
        out.append(f'<div class="flow-card"><h4>{_esc(title)}</h4><dl>{dl}</dl></div>')
    return f'<div class="flow-wrap grid2">{"".join(out)}</div>'


def meta_grid_html(items) -> str:
    """信息网格：小标签 + 数值，自动按宽度换列。"""
    cells = "".join(f"<div><span>{_esc(k)}</span><b>{_esc(v)}</b></div>" for k, v in items)
    return f'<div class="dap-meta">{cells}</div>'



_STATUS_RE = re.compile(r"<b>(.*?)</b>：(.*)")
_GOOD = {"已加载", "已训练"}
_WARN = {"未加载", "未训练", "等待数据"}


def _parse_status(items) -> dict:
    out = {}
    for item in items:
        m = _STATUS_RE.match(str(item))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def topbar_html(status_items, demo: bool = False) -> str:
    """把 context_status_items 的 7 项状态压成一行（内容只读，不做二次计算）。"""
    st_ = _parse_status(status_items)
    crumb = (f'<span class="dap-crumb"><b>{_esc(st_.get("研究模式", "—"))}</b><i>/</i>'
             f'{_esc(st_.get("数据来源", "—"))}</span>')
    stats = []
    for key, text in (("数据状态", "数据{v}"), ("模型状态", "模型{v}")):
        v = st_.get(key, "—")
        tone = "good" if v in _GOOD else "warn" if v in _WARN else ""
        stats.append(f'<span class="dap-stat {tone}">{_esc(text.format(v=v))}</span>')
    if st_.get("数据记录数", "—") != "—":
        stats.append(f'<span class="dap-stat">{_esc(st_["数据记录数"])} 条记录</span>')
    flag = '<span class="dap-flag">演示数据 · 不得用于科研结论</span>' if demo else ""
    return f'<div class="dap-top">{crumb}<span class="dap-stats">{"".join(stats)}</span>{flag}</div>'


def page_head_html(title: str | None, intro: str = "") -> str:
    parts = []
    if title:
        parts.append(f"<h2>{_esc(title)}</h2>")
    if intro:
        parts.append(f"<p>{_esc(intro)}</p>")
    return f'<div class="dap-page-head">{"".join(parts)}</div>'


def group_title_html(text: str) -> str:
    return f'<div class="sb-group-title">{_esc(text)}</div>'


def section_title_html(text: str) -> str:
    return f'<div class="dap-section-title">{_esc(text)}</div>'


def action_head_html(title: str, hint: str) -> str:
    return f'<p class="dap-action-title">{_esc(title)}</p><p class="dap-action-hint">{_esc(hint)}</p>'
