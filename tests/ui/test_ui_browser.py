# -*- coding: utf-8 -*-
"""界面退出门 U5、U7（docs/UI_DESIGN_SPEC.md 第 9.1 节）：用 Playwright 驱动真实浏览器启动平台。

U5 运行时没有任何外部网络请求（浏览器网络日志为空）
U7 1280×800 与 1440×900 下所有页面无横向滚动、无文字溢出
另：减少动效下页面上只剩纯淡入动画（U4 的运行时旁证）。

Playwright 与 Chromium 是开发依赖（AUTOPILOT 第 1 节第 8 条）；平台运行时不依赖它们。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.ui, pytest.mark.slow]


@pytest.fixture(scope="module")
def browser_report(ui_ws, tmp_path_factory):
    pytest.importorskip("playwright.sync_api", reason="开发依赖 Playwright 未安装（pip install playwright）")
    sys.path.insert(0, str(ROOT / "scripts"))
    import ui_review
    ws, runs, _ = ui_ws
    out = tmp_path_factory.mktemp("ui_review")
    # 两种尺寸都检查；浅色、深色只影响颜色，不影响布局，这里各页都拍浅色，另抽查深色首页与结论卡
    rep = ui_review.shoot(ws, runs, viewports=ui_review.VIEWPORTS, schemes=["light"], out=out)
    dark = ui_review.shoot(ws, runs, only=["start", "results", "card_cd"], viewports=ui_review.VIEWPORTS[:1],
                           schemes=["dark"], out=out)
    rep["pages"].update(dark["pages"])
    rep["external_requests"] = sorted(set(rep["external_requests"]) | set(dark["external_requests"]))
    return rep


def test_u5_no_external_requests(browser_report):
    assert browser_report["external_requests"] == []


def test_u7_no_horizontal_scroll_or_overflow(browser_report):
    pages = browser_report["pages"]
    assert len(pages) >= 2 * 17                      # 新手 4 + 专家 9 + 流程 2 + 结论卡 2，两种尺寸
    sizes = {tuple(v["viewport"]) for v in pages.values()}
    assert sizes >= {(1280, 800), (1440, 900)}
    bad = {k: (v["hscroll"], v["bad"][:3]) for k, v in pages.items() if v["hscroll"] or v["bad"]}
    assert not bad, bad


def test_u4_runtime_reduced_motion_only_fades(browser_report):
    for page, names in browser_report["reduced_motion"].items():
        assert set(names) <= {"mlp-fade"}, (page, names)


def test_pages_have_no_console_errors(browser_report):
    assert browser_report["console_errors"] == []
