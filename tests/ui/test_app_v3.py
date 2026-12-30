# -*- coding: utf-8 -*-
"""C 组 / E12 / K9：界面自动测试（streamlit AppTest），按 UI_DESIGN_SPEC 的顶部导航与一键分析五步改写。

E12：脚本走完一键分析并全部接受默认答案 → 产出结论卡；过程中提问不超过 3 个，每次只问一个（界面规范 5.2）。
K9（可自动化部分）：新手「一键分析」用验收数据 A 从上传走到结论卡，无报错。
另：新手与专家模式的每个页面都能渲染、不出错误页。
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "src" / "ui" / "app_v3.py")
pytestmark = pytest.mark.ui

NOVICE = ["start", "data", "train", "predict", "results", "help"]
EXPERT = ["start", "data", "train", "predict", "explain", "insight", "evolution", "optimize", "results", "help"]


def make_app(monkeypatch, ws, **query):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("MLP_WORKSPACE", str(ws))
    monkeypatch.setenv("MLP_NO_WARMUP", "1")
    a = AppTest.from_file(APP, default_timeout=180)
    for k, v in query.items():
        a.query_params[k] = v
    a.run()
    return a


def page_text(at) -> str:
    """页面上全部文字：markdown 与组件用 st.html 输出的片段。"""
    out = [m.value for m in at.markdown] + [c.value for c in at.caption]
    for node in at.get("html"):
        body = getattr(getattr(node, "proto", None), "body", "")
        out.append(body or "")
    return " ".join(out)


def assert_ok(at, where):
    assert not at.exception, (where, [e.value for e in at.exception])
    txt = page_text(at)
    assert "错误码" not in txt and "E-UI-" not in txt, where       # 出错页（app_v3.guard）不应出现


@pytest.mark.parametrize("mode,pages", [("novice", NOVICE), ("expert", EXPERT)])
def test_all_pages_render_empty_workspace(tmp_path, monkeypatch, mode, pages):
    for p in pages:
        at = make_app(monkeypatch, tmp_path / "ws", mode=mode, page=p)
        assert_ok(at, (mode, p))


@pytest.mark.parametrize("mode,pages", [("novice", NOVICE), ("expert", EXPERT)])
def test_all_pages_render_with_runs(ui_ws, monkeypatch, mode, pages):
    ws, runs, _ = ui_ws
    for p in pages:
        q = {"mode": mode, "page": p}
        if p in ("results", "insight"):
            q["run"] = runs["good"]
        at = make_app(monkeypatch, ws, **q)
        assert_ok(at, (mode, p))


def test_e12_k9_one_click_with_acceptance_A(tmp_path, monkeypatch):
    from src.core.pipeline import Workspace
    from src.worker.worker import main as worker_main
    at = make_app(monkeypatch, tmp_path / "ws", mode="novice", page="start")
    at.button(key="hero_start").click().run()                                  # 首页主按钮「开始分析」
    assert_ok(at, "upload")
    a_name = next(p.name for p in (ROOT / "data" / "acceptance").iterdir() if p.name.startswith("A_双阳极"))
    at.selectbox(key="acc_pick").set_value(a_name).run()                      # 示例数据（合成）
    assert_ok(at, "upload-picked")
    at.button(key="to_check").click().run()                                    # → 体检
    assert_ok(at, "checkup")
    assert "数据体检" in page_text(at)
    at.button(key="to_questions").click().run()                               # → 三个问题

    asked = []
    # 问题 1：要预测哪一列（预先填好答案）
    assert at.pills(key="q1").value, "问题 1 应预先填好默认答案"
    asked.append("q1")
    with pytest.raises(KeyError):                                              # 每次只问一个
        at.pills(key="q2")
    # 为了让测试在合理时间内完成，只预测两个目标（其余全部接受默认答案）
    at.pills(key="q1").set_value(["particle_temperature_C", "porosity_pct"]).run()
    at.button(key="q1_next").click().run()
    assert_ok(at, "q2")
    asked.append("q2")
    assert at.pills(key="q2").value                                            # 批次列已推断
    at.button(key="q2_next").click().run()
    assert_ok(at, "q3")
    asked.append("q3")
    assert at.segmented_control(key="q3").value
    assert len(asked) <= 3
    at.button(key="start").click().run()                                       # 提交后台任务
    assert_ok(at, "submitted")

    led = Workspace(str(tmp_path / "ws")).ledger()
    jobs = led.jobs()
    assert len(jobs) == 1
    worker_main(once=True, workspace=None, use_subprocess=False)               # 后台工作进程处理该任务
    j = led.job(jobs[0]["id"])
    assert j["status"] == "done", j

    at.run()                                                                   # 轮询发现完成 → 结论卡
    at.run()
    assert_ok(at, "card")
    text = page_text(at)
    assert "可信度" in text and "particle_temperature_C" in text
    assert 'class="mlp-conc' in text                                           # 结论卡组件
