# -*- coding: utf-8 -*-
"""V3.1 交互：结果包改为后台生成、动画只播一次、切换时不崩溃、刷新耗时上限。"""
import re
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "src" / "ui" / "app_v3.py")
pytestmark = pytest.mark.ui


def _app(monkeypatch, ws, **q):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("MLP_WORKSPACE", str(ws))
    monkeypatch.setenv("MLP_NO_WARMUP", "1")
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params.update(q)
    at.run()
    assert not at.exception
    return at


def _html(at) -> str:
    return " ".join(getattr(getattr(n, "proto", None), "body", "") or "" for n in at.get("html")) + \
        " ".join(m.value for m in at.markdown)


def test_export_runs_in_background_and_offers_download(ui_ws, monkeypatch):
    """点「导出结果包」只提交后台任务（界面不卡），工作进程完成后出现下载按钮。"""
    from src.core.pipeline import Workspace
    from src.worker.worker import main as worker_main
    ws, runs, _ = ui_ws
    rid = runs["good"]
    at = _app(monkeypatch, ws, mode="novice", page="results", run=rid)
    t0 = time.perf_counter()
    at.button(key=f"pkg_{rid}").click().run()
    assert time.perf_counter() - t0 < 10                     # V3.0 这里要在界面线程里出完所有图
    assert not at.exception
    led = Workspace(str(ws)).ledger()
    jobs = [j for j in led.jobs() if j["kind"] == "package"]
    assert jobs and jobs[0]["status"] == "queued"
    worker_main(once=True, workspace=None, use_subprocess=False)
    assert led.job(jobs[0]["id"])["status"] == "done", led.job(jobs[0]["id"])
    assert (ws / "runs" / rid / f"result_package_{rid}.zip").exists()
    at.run()
    at.run()
    assert not at.exception
    labels = [getattr(b, "label", None) or getattr(getattr(b, "proto", None), "label", "") for b in at.get("download_button")]
    assert any("下载结果包" in (x or "") for x in labels), labels


def test_figure_settings_tab_saves_language_and_names(ui_ws, monkeypatch):
    """V3.1.1：详情里的「出图设置」保存图中文字语言与列显示名，导出结果包时生效。"""
    from src.paper_v3 import load_figure_settings
    ws, runs, _ = ui_ws
    rid = runs["good"]
    at = _app(monkeypatch, ws, mode="novice", page="results", run=rid)
    at.button(key=f"det_{rid}").click().run()
    assert not at.exception
    at.segmented_control(key=f"figlang_{rid}").set_value("English").run()
    at.button(key=f"figsave_{rid}").click().run()
    assert not at.exception
    s = load_figure_settings(str(ws))
    assert s["language"] == "en" and s["columns"], s


def test_card_reveal_plays_once_per_session(ui_ws, monkeypatch):
    ws, runs, grades = ui_ws
    rid = runs["good"]
    if not any(g in ("A", "B") for g in grades["good"].values()):
        # Use a separate, genuinely trained positive control. Never alter a grade to test the animation.
        import numpy as np
        import pandas as pd
        from src.core.pipeline import RunConfig,run
        rng=np.random.default_rng(919)
        x,z=rng.normal(size=(2,160))
        data=pd.DataFrame(dict(batch_id=np.arange(160)//4,x=x,z=z,y=5*x-2*z+rng.normal(size=160)*1.4))
        ws=ws.parent/"reveal_control"
        result=run(RunConfig(data=data,targets=["y"],workspace=str(ws),only_models=["ridge"],mode="L3",
            master_seed=712,nested=True,stability=False,loo_reference=False,tune=False,features=["x","z"]))
        assert result["results"]["y"]["grade"]["grade"] in ("A","B")
        rid=result["run_id"]
    # 注意：页面注入的样式表里本来就有 .mlp-reveal / .mlp-static 规则，只能检查元素自己的 class
    reveal = re.compile(r'<article class="[^"]*\bmlp-reveal\b')
    at = _app(monkeypatch, ws, mode="novice", page="results", run=rid)
    assert reveal.search(_html(at))
    at.run()
    assert not reveal.search(_html(at))                       # 同一张卡第二次显示时直接给终态


def test_home_hero_animates_only_first_time(ui_ws, monkeypatch):
    ws, _, _ = ui_ws
    at = _app(monkeypatch, ws, mode="novice", page="start")
    assert 'class="mlp-hero"' in _html(at)
    at.run()
    assert 'class="mlp-hero mlp-static"' in _html(at)


def test_expert_switch_run_keeps_working(ui_ws, monkeypatch):
    """专家模式在解析页 / 预测页切换「哪次分析」后，上次选的目标不在新结果里也不报错。"""
    ws, runs, _ = ui_ws
    at = _app(monkeypatch, ws, mode="expert", page="explain")
    ids = list(runs.values())
    for rid in ids:
        at.selectbox(key="ex_run").set_value(rid).run()
        assert not at.exception
        assert "错误码" not in _html(at)


def test_expert_train_page_with_jobs(tmp_path, monkeypatch):
    """账本里有任务时「③ 训练」页同时渲染运行监视与模型库两个列表（V3.0 因搜索框重复键整页出错）。"""
    from src.core.pipeline import Workspace
    from src.worker.worker import submit
    ws = tmp_path / "ws"
    led = Workspace(str(ws)).ledger()
    j = submit(led, {"data": "x.csv"})
    led.update_job(j, status="done", progress=1.0)
    at = _app(monkeypatch, ws, mode="expert", page="train")
    assert "错误码" not in _html(at)
    at.run()
    assert not at.exception and "错误码" not in _html(at)


def test_warm_reruns_are_fast(ui_ws, monkeypatch):
    """热刷新（每次点击触发的重跑）在常用页面上不超过 1.5 秒（宽松上限，防止性能回退）。"""
    ws, runs, _ = ui_ws
    slow = []
    for mode, page, extra in [("novice", "start", {}), ("novice", "results", {"run": runs["mid"]}),
                              ("expert", "explain", {}), ("novice", "start", {"flow": "1", "sample": "A_双阳极"})]:
        at = _app(monkeypatch, ws, mode=mode, page=page, **extra)
        at.run()
        t0 = time.perf_counter()
        at.run()
        dt = time.perf_counter() - t0
        if dt > 1.5:
            slow.append((mode, page, extra, round(dt, 2)))
    assert not slow, slow
