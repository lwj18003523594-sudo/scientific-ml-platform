# -*- coding: utf-8 -*-
"""最终演示（AUTOPILOT F2）：验收数据 A 走新手「一键分析」，全部接受默认答案，产出放进 docs/final_demo/。

步骤与 tests/ui/test_app_v3.py::test_e12_k9_one_click_with_acceptance_A 相同，只是问题 1 不改默认答案：
  首页「开始分析」→ 选示例数据 A → 体检 → 三个问题（全部默认）→ 提交 → 后台工作进程处理 → 结论卡
然后调用论文结果包（src/paper_v3.build_result_package）导出图与模型卡，并截一张结论卡（1440×900 浅色）。
本脚本只读取内核产出，不计算、不改写任何指标与等级。

用法：python scripts/final_demo.py [--workspace _work/final_ws]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "final_demo"
sys.path.insert(0, str(ROOT))


def one_click(ws: Path) -> str:
    from streamlit.testing.v1 import AppTest
    from src.core.pipeline import Workspace
    from src.worker.worker import main as worker_main
    os.environ["MLP_WORKSPACE"] = str(ws)
    at = AppTest.from_file(str(ROOT / "src" / "ui" / "app_v3.py"), default_timeout=600)
    at.query_params["mode"] = "novice"
    at.query_params["page"] = "start"
    at.run()
    at.button(key="hero_start").click().run()
    a_name = next(p.name for p in (ROOT / "data" / "acceptance").iterdir() if p.name.startswith("A_双阳极"))
    at.selectbox(key="acc_pick").set_value(a_name).run()
    at.button(key="to_check").click().run()
    at.button(key="to_questions").click().run()
    def val(v):                                     # 多选为列表，单选为字符串：原样记录
        return v if isinstance(v, str) else list(v)
    answers = {"q1": val(at.pills(key="q1").value)}
    at.button(key="q1_next").click().run()
    answers["q2"] = val(at.pills(key="q2").value)
    at.button(key="q2_next").click().run()
    answers["q3"] = at.segmented_control(key="q3").value
    at.button(key="start").click().run()
    assert not at.exception, [e.value for e in at.exception]
    led = Workspace(str(ws)).ledger()
    jobs = led.jobs()
    assert len(jobs) == 1, jobs
    worker_main(once=True, workspace=None, use_subprocess=False)
    j = led.job(jobs[0]["id"])
    assert j["status"] == "done", j
    at.run()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    runs = sorted((ws / "runs").iterdir(), key=lambda p: p.stat().st_mtime)
    print("默认答案：", json.dumps(answers, ensure_ascii=False))
    (OUT / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    return runs[-1].name


def export(ws: Path, run_id: str):
    from src.paper_v3 import build_result_package
    run_dir = ws / "runs" / run_id
    res = build_result_package(run_dir, preset="nature", workspace=str(ws))
    pkg = Path(res["dir"])
    for f in ("model_card.md", "methods_zh.md", "methods_en.md", "doctor_report.md", "run_manifest.json"):
        if (pkg / f).exists():
            shutil.copy2(pkg / f, OUT / f)
    for f in pkg.glob("*.md"):
        if f.name.startswith(("block_report_", "not_released_")):
            shutil.copy2(f, OUT / f.name)
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    # 结论卡原文（内核给出的字段，原样写出）
    cards = {t: {"grade": r.get("grade"), "card": r.get("card"), "blocked": r.get("blocked")} for t, r in results.items()}
    (OUT / "conclusion_cards.json").write_text(json.dumps(cards, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    figs = OUT / "figures"
    if figs.exists():
        shutil.rmtree(figs)
    figs.mkdir()
    # 三张主要论文图：第一个放行回归目标的实测-预测图、排行榜、特征重要性（每种格式都复制，含元数据与 CSV）
    recs = res["figures"]
    chosen = []
    for prefix in ("fig1_parity_", "fig3_leaderboard_", "fig4_importance_"):
        r = next((x for x in recs if x["figure_id"].startswith(prefix)), None)
        if r:
            chosen.append(r)
    for r in chosen:
        for p in Path(res["dir"], "02_结果图").glob(r["figure_id"] + ".*"):      # V3.2：两段式目录
            shutil.copy2(p, figs / p.name)
    summary = {"run_id": run_id, "released": res["released"], "s8_ok": res["s8_ok"],
               "figures_all": [x["figure_id"] for x in recs], "figures_copied": [x["figure_id"] for x in chosen]}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def card_shot(ws: Path, run_id: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    import ui_review
    shots = OUT / "_shot"
    rep = ui_review.shoot(ws, {"mid": run_id}, only=["card_c"], viewports=[(1440, 900)], schemes=["light"], out=shots)
    for p in shots.glob("*.png"):
        shutil.copy2(p, OUT / "conclusion_card_1440x900_light.png")
    print("截图检查：外部请求", rep["external_requests"], "控制台报错", rep["console_errors"][:5])
    shutil.rmtree(shots)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=str(ROOT / "_work" / "final_ws"))
    ap.add_argument("--run", default=None, help="跳过一键分析，直接用已有运行导出")
    ap.add_argument("--no-shot", action="store_true")
    a = ap.parse_args()
    ws = Path(a.workspace)
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.run and ws.exists():
        sys.exit(f"工作区 {ws} 已存在，请换一个路径或用 --run 指定已有运行")
    ws.mkdir(parents=True, exist_ok=True)
    run_id = a.run or one_click(ws)
    print("run_id", run_id)
    export(ws, run_id)
    if not a.no_shot:
        card_shot(ws, run_id)
