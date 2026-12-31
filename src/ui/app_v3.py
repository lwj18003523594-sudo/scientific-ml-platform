# -*- coding: utf-8 -*-
"""科研机器学习平台主入口（纯 ML 独立版；视觉与交互遵循 docs/UI_DESIGN_SPEC.md）。

架构特性：
1. 纯血科研机器学习工作台：聚焦数据体检、多模型嵌套交叉验证竞赛、SHAP 解析、颗粒三维演化、逆向 Pareto 寻优与论文图表交付；
2. 零外部仿真软件依赖：开箱即用，空账本下全部页面均可零异常独立运行；
3. 前端绝不直接创建计算子进程，所有训练、结果包生成与账本回放统一写 SQLite jobs 表由单实例 worker.py 串行执行。
"""
from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.ui import components as C  # noqa: E402
from src.ui import theme  # noqa: E402
from src.ui.pages import common as K  # noqa: E402


def _version() -> str:
    try:
        v = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        return v.lstrip("Vv") or "4.2.0"
    except OSError:
        return "4.2.0"


VERSION = _version()
WARM_MODULES = (
    "sklearn.ensemble", "sklearn.linear_model", "sklearn.gaussian_process", "plotly.graph_objects",
    "src.core.data.doctor", "src.core.data.roles", "src.core.predict", "src.core.report",
    "src.core.optimize", "src.core.gates", "openpyxl", "src.paper_v3",
    "src.ui.pages.start", "src.ui.pages.results", "src.ui.pages.predict", "src.ui.pages.evolution",
    "src.ui.pages.expert", "src.ui.pages.help",
)

NOVICE = {
    "start": "① 首页",
    "data": "② 数据",
    "train": "③ 训练",
    "predict": "④ 预测",
    "results": "⑤ 结果",
}
EXPERT = {
    "start": "① 首页",
    "data": "② 数据",
    "train": "③ 训练",
    "predict": "④ 预测",
    "explain": "⑤ 解析",
    "insight": "⑥ 洞察",
    "evolution": "⑦ 演化",
    "optimize": "⑧ 逆向",
    "results": "⑨ 输出",
    "help": "帮助",
}
ALL_ML_ROUTES = set(EXPERT) | {"results", "help"}
MODES = {"novice": "新手", "expert": "专家"}
THEMES = {"system": "跟随系统", "light": "浅色", "dark": "深色"}

_T_START = time.perf_counter()


def _warm(ws_root: str):
    try:
        _warm_inner(ws_root)
    finally:
        _perf_log("预热完成", time.perf_counter() - _T_START)


def _warm_inner(ws_root: str):
    import importlib

    def _imp(names):
        for m in names:
            try:
                importlib.import_module(m)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.05)

    time.sleep(1.5)
    pages = [m for m in WARM_MODULES if m.startswith("src.ui.pages.")]
    _imp(pages)
    try:
        from src.model_zoo.admin import catalog
        catalog()
    except Exception:  # noqa: BLE001
        pass
    try:
        from src.ui.pages.predict import prewarm
        prewarm(ws_root)
    except Exception:  # noqa: BLE001
        pass
    _imp([m for m in WARM_MODULES if m not in pages])


@st.cache_resource(show_spinner=False)
def _start_warmup(ws_root: str) -> bool:
    if os.environ.get("MLP_NO_WARMUP") != "1":
        threading.Thread(target=_warm, args=(ws_root,), name="mlp-warmup", daemon=True).start()
    return True


def _perf_log(page: str, seconds: float) -> None:
    if os.environ.get("MLP_PROFILE") != "1":
        return
    try:
        p = K.workspace().root / "outputs" / "logs" / "ui_perf.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{page}\t{seconds * 1000:.0f} ms\n")
    except OSError:
        pass


def _ml_page_fn(page: str, expert: bool):
    from src.ui.pages import evolution as EV
    from src.ui.pages import expert as X
    from src.ui.pages import help as H
    from src.ui.pages import predict as PR
    from src.ui.pages import results as R
    from src.ui.pages import start as S

    table = {
        "start": S.render,
        "results": X.render_output if expert else R.render,
        "predict": PR.render,
        "evolution": EV.render,
        "help": H.render,
        "data": X.render_data,
        "train": X.render_train,
        "explain": X.render_explain,
        "insight": X.render_insight,
        "optimize": PR.render_optimize,
    }
    return table.get(page, S.render)


def guard(fn, *a, **kw):
    """全局错误护栏：出错时不崩溃白屏，记录完整堆栈到 outputs/logs/ui_errors.log 并提供诊断包。"""
    try:
        fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("RerunException", "StopException", "RerunData"):
            raise
        code = "E-UI-" + hashlib.sha256(type(e).__name__.encode()).hexdigest()[:3].upper()
        try:
            p = K.workspace().root / "outputs" / "logs" / "ui_errors.log"
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {code}\n{traceback.format_exc()}\n")
        except OSError:
            pass
        C.page_header("你的数据没有丢", "这一页的操作没有完成，其他页面不受影响。")
        C.notice(f"页面出错（错误码 {code}）。", "工作区数据与已完成的分析均完整保留。",
                 "请重试；仍然出错时生成诊断包并反馈。", "stop")
        from src.ui.pages.help import diagnostics
        diagnostics("diag_err")
        with st.expander("技术细节"):
            st.code(traceback.format_exc(), language=None)


def _init_state():
    p = K.prefs()
    q = st.query_params
    ss = st.session_state

    if "mode_ui" not in ss:
        ss["mode_ui"] = q.get("mode") if q.get("mode") in MODES else p.get("mode", "novice")
    if "theme_mode" not in ss:
        ss["theme_mode"] = q.get("theme") if q.get("theme") in THEMES else p.get("theme", "system")

    q_page = q.get("page")
    q_changed = ss.get("_last_q_page") != q_page

    if "ml.page" not in ss or q_changed:
        if q_page in ALL_ML_ROUTES:
            ss["ml.page"] = q_page
        elif "ml.page" not in ss:
            ss["ml.page"] = "start"

    ss["_last_q_page"] = q_page

    if q.get("run"):
        ss.setdefault("res_run", q.get("run"))
        ss.setdefault("ml.res_run", q.get("run"))
    if q.get("flow") and "flow" not in ss:
        try:
            ss["flow"] = {"step": int(q.get("flow"))}
        except ValueError:
            pass
        smp = q.get("sample")
        if smp:
            hit = sorted(K.ACC_DIR.glob(f"{smp}*"))
            if hit:
                ss["flow"].update(path=str(hit[0]), sheet=None, demo=True)
        if "flow" in ss:
            ss["ml.flow"] = ss["flow"]


def _sync_ml_nav():
    picked = st.session_state.get("nav")
    if picked in ALL_ML_ROUTES:
        st.session_state["ml.page"] = picked


def _topbar(ml_pages: dict):
    ss = st.session_state
    with st.container(key="topbar", gap="small"):
        with st.container(key="toolbar_controls", horizontal=True, vertical_alignment="center", gap="small"):
            C.brand(VERSION)
            if K.active_job() is not None:
                _job_indicator()
            pop_lbl = MODES[ss["mode_ui"]] + "模式"
            with st.popover(pop_lbl, icon=":material/tune:", type="tertiary", key="settings",
                            help="切换界面模式、外观与辅助页"):
                st.segmented_control("使用模式", list(MODES), format_func=MODES.get, key="mode_ui", required=True)
                C.caption("新手模式聚焦四步核心流程；专家模式开放十步全功能工作台。")
                if ss["mode_ui"] == "novice":
                    q1, q2 = st.columns(2)
                    if q1.button("历史结果", key="nov_go_res", type="secondary", width="stretch"):
                        K.go_ml("results")
                    if q2.button("帮助诊断", key="nov_go_help", type="secondary", width="stretch"):
                        K.go_ml("help")
                st.segmented_control("界面外观", list(THEMES), format_func=THEMES.get, key="theme_mode", required=True)
                C.caption("偏好仅保存在本机工作区。")

        cur_ml = ss.get("ml.page", "start")
        in_bar = cur_ml in ml_pages
        ss["nav"] = cur_ml if in_bar else None
        st.segmented_control(
            "ML 导航",
            list(ml_pages),
            format_func=ml_pages.get,
            key="nav",
            label_visibility="collapsed",
            required=in_bar,
            on_change=_sync_ml_nav,
        )


def _job_indicator():
    """后台 ML 任务进度环。"""
    if not K.active_job():
        return

    @st.fragment(run_every=3)
    def _live():
        jobs = K.active_jobs()
        if not jobs:
            C.caption("后台任务已结束")
            return
        j = jobs[0]
        p = float(j.get("progress") or 0)
        with st.popover(f"ML {int(p * 100)}%", icon=":material/progress_activity:", type="tertiary",
                        key="jobs_drawer", help="后台串行队列：点开查看训练与导出实时进度"):
            from src.ui.copy import text
            from src.ui.pages.start import eta_text, stage_index

            C.caption(f"当前活跃任务：{len(jobs)} 项")
            C.ring(p)
            if j.get("kind") == "run":
                stages = text("stages")
                i = stage_index(p)
                C.body(f"ML 训练 · {stages[i][0]} · {stages[i][1]}")
            else:
                C.body({"package": "生成论文结果包", "replay": "账本回放校验"}.get(j.get("kind"), "后台任务")
                       + (f" · {j.get('message')}" if j.get("message") else ""))
            C.caption(eta_text(j))
            if j.get("status") in ("queued", "running") and K.worker_running() is False:
                C.caption("后台单实例 Worker 未运行：重新运行平台启动脚本（Windows 双击 01_Windows_启动平台.bat，Mac 双击 01_Mac_启动平台.command）后将从断点自动续跑。")
    _live()


def main():
    t0 = time.perf_counter()
    fav = ROOT / "assets" / "platform_icon.png"
    st.set_page_config(
        page_title=f"科研机器学习平台 V{VERSION}",
        layout="wide",
        initial_sidebar_state="collapsed",
        page_icon=str(fav) if fav.exists() else ":material/insights:",
    )
    _init_state()
    ss = st.session_state

    if ss.get("nav_target"):
        tgt = ss.pop("nav_target")
        if tgt in ALL_ML_ROUTES:
            ss["ml.page"] = tgt

    expert = ss["mode_ui"] == "expert"
    theme.inject(ss["theme_mode"])
    C.keyboard()

    ml_pages = EXPERT if expert else NOVICE
    _topbar(ml_pages)
    K.save_prefs(mode=ss["mode_ui"], theme=ss["theme_mode"])

    ml_page = ss.get("ml.page") if ss.get("ml.page") in ALL_ML_ROUTES else "start"
    if not expert and ml_page not in NOVICE and ml_page not in ("results", "help"):
        ml_page = "start"
        ss["ml.page"] = "start"
    guard(_ml_page_fn(ml_page, expert), expert=expert)
    _perf_log(f"ml.{ml_page}", time.perf_counter() - t0)

    C.sunset_divider()
    _start_warmup(str(K.workspace().root))


main()
