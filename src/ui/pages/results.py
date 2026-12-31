# -*- coding: utf-8 -*-
"""结果：结论卡（UI 规范 5.3）、可靠门、选择说明、结果包；专家视图在「查看详情」里展开。

结论句、数字、原因全部来自账本与内核固定模板（SPEC 第 5.7、8.7 节），本页不自行生成描述。
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import components as C
from . import common as K


def _sentences(s: str, n: int) -> list:
    parts = [p + "。" for p in (s or "").split("。") if p.strip()]
    return parts[:n]


def _card_parts(t: str, r: dict, fx: dict, cols=None):
    g = r.get("grade") or {}
    card = r.get("card") or {}
    lines = list(card.get("lines") or [])
    demo = next((l for l in lines if l.startswith("【演示数据】")), None)
    lines = [l for l in lines if l != demo]
    claim = K.localize_text(lines[0] if lines else card.get("headline", ""), cols)
    unit = K.normalize_unit_str(r.get("unit")) or K.col_unit(t) or ""
    mets = []
    if fx.get(f"{t}.card.rmse"):
        mets.append((fx[f"{t}.card.rmse"], unit, "典型误差（±）", ""))
    if fx.get(f"{t}.card.delta"):
        mets.append((fx[f"{t}.card.delta"], "%", "比均值基线的误差小", ""))
    if fx.get(f"{t}.card.n_batches"):
        mets.append((fx[f"{t}.card.n_batches"], "个", "独立批次", ""))
    reasons = g.get("reasons") or []
    alert = (g.get("text", "") + ("：" + "；".join(reasons[:2]) if reasons else "") + "。") if g.get("grade") in ("C", "D") else None
    reason = _sentences(K.localize_text(r.get("selection_text", ""), cols), 2) or ["本目标被可靠门拦截，没有推荐模型。"]
    nexts = list(g.get("climb") or [])
    return g, claim, alert, mets[:3], reason, nexts, demo


def render_run(run_id: str, expert: bool, compact: bool = False):
    res, man = K.read_run(run_id)
    if not res:
        C.skeleton()
        return
    fx = K.facts(run_id)
    targets = list(res)
    t = targets[0]
    if len(targets) > 1:
        t = st.segmented_control("预测目标", targets, default=targets[0],
                                 format_func=K.col_label, key=f"tgt_{run_id}", required=True) or targets[0]
    r = res[t]
    ov_gates = [o["gate"] for o in K.ledger().overrides(run_id) if o.get("target") == t]
    if ov_gates:
        from src.core import gates as GT
        r = {**r, "grade": GT.effective_grade(r, ov_gates)}
    cols = list((man or {}).get("roles") or []) + targets
    # 标题行与右侧操作按钮保持单行垂直居中对齐，不再把结果包提示塞进右栏造成左侧大面积留白
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    with c1:
        C.page_header(f"「{K.col_label(t)}」的结论", None, tooltip=f"对应原列名：{t}", inline=True)
    with c2:
        _card_actions(run_id, t, res, man, expert)
    g, claim, alert, mets, reason, nexts, demo = _card_parts(t, r, fx, cols=cols)
    # 揭晓动画每张卡每次会话只播一次：切换目标、展开详情时不再重播（V3.1）
    C.conclusion_card(g, claim, alert, mets, reason, nexts, demo, animate=C.first_time(f"card_{run_id}_{t}"))
    with st.container(horizontal=True, horizontal_alignment="right"):
        C.grade_badge(g, f"{run_id}_{t}", with_badge=False)
    _package_status(run_id, res)
    if st.session_state.get(f"detail_{run_id}"):
        _details(run_id, t, r, man, expert)


def _card_actions(run_id, t, res, man, expert):
    """卡片右上角只有三个操作：导出结果包、方法段落、查看详情。"""
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
        if C.link("导出结果包", f"pkg_{run_id}", icon=":material/ios_share:"):
            # V3.1：交给后台工作进程生成（上百张图要几分钟），页面不再卡住，可以继续看别的
            from src.worker.worker import submit
            st.session_state[f"pkgjob_{run_id}"] = submit(K.ledger(), {"package_of": run_id}, kind="package")
            st.session_state.pop(f"zip_{run_id}", None)
        with st.popover("方法段落", type="tertiary", icon=":material/content_copy:", key=f"meth_{run_id}"):
            from src.core.report import methods
            # 弹出框的内容每次刷新都会生成；按结果文件签名缓存，不再每次重拼方法段落（V3.1）
            sig = K.file_sig(K.workspace().runs / run_id / "results.json")
            st.code(K.memo(("methods", run_id, sig), lambda: methods(man, res, "zh")), language=None, wrap_lines=True)
            C.caption("点右上角的复制图标即可复制。")
        on = st.session_state.get(f"detail_{run_id}", False)
        if C.link("收起详情" if on else "查看详情", f"det_{run_id}", icon=":material/expand_content:"):
            st.session_state[f"detail_{run_id}"] = not on
            st.rerun()


def _package_status(run_id, res):
    """结果包状态：生成中显示进度（每 2 秒只刷新这一小块），生成好了以紧凑横栏展示下载入口，不挤占顶部标题区。"""
    job_id = st.session_state.get(f"pkgjob_{run_id}")
    z = K.workspace().runs / run_id / f"result_package_{run_id}.zip"

    @st.fragment(run_every=2 if job_id else None)
    def _box():
        j = K.ledger().job(job_id) if job_id else None
        if j and j["status"] in ("queued", "running", "interrupted"):
            p = float(j.get("progress") or 0)
            st.progress(min(max(p, 0.0), 1.0), text=f"正在后台生成结果包 · {int(p * 100)}% · {j.get('message') or '排队中'}")
            if K.worker_running() is False:
                C.caption("后台工作进程没有运行：双击桌面图标重新启动平台，任务会自动接着做。")
            return
        if j and j["status"] == "failed":
            C.notice("结果包没有生成。", f"原因：{(j.get('message') or '')[:200]}", "到「帮助」生成诊断包反馈；或稍后重试。", "stop")
            return
        if j and j["status"] == "done" and st.session_state.get(f"pkgjob_{run_id}"):
            st.session_state.pop(f"pkgjob_{run_id}", None)
            C.toast("结果包已生成。")
            st.rerun()          # 整页刷新一次，停止轮询
        if z.exists():
            from datetime import datetime
            when = datetime.fromtimestamp(z.stat().st_mtime).strftime("%m-%d %H:%M")
            with C.sheet(f"pkgbar_{run_id}"):
                left, right = st.columns([3, 1.4], vertical_alignment="center")
                with left:
                    C.caption(_two_part_summary(z.parent / "result_package" / "figure_log.json"))
                    if any((r.get("package") or {}).get("stores_training_data") for r in res.values()):
                        C.caption("提示：模型包内含有你的训练数据，对外分享结果包前请确认数据可以公开。")
                with right:
                    C.download_file(f"下载结果包（{z.stat().st_size / 1e6:.1f} MB · {when}）", z, key=f"dl_{run_id}",
                                    icon=":material/download:", width="stretch")
    _box()


def _two_part_summary(log_path) -> str:
    """V3.2：结果包分「01_过程图」「02_结果图」两部分；跳过的图及原因写在包内「出图日志.md」。"""
    import json
    try:
        rows = json.loads(log_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 —— 旧版结果包没有出图日志
        return "这是 V3.2 之前生成的结果包（图在 figures/ 中）；重新点「导出结果包」可得到过程图与结果图两部分。"
    n1 = sum(r["status"] == "已生成" and r["part"] == "01_过程图" for r in rows)
    n2 = sum(r["status"] == "已生成" and r["part"] == "02_结果图" for r in rows)
    sk = sum(r["status"] in ("跳过", "错误") for r in rows)
    return (f"结果包分两部分：01_过程图 {n1} 张（训练过程与模型的判断过程，用于方法与附录），02_结果图 {n2} 张（用于结果部分）。"
            f"有 {sk} 项因不适用或数据不足跳过，原因见包内「出图日志.md」；每张图的四段图注见各目录的「图注.md」。")


def _details(run_id, t, r, man, expert):
    C.section("详情")
    tabs = st.tabs(["可靠门", "选择说明", "模型排行", "模型卡", "出图设置"] + (["专家放行"] if expert else []))
    with tabs[0]:
        C.table(pd.DataFrame([{"可靠门": K.gate_label(g["gate"]), "判定": g.get("verdict", g.get("level")), "说明": g.get("text", "")}
                              for g in r.get("gates", [])]))
        if r.get("blocked"):
            st.markdown((r.get("block_report") or {}).get("markdown", ""))
    with tabs[1]:
        C.selection_view(K.localize_text(r.get("selection_text") or "", list((man or {}).get("roles") or [])))
    with tabs[2]:
        lb = K.leaderboard_view(r.get("leaderboard"))
        if len(lb):
            C.table(lb)
            _parity(run_id, t)
        else:
            C.caption("没有模型排行。")
    with tabs[3]:
        p = K.workspace().runs / run_id / "model_card.md"
        if p.exists():
            st.markdown(p.read_text(encoding="utf-8"))
    with tabs[4]:
        _figure_settings(run_id, man)
    if expert:
        with tabs[5]:
            _override(run_id, t, r)


def _figure_settings(run_id, man):
    """结果包出图设置：图中文字语言与各列的显示名称、单位（保存在工作区 ledger/figure_labels.yaml）。"""
    from src.paper_v3 import Names, load_figure_settings, save_figure_settings
    ws = str(K.workspace().root)
    s = load_figure_settings(ws)
    lang = st.segmented_control("图中文字", ["中文", "English"],
                                default="English" if s["language"] == "en" else "中文",
                                format_func=lambda x: "简体中文" if x == "中文" else "英文（投稿用）",
                                key=f"figlang_{run_id}", required=True) or "中文"
    cols = [c for c, role in (man.get("roles") or {}).items() if role in ("feature", "target")]
    zh, en = Names("zh", s["columns"]), Names("en", s["columns"])
    df = pd.DataFrame([{"原列名": c, "中文显示名": zh.name(c), "英文显示名（英文出图用）": en.name(c), "单位": zh.unit(c)}
                       for c in cols])
    C.caption("轴标题写成「显示名 (单位)」。单位留空则不写括号。交付结果图的语言与内容完全按此处设置输出。")
    ed = st.data_editor(df, disabled=["原列名"], hide_index=True, key=f"figcols_{run_id}", width="stretch")
    if C.secondary("保存出图设置", f"figsave_{run_id}"):
        for row in ed.to_dict("records"):
            s["columns"][str(row["原列名"])] = {"zh": str(row.get("中文显示名") or "").strip(),
                                                 "en": str(row.get("英文显示名（英文出图用）") or "").strip(),
                                                 "unit": str(row.get("单位") or "").strip()}
        s["language"] = "en" if lang == "English" else "zh"
        save_figure_settings(s, ws)
        C.notice("出图设置已保存。", "图中文字：" + ("英文（投稿用）" if s["language"] == "en" else "简体中文") + "。",
                 "重新点「导出结果包」后生效。", "ok")


def _parity(run_id, t):
    p = K.workspace().runs / run_id / f"oof_{t}.csv"
    if not p.exists():
        return
    try:
        import plotly.graph_objects as go
        from ..theme.plotly_theme import colors as theme_colors, template
        dark = st.session_state.get("theme_mode") == "dark"
        pal = theme_colors(dark)
        df = K.memo(("csv", str(p), K.file_sig(p)), lambda: pd.read_csv(p))
        ycol = next((c for c in df.columns if c in ("y", "y_true", t)), df.columns[0])
        pcol = next((c for c in df.columns if c in ("pred", "y_pred", "oof")), df.columns[-1])
        fig = go.Figure(
            go.Scatter(
                x=df[ycol],
                y=df[pcol],
                mode="markers",
                name="折外预测",
                marker={"size": 8, "color": pal["brand-blue"], "line": {"color": pal["surface"], "width": 1.2}},
            )
        )
        lo, hi = float(min(df[ycol].min(), df[pcol].min())), float(max(df[ycol].max(), df[pcol].max()))
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="理想对角线（预测 = 实测）",
                line={"color": pal["text-2"], "width": 1.5, "dash": "dash"},
            )
        )
        fig.update_layout(template=template(dark), height=360,
                          xaxis_title="实测值", yaxis_title="折外预测值")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"parity_{run_id}_{t}")
    except Exception:  # noqa: BLE001
        pass


def _override(run_id, t, r=None):
    C.notice("硬拦截在任何模式下都不能覆盖。", "「需理由放行」只有专家手动模式（L3）写明至少 20 字理由后才可导出，理由只追加不可删。",
             "放行后结论最高只能是「B（研究者覆盖）」。", "info")
    run = K.ledger().run(run_id)
    gates_list = list((r or {}).get("gates") or [])
    gate_codes = [g["gate"] for g in gates_list] or list(K.GATE_ZH)
    verdict_map = {g["gate"]: g.get("verdict", "") for g in gates_list}
    def_idx = next((i for i, g in enumerate(gates_list) if g.get("level") == "release"), 0)
    gate = st.selectbox("选择要放行的可靠门", gate_codes, index=def_idx,
                        format_func=lambda c: f"{K.gate_label(c)}" + (f"（当前：{verdict_map[c]}）" if verdict_map.get(c) else ""),
                        placeholder="请选择可靠门", key="ov_gate")
    reason = st.text_area("放行理由（至少 20 字）", placeholder="请写明数据或物理前提依据，理由会永久记入账本与图注…", key="ov_reason")
    if C.secondary("记录放行", "ov_go"):
        from src.core import gates as GT
        rows = K.ledger().q("SELECT level FROM gates WHERE run_id=? AND target=? AND gate=? ORDER BY id DESC",
                            (run_id, t, gate))
        g = GT.GateResult(gate, rows[0]["level"] if rows else "pass")
        try:
            GT.check_override(run["mode"], g, reason)
            K.ledger().add_override(run_id, t, gate, reason)
            C.notice("已记录放行。", "结论最高只能是「B（研究者覆盖）」。", "图注会永久注明研究者覆盖。", "ok")
            st.rerun()
        except GT.OverrideDenied as e:
            C.notice("不能放行。", str(e), "", "stop")


def render(expert: bool = False):
    rs = K.finished_runs(50)
    if not rs:
        C.page_header("结果", "分析完成后，结论卡会出现在这里。")
        if C.empty_state("还没有结果。先上传一张表做一次一键分析。", "开始分析", "res_empty_go"):
            K.ml_set(flow={"step": 0})
            K.go("start")
        return
    ids = [r["id"] for r in rs]
    cur = K.ml_get("res_run")
    if cur not in ids:
        cur = ids[0]
        K.ml_set(res_run=cur)
    with st.expander(f"当前分析：{K.run_label(cur)}", expanded=False):
        pick = st.selectbox("选择一次分析", ids, index=ids.index(cur), format_func=K.run_label,
                            placeholder="请选择一次历史分析", key="res_pick") or cur
        if pick != cur:
            K.ml_set(res_run=pick)
            st.rerun()
    render_run(cur, expert)
    res, _ = K.read_run(cur)
    g = K.first_result(res).get("grade") or {}
    tips = list(g.get("climb") or [])
    if tips:
        with C.action_bar(f"{tips[0]}。", lead="下一步"):
            if C.primary("看补测建议" if g.get("grade") in ("C", "D") else "做一次预测", "res_next", width="stretch"):
                K.go("insight" if expert and g.get("grade") in ("C", "D") else "predict")
