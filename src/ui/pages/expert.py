# -*- coding: utf-8 -*-
"""专家模式（UI 规范 5.5）：沿用 V2.1 的八步结构，统一换成本规范的组件和令牌。

① 平台首页 ② 数据管理 ③ 模型训练 ④ 工艺预测 ⑤ 模型解析 ⑥ 数据洞察与实验反馈 ⑦ 逆向设计 ⑧ 结果输出。
运行监视、模型库、账本与回放用同一种「列表 + 右侧详情抽屉」布局：点击列表行，详情从右侧滑出，不跳转页面。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.worker.worker import submit

from .. import components as C
from . import common as K


def _list_drawer(df: pd.DataFrame, key: str, detail_fn, search_cols: list | None = None):
    """列表 + 右侧抽屉。/ 聚焦搜索，Esc 关闭抽屉。"""
    if search_cols:
        # 每个列表的搜索框用自己的键（V3.1：V3.0 统一用 key="search"，「③ 训练」页同时有运行监视与模型库两个列表，
        # 只要账本里有任务就因重复键整页出错）
        with st.container(key=f"search_{key}"):
            q = st.text_input("搜索", key=f"q_{key}", placeholder="按 / 快速搜索", label_visibility="collapsed")
        if q:
            mask = pd.Series(False, index=df.index)
            for c in search_cols:
                mask |= df[c].astype(str).str.contains(q, case=False, regex=False)
            df = df[mask]
    sel_key = f"sel_{key}"
    picked = st.session_state.get(f"open_{key}")
    cols = st.columns([3, 2], gap="large") if picked is not None else [st.container()]
    with cols[0]:
        ev = C.table(df.reset_index(drop=True), key=sel_key, select=True)
        rows = (ev.selection.rows if ev is not None and hasattr(ev, "selection") else []) or []
        if rows:
            new = df.iloc[rows[0]].to_dict()
            if new != picked:
                st.session_state[f"open_{key}"] = new
                st.rerun()
    if picked is not None:
        with cols[1]:
            with C.drawer(key):
                with st.container(key=f"drawerclose_{key}"):
                    if C.link("关闭", f"close_{key}", icon=":material/close:"):
                        st.session_state[f"open_{key}"] = None
                        st.session_state.pop(sel_key, None)
                        st.rerun()
                detail_fn(picked)


# ---------------------------------------------------------------- ② 数据管理
def render_data(expert=True):
    C.page_header("数据管理", "已上传的数据集与它们的体检结果。新数据从「平台首页」上传。")
    up = K.workspace().root / "data" / "uploads"
    files = sorted(
        (p for p in up.glob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if up.exists() else []
    if not files:
        if C.empty_state("还没有上传过数据。上传一张表，体检结果会出现在这里。", "上传数据", "data_empty_go"):
            K.ml_set(flow={"step": 0})
            K.go("start")
        return
    df = pd.DataFrame([{"文件": K.clean_upload_filename(p.name), "大小（KB）": round(p.stat().st_size / 1024, 1),
                        "路径": str(p)} for p in files])

    def detail(row):
        C.heading(row["文件"])
        try:   # V3.1：读表与体检按文件签名缓存，抽屉打开后每次点击不再重读重算
            _, sheet, d = K.load_sheet(row["路径"])
        except Exception as e:  # noqa: BLE001
            C.notice("这个文件读不出来。", f"原因：{K.error_zh(e)}。", "确认文件没有被其他程序占用，或重新上传。", "stop")
            return
        dom_name = K.guess_domain([str(c) for c in d.columns])
        roles = K.infer_roles_cached(row["路径"], sheet, d, dom_name)
        rep = K.doctor_report(row["路径"], sheet, d, roles, dom_name, with_guard=False)
        C.caption(f"{len(d)} 行 × {d.shape[1]} 列 · 领域模板：{K.domain_label(dom_name)}")
        C.doctor_list(rep.issues, K.excel_row, limit=12)

    _list_drawer(df[["文件", "大小（KB）", "路径"]], "data", detail, ["文件"])


# ---------------------------------------------------------------- ③ 模型训练（含运行监视、模型库）
def render_train(expert=True):
    from . import start
    in_flow = start._flow().get("step", -1) >= 0
    if not in_flow:  # 页面结构固定：标题与一句说明 → 主内容（UI 规范第 3 节）
        C.page_header(
            "模型训练",
            "新建分析、查看后台任务、模型库与 PINN 物理规则库。" if expert else "按向导上传实验表并发起分析，或查看后台运行进度。",
        )
    if not expert:
        t1, t2 = st.tabs(["新建分析", "运行监视"])
        t3 = t4 = None
    else:
        t1, t2, t3, t4 = st.tabs(["新建分析", "运行监视", "模型库", "PINN 物理规则"])
    with t1:
        start.render(expert=expert) if in_flow else _train_entry()
    with t2:
        _jobs()
    if t3 is not None:
        with t3:
            _zoo()
    if t4 is not None:
        with t4:
            _pinn_rules()


def _train_entry():
    with C.sheet("train_entry"):
        C.body("上传实验或文献表格后，按分步引导确认目标列与批次设置；专家专属参数（运行模式、领域模板、随机种子与指定候选模型）位于确认设置步骤底部。")
        c = st.columns([1, 1.2, 1])[1]
        with c:
            if C.primary("上传数据并开始", "train_go", icon=":material/upload:", width="stretch"):
                K.ml_set(flow={"step": 0})
                st.rerun()


def _jobs():
    js = K.ledger().jobs()
    if not js:
        C.empty_state("没有后台任务。")
        return
    df = pd.DataFrame(js)
    df = df[[c for c in ("id", "kind", "status", "progress", "message", "updated_at") if c in df.columns]]
    if "kind" in df:
        df["kind"] = df["kind"].map(lambda k: {"run": "分析", "package": "结果包", "replay": "回放"}.get(k, k))
    if "status" in df:
        df["status"] = df["status"].map(lambda s: {"queued": "排队", "running": "运行中", "paused": "已暂停",
                                                   "interrupted": "中断待续", "done": "完成", "failed": "失败",
                                                   "cancelled": "已取消"}.get(s, s))
    if "progress" in df:
        df["progress"] = df["progress"].map(lambda v: f"{int(round(float(v or 0) * 100))}%")
    if "updated_at" in df:
        df["updated_at"] = df["updated_at"].map(lambda x: str(x)[:19].replace("T", " "))
    df = df.rename(columns={"id": "任务", "kind": "类型", "status": "状态", "progress": "进度", "message": "说明",
                            "updated_at": "更新时间"})

    def detail(row):
        from .start import eta_text, stage_index
        from ..copy import text
        j = K.ledger().job(row["任务"])
        if not j:
            C.caption("该任务记录不存在。")
            return
        C.heading(row["任务"])
        p_val = float(j.get("progress") or 0)
        C.ring(p_val)
        kind = str(j.get("kind") or "run")
        st_cur = str(j.get("status") or "")
        if kind == "run":
            C.timeline(text("stages"), stage_index(p_val) if st_cur != "done" else 8)
        C.caption(eta_text(j) + "。" + (j.get("message") or ""))
        a, b, c = st.columns(3)
        can_pause = (st_cur == "running") and (kind == "run")
        if a.button("暂停", key=f"j_pause_{j['id']}", type="secondary", disabled=not can_pause):
            if K.ledger().pause_job(j["id"]):
                C.toast("已请求在阶段或算例边界安全暂停。")
                st.rerun()
        if b.button("继续", key=f"j_resume_{j['id']}", type="secondary", disabled=(st_cur != "paused")):
            if K.ledger().resume_job(j["id"]):
                C.toast("已恢复排队。")
                st.rerun()
        if c.button("取消", key=f"j_cancel_{j['id']}", type="secondary", disabled=(st_cur not in ("queued", "running", "paused", "interrupted"))):
            K.ledger().cancel_job(j["id"])
            C.toast("已请求安全取消；已完成的检查点已完整保留。")
            st.rerun()

    _list_drawer(df, "jobs", detail, ["任务", "状态"])


def _zoo():
    from src.model_zoo.admin import catalog
    cat = pd.DataFrame(catalog())
    show = cat[[c for c in ("key", "label", "status", "tier") if c in cat.columns]].copy()
    if "tier" in show:
        show["tier"] = show["tier"].map(K.tier_label)
    show = show.rename(columns={"key": "内部编号", "label": "模型名称", "status": "可用状态", "tier": "复杂度档位"})

    def detail(row):
        info = cat[cat["key"] == row["内部编号"]].iloc[0].to_dict()
        C.heading(str(info.get("label")))
        for k, v in info.items():
            name = K.ZOO_FIELD_ZH.get(k, k)
            val = K.tier_label(v) if k == "tier" else K.fmt_bool(v)
            C.caption(f"{name}：{val}")

    _list_drawer(show, "zoo", detail, ["内部编号", "模型名称"])
    C.caption("如需扩展自定义模型，可将插件放入 plugins/models/<模型名>/plugin.py，再执行模型同步命令生成差异审计单。")


def _pinn_rules():
    from src.core import pinn_physics as PPH
    cands = PPH.list_candidate_rules()
    if not cands:
        C.empty_state("尚未在 config/pinn/physics.yaml 中声明任何物理规律。")
        return
    ev_zh = {
        "first_principles": "第一性原理",
        "engineering_rule": "工程经验准则",
        "empirical_hypothesis": "工艺经验假设",
    }
    rows = []
    for r in cands:
        rows.append({
            "规则编号": r["id"],
            "适用目标": "、".join(K.col_label(t) for t in r["targets"]),
            "约束形式": K.localize_text(r["summary"], [r["x"]] if r.get("x") else None),
            "证据等级": ev_zh.get(r["evidence_level"], r["evidence_level"] or "—"),
            "默认配置": "已默认开启" if r["default_enabled"] else "需确认启用",
        })
    df_r = pd.DataFrame(rows)

    def detail(row):
        info = next((x for x in cands if x["id"] == row["规则编号"]), cands[0])
        C.heading(f"{info['id']} · {row['适用目标']}")
        C.caption(f"约束形式：{row['约束形式']} · 证据等级：{row['证据等级']}")
        C.body(info.get("basis") or "未填写物理依据。")
        C.caption(
            f"声明文件：config/pinn/{info['file']}（SHA-256 前 12 位：{(info.get('file_sha256') or '')[:12]}）。"
            "在「新建分析 → 确认参数 → 专家设置」中勾选对应规则即可在当次训练激活 PINN 物理信息神经网络。"
        )

    _list_drawer(df_r, "pinn_lib", detail, ["规则编号", "适用目标", "约束形式"])
    C.caption("遵循确认后生效原则：随平台发布的物理假设默认关闭，仅在研究者勾选确认或将配置文件 enabled 设为 true 后约束模型。")


# ---------------------------------------------------------------- ⑤ 模型解析
def render_explain(expert=True):
    C.page_header("模型解析", "模型排行、置换重要性、可靠门与选择说明。", eyebrow="EXPLAINABILITY & LEADERBOARD")
    rs = K.finished_runs(50)
    if not rs:
        C.empty_state("还没有结果。")
        return
    rid = st.selectbox("选择一次分析", [r["id"] for r in rs], format_func=K.run_label,
                       placeholder="请选择一次历史分析", key="ex_run") or rs[0]["id"]
    res, _ = K.read_run(rid)
    if not res:
        C.empty_state("这次分析的结果文件读不出来。")
        return
    t = st.segmented_control("目标", list(res), default=list(res)[0],
                             format_func=K.col_label, key="ex_tgt", required=True)
    if t not in res:     # 换了一次分析、上次选的目标不在新结果里（V3.0 这里会 KeyError）
        t = list(res)[0]
    r = res[t]
    C.section("模型排行")
    C.table(K.leaderboard_view(r.get("leaderboard")))
    C.section("重要性")
    imp = pd.DataFrame(r.get("importance") or [])
    if len(imp):
        imp = imp.rename(columns={"feature": "特征", "importance": "重要性", "std": "标准差", "basis": "依据"})
        if "特征" in imp:
            imp["特征"] = imp["特征"].map(K.col_label)
        for c in ("重要性", "标准差"):
            if c in imp:
                imp[c] = imp[c].map(K._sig)
        C.table(imp)
        C.caption("这是模型学到的关联，不是因果。")
    C.section("选择说明")
    C.selection_view(K.localize_text(r.get("selection_text") or "", list(res)))
    pph = r.get("pinn_physics") or {}
    if pph.get("rules"):
        C.section("已生效物理与边界约束")
        pr_df = pd.DataFrame([
            {
                "规则编号": x.get("id", ""),
                "约束类型": {"monotone": "单调导数", "curvature": "二阶凹凸", "equation": "微分方程",
                             "boundary": "定点边界", "bound": "输出定义域"}.get(x.get("kind"), str(x.get("kind"))),
                "规则来源": str(x.get("source") or ""),
                "物理依据": str(x.get("basis") or ""),
            }
            for x in pph["rules"]
        ])
        C.table(pr_df, key=f"ex_pinn_{rid}_{t}")
        C.caption(f"生效方程项 {pph.get('n_pde_rules', 0)} 条 · 边界项 {pph.get('n_bc_rules', 0)} 条 · 物理文件哈希 {(pph.get('file_sha256') or '')[:12]}")


# ---------------------------------------------------------------- ⑥ 数据洞察与实验反馈
def render_insight(expert=True):
    C.page_header("数据洞察与实验反馈", "拦截诊断书、补测建议，以及让可信度往上走的办法。", eyebrow="INSIGHTS & ACTIVE SUPPLEMENT")
    rs = K.finished_runs(50)
    if not rs:
        C.empty_state("还没有结果。")
        return
    ids = [r["id"] for r in rs]
    rid = K.ml_get("res_run") or ids[0]
    rid = st.selectbox("选择一次分析", ids, index=ids.index(rid) if rid in ids else 0,
                       format_func=K.run_label, placeholder="请选择一次历史分析", key="in_run") or ids[0]
    K.ml_set(res_run=rid)
    res, _ = K.read_run(rid)
    for t, r in (res or {}).items():
        g = r.get("grade") or {}
        with C.sheet(f"in_{t}"):
            C.heading(K.col_label(t), C.badge_html(g))
            C.bullets(list(g.get("climb") or []))
            if r.get("blocked"):
                with st.expander("拦截诊断书与补测清单"):
                    br = r.get("block_report") or {}
                    st.markdown(br.get("markdown", ""))


# ---------------------------------------------------------------- ⑧ 结果输出（含账本与回放）
def render_output(expert=True):
    from . import results
    t1, t2 = st.tabs(["结果与结果包", "账本与回放"])
    with t1:
        results.render(expert=True)
    with t2:
        _ledger()


def _ledger():
    runs = K.ledger().q("SELECT id, mode, policy_version, master_seed, parent_run_id, created_at FROM runs "
                        "ORDER BY created_at DESC LIMIT 200")
    if not runs:
        C.empty_state("账本里还没有运行。")
        return
    df = pd.DataFrame(runs)
    if "mode" in df:
        df["mode"] = df["mode"].map(K.mode_short_label)
    if "created_at" in df:
        df["created_at"] = df["created_at"].map(lambda x: str(x)[:19].replace("T", " "))
    df = df.rename(columns={"id": "运行编号", "mode": "运行模式", "policy_version": "策略版本",
                            "master_seed": "随机种子", "parent_run_id": "上级运行", "created_at": "创建时间"})

    def detail(row):
        rid = row["运行编号"]
        C.heading(rid)
        C.caption(f"运行模式：{row['运行模式']} · 策略版本：{row['策略版本']} · 随机种子：{row['随机种子']}")
        if C.secondary("提交回放任务", "rp_go", icon=":material/replay:"):
            submit(K.ledger(), {"replay_of": rid}, kind="replay")
            C.toast("回放任务已提交；结果会作为事件写入账本。")
        ev = K.ledger().events(rid, "replay")
        if ev:
            C.caption("最近一次回放校验记录：")
            st.json(json.loads(ev[-1]["payload"]), expanded=False)

    _list_drawer(df, "ledger", detail, ["运行编号", "运行模式"])
