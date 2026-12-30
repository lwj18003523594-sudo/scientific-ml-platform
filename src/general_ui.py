# -*- coding: utf-8 -*-
"""V2.0「通用机器学习」工作区界面（任意学科的表格数据）

由 app.py 在研究模式选中「通用机器学习」时调用 render()，随后 st.stop()；
等离子喷涂各模式的页面、数据与模型完全不受影响。计算全部在 src/general_ml.py。
会话状态统一以 g_ 开头，与其他模式隔离。
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import general_ml as gm
from . import plot_style as pstyle

SS_KEYS = ("g_df", "g_name", "g_roles", "g_bundle", "g_source", "g_opt", "g_pred", "g_export")

TAB_LABELS = [":material/counter_1: 工作台首页", ":material/counter_2: 数据与变量",
              ":material/counter_3: 模型训练", ":material/counter_4: 模型评估",
              ":material/counter_5: 模型解释", ":material/counter_6: 预测",
              ":material/counter_7: 优化设计", ":material/counter_8: 结果导出"]

INTRO = {
    "data": "上传任意 CSV / Excel 表格，平台自动识别列类型并建议每一列的角色，您确认即可。",
    "train": "多个候选模型在同一交叉验证划分上比较，按折外指标自动选出每个目标的最优模型。",
    "eval": "全部指标来自折外预测：每个样本都由没见过它的模型预测，反映对新样本的真实泛化能力。",
    "explain": "置换重要性回答「哪些特征最影响预测」，部分依赖回答「某个特征变化时预测如何变化」。",
    "predict": "单条输入即时预测，或上传一批新样本批量预测；超出训练范围的输入会被标出。",
    "opt": "设定每个目标是最大化、最小化还是接近某个值，平台在训练范围内搜索最优输入组合。",
    "export": "导出 Nature 规范论文图、Excel 源数据、可复用的模型文件与模型卡。",
}


def _reset(st):
    for k in SS_KEYS:
        st.session_state.pop(k, None)


def _df(st):
    return st.session_state.get("g_df")


def _bundle(st):
    return st.session_state.get("g_bundle")


def _read_table(uploaded, sheet=None) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        raw = uploaded.getvalue()
        for enc in ("utf-8-sig", "gbk", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=enc)
            except UnicodeDecodeError:
                continue
    return pd.read_excel(uploaded, sheet_name=sheet or 0)


# ---------------- 侧边栏 ----------------
def sidebar(st, ui, root: Path):
    with st.sidebar:
        st.markdown(ui.group_title_html("项目"), unsafe_allow_html=True)
        projects = gm.list_projects(root)
        opts = ["（新项目）"] + projects
        cur = st.session_state.get("g_name")
        # 链接参数 ?project=<项目名>：会话首次进入通用工作区时直接打开该项目
        qp = st.query_params.get("project")
        if qp in projects and not st.session_state.get("g_qp_done"):
            st.session_state["g_qp_done"] = True
            if cur != qp:
                st.session_state["g_project_pick"] = qp
                st.session_state["g_pick_changed"] = True
        # 只有用户亲手切换时才载入 / 清空；其余时候下拉框跟随当前项目
        changed = st.session_state.pop("g_pick_changed", False)
        if not changed or st.session_state.get("g_project_pick") not in opts:
            st.session_state["g_project_pick"] = cur if cur in opts else "（新项目）"
        pick = st.selectbox("项目", opts, key="g_project_pick", label_visibility="collapsed",
                            on_change=lambda: st.session_state.__setitem__("g_pick_changed", True),
                            help="每个项目单独保存数据、变量角色与模型，可随时切换。")
        if changed and pick == "（新项目）":
            _reset(st)
            st.rerun()
        elif changed and pick != cur:
            try:
                df, meta, bundle = gm.load_project(root, pick)
                _reset(st)
                st.session_state.update(g_df=df, g_name=pick, g_roles=meta.get("roles"),
                                        g_bundle=bundle, g_source=meta.get("source", ""))
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"项目无法载入：{e}")
        df, b = _df(st), _bundle(st)
        if df is not None:
            st.caption(f"数据：{st.session_state.get('g_source') or '—'}  \n"
                       f"{len(df)} 行 × {df.shape[1]} 列")
        if b is not None:
            st.caption(f"模型：{len(b['targets'])} 个目标 · 训练于 {b['created'][5:16]}")


# ---------------- ① 首页 ----------------
def tab_home(st, ui, title):
    st.markdown(ui.hero_html("", title, "上传一张表格，自动完成建模、评估、解释、预测与优化设计。"),
                unsafe_allow_html=True)
    df, b = _df(st), _bundle(st)
    with st.container(border=True, key="card_g_status"):
        st.markdown(ui.section_title_html("当前项目"), unsafe_allow_html=True)
        roles = st.session_state.get("g_roles") or {}
        st.markdown(ui.meta_grid_html([
            ("项目", st.session_state.get("g_name") or "未保存"),
            ("数据", f"{len(df)} 行 × {df.shape[1]} 列" if df is not None else "未导入"),
            ("目标", "、".join(map(str, roles.get("targets") or [])) or "未设置"),
            ("特征", f"{len(roles.get('features') or [])} 个" if roles else "未设置"),
            ("模型", "已训练" if b is not None else "未训练"),
            ("验证", next((v["cv_desc"] for v in (b or {}).get("targets", {}).values() if "cv_desc" in v), "—")),
        ]), unsafe_allow_html=True)
        if b is not None:
            st.dataframe(gm.bundle_summary(b), width="stretch", hide_index=True)
    st.markdown(ui.spec_cards_html([
        ("1 · 数据与变量", "任意 CSV / Excel → 数据画像与角色建议",
         "说明：自动识别数值 / 类别 / ID / 分组列，检查目标泄漏与小样本风险"),
        ("2 · 训练与评估", "特征 + 目标 → 模型排行榜与最优模型",
         f"说明：模型库现有 {len(gm.MODEL_ZOO[gm.REG])} 种回归 / {len(gm.MODEL_ZOO[gm.CLF])} 种分类模型"
         "（含 TabPFN 等新模型，持续扩充），同一折划分公平比较，指标全部来自折外预测"),
        ("3 · 解释与预测", "最优模型 → 重要性、部分依赖、单条 / 批量预测",
         "说明：回归给出 90% 经验区间，分类给出置信度，超出训练范围自动提示"),
        ("4 · 优化与导出", "目标方向 → Pareto 最优输入组合与论文图",
         "说明：多目标同时优化；Nature 规范图、Excel 源数据、模型文件与模型卡一键导出"),
    ]), unsafe_allow_html=True)


# ---------------- ② 数据与变量 ----------------
def tab_data(st, ui, root):
    st.markdown(ui.page_head_html("数据与变量", INTRO["data"]), unsafe_allow_html=True)
    with st.container(border=True, key="card_g_import"):
        st.markdown(ui.section_title_html("导入数据"), unsafe_allow_html=True)
        src = st.radio("数据来源", ["上传文件", "示例数据"], horizontal=True, key="g_src_kind",
                       label_visibility="collapsed")
        if src == "上传文件":
            up = st.file_uploader("CSV / Excel 文件", type=["csv", "xlsx", "xls"], key="g_upload")
            if up is not None:
                sheet = None
                if not up.name.lower().endswith(".csv"):
                    try:
                        sheets = pd.ExcelFile(up).sheet_names
                        sheet = st.selectbox("工作表", sheets, key="g_sheet") if len(sheets) > 1 else sheets[0]
                    except Exception as e:  # noqa: BLE001
                        st.error(f"无法读取工作表：{e}")
                if st.button("载入这个文件", key="g_load_file", type="primary", icon=":material/upload_file:"):
                    try:
                        df = _read_table(up, sheet)
                        df.columns = [str(c).strip() for c in df.columns]
                        _reset(st)
                        st.session_state.update(g_df=df, g_source=up.name + (f" / {sheet}" if sheet else ""),
                                                g_name=Path(up.name).stem)
                        st.rerun()
                    except Exception as e:  # noqa: BLE001
                        st.error(f"读取失败：{e}")
        else:
            ex = gm.example_datasets()
            name = st.selectbox("示例数据（scikit-learn 自带，离线可用）", list(ex), key="g_example")
            if st.button("载入示例数据", key="g_load_example", type="primary", icon=":material/dataset:"):
                _reset(st)
                st.session_state.update(g_df=gm.load_example(ex[name]), g_source=f"示例：{name}",
                                        g_name=name.split("（")[0])
                st.rerun()
    df = _df(st)
    if df is None:
        st.info("先导入一张表格：每行一个样本，每列一个变量，第一行为列名。")
        return
    prof = gm.profile(df)
    with st.container(border=True, key="card_g_profile"):
        st.markdown(ui.section_title_html("数据画像"), unsafe_allow_html=True)
        st.markdown(ui.meta_grid_html([
            ("样本数", len(df)), ("列数", df.shape[1]),
            ("数值列", int((prof["kind"] == "numeric").sum())),
            ("类别列", int((prof["kind"] == "categorical").sum())),
            ("整体缺失", f"{df.isna().mean().mean() * 100:.1f}%"),
            ("重复行", int(df.duplicated().sum())),
        ]), unsafe_allow_html=True)
        with st.expander("逐列画像与建议角色", expanded=False):
            show = prof.drop(columns=["kind"]).copy()
            show["建议角色"] = show["建议角色"].map(gm.ROLE_ZH)
            st.dataframe(show, width="stretch", hide_index=True)
        with st.expander("数据预览（前 30 行）", expanded=False):
            st.dataframe(df.head(30), width="stretch")

    with st.container(border=True, key="card_g_roles"):
        st.markdown(ui.section_title_html("变量角色"), unsafe_allow_html=True)
        sug = st.session_state.get("g_roles") or gm.suggest_roles(df, prof)
        cols = [str(c) for c in df.columns]
        keep = lambda xs: [x for x in (xs or []) if x in cols]  # noqa: E731
        targets = st.multiselect("预测目标 Y（可多个；数值自动按回归、类别自动按分类）", cols,
                                 default=keep(sug.get("targets")), key=f"g_t_{st.session_state.get('g_source')}")
        avail = [c for c in cols if c not in targets]
        feats = st.multiselect("输入特征 X", avail, default=[c for c in keep(sug.get("features")) if c in avail],
                               key=f"g_x_{st.session_state.get('g_source')}")
        c1, c2 = st.columns(2)
        grp_opts = ["（无）"] + [c for c in cols if c not in targets and c not in feats]
        g0 = sug.get("group") if sug.get("group") in grp_opts else "（无）"
        group = c1.selectbox("分组列（同组样本不会同时出现在训练与验证中）", grp_opts,
                             index=grp_opts.index(g0), key=f"g_g_{st.session_state.get('g_source')}")
        tasks = {}
        if targets:
            c2.caption("任务类型（自动识别，可改）")
            for t in targets:
                auto = gm.infer_task(df[t])
                tasks[t] = c2.selectbox(f"「{t}」", [gm.REG, gm.CLF], index=[gm.REG, gm.CLF].index(auto),
                                        format_func=lambda x: gm.TASK_ZH[x], key=f"g_task_{t}")
        group = None if group == "（无）" else group
        checks = gm.data_checks(df, feats, targets, group)
        for lvl, msg in checks:
            (st.error if lvl == "error" else st.warning)(msg)
        name = st.text_input("项目名称", value=st.session_state.get("g_name") or "", key="g_name_input")
        if st.button("确认变量并保存项目", key="g_save_roles", type="primary", icon=":material/check:",
                     disabled=any(l == "error" for l, _ in checks)):
            roles = {"targets": targets, "features": feats, "group": group, "tasks": tasks,
                     "id": [c for c in prof[prof["建议角色"] == "id"]["列名"] if c not in feats + targets]}
            st.session_state.update(g_roles=roles, g_name=name.strip() or "未命名项目", g_bundle=None)
            d = gm.save_project(root, st.session_state["g_name"], df, roles, None,
                                st.session_state.get("g_source", ""))
            st.session_state["g_name"] = d.name
            st.session_state["g_flash"] = "变量角色已确认，项目已保存。下一步：③ 模型训练。"
            st.rerun()


# ---------------- ③ 训练 ----------------
def tab_train(st, ui, root):
    st.markdown(ui.page_head_html("模型训练", INTRO["train"]), unsafe_allow_html=True)
    df, roles = _df(st), st.session_state.get("g_roles")
    if df is None or not roles:
        st.info("先在「数据与变量」导入数据并确认变量角色。")
        return
    tasks_used = sorted({roles["tasks"].get(t) or gm.infer_task(df[t]) for t in roles["targets"]})
    with st.container(border=True, key="card_g_train_cfg"):
        st.markdown(ui.section_title_html("训练设置"), unsafe_allow_html=True)
        models = {}
        n_rows = len(df)
        for task in tasks_used:
            zoo = gm.MODEL_ZOO[task]
            models[task] = st.multiselect(
                f"候选模型（{gm.TASK_ZH[task]}）", list(zoo), default=gm.default_models(task),
                format_func=lambda k, z=zoo: z[k]["label"] + ("（小样本专长）" if z[k]["spec"].small_data
                                                                and "小样本" not in z[k]["label"] else ""),
                key=f"g_models_{task}")
            slow = [zoo[k]["label"] for k in models[task] if zoo[k]["spec"].slow]
            if slow and n_rows > 2000:
                st.caption(f"提示：{'、'.join(slow)} 在 CPU 上预测较慢，{n_rows} 行数据时训练可能需要数分钟。")
        with st.expander(f"模型库（{len(gm.zoo.all_specs())} 个模型，持续扩充）", expanded=False,
                         icon=":material/category:"):
            st.caption("平台的全部模型登记在统一模型库（src/model_zoo）：通用工作区与喷涂模板的学习器预设共用。"
                       "新模型以插件形式加入 src/model_zoo/plugins/，重启平台后即出现在这里。")
            cat = pd.DataFrame(gm.zoo.catalog_rows())
            st.dataframe(cat[["模型", "家族", "任务", "状态", "加入版本", "适用", "参考文献"]],
                         width="stretch", hide_index=True, height=36 * (len(cat) + 1) + 4)
        c1, c2 = st.columns(2)
        strat = c1.selectbox("交叉验证", list(gm.CV_ZH), format_func=gm.CV_ZH.get, key="g_cv",
                             help="自动：有分组列按组划分；回归小样本（≤30）用留一；其余 5 折（分类为分层）。")
        k = c2.slider("折数", 3, 10, 5, key="g_folds", disabled=strat == "loo")
        nested = st.checkbox(
            "严格评估：嵌套交叉验证（报告不含模型选择偏差的指标，耗时约为普通训练的 3–5 倍）",
            key="g_nested",
            help="普通排行榜在同一批折上先比较、后报告最优分数，会略偏乐观；嵌套交叉验证把「选模型」本身也放进外层验证，"
                 "得到对新数据的无偏估计。投稿或需要严格报告时建议开启。")
        n = len(df)
        _est = max(5, int(n / 40 * len(roles["features"]) / 10 + 10))
        _n_slow = sum(gm.MODEL_ZOO[t][k]["spec"].slow for t, ks in models.items() for k in ks)
        _est += int(_n_slow * len(roles["targets"]) * 60 * max(1.0, n / 400))   # TabPFN 等在 CPU 上较慢
        st.caption(f"{len(roles['targets'])} 个目标 × {sum(len(v) for v in models.values())} 个候选模型；"
                   f"{n} 行数据，预计约 {_est // 60} 分 {_est % 60} 秒" if _est >= 60 else
                   f"{len(roles['targets'])} 个目标 × {sum(len(v) for v in models.values())} 个候选模型；"
                   f"{n} 行数据，预计 {_est} 秒左右。")
        go_ = st.button("开始训练", key="g_train", type="primary", icon=":material/model_training:",
                        disabled=not any(models.values()))
    if go_:
        bar = st.progress(0.0, text="准备中…")
        try:
            cfg = {**roles, "models": models, "cv": {"strategy": strat, "n_splits": k}, "nested": nested}
            b = gm.train_project(df, cfg, progress=lambda p, msg: bar.progress(min(p, 1.0), text=msg))
            st.session_state["g_bundle"] = b
            d = gm.save_project(root, st.session_state.get("g_name") or "未命名项目", df, roles, b,
                                st.session_state.get("g_source", ""))
            st.session_state["g_name"] = d.name
            st.session_state["g_flash"] = f"训练完成，用时 {b['seconds']} 秒；模型已保存到项目「{d.name}」。"
            st.rerun()
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"训练失败：{e}")
    b = _bundle(st)
    if b is None:
        return
    with st.container(border=True, key="card_g_board"):
        st.markdown(ui.section_title_html("模型排行榜"), unsafe_allow_html=True)
        st.dataframe(gm.bundle_summary(b), width="stretch", hide_index=True)
        t = st.selectbox("查看目标", list(b["targets"]), key="g_board_t")
        info = b["targets"][t]
        st.dataframe(gm.leaderboard_display(info), width="stretch", hide_index=True)
        if "best" in info:
            st.plotly_chart(_board_chart(info), width="stretch", key="g_board_chart")


def _board_chart(info):
    pm = gm.PRIMARY_METRIC[info["task"]]
    lb = info["leaderboard"]
    lb = lb[lb["status"] == "ok"].sort_values(pm)
    err = lb.get(f"{pm}_std", pd.Series(0, index=lb.index)).fillna(0)
    colors = [pstyle.UI_EMBER if m == info["best"] else pstyle.UI_PRIMARY for m in lb["model"]]
    fig = go.Figure(go.Bar(x=lb[pm], y=lb["模型"], orientation="h", marker_color=colors,
                           error_x=dict(type="data", array=err, color=pstyle.UI_TERTIARY, thickness=1),
                           text=[f"{v:.3f}" for v in lb[pm]], textposition="inside", insidetextanchor="end",
                           textfont=dict(color="#FFFFFF")))
    fig.update_xaxes(title_text=f"折外 {gm.METRIC_ZH[pm]}（误差线 = 逐折标准差）")
    return pstyle.nature_layout(fig, legend=None, height=max(240, 44 * len(lb) + 100))


# ---------------- ④ 评估 ----------------
def tab_eval(st, ui):
    st.markdown(ui.page_head_html("模型评估", INTRO["eval"]), unsafe_allow_html=True)
    b = _bundle(st)
    if b is None:
        st.info("先在「模型训练」完成训练。")
        return
    ok = [t for t, v in b["targets"].items() if "model" in v]
    t = st.selectbox("目标", ok, key="g_eval_t")
    info = b["targets"][t]
    m = info["metrics"]
    with st.container(border=True, key="card_g_eval"):
        cols = st.columns(4)
        keys = ["R2", "RMSE", "MAE"] if info["task"] == gm.REG else ["Balanced_Accuracy", "Accuracy", "F1_macro", "ROC_AUC"]
        for c, k_ in zip(cols, keys):
            if k_ in m:
                c.metric(gm.METRIC_ZH[k_], f"{m[k_]:.3f}" if abs(m[k_]) < 1000 else f"{m[k_]:.4g}")
        st.caption(f"最优模型：{info['best_label']} · 验证：{info['cv_desc']} · n = {info['n']}。"
                   "指标由全部折外预测合并计算（每个样本只由没见过它的模型预测）。")
        pm = gm.PRIMARY_METRIC[info["task"]]
        if info.get("nested"):
            nm = info["nested"]["metrics"].get(pm)
            st.info(f"嵌套交叉验证（无偏估计）{gm.METRIC_ZH[pm]} = {nm:.3f}；"
                    f"排行榜最优分数 {m[pm]:.3f} 与它的差值 {m[pm] - nm:+.3f} 即模型选择带来的乐观偏差。"
                    "论文中建议报告嵌套结果。", icon=":material/verified:")
        elif info.get("n_candidates", 1) > 1:
            st.caption(f"说明：最优模型是在 {info['n_candidates']} 个候选中按同一批折选出的，上述指标含轻微乐观偏差；"
                       "需要严格报告时，在「模型训练」勾选「严格评估：嵌套交叉验证」。")
        o = info["oof"]
        if info["task"] == gm.REG:
            fig = pstyle.parity_chart(o.rename(columns={"actual": "实测", "oof": "预测"}), x="实测", y="预测",
                                      x_label="实测值", y_label="折外预测值")
            cl, cr = st.columns(2, gap="medium")
            fig.layout.yaxis.scaleanchor = None   # 两轴已用同一范围；不再强制等比例，避免窄栏里坐标轴被拉出大片空白
            cl.plotly_chart(pstyle.nature_layout(fig, legend=None, height=420), width="stretch", key="g_parity")
            res = o["actual"] - o["oof"]
            fig2 = go.Figure(go.Histogram(x=res, marker=dict(color=pstyle.UI_PRIMARY,
                                                             line=dict(color="#FFFFFF", width=1)), nbinsx=24))
            fig2.update_layout(bargap=0.06)
            fig2.update_xaxes(title_text="残差（实测 − 预测）")
            fig2.update_yaxes(title_text="样本数")
            cr.plotly_chart(pstyle.nature_layout(fig2, legend=None, height=420), width="stretch", key="g_resid")
            st.caption(f"90% 预测区间：90% 样本的折外绝对误差不超过 {info['interval90']:.4g}，预测值 ± 该值即为区间"
                       "（经验区间，假设误差大小在数据范围内大致均匀；对外推样本不适用）。")
        else:
            from sklearn.metrics import confusion_matrix
            cls = info["classes"]
            cm = confusion_matrix(o["actual"].astype(int), o["oof"].astype(int), labels=list(range(len(cls))))
            fig = go.Figure(go.Heatmap(z=cm, x=cls, y=cls, colorscale=[[0, "#FFFFFF"], [1, pstyle.UI_PRIMARY]],
                                       text=cm, texttemplate="%{text}", showscale=False))
            fig.update_xaxes(title_text="预测类别")
            fig.update_yaxes(title_text="真实类别", autorange="reversed")
            st.plotly_chart(pstyle.nature_layout(fig, legend=None, height=380), width="stretch", key="g_cm")
        if len(info["folds"]):
            with st.expander("逐折指标", expanded=False):
                st.dataframe(info["folds"].rename(columns=gm.METRIC_ZH).round(4), width="stretch", hide_index=True)


# ---------------- ⑤ 解释 ----------------
def tab_explain(st, ui):
    st.markdown(ui.page_head_html("模型解释", INTRO["explain"]), unsafe_allow_html=True)
    b = _bundle(st)
    if b is None:
        st.info("先在「模型训练」完成训练。")
        return
    ok = [t for t, v in b["targets"].items() if "model" in v]
    t = st.selectbox("目标", ok, key="g_exp_t")
    info = b["targets"][t]
    with st.container(border=True, key="card_g_imp"):
        st.markdown(ui.section_title_html("置换重要性"), unsafe_allow_html=True)
        imp = info["importance"].head(15)
        st.plotly_chart(pstyle.importance_chart(imp[["feature", "importance"]], title=None,
                                                x_label="打乱该特征后主指标的下降"),
                        width="stretch", key="g_imp")
        st.caption(f"计算口径：{imp['basis'].iloc[0]}；数值越大越重要，接近 0 或为负说明模型基本没用到。")
    with st.container(border=True, key="card_g_pdp"):
        st.markdown(ui.section_title_html("部分依赖"), unsafe_allow_html=True)
        f = st.selectbox("特征", list(info["importance"]["feature"]), key="g_pdp_f")
        pdp = gm.partial_dependence(b, t, f)
        fig = go.Figure()
        for col in pdp.columns[1:]:
            fig.add_trace(go.Scatter(x=pdp[f], y=pdp[col], mode="lines+markers" if len(pdp) < 12 else "lines",
                                     name=col))
        fig.update_xaxes(title_text=str(f))
        fig.update_yaxes(title_text=f"{t}（预测）" if info["task"] == gm.REG else "类别概率")
        st.plotly_chart(pstyle.nature_layout(fig, height=340, legend="top" if len(pdp.columns) > 2 else None),
                        width="stretch", key="g_pdp")
        st.caption("其他特征固定为训练数据的中位数 / 众数；曲线描述模型学到的关系，不等于因果关系。")


# ---------------- ⑥ 预测 ----------------
def tab_predict(st, ui):
    st.markdown(ui.page_head_html("预测", INTRO["predict"]), unsafe_allow_html=True)
    b = _bundle(st)
    if b is None:
        st.info("先在「模型训练」完成训练。")
        return
    dom = b["domain"]
    with st.container(border=True, key="card_g_single"):
        st.markdown(ui.section_title_html("单条预测"), unsafe_allow_html=True)
        row = {}
        cols = st.columns(3)
        for i, f in enumerate(b["features"]):
            c = cols[i % 3]
            if f in dom["num"] and dom["num"][f].get("levels"):
                lv = dom["num"][f]["levels"]
                med = min(lv, key=lambda u: abs(u - dom["num"][f]["median"]))
                row[f] = c.selectbox(str(f), lv, index=lv.index(med), key=f"g_in_{f}",
                                     format_func=lambda u: f"{u:g}", help="档位 / 编码类变量：只取数据中出现过的值")
            elif f in dom["num"]:
                r = dom["num"][f]
                row[f] = c.number_input(str(f), value=float(r["median"]), key=f"g_in_{f}",
                                        help=f"训练范围 {r['min']:.4g} – {r['max']:.4g}", format="%.4g")
            else:
                lv = dom["cat"][f]["levels"]
                row[f] = c.selectbox(str(f), lv, index=lv.index(dom["cat"][f]["mode"]) if dom["cat"][f]["mode"] in lv else 0,
                                     key=f"g_in_{f}")
        if st.button("预测", key="g_pred_one", type="primary", icon=":material/insights:"):
            st.session_state["g_pred"] = gm.predict(b, pd.DataFrame([row]))
        if st.session_state.get("g_pred") is not None:
            p = st.session_state["g_pred"]
            st.dataframe(p, width="stretch", hide_index=True)
            flags = p["超出训练范围的特征"].iloc[0]
            sup = p["数据支持度"].iloc[0] if "数据支持度" in p else "有数据支持"
            if sup != "有数据支持":
                st.warning(f"这组输入的组合远离已有实验数据（{sup}），预测属于外推，可信度明显下降；"
                           "建议在该区域补充实验后再使用。")
            if flags:
                st.warning(f"以下输入超出训练范围，预测属于外推，可信度下降：{flags}")
    with st.container(border=True, key="card_g_batch"):
        st.markdown(ui.section_title_html("批量预测"), unsafe_allow_html=True)
        up = st.file_uploader("上传新样本表（列名与训练特征一致，目标列可以没有）", type=["csv", "xlsx", "xls"],
                              key="g_batch_up")
        if up is not None:
            try:
                new = _read_table(up)
                new.columns = [str(c).strip() for c in new.columns]
                res = pd.concat([new.reset_index(drop=True), gm.predict(b, new).reset_index(drop=True)], axis=1)
                n_out = int((res["超出训练范围的特征"] != "").sum())
                if "数据支持度" in res:
                    n_out = int(((res["超出训练范围的特征"] != "") | (res["数据支持度"] != "有数据支持")).sum())
                st.caption(f"{len(res)} 个样本已预测；其中 {n_out} 个属于外推（有特征超出训练范围，或输入组合远离已有实验数据），"
                           "这些样本的预测可信度明显下降。")
                st.dataframe(res.head(200), width="stretch", hide_index=True)
                buf = io.BytesIO()
                res.to_excel(buf, index=False)
                st.download_button("下载预测结果（Excel）", buf.getvalue(), file_name="批量预测结果.xlsx",
                                   key="g_batch_dl", icon=":material/download:")
            except Exception as e:  # noqa: BLE001
                st.error(f"批量预测失败：{e}")
        tmpl = pd.DataFrame([gm.defaults_row(b)])[b["features"]]
        buf = io.BytesIO()
        tmpl.to_excel(buf, index=False)
        st.download_button("下载输入模板", buf.getvalue(), file_name="预测输入模板.xlsx", key="g_tmpl",
                           icon=":material/table:")


# ---------------- ⑦ 优化 ----------------
def tab_opt(st, ui):
    st.markdown(ui.page_head_html("优化设计", INTRO["opt"]), unsafe_allow_html=True)
    b = _bundle(st)
    if b is None:
        st.info("先在「模型训练」完成训练。")
        return
    ok = [t for t, v in b["targets"].items() if "model" in v]
    with st.container(border=True, key="card_g_obj"):
        st.markdown(ui.section_title_html("优化目标"), unsafe_allow_html=True)
        objectives = {}
        for t in ok:
            info = b["targets"][t]
            c1, c2 = st.columns([1, 1])
            if info["task"] == gm.REG:
                mode = c1.selectbox(f"「{t}」", ["max", "min", "target", "ignore"], key=f"g_obj_{t}",
                                    format_func={"max": "最大化", "min": "最小化", "target": "接近目标值",
                                                 "ignore": "不参与"}.get)
                val = None
                if mode == "target":
                    o = info["oof"]["actual"]
                    val = c2.number_input("目标值", value=float(np.median(o)), key=f"g_objv_{t}", format="%.4g")
                if mode != "ignore":
                    objectives[t] = (mode, val)
            else:
                mode = c1.selectbox(f"「{t}」", ["class", "ignore"], key=f"g_obj_{t}",
                                    format_func={"class": "提高某一类别的概率", "ignore": "不参与"}.get)
                if mode == "class":
                    objectives[t] = ("class", c2.selectbox("期望类别", info["classes"], key=f"g_objc_{t}"))
    with st.container(border=True, key="card_g_bounds"):
        st.markdown(ui.section_title_html("搜索范围"), unsafe_allow_html=True)
        st.caption("默认在训练数据范围内搜索（超出范围属于外推，不建议）。可以收窄范围或固定某些特征。")
        bounds, fixed = {}, {}
        with st.expander("调整范围 / 固定特征", expanded=False):
            for f, r in b["domain"]["num"].items():
                c1, c2 = st.columns([3, 1])
                fix = c2.checkbox("固定", key=f"g_fix_{f}")
                if fix:
                    fixed[f] = c1.number_input(str(f), value=float(r["median"]), key=f"g_fixv_{f}", format="%.4g")
                elif r["max"] > r["min"]:
                    bounds[f] = c1.slider(str(f), float(r["min"]), float(r["max"]),
                                          (float(r["min"]), float(r["max"])), key=f"g_rng_{f}")
        n = st.select_slider("搜索样本数", [1000, 3000, 5000, 10000, 20000], value=5000, key="g_nsamp")
        if st.button("开始优化", key="g_opt_go", type="primary", icon=":material/tune:", disabled=not objectives):
            with st.spinner("搜索中…"):
                st.session_state["g_opt"] = (gm.optimize(b, objectives, bounds, fixed, n_samples=n, top=50),
                                             objectives)
    if st.session_state.get("g_opt"):
        res, objs = st.session_state["g_opt"]
        with st.container(border=True, key="card_g_opt_res"):
            st.markdown(ui.section_title_html("推荐输入组合"), unsafe_allow_html=True)
            st.caption("只在「有数据支持」的候选中计算 Pareto 前沿（远离已有实验点的组合属于外推，预测不可靠，不作为推荐）。"
                       "推荐方案是模型给出的候选，须经实验验证。")
            st.caption(f"Pareto 最优：任何一个目标都无法在不牺牲其他目标的情况下继续改进。"
                       f"前 {len(res)} 个方案，Pareto 最优在前。")
            st.dataframe(res.round(4), width="stretch", hide_index=True)
            pcols = [c for c in res.columns if c.endswith("（预测）") or c.startswith("P(")]
            if len(pcols) >= 2:
                fig = go.Figure(go.Scatter(x=res[pcols[0]], y=res[pcols[1]], mode="markers",
                                           marker=dict(size=10, color=np.where(res["Pareto 最优"], pstyle.UI_EMBER,
                                                                              pstyle.UI_PRIMARY))))
                fig.update_xaxes(title_text=pcols[0])
                fig.update_yaxes(title_text=pcols[1])
                st.plotly_chart(pstyle.nature_layout(fig, legend=None, height=360), width="stretch", key="g_pareto")
            buf = io.BytesIO()
            res.to_excel(buf, index=False)
            st.download_button("下载推荐方案（Excel）", buf.getvalue(), file_name="优化推荐方案.xlsx",
                               key="g_opt_dl", icon=":material/download:")


# ---------------- ⑧ 导出 ----------------
def tab_export(st, ui, root):
    from . import general_figures as gf
    st.markdown(ui.page_head_html("结果导出", INTRO["export"]), unsafe_allow_html=True)
    b, df = _bundle(st), _df(st)
    if b is None:
        st.info("先在「模型训练」完成训练。")
        return
    name = st.session_state.get("g_name") or "未命名项目"
    with st.container(border=True, key="card_g_exp_fig"):
        st.markdown(ui.section_title_html("论文图（Nature 规范）"), unsafe_allow_html=True)
        st.caption("每个目标：模型排行、实测–预测（回归）或混淆矩阵（分类）、置换重要性，外加一张 a/b/c 多面板综合图。"
                   "Arial 6–8 pt、600 dpi PNG + 文字可编辑 SVG，附每张图的 CSV 源数据。")
        lang = st.radio("图表语言", ["zh", "en"], format_func={"zh": "中文", "en": "English"}.get,
                        horizontal=True, key="g_fig_lang")
        if st.button("生成论文图", key="g_fig_go", type="primary", icon=":material/image:"):
            with st.spinner("绘图中…"):
                folder = gf.run_folder(root, name)
                paths = gf.export_figures(b, folder, lang=lang)
                st.session_state["g_export"] = (str(folder), len([p for p in paths if p.suffix == ".png"]))
        if st.session_state.get("g_export"):
            folder, n_png = st.session_state["g_export"]
            st.success(f"已生成 {n_png} 张图：{folder}")
            pngs = sorted(Path(folder, "figures").glob("*.png"))
            summ = [p for p in pngs if "Summary" in p.name]
            if summ:
                st.image(str(summ[0]), width="stretch")
            st.download_button("下载全部图与数据（ZIP）", data=lambda f=folder: gf.zip_dir(Path(f)),
                               file_name=f"{name}_论文图.zip", key="g_fig_zip", on_click="ignore",
                               icon=":material/folder_zip:")
    with st.container(border=True, key="card_g_exp_data"):
        st.markdown(ui.section_title_html("数据与模型"), unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button("源数据（Excel）", data=lambda: gm.export_workbook(b, df, name),
                               file_name=f"{name}_源数据.xlsx", key="g_xlsx", on_click="ignore",
                               icon=":material/table:", width="stretch")
        with c2:
            st.download_button("模型卡（Markdown）", data=gm.model_card(b, name).encode("utf-8"),
                               file_name=f"{name}_模型卡.md", key="g_model_card_md", icon=":material/description:",
                               width="stretch")
        with c3:
            p = gm.project_dir(root, name) / "model.joblib"
            if p.exists():
                st.download_button("模型文件（joblib）", data=lambda q=p: q.read_bytes(),
                                   file_name=f"{name}_model.joblib", key="g_joblib", on_click="ignore",
                                   icon=":material/deployed_code:", width="stretch")
        st.caption("Excel 含：结果汇总、数据集、每个目标的模型排行 / 折外预测 / 特征重要性 / 逐折指标、训练范围。"
                   "模型文件可在 Python 中 joblib.load 后直接调用 bundle['targets'][目标]['model'].predict。")


# ---------------- 入口 ----------------
def render(st, ui, root: Path, title: str, topbar_demo: bool = False):
    sidebar(st, ui, root)
    df, b = _df(st), _bundle(st)
    status = [f"<b>研究模式</b>：通用机器学习",
              f"<b>数据来源</b>：{st.session_state.get('g_name') or '新项目'}",
              f"<b>数据状态</b>：{'已加载' if df is not None else '未加载'}",
              f"<b>模型状态</b>：{'已训练' if b is not None else '未训练'}",
              f"<b>数据记录数</b>：{len(df) if df is not None else '—'}"]
    with st.container(key="dap_topbar", horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown(ui.topbar_html(status, demo=topbar_demo), unsafe_allow_html=True, width="stretch")
    flash = st.session_state.pop("g_flash", None)
    if flash:
        st.success(flash, icon=":material/check_circle:")
    tabs = st.tabs(TAB_LABELS)
    with tabs[0]:
        tab_home(st, ui, title)
    with tabs[1]:
        tab_data(st, ui, root)
    with tabs[2]:
        tab_train(st, ui, root)
    with tabs[3]:
        tab_eval(st, ui)
    with tabs[4]:
        tab_explain(st, ui)
    with tabs[5]:
        tab_predict(st, ui)
    with tabs[6]:
        tab_opt(st, ui)
    with tabs[7]:
        tab_export(st, ui, root)
