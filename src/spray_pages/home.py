# -*- coding: utf-8 -*-
"""喷涂模板 · ① 平台首页（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab0: spray_pages.run_page("① 平台首页", home.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'CTX', 'MODE', 'MODE_ID', 'SMART_HUB', '_bg', '_cc',
    '_cols_cv', '_cur_id', '_cur_lab', '_cv_status', '_eff', '_eff_txt',
    '_fg', '_h', '_hist_q', '_hub_info', '_hub_note', '_hub_row',
    '_lab', '_lk', '_loc', '_lt', '_pending_file', '_pick_id',
    '_pill', '_promote_id', '_qa_hist_now', '_render_image_import', '_section', '_seen_sum',
    '_smart_run_analysis', '_smart_run_now', '_stale', '_stale_txt', '_stale_txt2', '_sum_label2id',
    '_sum_pick_changed', '_sum_runs', '_txt', '_v', 'already_analyzed', 'ambiguous',
    'c', 'c1', 'c2', 'c3', 'c5', 'c_ana',
    'c_imp', 'cards', 'col', 'completeness_pct', 'confirmed', 'current_df',
    'cvr_mod', 'd', 'dst', 'e', 'evidence_mod', 'file_hash',
    'flow', 'frame', 'friendly_error', 'get_bundle', 'h', 'hashlib',
    'hist_rows', 'i', 'items', 'json', 'key', 'label',
    'list_sheets', 'load_sheet', 'mapping', 'orientations', 'pd', 'perf',
    'qa', 'qa_data_sheets', 'qa_file', 'qa_hist', 'qa_meta_sheets', 'qa_sheets',
    'recent_summary', 'render_smart_summary', 'render_step_indicator', 'render_tab_header', 'rid', 'role_choices',
    'selected', 'sheet', 'st', 't', 'use_demo', 'x',
)

_STORES = (
    '_bg', '_cc', '_cols_cv', '_cur_id', '_cur_lab', '_cv_status',
    '_eff', '_eff_txt', '_fg', '_h', '_hist_q', '_hub_info',
    '_hub_note', '_hub_row', '_lab', '_lk', '_loc', '_lt',
    '_pending_file', '_pick_id', '_pill', '_promote_id', '_qa_hist_now', '_seen_sum',
    '_smart_run_now', '_stale', '_stale_txt', '_stale_txt2', '_sum_label2id', '_sum_pick_changed',
    '_sum_runs', '_txt', '_v', 'already_analyzed', 'ambiguous', 'c1',
    'c2', 'c3', 'c5', 'c_ana', 'c_imp', 'cards',
    'col', 'confirmed', 'd', 'dst', 'e', 'file_hash',
    'flow', 'frame', 'h', 'hist_rows', 'i', 'items',
    'key', 'label', 'mapping', 'orientations', 'perf', 'qa_data_sheets',
    'qa_file', 'qa_hist', 'qa_meta_sheets', 'qa_sheets', 'recent_summary', 'rid',
    'role_choices', 'selected', 'sheet', 't',
)


def render(ns):
    (
        CTX, MODE, MODE_ID, SMART_HUB, _bg, _cc,
        _cols_cv, _cur_id, _cur_lab, _cv_status, _eff, _eff_txt,
        _fg, _h, _hist_q, _hub_info, _hub_note, _hub_row,
        _lab, _lk, _loc, _lt, _pending_file, _pick_id,
        _pill, _promote_id, _qa_hist_now, _render_image_import, _section, _seen_sum,
        _smart_run_analysis, _smart_run_now, _stale, _stale_txt, _stale_txt2, _sum_label2id,
        _sum_pick_changed, _sum_runs, _txt, _v, already_analyzed, ambiguous,
        c, c1, c2, c3, c5, c_ana,
        c_imp, cards, col, completeness_pct, confirmed, current_df,
        cvr_mod, d, dst, e, evidence_mod, file_hash,
        flow, frame, friendly_error, get_bundle, h, hashlib,
        hist_rows, i, items, json, key, label,
        list_sheets, load_sheet, mapping, orientations, pd, perf,
        qa, qa_data_sheets, qa_file, qa_hist, qa_meta_sheets, qa_sheets,
        recent_summary, render_smart_summary, render_step_indicator, render_tab_header, rid, role_choices,
        selected, sheet, st, t, use_demo, x,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab0", CTX, "平台首页")

    # ---------- ⓪ 智能操作区（Smart Actions Hub，P0-1）：首屏第一视觉 ----------
    _smart_run_now = False
    with st.container(key="smart_hub"):
        _qa_hist_now = [h for h in qa.latest_runs(10) if not h.get("failed")]
        _pending_file = st.session_state.get("qa_file_cache")
        _hub_note, _hub_info = "", ""
        _hub_row = st.container(horizontal=True, horizontal_alignment="center", gap="medium")
        c_imp = c_ana = _hub_row
        with c_imp:
            # 全站实底按钮只给「当前最该点的那一个」：有待分析文件时让位给分析按钮
            # 「智能一键导入」：点击展开内联拖放区（key="qa_uploader"，行为与 V1.5 一致）
            if st.button(SMART_HUB["btn_import"], key="smart_import_btn", icon=":material/upload_file:",
                         type="secondary" if _pending_file is not None else "primary"):
                st.session_state["smart_import_open"] = not st.session_state.get("smart_import_open", False)
        with c_ana:
            if _pending_file is not None:
                # V1.8.1（要求 F）：命中缓存需同时满足 文件哈希一致 且 demo 勾选
                # 状态与上次分析一致；demo 勾选变化 → 必须生成新 run 并选中。
                already_analyzed = (st.session_state.get("qa_last_analyzed_run_id") and
                                    st.session_state.get("qa_last_analyzed_hash") ==
                                    st.session_state.get("qa_file_hash") and
                                    bool(st.session_state.get("qa_last_analyzed_demo", False)) ==
                                    bool(st.session_state.get("qa_uploaded_demo", False)))
                if already_analyzed:
                    if st.button("查看本次结果", type="primary", key="smart_analyze_btn",
                                 icon=":material/visibility:"):
                        rid = st.session_state["qa_last_analyzed_run_id"]
                        st.session_state["smart_summary_run_id"] = rid
                        st.session_state["sum_run_pick"] = rid
                        recent_summary = qa.load_smart_summary(rid)
                        if recent_summary and recent_summary.get("mode") == MODE_ID:
                            st.session_state["active_quick_run_id"] = rid
                        st.rerun()
                    if st.button("重新分析", key="smart_reanalyze_btn", icon=":material/refresh:",
                                 help="重新训练当前文件"):
                        _smart_run_now = True
                    _hub_note = f"文件：{_pending_file.name} · 已完成分析，查看结果不会重复训练。"
                else:
                    if st.button(SMART_HUB["btn_analyze"], type="primary", key="smart_analyze_btn",
                                 icon=":material/auto_awesome:"):
                        _smart_run_now = True
                    _hub_note = f"{SMART_HUB['ready_hint']}（文件：{_pending_file.name}）"
            elif _qa_hist_now:
                # 结果态：有最新 run → 刷新摘要卡
                if st.button("查看最新结果", key="smart_analyze_btn", icon=":material/auto_awesome:"):
                    st.session_state["smart_summary_run_id"] = _qa_hist_now[0]["run_id"]
            else:
                # 空态：点击引导导入
                if st.button(SMART_HUB["btn_analyze"], key="smart_analyze_btn",
                             icon=":material/auto_awesome:"):
                    _hub_info = SMART_HUB["empty_guide"]
        if _hub_note:
            st.caption(_hub_note)
        if _hub_info:
            st.info(_hub_info)

        # 内联拖放区（智能一键导入展开时显示； uploader key 与 V1.5 完全一致）
        if st.session_state.get("smart_import_open"):
            qa_file = st.file_uploader("将 Excel / CSV 拖到这里（支持 XLSX、XLS、CSV）",
                                       type=["xlsx", "xls", "csv"], key="qa_uploader")
            if qa_file is not None:
                st.checkbox("上传文件为模拟演示数据", value=False, key="qa_uploaded_demo",
                            help="仅模拟数据勾选；文献实测数据不应继承首页演示模式。")
                file_hash = hashlib.sha256(qa_file.getvalue()).hexdigest()
                if st.session_state.get("qa_file_hash") != file_hash:
                    st.session_state["qa_file_hash"] = file_hash
                    st.session_state["qa_confirm_maps"] = {}
                st.session_state["qa_file_cache"] = qa_file
                try:
                    qa_sheets = list_sheets(qa_file)
                    qa_data_sheets, qa_meta_sheets = qa.classify_sheets(qa_sheets)
                    st.info(f"识别到 {len(qa_data_sheets)} 个数据工作表（已跳过说明/元数据表："
                            f"{'、'.join(qa_meta_sheets) or '无'}），每个将独立运行；"
                            "数据安全检查未通过时会明确拦截并说明原因。")
                    confirmed = {}
                    role_choices = {"忽略": "ignore", "工艺输入 X": "x",
                                    "过程状态 Y": "states", "涂层缺陷 Y": "defects",
                                    "涂层性能 Y": "performance", "材料属性": "material"}
                    with st.expander("确认未识别字段与涂层性能优化方向", expanded=False):
                        for sheet in qa_data_sheets:
                            frame = load_sheet(qa_file, sheet)
                            selected, ambiguous = qa.infer_field_map(frame)
                            st.markdown(f"**{sheet}**：输入 {selected['x']}；过程目标 {selected['states']}；"
                                        f"涂层性能 {selected['performance']}")
                            mapping = {}
                            for col in ambiguous:
                                key = hashlib.sha256(f"{file_hash}/{sheet}/{col}".encode()).hexdigest()[:16]
                                label = st.selectbox(f"字段「{col}」的角色", list(role_choices),
                                                     key=f"qa_role_{key}")
                                mapping[col] = role_choices[label]
                            perf = list(selected["defects"]) + list(selected["performance"]) + [
                                c for c, role in mapping.items() if role in ("defects", "performance")]
                            orientations = {}
                            for col in perf:
                                key = hashlib.sha256(f"{file_hash}/{sheet}/{col}/goal".encode()).hexdigest()[:16]
                                label = st.selectbox(f"涂层缺陷/性能「{col}」的优化方向",
                                                     ["仅预测", "最大化", "最小化"],
                                                     key=f"qa_goal_{key}")
                                orientations[col] = {"仅预测": "prediction_only",
                                                     "最大化": "maximize", "最小化": "minimize"}[label]
                            mapping["_directions"] = orientations
                            confirmed[sheet] = mapping
                        st.caption("多目标优化至少需要两个已训练的缺陷/性能目标，且有涂层性能预测层；"
                                   "Ar/H₂ 压力（psi）按压力输入，不会按气体流量处理。")
                    st.session_state["qa_confirm_maps"] = confirmed
                except Exception as e:
                    st.error(f"文件读取失败：{friendly_error(e)}")
        elif st.session_state.get("qa_file_cache") is not None:
            st.caption(f"已缓存待分析文件：{st.session_state['qa_file_cache'].name}"
                       "（点击「智能分析」开始；重新点击「智能一键导入」可更换文件）")

    # 三步指示器（P1-3）：在智能操作区之下、分析执行之后渲染，确保显示最新状态
    render_step_indicator()
    if _smart_run_now and st.session_state.get("qa_file_cache") is not None:
        _smart_run_analysis(st.session_state["qa_file_cache"])
        render_step_indicator()  # 分析完成后即时刷新指示器终态

    # ---------- ⓛ 智能分析摘要卡（Smart Summary Card，P0-3） ----------
    if st.session_state.get("smart_summary_run_id"):
        _sum_runs = [h for h in qa.latest_runs(10) if not h.get("failed")]
        if len(_sum_runs) > 1:
            # 标签去重（与侧边栏同一套逻辑）：同分钟同文件的 run 不互相挤掉
            _sum_label2id = {}
            _seen_sum = {}
            for _h in _sum_runs:
                _lab = (qa.run_display_label(_h) if hasattr(qa, "run_display_label")
                        else _h["run_id"])
                if _lab in _seen_sum or _lab in _sum_label2id:
                    _seen_sum[_lab] = _seen_sum.get(_lab, 0) + 1
                    _lab = f"{_lab}（#{_seen_sum[_lab]}·…{_h['run_id'][-6:]}）"
                else:
                    _seen_sum[_lab] = 0
                _sum_label2id[_lab] = _h["run_id"]

            def _sum_pick_changed():
                """首页查看运行切换：同步权威 active_quick_run_id 与摘要卡。"""
                _rid = _sum_label2id.get(st.session_state.get("sum_run_pick"))
                if _rid is not None:
                    st.session_state["smart_summary_run_id"] = _rid
                    st.session_state["active_quick_run_id"] = _rid
                    st.session_state["quick_workspace_cache"] = {}

            # 陈旧值归位：smart_summary_run_id 被侧边栏等入口改变时，
            # 查看运行选择器跟随（不覆盖权威状态，无 rerun 劫持）。
            _cur_id = st.session_state.get("smart_summary_run_id")
            _cur_lab = next((lab for lab, rid in _sum_label2id.items()
                             if rid == _cur_id), None)
            if _cur_lab is not None:
                if st.session_state.get("sum_run_pick") != _cur_lab:
                    st.session_state["sum_run_pick"] = _cur_lab
            elif st.session_state.get("sum_run_pick") not in _sum_label2id:
                st.session_state["sum_run_pick"] = next(iter(_sum_label2id))
            _pick_id = _sum_label2id[st.session_state["sum_run_pick"]]
            st.session_state["smart_summary_run_id"] = _pick_id
        render_smart_summary(st.session_state["smart_summary_run_id"])

    with st.container(key="home_overview"):
        _section("平台概览")
        st.caption("当前研究模式下的数据与模型状态，与各页面同源。")
        # ---------- ⓞ 平台状态面板（P1-2 升级：与 ③⑧ 同源 CTX，禁止二次计算） ----------
        d = current_df()
        # 大数字只放数值；版本号、数据模式这类文字信息放到下面一行说明里
        c1, c2, c3, c5 = st.columns(4)
        c1.metric("当前实验数据量", CTX.get("record_count") if CTX.get("dataset_loaded") else "-")
        c2.metric("喷涂批次数", CTX.get("batch_count") if CTX.get("batch_count") is not None else "-")
        c3.metric("数据完整率", f"{completeness_pct(d):.1f} %" if d is not None else "-")
        c5.metric("模型状态", "已训练" if CTX.get("model_trained") else "未训练")
        st.caption(f"{'模拟数据' if use_demo else '真实数据'} · 数据版本 {CTX.get('dataset_version') or '—'}"
                   f" · 模型版本 {CTX.get('model_version') or '—'}"
                   f" · 状态与 ③ 模型训练 / ⑧ 结果输出 同源。")

        # ---------------- V1.7/V1.8 · 核心价值验证四维证据徽标（首页概览） ----------------
        # V1.8（方案 §3/§10）：四个证据维度独立判定（非闯关）；绑定当前模型/数据才显示有效通过
        _cv_status = cvr_mod.core_value_status(
            (get_bundle() or {}).get("model_version") if get_bundle() else None,
            (CTX.get("dataset_hash") if isinstance(CTX, dict) else None))
        _pill = {"L1": ("L1 校准", "③ 模型训练"), "L2": ("L2 覆盖+达标", "⑥ 数据洞察"),
                 "L3": ("L3 离线策略评估", "⑥ 数据洞察"), "L4": ("L4 物理合理性", "⑤ 模型解析")}
        _cols_cv = st.columns(4)
        for _cc, (_lk, (_lt, _loc)) in zip(_cols_cv, _pill.items()):
            _v = _cv_status["layers"].get(_lk) or {}
            if _v.get("passed"):
                _txt, _bg, _fg = f"✓ {_lt}", "var(--good-soft)", "var(--good-deep)"
            elif _v.get("done") and _v.get("fresh") is False:
                _txt, _bg, _fg = f"{_lt}（历史）", "var(--subtle)", "var(--muted)"
            elif _v.get("done"):
                _txt, _bg, _fg = f"△ {_lt}（未通过）", "var(--warn-soft)", "var(--warn-deep)"
            else:
                _txt, _bg, _fg = f"○ {_lt}（未运行）", "var(--subtle)", "var(--muted)"
            _cc.markdown(
                f'<span class="status-pill" style="color:{_fg};background:{_bg};">{_txt}'
                f'<small>{_loc}</small></span>', unsafe_allow_html=True)
        _eff = _cv_status.get("effective") or []
        _stale = _cv_status.get("stale") or []
        if _eff:
            _eff_txt = "、".join(_eff)
            _stale_txt = (" ｜ 历史结果（旧模型/数据，不计入当前）：" + "、".join(_stale) + "。") if _stale else ""
            st.caption("当前上下文下有效证据维度：**" + _eff_txt + "**（结果绑定当前模型/数据）。"
                       + _stale_txt
                       + " 总报告在「⑧ 结果输出 → 核心价值验证总报告」。")
        else:
            _stale_txt2 = ("；历史结果（旧模型/数据）：" + "、".join(_stale)) if _stale else ""
            st.caption("核心价值验证（L1 校准 ｜ L2 覆盖+达标 ｜ L3 离线策略评估 ｜ L4 物理合理性）"
                       "当前上下文下暂无有效通过的维度"
                       + _stale_txt2
                       + "。建议从「③ 模型训练 → L1 校准」开始补齐当前证据。")

        if use_demo and d is not None:
            evidence_mod.demo_banner()

    st.markdown("")
    # ---------- ⬆b 图片导入（参数表截图 / 拍照）：Excel 导入旁的第二入口 ----------
    # 本机 Apple Vision OCR；非表格图片拦截；确认前绝不训练/预测；Windows 上自动隐藏。
    _render_image_import()

    with st.expander("研究路线", expanded=False):
        # ---------- ⓜ 研究主线卡片 flow-card ----------
        flow = MODE["research_line"]
        cards = []
        for i, (t, items) in enumerate(flow):
            cards.append(f'<div class="flow-card"><h4>{t}</h4>{"".join(f"<p>{x}</p>" for x in items.split("<br>"))}</div>')
            if i < len(flow) - 1:
                cards.append('<div class="flow-arrow">→</div>')
        st.markdown(f'<div class="flow-wrap">{"".join(cards)}</div>', unsafe_allow_html=True)
        st.markdown('<p class="chain-note">喷枪结构/工艺 + 材料/粉末属性 → 射流与粒子状态 → 颗粒熔融与沉积（可选）'
                    ' → 缺陷网络 → 涂层性能 → 多目标逆向设计 → 实验验证与模型更新</p>',
                    unsafe_allow_html=True)

    # ---------- ⓝ 运行历史 / 设为正式模型（折叠 expander，V1.5 原样保留） ----------
    qa_hist = qa.latest_runs(10)
    if qa_hist:
        with st.expander(f"运行历史（Run History，最近 {len(qa_hist)} 次）", expanded=False):
            _hist_q = st.text_input("检索历史运行（输入编号 / 文件名关键词）", "")
            if _hist_q:
                qa_hist = [h for h in qa_hist if _hist_q.lower() in
                           json.dumps(h, ensure_ascii=False).lower()]
                if not qa_hist:
                    st.caption("没有匹配的运行记录。")
            hist_rows = []
            for h in qa_hist:
                hist_rows.append({
                    "run_id": h["run_id"], "时间": h["date"],
                    "研究模式": h["research_mode"], "数据表": h.get("sheet"),
                    "模型版本": h.get("model_version") or "—",
                    "Stage 1.5": "启用" if h.get("stage15") else "未启用",
                    "验证方式": (h.get("validation_method") or "—")[:40],
                })
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
            st.caption("【设为正式模型】需在下方选择 run 并主动确认；Quick Run 默认不进入正式 models/。")
            _promote_id = st.text_input("要设为正式模型的 run_id", key="qa_promote_id")
            if st.button("设为正式模型（需确认）", key="qa_promote_btn"):
                if _promote_id:
                    try:
                        dst = qa.promote_to_formal(_promote_id, MODE_ID)
                        # 清掉会话里的旧模型，否则 ③–⑧ 继续显示设为正式之前的结果
                        st.session_state.pop(f"bundle_{MODE_ID}", None)
                        st.session_state.pop(f"train_status_{MODE_ID}", None)
                        st.success(f"已把 Quick Run {_promote_id} 设为 {MODE['label']} 正式模型：{dst}")
                    except Exception as e:
                        st.error(f"设置失败：{e}")
                else:
                    st.warning("请先填写 run_id。")
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
