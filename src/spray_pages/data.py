# -*- coding: utf-8 -*-
"""喷涂模板 · ② 数据管理（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab1: spray_pages.run_page("② 数据管理", data.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'ACTIVE_QUICK_ID', 'CTX', 'CURRENT_DATA_FILE', 'DATA_KIND', 'MODE_ID', 'MODE_SCHEMA',
    'QUALITY_LABELS', 'SOURCE', 'USE_DEMO', '_bad_arch', '_bad_ids', '_conv',
    '_cta', '_cv_kind', '_cv_txt', '_def', '_def_col', '_has_groups',
    '_i', '_iss', '_ok_arch', '_rej', '_ren', '_sch',
    '_section', '_up_sig', '_up_sig_key', '_ve', '_w', '_warns',
    'a', 'build_runtime_schema', 'c', 'c1', 'c2', 'c3',
    'c4', 'cols_', 'comp', 'comp_disp', 'completeness_pct', 'current_df',
    'd', 'data_dir', 'default_objectives_for', 'dest', 'disp_rep', 'ensure_thermal_margin',
    'evidence_mod', 'f', 'grp', 'hashlib', 'issues', 'list_sheets',
    'lit', 'load_sheet', 'm1', 'm2', 'm3', 'm4',
    'm5', 'melt_fields', 'melt_map', 'n_samples', 'num_cols', 'numeric_completion',
    'opts', 'pd', 'pick', 'pick_default_sheet', 'preview', 'r',
    'render_tab_header', 'replicate_stats', 'sample_ids', 'sch', 'schema', 'sel',
    'sel_defects', 'sel_mat', 'sel_perf', 'sel_states', 'sel_x', 'sheet_choice',
    'sheets', 'st', 'stats_df', 'sugg', 'suggest_cv', 'suggest_melting_mapping',
    'target_cols', 'uploaded', 'v', 'validate_data', 'w', 'x',
    'zh', 'zh_df',
)

_STORES = (
    '_bad_arch', '_bad_ids', '_conv', '_cta', '_cv_kind', '_cv_txt',
    '_def', '_def_col', '_has_groups', '_i', '_iss', '_ok_arch',
    '_rej', '_ren', '_sch', '_up_sig', '_up_sig_key', '_ve',
    '_w', '_warns', 'c1', 'c2', 'c3', 'c4',
    'cols_', 'comp', 'comp_disp', 'd', 'dest', 'disp_rep',
    'f', 'issues', 'lit', 'm1', 'm2', 'm3',
    'm4', 'm5', 'melt_fields', 'melt_map', 'n_samples', 'num_cols',
    'opts', 'pick', 'preview', 'sample_ids', 'sch', 'sel',
    'sel_defects', 'sel_mat', 'sel_perf', 'sel_states', 'sel_x', 'sheet_choice',
    'sheets', 'stats_df', 'sugg', 'target_cols', 'uploaded', 'w',
    'x',
)


def render(ns):
    (
        ACTIVE_QUICK_ID, CTX, CURRENT_DATA_FILE, DATA_KIND, MODE_ID, MODE_SCHEMA,
        QUALITY_LABELS, SOURCE, USE_DEMO, _bad_arch, _bad_ids, _conv,
        _cta, _cv_kind, _cv_txt, _def, _def_col, _has_groups,
        _i, _iss, _ok_arch, _rej, _ren, _sch,
        _section, _up_sig, _up_sig_key, _ve, _w, _warns,
        a, build_runtime_schema, c, c1, c2, c3,
        c4, cols_, comp, comp_disp, completeness_pct, current_df,
        d, data_dir, default_objectives_for, dest, disp_rep, ensure_thermal_margin,
        evidence_mod, f, grp, hashlib, issues, list_sheets,
        lit, load_sheet, m1, m2, m3, m4,
        m5, melt_fields, melt_map, n_samples, num_cols, numeric_completion,
        opts, pd, pick, pick_default_sheet, preview, r,
        render_tab_header, replicate_stats, sample_ids, sch, schema, sel,
        sel_defects, sel_mat, sel_perf, sel_states, sel_x, sheet_choice,
        sheets, st, stats_df, sugg, suggest_cv, suggest_melting_mapping,
        target_cols, uploaded, v, validate_data, w, x,
        zh, zh_df,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab1", CTX, "数据管理与质量检查")
    if USE_DEMO:
        d = current_df()
        evidence_mod.demo_banner()
    else:
        # V1.4/V1.5：按模式/来源上传；修复上传按钮图标连字重复残片（隐藏图标 + 明确格式说明）
        if ACTIVE_QUICK_ID:
            st.caption("当前查看的是智能分析快照；如需导入新的正式数据，请先在左侧「当前分析」切换到「正式项目数据与模型」。")
        uploaded = st.file_uploader("上传数据文件", type=["xlsx", "xls", "csv"],
                                    key=f"up_{MODE_ID}_{DATA_KIND}",
                                    disabled=bool(ACTIVE_QUICK_ID))
        st.caption("支持 XLSX、XLS、CSV")
        if uploaded is not None:
            try:
                sheets = list_sheets(uploaded)
                sheet_choice = None
                if len(sheets) > 1:
                    # V1.4 spec 三十六：多工作表必须先选择，禁止默认拿 README/说明表当训练数据
                    _def = pick_default_sheet(sheets)
                    sheet_choice = st.selectbox(
                        "【选择数据工作表】", sheets,
                        index=sheets.index(_def) if _def in sheets else 0,
                        key=f"sheet_{MODE_ID}_{DATA_KIND}_{uploaded.name}")
                    st.caption(f"共 {len(sheets)} 个工作表，默认已跳过说明类工作表。")
                # 上传控件的文件在每次页面刷新时都还在。只在文件或工作表变化时才读取落盘：
                # V1.10 每次刷新都用原始文件覆盖，文献模式「应用变量选择」做的单位归一化、
                # data_origin 标记和熔融字段重命名会在下一次刷新时丢失。
                _up_sig = (hashlib.sha256(uploaded.getvalue()).hexdigest(), sheet_choice)
                _up_sig_key = f"up_sig_{MODE_ID}_{DATA_KIND}"
                if st.session_state.get(_up_sig_key) == _up_sig and current_df() is not None:
                    d = current_df()
                else:
                    d = load_sheet(uploaded, sheet_choice)
                    # V1.9.1（B3.5）：喷枪架构匹配——非本模式的文献数据默认拒绝导入
                    if "torch_architecture" in d.columns and \
                            MODE_ID in ("dual_anode", "conventional_aps", "cascade"):
                        from src.literature import check_torch_architecture as _cta
                        _ok_arch, _bad_arch = _cta(d, expected=MODE_ID)
                        if not _ok_arch:
                            _bad_ids = (_bad_arch["experiment_id"].astype(str).head(3).tolist()
                                        if "experiment_id" in _bad_arch.columns else [])
                            raise ValueError(
                                f"喷枪架构不匹配：检测到 {len(_bad_arch)} 行 torch_architecture≠{MODE_ID}"
                                + (f"（如 {_bad_ids}）" if _bad_ids else "")
                                + "。已按默认拒绝导入（不得跨模式混用）——请改用对应研究模式，"
                                  "或删除/修正这些行后重新上传。")
                    dest = data_dir(MODE_ID, DATA_KIND)
                    dest.mkdir(parents=True, exist_ok=True)
                    with pd.ExcelWriter(CURRENT_DATA_FILE, engine="openpyxl") as w:
                        d.to_excel(w, sheet_name="Data", index=False)
                    st.session_state["data_name"] = uploaded.name
                    st.session_state[f"df_{MODE_ID}_{DATA_KIND}"] = ensure_thermal_margin(d)
                    st.session_state[_up_sig_key] = _up_sig
                st.success(f"已加载{SOURCE}：{uploaded.name}"
                           + (f"（工作表：{sheet_choice}）" if sheet_choice else ""))
            except ValueError as _ve:
                # V1.9.1（B3.5）：架构不匹配等业务性拒绝——显示具体原因，不落入通用读取失败提示
                d = current_df()
                st.error(str(_ve))
            except Exception:
                d = current_df()
                st.error("数据读取失败：请检查文件是否为有效的 Excel / CSV，且包含实验数据表。")
        else:
            d = current_df()
            if d is not None:
                st.success(f"当前使用{SOURCE}（{CURRENT_DATA_FILE.name}）。")

    if d is not None:
        # V1.3.2：数据记录数、独立喷涂批次数、独立试样数三者的定义彼此独立，不再混用
        sample_ids = pd.to_numeric(d["sample_id"], errors="coerce").dropna() \
            if "sample_id" in d.columns else pd.Series(dtype="float64")
        n_samples = sample_ids.nunique() if len(sample_ids) else None
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("数据记录数", len(d))
        m2.metric("独立喷涂批次数", d["batch_id"].nunique() if "batch_id" in d else "-")
        m3.metric("独立试样数", n_samples if n_samples is not None else "未填写 sample_id")
        m4.metric("完整数据比例", f"{completeness_pct(d):.1f} %")
        issues = validate_data(d, schema)
        m5.metric("异常字段数量", len(issues))
        if "sample_id" not in d.columns:
            st.caption("说明：当前数据未包含 sample_id 列，独立试样数暂无法统计；"
                       "数据记录数按行计数，与独立试样数是不同概念。")

        # V1.6（P0-7 验收 2）：异常字段检查为 hero（首屏可见）；预览/完整度收进次级证据区
        if issues:
            st.warning("检测到以下数据问题")
            for x in issues:
                st.write("•", x)
        else:
            st.success("基础数据格式检查通过")

        with st.expander("次级证据：数据预览（前 30 行）", expanded=False):
            preview = d.head(30).copy()
            num_cols = preview.select_dtypes("number").columns
            preview[num_cols] = preview[num_cols].round(3)
            st.dataframe(zh_df(preview), width="stretch")

        target_cols = grp["process_states"] + grp["defect_network"] + grp["performance_outputs"]
        comp = numeric_completion(d, target_cols)
        if len(comp):
            with st.expander("次级证据：关键字段数据完整度", expanded=False):
                comp_disp = comp.copy()
                comp_disp["column"] = comp_disp["column"].map(zh)
                comp_disp = comp_disp.rename(columns=QUALITY_LABELS)
                comp_disp["缺失比例（%）"] = comp_disp["缺失比例（%）"].round(1)
                st.dataframe(comp_disp, width="stretch", hide_index=True)

        with st.expander("次级证据：重复性统计（重复测量，n/mean/std/CV%）", expanded=False):
            # 不能写 a or b：DataFrame 没有真值，有重复测量的数据会让整页报错
            stats_df = replicate_stats(d, "sample_id")
            if stats_df is None or stats_df.empty:
                stats_df = replicate_stats(d, "experiment_id")
            if stats_df is None or stats_df.empty:
                st.caption("当前数据未检测到重复测量记录（同一试样/实验条件下 ≥2 次测量）。"
                           "填写模板中的 sample_id / replicate_id 后可自动统计。")
            else:
                st.caption("以下统计仅用于展示重复性，不会用均值覆盖原始数据。")
                disp_rep = stats_df.copy()
                disp_rep["字段"] = disp_rep["字段"].map(zh)
                disp_rep["mean"] = disp_rep["mean"].round(3)
                disp_rep["std"] = disp_rep["std"].round(3)
                st.dataframe(disp_rep, width="stretch", hide_index=True)

        # ---------------- V1.4 文献模式变量选择（spec 37/29/38） ----------------
        if MODE_ID == "literature" and d is not None and not ACTIVE_QUICK_ID:
            st.markdown("---")
            st.markdown("**文献模式变量选择**（不假设所有文献都符合完整链条）")
            cols_ = [str(c) for c in d.columns]
            c1, c2 = st.columns(2)
            sel_x = c1.multiselect("输入变量 X（至少 1 个）", cols_, key="lit_x")
            sel_mat = c2.multiselect("材料 / 粉末属性（可选）", cols_, key="lit_mat")
            c3, c4 = st.columns(2)
            sel_states = c3.multiselect("过程状态变量（可选）", cols_, key="lit_states")
            sel_defects = c4.multiselect("缺陷变量（可选）", cols_, key="lit_defects")
            sel_perf = st.multiselect("性能目标 Y（可选）", cols_, key="lit_perf")

            _section("熔融状态字段映射（Stage 1.5，可选）")
            st.caption("平台只提出「建议映射」，最终以您确认的选择为准；"
                       "温度超过熔点不等于完全熔融，平台不会用温度阈值自动生成熔融标签。")
            sugg = suggest_melting_mapping(cols_)
            melt_fields = [f for f, sp in (MODE_SCHEMA.get("melting_states") or {}).items()
                           if sp.get("role") != "metadata" and f != "melting_data_source"]
            melt_map = {}
            for f in melt_fields:
                opts = ["（不映射）"] + cols_
                _def_col = sugg.get(f, "（不映射）")
                pick = st.selectbox(f"{zh(f)}（{f}） ← 数据列", opts,
                                    index=opts.index(_def_col) if _def_col in opts else 0,
                                    key=f"lit_melt_{f}")
                if pick != "（不映射）":
                    melt_map[f] = pick
            if sugg:
                st.caption("建议映射：" + ("；".join(f"{zh(k)} ← {v}" for k, v in sugg.items())
                                          or "无相近列名"))

            if st.button("应用变量选择并构建运行时 Schema", key="lit_apply"):
                if not sel_x:
                    st.error("至少选择 1 个输入变量 X。")
                else:
                    # V1.9.1（B3）：文献阶段护栏——元数据校验 → data_origin → 单位归一化
                    from src import literature as lit
                    _iss, _warns = lit.validate_literature_meta(d)
                    for _w in _warns:
                        st.warning("文献不确定度：" + _w)
                    if _iss:
                        for _i in _iss:
                            st.error("文献元数据校验未通过：" + _i)
                        st.info("请修正上述问题（补充 source_id 等）后重新点击「应用变量选择」。")
                    else:
                        d = lit.enforce_literature_origin(d)
                        d, _conv, _rej = lit.normalize_units(d)
                        if _conv:
                            st.caption("单位归一化（换算记录将写入 Run 元数据）："
                                       + "；".join(f"{c['column']} {c['from_unit']}→{c['to_unit']}"
                                                   for c in _conv))
                        if _rej:
                            st.warning("以下列的单位无法自动确证，已保持原样（需人工确认后处理）："
                                       + "；".join(f"{r['column']}（{r['detected_unit']}）"
                                                   for r in _rej))
                        st.session_state["lit_unit_log"] = {"conversions": _conv,
                                                            "rejections": _rej}
                        sel = {"x": sel_x, "states": sel_states, "defects": sel_defects,
                               "performance": sel_perf, "material": sel_mat, "melting_map": melt_map}
                        sch = build_runtime_schema(d, sel)
                        st.session_state["lit_schema"] = sch
                        st.session_state["lit_objectives"] = default_objectives_for(d, sch)
                        # 熔融字段按用户确认的映射重命名为规范字段名（Stage 1.5 目标名）
                        _ren = {v: k for k, v in melt_map.items()}
                        if _ren:
                            d = d.rename(columns=_ren)
                            st.caption("已将映射列重命名为规范熔融字段：" +
                                       "；".join(f"{a} → {b}" for a, b in _ren.items()))
                        # 单位归一化与 data_origin 标记必须一起落盘：V1.10 只在有熔融映射时
                        # 才保存，其余情况训练用的仍是未归一化的数据，与 Schema 不一致。
                        st.session_state[f"df_{MODE_ID}_{DATA_KIND}"] = d
                        CURRENT_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
                        with pd.ExcelWriter(CURRENT_DATA_FILE, engine="openpyxl") as w:
                            d.to_excel(w, sheet_name="Data", index=False)
                        st.session_state[f"bundle_{MODE_ID}"] = None  # 数据角色变化，旧模型不再展示
                        st.success("运行时 Schema 已构建，请前往「模型训练」。")
            if st.session_state.get("lit_schema"):
                _sch = st.session_state["lit_schema"]
                st.caption(f"当前运行时 Schema：X {len(_sch['process_inputs'])} ｜ "
                           f"过程状态 {len(_sch['process_states'])} ｜ 缺陷 {len(_sch['defect_network'])} ｜ "
                           f"性能 {len(_sch['performance_outputs'])} ｜ 熔融 {len(_sch.get('melting_states') or {})}")
                _has_groups = "batch_id" in d.columns and d["batch_id"].nunique() >= 2
                _cv_txt, _cv_kind = suggest_cv(len(d), _has_groups)
                st.caption(f"CV 方式自动建议（小样本）：{_cv_txt}（存在真实独立批次时优先按批次分组；"
                           f"严禁人为制造 batch_id）")
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
