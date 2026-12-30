# -*- coding: utf-8 -*-
"""喷涂模板 · ④ 工艺预测（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab3: spray_pages.run_page("④ 工艺预测", predict.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'CTX', 'MELTING_CLASS_ZH', 'MODE_ID', 'X', '_c1', '_c2',
    '_cal_factors', '_d_diag', '_defaults_pred', '_diag_cols', '_dom', '_k',
    '_k_show', '_med', '_pg_adj', '_pg_notes', '_pg_status', '_pgu',
    '_pred_mode', '_predict_chain_diagnostic', '_section', '_use', '_v', 'apply_physics_guard',
    'bad_cols', 'bundle', 'c', 'calib_mod', 'classify_support', 'col',
    'cols', 'compute_default_inputs', 'current_df', 'd4', 'd_ref', 'defects',
    'device_violation', 'dom', 'domain', 'domain_ref', 'e', 'edge_cols',
    'ensure_from_bundle', 'fmt_value', 'friendly_error', 'get_bundle', 'has_extrap', 'i',
    'insight_mod', 'lines', 'log_event', 'lv', 'measured_states', 'med',
    'melt', 'near', 'np', 'pd', 'perf', 'pg_mod',
    'predict_chain', 'pstyle', 'qb1', 'qb2', 'raw', 'render_physics_blocked',
    'render_physics_status', 'render_tab_header', 'rows_m', 'schema', 'sec', 'spec',
    'st', 'stage_result_table', 'states', 'status', 'std_map', 'support_label',
    't', 'unc', 'use_demo', 'v', 'v_m', 'vals',
    'zh', 'zh_short',
)

_STORES = (
    'X', '_c1', '_c2', '_cal_factors', '_d_diag', '_defaults_pred',
    '_diag_cols', '_dom', '_k', '_k_show', '_med', '_pg_adj',
    '_pg_notes', '_pg_status', '_pgu', '_pred_mode', '_use', '_v',
    'bad_cols', 'bundle', 'col', 'cols', 'd4', 'd_ref',
    'defects', 'device_violation', 'dom', 'domain', 'domain_ref', 'e',
    'edge_cols', 'ensure_from_bundle', 'has_extrap', 'i', 'lines', 'lv',
    'measured_states', 'med', 'melt', 'near', 'perf', 'qb1',
    'qb2', 'raw', 'rows_m', 'sec', 'spec', 'states',
    'status', 'std_map', 't', 'unc', 'v', 'v_m',
    'vals',
)


def render(ns):
    (
        CTX, MELTING_CLASS_ZH, MODE_ID, X, _c1, _c2,
        _cal_factors, _d_diag, _defaults_pred, _diag_cols, _dom, _k,
        _k_show, _med, _pg_adj, _pg_notes, _pg_status, _pgu,
        _pred_mode, _predict_chain_diagnostic, _section, _use, _v, apply_physics_guard,
        bad_cols, bundle, c, calib_mod, classify_support, col,
        cols, compute_default_inputs, current_df, d4, d_ref, defects,
        device_violation, dom, domain, domain_ref, e, edge_cols,
        ensure_from_bundle, fmt_value, friendly_error, get_bundle, has_extrap, i,
        insight_mod, lines, log_event, lv, measured_states, med,
        melt, near, np, pd, perf, pg_mod,
        predict_chain, pstyle, qb1, qb2, raw, render_physics_blocked,
        render_physics_status, render_tab_header, rows_m, schema, sec, spec,
        st, stage_result_table, states, status, std_map, support_label,
        t, unc, use_demo, v, v_m, vals,
        zh, zh_short,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab3", CTX, "单组工艺参数全链预测")
    if get_bundle() is None:
        st.warning("请先完成模型训练。")
    else:
        bundle = get_bundle()
        if use_demo:
            pass  # 演示数据标记已常驻顶部状态行，页内不再重复

        vals = {}
        # V1.3.2：默认值优先取当前训练数据中位数（截断到设备范围），无数据回退 config.default，
        # 再回退范围中点——确保默认值落在训练数据支持域内，避免"默认即外推"。
        _defaults_pred = compute_default_inputs(schema, current_df())
        _section("喷枪结构参数")
        qb1 = qb2 = st.container(horizontal=True, gap="small")
        if qb1.button("恢复默认参数", key="btn_reset_pred", icon=":material/restart_alt:"):
            for sec in ["structure_inputs", "process_inputs"]:
                for col, spec in schema[sec].items():
                    if spec.get("categorical") or "min" not in spec or "max" not in spec:
                        continue   # 分类列没有数值输入框（与下方输入区同一规则）
                    st.session_state["pred_" + col if sec == "structure_inputs" else "predp_" + col] = \
                        float(_defaults_pred[col])
            st.rerun()
        if qb2.button("使用当前数据中位数", key="btn_median_pred", icon=":material/functions:"):
            d4 = current_df()
            if d4 is not None:
                for sec in ["structure_inputs", "process_inputs"]:
                    for col, spec in schema[sec].items():
                        if spec.get("categorical") or "min" not in spec or "max" not in spec:
                            continue
                        if col in d4.columns:
                            med = pd.to_numeric(d4[col], errors="coerce").median()
                            if pd.notna(med):
                                st.session_state["pred_" + col if sec == "structure_inputs" else "predp_" + col] = \
                                    float(np.clip(med, spec["min"], spec["max"]))
                st.rerun()
        st.caption("恢复默认参数优先使用当前训练数据中位数（截断到设备允许范围）；仅当无训练数据时才"
                   "回退配置默认值，再回退配置范围中点。不会修改数据源。")

        cols = st.columns(3)
        i = 0
        for col, spec in schema["structure_inputs"].items():
            if spec.get("categorical") or "min" not in spec or "max" not in spec:
                continue  # 分类列（如 torch_type）不参与数值输入与模型特征
            vals[col] = cols[i % 3].number_input(
                zh(col),
                min_value=float(spec["min"]), max_value=float(spec["max"]), key="pred_" + col,
                **({} if "pred_" + col in st.session_state
                   else {"value": float(_defaults_pred[col])}))
            i += 1
        _section("喷涂工艺参数")
        cols = st.columns(3)
        i = 0
        for col, spec in schema["process_inputs"].items():
            if spec.get("categorical") or "min" not in spec or "max" not in spec:
                continue
            vals[col] = cols[i % 3].number_input(
                zh(col),
                min_value=float(spec["min"]), max_value=float(spec["max"]), key="predp_" + col,
                **({} if "predp_" + col in st.session_state
                   else {"value": float(_defaults_pred[col])}))
            i += 1

        # ---------------- V1.8 P1（方案 §6.2）：设计预测 vs 诊断预测两种任务分开 ----------------
        st.markdown("---")
        _pred_mode = st.radio(
            "预测任务类型（两种口径分别报告，不得混用）",
            ["设计预测（默认：只输入喷涂前可确定参数，用于逆向优化）",
             "诊断预测（可填入实测过程状态，评估特定实验/测量信息价值）"],
            index=0, key="pred_mode_radio",
            help="设计预测只用喷涂前可获得的参数做全链推断；诊断预测允许用已实测的"
                 "射流/粒子状态替代 Stage 1 模型预测。两者误差口径不同："
                 "诊断高分不得当成设计预测能力。")
        measured_states = {}
        if _pred_mode.startswith("诊断"):
            st.caption("勾选并填入【已实测】的过程状态（将直接进入 Stage 2/3，跳过 Stage 1 模型预测）。"
                       "未勾选的状态仍由 Stage 1 模型推断。")
            _d_diag = current_df()
            _diag_cols = st.columns(3)
            _k = 0
            for t in bundle["state_cols"]:
                if t not in (schema.get("process_states") or {}):
                    continue
                _dom = (bundle.get("training_domain") or {}).get(t) or {}
                _med = None
                if _d_diag is not None and t in _d_diag.columns:
                    _med = pd.to_numeric(_d_diag[t], errors="coerce").median()
                _c1, _c2 = _diag_cols[_k % 3].columns(2)
                _use = _c1.checkbox(zh_short(t), key=f"diag_use_{t}",
                                    help=f"实测{zh_short(t)}（勾选后按实测值进入下游）")
                _v = _c2.number_input(
                    "值", min_value=-1e6, max_value=1e6,
                    value=float(_med) if pd.notna(_med) else
                    float((_dom.get("min", 0) + _dom.get("max", 1)) / 2),
                    key=f"diag_val_{t}", label_visibility="collapsed")
                if _use:
                    measured_states[t] = float(_v)
                _k += 1
            if measured_states:
                st.info(f"诊断模式：{len(measured_states)} 个实测状态将直接进入下游"
                        f"（{('、'.join(zh_short(t) for t in measured_states))}）——"
                        "本结果为诊断口径，不代表设计预测能力。")
        st.caption("诊断预测的实测状态不进入设计模型训练（训练输入始终只用 OOF 预测），"
                   "两种口径的误差分别报告。")

        # 训练数据覆盖范围检查（范围来源于训练数据，并非设备极限）——V1.6 收进次级证据区
        domain = bundle.get("training_domain") or {}
        if domain:
            with st.expander("次级证据：训练数据覆盖范围检查（范围来源于训练数据，并非设备极限）",
                             expanded=False):
                lines = []
                has_extrap = False
                for col, v in vals.items():
                    dom = domain.get(col)
                    if dom is None:
                        continue
                    status = classify_support(v, dom)
                    if status == "extrap":
                        has_extrap = True
                    lines.append(f'<span style="color:{pstyle.WEB_SUPPORT[status]};">●</span> '
                                 f'{zh(col)}：{support_label(status)}'
                                 f'<span style="color:var(--gray-muted);">（训练数据 {dom["min"]:.1f}–{dom["max"]:.1f}，'
                                 f'中位数 {dom["median"]:.1f}）</span>')
                st.markdown("<br>".join(lines), unsafe_allow_html=True)
                if has_extrap:
                    st.error("当前输入超出了模型训练数据覆盖范围，属于外推预测，结果可靠性可能降低。"
                             "如仍在设备允许范围内，可继续预测，但请谨慎解读结果。")
                st.caption("范围分级来源于当前训练数据，并非设备极限。")

        if st.button("开始全链预测", type="primary", icon=":material/play_arrow:"):
            device_violation = \
                [c for c in vals
                 if c in schema["structure_inputs"] and
                 (vals[c] < schema["structure_inputs"][c]["min"] or vals[c] > schema["structure_inputs"][c]["max"])] + \
                [c for c in vals
                 if c in schema["process_inputs"] and
                 (vals[c] < schema["process_inputs"][c]["min"] or vals[c] > schema["process_inputs"][c]["max"])]
            if device_violation:
                st.error("以下参数超出设备允许范围，请修改后再预测：" + "、".join(zh(c) for c in device_violation))
            else:
                try:
                    X = pd.DataFrame([vals])
                    # V1.8（方案 §6.2）诊断模式：实测状态覆盖 Stage 1 预测
                    if measured_states:
                        states, defects, perf, unc, melt = _predict_chain_diagnostic(
                            X, bundle, measured_states)
                    else:
                        from src.features import ensure_from_bundle
                        ensure_from_bundle(bundle)
                        states, defects, perf, unc, melt = predict_chain(X, bundle, return_melting=True)
                    # V1.9 物理关（核心逻辑控制器）：所有展示数值先过物理边界审查
                    states, defects, perf, melt, _pg_status, _pg_notes, _pg_adj = \
                        apply_physics_guard(X, states, defects, perf, melt, bundle)
                    render_physics_status(_pg_status, _pg_notes, _pg_adj)
                    std_map = unc.iloc[0].to_dict() if len(unc.columns) else {}
                    # V1.7（L1 联动）：σ 乘 L1 校准因子（无校准文件时因子=1，显示不变）
                    _cal_factors = calib_mod.load_factors()
                    if _cal_factors:
                        std_map = {k: (v * _cal_factors.get(k[:-4], 1.0) if isinstance(v, (int, float))
                                       and k.endswith("_std") and np.isfinite(v) else v)
                                   for k, v in std_map.items()}
                    if len(_pg_status) and str(_pg_status.iloc[0]) == pg_mod.ROW_REJECTED:
                        std_map = {}   # 被物理关拦截的预测不展示数值与不确定度
                    log_event("predict", f"mode={MODE_ID} inputs={ {k: round(float(v), 2) for k, v in vals.items()} }")

                    _section("第一阶段：射流与粒子状态")
                    st.dataframe(stage_result_table(bundle["state_cols"], states.iloc[0]),
                                 width="stretch", hide_index=True)
                    st.markdown('<p class="chain-note">↓</p>', unsafe_allow_html=True)

                    # V1.4：Stage 1.5 熔融层（未启用时明确提示，主链继续）
                    if bundle.get("stage15_enabled") and melt is not None:
                        _section("Stage 1.5：颗粒熔融与沉积状态")
                        rows_m = []
                        for t in melt["continuous"].columns:
                            v_m = fmt_value(t, melt["continuous"].iloc[0][t])
                            if t == "overheating_risk" and isinstance(v_m, (int, float)):
                                lv = "低" if v_m < 0.33 else ("中" if v_m < 0.66 else "高")
                                rows_m.append({"熔融指标": zh(t),
                                               "预测值": f"{v_m}（风险等级参考：{lv}）"})
                            else:
                                rows_m.append({"熔融指标": zh(t), "预测值": v_m})
                        for t in melt["class"].columns:
                            raw = str(melt["class"].iloc[0][t])
                            rows_m.append({"熔融指标": zh(t),
                                           "预测值": MELTING_CLASS_ZH.get(raw, raw)})
                        st.dataframe(pd.DataFrame(rows_m), width="stretch", hide_index=True)
                        st.markdown('<p class="chain-note">↓</p>', unsafe_allow_html=True)
                    else:
                        st.info("当前模型未建立颗粒熔融状态预测。")

                    _section("第二阶段：涂层缺陷网络")
                    st.dataframe(stage_result_table(bundle["defect_cols"], defects.iloc[0]),
                                 width="stretch", hide_index=True)
                    st.markdown('<p class="chain-note">↓</p>', unsafe_allow_html=True)

                    _section("第三阶段：涂层性能")
                    st.dataframe(stage_result_table(bundle["perf_cols"], perf.iloc[0], std_map),
                                 width="stretch", hide_index=True)
                    if _cal_factors:
                        _k_show = "、".join(f"{zh(t)} k={k:.2f}" for t, k in _cal_factors.items())
                        st.caption(f"σ 已按 L1 校准因子修正（{_k_show}）；"
                                   "校准来自带 σ 的全链交叉验证（③ 模型训练 → L1）。")

                    # V1.5 spec 四十一 + V1.6 四段式：历史数据参考收进次级证据区
                    with st.expander("次级证据：历史数据参考（最近 3–5 个真实实验/文献数据）",
                                     expanded=False):
                        d_ref = current_df()
                        near = insight_mod.nearest_experiments(vals, d_ref,
                                                               input_cols=list(vals.keys()), k=5)
                        if len(near):
                            st.dataframe(near, width="stretch", hide_index=True)
                            domain_ref = bundle.get("training_domain") or {}
                            if domain_ref:
                                bad_cols = [c for c, v in vals.items()
                                            if c in domain_ref and not (domain_ref[c]["min"] <= v <= domain_ref[c]["max"])]
                                edge_cols = [c for c, v in vals.items()
                                             if c in domain_ref and (v < domain_ref[c]["q1"] or v > domain_ref[c]["q3"])
                                             and domain_ref[c]["min"] <= v <= domain_ref[c]["max"]]
                                if bad_cols:
                                    st.warning("当前输入相对历史数据存在外推风险：" + "、".join(zh(c) for c in bad_cols))
                                elif edge_cols:
                                    st.caption("当前输入接近历史数据边界：" + "、".join(zh(c) for c in edge_cols))
                                else:
                                    st.caption("当前输入位于历史数据覆盖范围内（数据支持充分）。")
                        else:
                            st.caption("当前无可参考的历史真实数据。")
                except pg_mod.PhysicsGuardUnavailable as _pgu:
                    # V1.9.1（B1）：审查失败即关闭——预测数值不展示、不导出
                    render_physics_blocked(_pgu)
                except Exception as e:
                    st.error(friendly_error(e, current_df(), schema))
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
