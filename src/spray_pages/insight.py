# -*- coding: utf-8 -*-
"""喷涂模板 · ⑥ 数据洞察与实验反馈（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab5: spray_pages.run_page("⑥ 数据洞察与实验反馈", insight.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'CTX', 'MODEL_DATA_STALE', '_a0', '_b_in', '_bm_batch', '_bm_c1',
    '_bm_c2', '_bm_c3', '_bm_cb', '_bm_init', '_bm_lines', '_bm_res',
    '_bm_seeds', '_bm_spec', '_card', '_color', '_cov_stats', '_curves',
    '_d_bm', '_def', '_dir', '_fc', '_fcols', '_fd',
    '_fig_bm', '_ft', '_g_m', '_go', '_grid', '_h1',
    '_i', '_key', '_l2_flow', '_label', '_mean', '_prog',
    '_r0c', '_r1', '_r2', '_r_m', '_section', '_sp',
    '_spec_cols', '_sr', '_stale', '_std', '_sv', '_t',
    '_vt_df', '_vt_file', '_vt_rep', '_vt_st', '_wt', '_wt_txt',
    'analyze_figure', 'anom', 'b_in', 'bench_mod', 'corr_df', 'cov_df',
    'cov_disp', 'current_df', 'd_in', 'disp_corr', 'e', 'evidence_mod',
    'factors', 'friendly_error', 'gaps', 'get_bundle', 'imp_df', 'insight_mod',
    'k0', 'md', 'np', 'pd', 'pstyle', 'render_tab_header',
    'schema', 'st', 'stability', 'use_demo', 'v', 'vtrack_mod',
    'zh',
)

_STORES = (
    '_a0', '_b_in', '_bm_batch', '_bm_c1', '_bm_c2', '_bm_c3',
    '_bm_cb', '_bm_init', '_bm_lines', '_bm_res', '_bm_seeds', '_bm_spec',
    '_color', '_cov_stats', '_curves', '_d_bm', '_def', '_dir',
    '_fc', '_fcols', '_fd', '_fig_bm', '_ft', '_g_m',
    '_go', '_grid', '_h1', '_i', '_key', '_l2_flow',
    '_label', '_mean', '_prog', '_r0c', '_r1', '_r2',
    '_r_m', '_sp', '_spec_cols', '_sr', '_stale', '_std',
    '_sv', '_t', '_vt_df', '_vt_file', '_vt_rep', '_vt_st',
    '_wt', '_wt_txt', 'anom', 'b_in', 'corr_df', 'cov_df',
    'cov_disp', 'd_in', 'disp_corr', 'e', 'factors', 'gaps',
    'imp_df', 'k0', 'md', 'stability',
)


def render(ns):
    (
        CTX, MODEL_DATA_STALE, _a0, _b_in, _bm_batch, _bm_c1,
        _bm_c2, _bm_c3, _bm_cb, _bm_init, _bm_lines, _bm_res,
        _bm_seeds, _bm_spec, _card, _color, _cov_stats, _curves,
        _d_bm, _def, _dir, _fc, _fcols, _fd,
        _fig_bm, _ft, _g_m, _go, _grid, _h1,
        _i, _key, _l2_flow, _label, _mean, _prog,
        _r0c, _r1, _r2, _r_m, _section, _sp,
        _spec_cols, _sr, _stale, _std, _sv, _t,
        _vt_df, _vt_file, _vt_rep, _vt_st, _wt, _wt_txt,
        analyze_figure, anom, b_in, bench_mod, corr_df, cov_df,
        cov_disp, current_df, d_in, disp_corr, e, evidence_mod,
        factors, friendly_error, gaps, get_bundle, imp_df, insight_mod,
        k0, md, np, pd, pstyle, render_tab_header,
        schema, st, stability, use_demo, v, vtrack_mod,
        zh,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab5", CTX, "数据洞察与实验反馈")
    st.caption("三源分级：【直接观测】实验/文献实测 ｜【模型推断】预测/SHAP/PDP ｜【优化建议】Pareto 与实验建议。"
               "model_prediction / optimization_candidate 不会参与真实事实统计，也不会自动进入训练集。")
    d_in = current_df()
    if d_in is None:
        st.warning("请先在「数据管理」页加载数据。")
    else:
        if use_demo:
            evidence_mod.demo_banner()

        with st.container(border=True, key=_card()):
            _section("【直接观测】数据覆盖")
            _cov_stats = insight_mod.coverage_stats(d_in, schema)
            st.caption(insight_mod.coverage_text(d_in, schema))
            # V1.6（P0-2）：direct 类证据徽标（界面态无 run registry，用轻量徽标展示关键数值）
            st.markdown(evidence_mod.badge_span(
                f"n={_cov_stats['n_fact']} ｜ 输入变量 {len(_cov_stats['coverage'])} 个"
                + (f" ｜ 重复测量试样 {_cov_stats['repeat_samples']} 个"
                   if _cov_stats.get("repeat_samples") else ""),
                source_class="direct", demo=use_demo), unsafe_allow_html=True)
            st.caption("计算方式：insights.coverage_stats（仅 experimental/literature/CFD 行参与事实统计）")
            cov_df = _cov_stats["coverage"]
            if len(cov_df):
                cov_disp = cov_df.copy()
                cov_disp["变量"] = cov_disp["变量"].map(zh)
                st.dataframe(cov_disp, width="stretch", hide_index=True)

        with st.container(border=True, key=_card()):
            _section("【直接观测】正向实验规律（相关趋势，非因果）")
            corr_df = insight_mod.correlation_report(d_in, schema)
            if len(corr_df):
                disp_corr = corr_df.copy()
                disp_corr["输入"] = disp_corr["输入"].map(zh)
                disp_corr["输出"] = disp_corr["输出"].map(zh)
                st.dataframe(disp_corr, width="stretch", hide_index=True)
                # V1.6（P0-2）：direct 类证据徽标（首位相关对真实数值）
                _r0c = corr_df.iloc[0]
                st.markdown(evidence_mod.badge_span(
                    f"n={int(_r0c['n'])} ｜ Pearson={float(_r0c['Pearson']):+.3f}"
                    f" ｜ Spearman={float(_r0c['Spearman']):+.3f}",
                    source_class="direct", demo=use_demo), unsafe_allow_html=True)
                st.caption("计算方式：insights.correlation_report；仅基于 experimental / literature / CFD 行计算；"
                           "未做显著性检验，不使用统计意义上的“显著”，不构成因果结论。")
                if st.button("生成科研解读（变量相关性）", key="ins_corr_an"):
                    md = analyze_figure(
                        "corr", target="变量相关性", n=int(len(d_in)),
                        pearson=float(corr_df.iloc[0]["Pearson"]),
                        spearman=float(corr_df.iloc[0]["Spearman"]),
                        trend_desc=f"数据显示 {zh(corr_df.iloc[0]['输入'])} 与 "
                                   f"{zh(corr_df.iloc[0]['输出'])} 之间存在相关趋势。",
                        demo=use_demo,
                        eid="fig.ins_corr_top", registry=None)  # 界面态无 run registry
                    st.markdown(md)
            else:
                st.caption("当前数据量不足以计算稳定的相关趋势。")

        b_in = get_bundle()
        with st.container(border=True, key=_card()):
            _section("【模型推断】模型规律与关键变量")
            if b_in is None:
                st.caption("尚未训练模型；请先在「模型训练」页训练。")
            else:
                factors, stability = insight_mod.model_key_factors(b_in)
                if factors:
                    k0 = list(factors.keys())[0]
                    imp_df = factors[k0].reset_index()
                    imp_df.columns = ["特征", "重要性"]
                    imp_df["特征"] = imp_df["特征"].map(zh)
                    st.markdown(f"当前模型（{k0}）特征重要性 Top {len(imp_df)}：")
                    st.dataframe(imp_df, width="stretch", hide_index=True)
                    # V1.6（P0-2）：model 类证据徽标（必须带 CV 方式限定）
                    st.markdown(evidence_mod.badge_span(
                        f"CV: {(b_in.get('chain_cv') or {}).get('method') or '—'} ｜ "
                        f"Top1 {imp_df.iloc[0]['特征']}（{float(imp_df.iloc[0]['重要性']):.3f}）",
                        source_class="model", demo=use_demo), unsafe_allow_html=True)
                    if stability:
                        st.markdown("**跨折稳定的重要变量**（模型中较稳定的重要变量）：")
                        st.caption("；".join(f"{zh(k)}（{v}）" for k, v in stability.items()))
                    else:
                        st.caption("（跨折特征重要性记录不足 3 折，稳定性统计暂缺）")
                    st.caption("计算方式：insights.model_key_factors；模型重要性仅表征统计关联"
                               "（“在当前模型中……”），不构成因果关系。")
                else:
                    st.caption("当前模型无可用特征重要性（例如 GP / RF 目标）。")

        with st.container(border=True, key=_card()):
            _section("【需进一步验证】值得复核的数据")
            if MODEL_DATA_STALE:
                st.caption("当前数据与模型训练数据不一致：模型残差项已跳过，重新训练后可查看。")
            anom = insight_mod.anomaly_review(d_in, None if MODEL_DATA_STALE else b_in)
            if len(anom):
                st.dataframe(anom, width="stretch", hide_index=True)
                _a0 = anom.iloc[0]
                st.markdown(evidence_mod.badge_span(
                    f"复核建议 {len(anom)} 条 ｜ 首条：{_a0['对象']}（{_a0['目标']}）",
                    source_class="direct", demo=use_demo), unsafe_allow_html=True)
                st.caption("计算方式：insights.anomaly_review；以上仅为复核建议；平台不会自动删除或修改任何数据。")
            else:
                st.caption("未检测到明显异常（或当前无模型 OOF 记录）。")

        with st.container(border=True, key=_card()):
            _section("【优化建议】建议补充实验区域")
            gaps = insight_mod.data_gap_suggestions(d_in, schema, b_in)
            if len(gaps):
                st.dataframe(gaps, width="stretch", hide_index=True)
                st.markdown(evidence_mod.badge_span(
                    f"建议补充区域 {len(gaps)} 处（稀疏/边界/空白参数区）",
                    source_class="direct", demo=use_demo), unsafe_allow_html=True)
                st.caption("计算方式：insights.data_gap_suggestions；仅为数据采集建议，"
                           "最终实验方案由研究者确定。")
            else:
                st.caption("当前数据覆盖较均匀，暂无明显空白区建议。")

        if "data_origin" in d_in.columns:
            st.caption(f"data_origin 分布：{d_in['data_origin'].value_counts().to_dict()} — "
                       "仅 experimental / literature / CFD 行参与事实统计；"
                       "model_prediction / optimization_candidate 永不自动进入训练集。")

        # ---------------- V1.7 · L2 推荐-验证闭环（核心价值验证第二层） ----------------
        st.markdown("---")
        with st.container(border=True, key=_card()):
            _section("L2 · 推荐-验证闭环（推荐即命中）")
            _l2_flow = [
                ("1 导出任务单", "⑦ 逆向设计寻优后点击「导出验证任务单」"),
                ("2 安排实验", "按任务单中的推荐工艺参数做喷涂实验"),
                ("3 回填实测值", "在任务单 Excel 的状态/缺陷/性能列填入实测值"),
                ("4 上传判定", "在下方上传，自动判定 |实测-预测| ≤ k·σ_cal 命中"),
            ]
            _fcols = st.columns(4)
            for _fc, (_ft, _fd) in zip(_fcols, _l2_flow):
                _fc.markdown(f'<div class="flow-card"><h4>{_ft}</h4><p>{_fd}</p></div>',
                             unsafe_allow_html=True)
            _vt_st = vtrack_mod.validation_status(
                (get_bundle() or {}).get("model_version") if get_bundle() else None,
                (CTX.get("dataset_hash") if isinstance(CTX, dict) else None))
            if _vt_st.get("done"):
                _h1 = _vt_st.get("last_hit_1sigma")
                _sp = _vt_st.get("last_spec_pass_rate")
                _stale = _vt_st.get("freshness") != "fresh"
                st.markdown(evidence_mod.badge_span(
                    ("历史判定（推荐基线已过期）" if _stale else "已判定")
                    + f" {_vt_st['n_rounds']} 轮 ｜ 最新 1σ 覆盖率 "
                    + (f"{_h1*100:.0f}%" if _h1 is not None else "待填写")
                    + (f" ｜ 工程达标率 {_sp*100:.0f}%" if _sp is not None else "")
                    + f" ｜ {_vt_st['last_judged_at']}",
                    source_class="direct", demo=use_demo), unsafe_allow_html=True)
            _vt_file = st.file_uploader("上传已填实测值的验证任务单（Excel）",
                                        type=["xlsx"], key="vt_upload")
            if _vt_file is not None and st.button("判定（双口径：区间覆盖 + 工程达标）", type="primary",
                                                   key="vt_judge", icon=":material/fact_check:"):
                try:
                    _vt_df = pd.read_excel(_vt_file, sheet_name=0)
                    with st.spinner("匹配候选预测并逐目标判定（冻结预测基线）…"):
                        _vt_rep = vtrack_mod.judge_validation(
                            _vt_df, demo=use_demo, spec=vtrack_mod.DEFAULT_SPEC,
                            bundle=get_bundle())
                    if _vt_rep.get("hit_rate_1sigma") is not None:
                        _r1, _r2 = _vt_rep["hit_rate_1sigma"], _vt_rep["hit_rate_2sigma"]
                        st.success(f"【口径一 · 区间覆盖】{_vt_rep['n_judged_pairs']} 个目标-样本对："
                                   f"1σ {_r1*100:.0f}% ｜ 2σ {_r2*100:.0f}%")
                        if _vt_rep.get("spec_pass_rate") is not None:
                            st.info(f"【口径二 · 工程达标】单目标达标率 "
                                    f"{_vt_rep['spec_pass_rate']*100:.0f}%"
                                    + (f" ｜ 联合达标 {_vt_rep['joint_pass_count']}/"
                                       f"{_vt_rep['joint_den']}"
                                       if _vt_rep.get("joint_den") else " ｜ 联合达标：未完成（缺测）"))
                        st.markdown(evidence_mod.badge_span(
                            f"1σ 覆盖 {_r1*100:.0f}% ｜ 2σ 覆盖 {_r2*100:.0f}%"
                            + (f" ｜ 达标 {_vt_rep['spec_pass_rate']*100:.0f}%"
                               if _vt_rep.get("spec_pass_rate") is not None else "")
                            + f" ｜ 判定对数 {_vt_rep['n_judged_pairs']}",
                            source_class="direct", demo=use_demo), unsafe_allow_html=True)
                        if _vt_rep.get("calibration_note"):
                            st.caption(_vt_rep['calibration_note'])
                        if _r1 < 0.6:
                            _wt = _vt_rep.get("worst_target")
                            _wt_txt = f"（偏差最大目标：{zh(_wt)}）" if _wt else ""
                            st.warning(f"1σ 覆盖率低于 60%{_wt_txt}：建议检查 L1 校准因子是否已应用、"
                                       "偏差最大目标在稀疏参数区域补充实验，并把逆向设计候选的悲观惩罚收紧。")
                    else:
                        st.info("本轮没有可判定记录：任务单中的实测值尚未填写（或 σ 不可用）。"
                                "填写后重新上传即可，不做任何编造判定。")
                    if _vt_rep.get("n_pending"):
                        st.warning(f"{_vt_rep['n_pending']} 条 REC 记录未匹配到候选存档"
                                   "（可能使用了被清理的旧任务单）。")
                    st.caption("判定基准：candidates 存档的校准后预测均值 ± σ_cal；"
                               "σ 不可用或实测缺失的记录如实标记待填写。"
                               "报告：outputs/validation/验证命中率报告.md；判定完成后核心价值总报告自动更新。")
                    if use_demo:
                        evidence_mod.demo_banner()
                except Exception as e:
                    st.error(friendly_error(e, None, schema))

        # ---------------- V1.7 · L3 闭环效率基准（核心价值验证第三层） ----------------
        with st.expander("L3 · 闭环效率基准对比（模型引导 vs 随机试错，核心价值主证据）",
                         expanded=False):
            st.caption("重放模拟竞赛：同一初始子集出发，模型引导策略（悲观惩罚 + 综合最优选点）与"
                       "随机基线每轮各补 5 个点，比较达到目标规格所需实验次数。"
                       "真实标签全部取自当前数据集（严禁以模型预测冒充真值）。")
            _d_bm = current_df()
            _b_in = get_bundle()
            if _d_bm is None or _b_in is None:
                st.info("需要已加载的数据与已训练的模型。")
            else:
                _spec_cols = st.columns(3)
                _bm_spec = {}
                for _i, (_t, _key, _dir) in enumerate([
                        ("porosity_pct", "max", "≤"), ("bond_strength_MPa", "min", "≥"),
                        ("coupled_damage_rate", "max", "≤")]):
                    _def = bench_mod.DEFAULT_SPEC[_t][_key]
                    _bm_spec[_t] = {_key: float(_spec_cols[_i].number_input(
                        f"{zh(_t)} {_dir}", min_value=0.0, max_value=1e4,
                        value=float(_def), step=0.1, key=f"bm_spec_{_t}"))}
                _bm_c1, _bm_c2, _bm_c3 = st.columns(3)
                _bm_init = int(_bm_c1.number_input("初始样本数", 10, 40, 15, key="bm_init"))
                _bm_batch = int(_bm_c2.number_input("每轮补点数", 3, 10, 5, key="bm_batch"))
                _bm_seeds = int(_bm_c3.selectbox("随机种子数", [3, 5, 10], index=1, key="bm_seeds"))
                st.caption(f"演示数据 280 行约需 {_bm_seeds} × 1–2 分钟；种子越多结论越稳。")
                if st.button("运行 L3 效率基准", key="bm_run", icon=":material/play_arrow:"):
                    _prog = st.status("L3 重放竞赛运行中…", expanded=True)
                    _bm_lines = []

                    def _bm_cb(name, frac=None):
                        _bm_lines.append(f"· {name}")
                        _prog.write("\n".join(_bm_lines[-10:]))

                    try:
                        with st.spinner(""):
                            _bm_res = bench_mod.run_benchmark(
                                _d_bm, schema, spec=_bm_spec, n_init=_bm_init,
                                n_batch=_bm_batch, n_seeds=_bm_seeds, progress_cb=_bm_cb,
                                bundle=_b_in)
                        if _bm_res.get("feasible"):
                            _sv = _bm_res["saved_experiments"]
                            _g_m, _r_m = _bm_res["guided_median_steps"], _bm_res["random_median_steps"]
                            if _sv is not None and _sv > 0:
                                st.success(f"达到目标规格：模型引导 {_g_m:.0f} 次 vs 随机 {_r_m:.0f} 次"
                                           f"（中位数，{_bm_seeds} 种子全部达成）——离线重放节省 {_sv:.0f} 次实验。")
                            else:
                                _sr = _bm_res.get("guided_success_ratio")
                                st.warning("未全部达成或未跑赢（不强行填节省次数，"
                                           "保留各种子状态与成功比例"
                                           + (f"：引导更快 {_bm_res.get('guided_success_count')}/"
                                              f"{_bm_res.get('n_both_completed')}（{_sr*100:.0f}%）"
                                              if _sr is not None else "") + "）。详见下方解释与排查建议。")
                            st.markdown(evidence_mod.badge_span(
                                f"引导中位 {_g_m} ｜ 随机中位 {_r_m}"
                                + (f" ｜ 节省 {_sv} 次" if _sv is not None else "")
                                + f" ｜ 达标点占比 {_bm_res['n_ok_ratio']*100:.0f}%",
                                source_class="model", demo=use_demo), unsafe_allow_html=True)
                            # 网页版对比曲线（plotly 统一模板）
                            import plotly.graph_objects as _go
                            _fig_bm = _go.Figure()
                            for _curves, _color, _label in (
                                    (_bm_res["random_curves"], pstyle.GRAY_MUTED, "随机基线"),
                                    (_bm_res["guided_curves"], pstyle.BLUE_SIGNAL, "模型引导")):
                                _grid, _mean, _std = bench_mod._curve_stats(_curves)
                                _fig_bm.add_trace(_go.Scatter(
                                    x=_grid, y=_mean, mode="lines", name=_label,
                                    line=dict(color=_color, width=2.5)))
                                _fig_bm.add_trace(_go.Scatter(
                                    x=np.concatenate([_grid, _grid[::-1]]),
                                    y=np.concatenate([np.clip(_mean - _std, 0, None), (_mean + _std)[::-1]]),
                                    fill="toself", fillcolor=_color, opacity=0.12,
                                    line=dict(width=0), name=f"{_label} ±1σ", showlegend=False))
                            pstyle.nature_layout(_fig_bm, title="离线策略评估（累计实验次数 vs 归一化超体积）",
                                                 height=380)
                            _fig_bm.update_xaxes(title_text="累计实验次数")
                            _fig_bm.update_yaxes(title_text="归一化超体积（MC 估计）")
                            st.plotly_chart(_fig_bm, width="stretch", key="bm_curve_fig")
                            st.info(_bm_res["explanation"])
                            st.caption("计算方式：benchmark.run_benchmark；论文级曲线已存 "
                                       "outputs/benchmark/闭环效率对比.png；报告：效率对比报告.md。"
                                       "真实标签全部来自数据集重放，非模型预测。")
                        else:
                            st.warning(_bm_res["explanation"])
                        if use_demo:
                            evidence_mod.demo_banner()
                    except Exception as e:
                        _prog.update(label="L3 运行失败", state="error")
                        st.error(friendly_error(e, _d_bm, schema))
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
