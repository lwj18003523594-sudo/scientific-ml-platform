# -*- coding: utf-8 -*-
"""喷涂模板 · ⑤ 模型解析（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab4: spray_pages.run_page("⑤ 模型解析", explain.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'CTX', 'MELTING_CLASS_ZH', 'MODEL_DATA_STALE', 'MODE_ID', 'ROOT', 'STAGE_FULL_LABELS',
    '_a_', '_an_c1', '_an_c2', '_an_c3', '_c', '_c1',
    '_c2', '_cancel_ev', '_card', '_cat15', '_cc_md', '_cdf',
    '_clean', '_cls', '_cls_levels', '_cnt', '_cont15', '_d_lopo',
    '_d_pg', '_d_ph', '_dd', '_df_an', '_ev', '_f_cc',
    '_fails', '_fi', '_fn', '_holder', '_holder_prev', '_imp',
    '_imp_df', '_imp_values', '_iss', '_kind', '_kind_lbl', '_line',
    '_log', '_lopo_err', '_lopo_prev', '_lopo_th', '_lopo_worker', '_m15_models',
    '_melt_col', '_mono', '_mt', '_mx', '_n_', '_n_an',
    '_obs', '_oof_all', '_out_pg', '_p_df', '_pairs', '_pairs_d',
    '_pairs_p', '_pg', '_ph_res', '_ph_st', '_pipe', '_pt',
    '_q', '_ratio', '_rep', '_res', '_rows', '_rule_rows',
    '_s', '_section', '_sm', '_t', '_t0', '_t1',
    '_t2', '_t_new', '_tag', '_tcol', '_threading', '_tr',
    '_tt', '_ttl', '_vcol', '_vl', '_vv', 'a',
    'a_lab', 'booster', 'bundle', 'c', 'calib_mod', 'classes',
    'cm', 'cnt', 'current_df', 'cvm', 'd_an', 'datetime',
    'dist_df', 'e', 'evidence_mod', 'f', 'fig', 'fig_c',
    'fig_cm', 'fig_dist', 'fig_i', 'fig_p', 'fig_r', 'fig_tv',
    'friendly_error', 'get_bundle', 'get_physics_guard', 'i', 'imp', 'kind_txt',
    'kinds', 'load_table', 'lopo_mod', 'm15', 'met', 'model_dict',
    'n15', 'names', 'np', 'o', 'oof15', 'p_lab',
    'pd', 'pg_mod', 'phys_mod', 'pipe', 'pstyle', 'px',
    'render_tab_header', 'rows15', 'rows_ph', 's', 'schema', 'st',
    'stage_disp', 'stage_key', 't', 'target', 'target_disp', 'target_map',
    'topn_disp', 'use_demo', 'v', 'x', 'zh', 'zh_short',
)

_STORES = (
    '_a_', '_an_c1', '_an_c2', '_an_c3', '_c', '_c1',
    '_c2', '_cancel_ev', '_cat15', '_cc_md', '_cdf', '_clean',
    '_cls', '_cls_levels', '_cnt', '_cont15', '_d_lopo', '_d_pg',
    '_d_ph', '_dd', '_df_an', '_ev', '_f_cc', '_fails',
    '_fi', '_fn', '_holder', '_holder_prev', '_imp', '_imp_df',
    '_imp_values', '_iss', '_kind', '_kind_lbl', '_line', '_log',
    '_lopo_err', '_lopo_prev', '_lopo_th', '_lopo_worker', '_m15_models', '_melt_col',
    '_mono', '_mt', '_mx', '_n_', '_n_an', '_obs',
    '_oof_all', '_out_pg', '_p_df', '_pairs', '_pairs_d', '_pairs_p',
    '_pg', '_ph_res', '_ph_st', '_pipe', '_pt', '_q',
    '_ratio', '_rep', '_res', '_rows', '_rule_rows', '_s',
    '_sm', '_t', '_t0', '_t1', '_t2', '_t_new',
    '_tag', '_tcol', '_threading', '_tr', '_tt', '_ttl',
    '_vcol', '_vl', '_vv', 'a', 'a_lab', 'booster',
    'bundle', 'classes', 'cm', 'cnt', 'cvm', 'd_an',
    'dist_df', 'e', 'fig', 'fig_c', 'fig_cm', 'fig_dist',
    'fig_i', 'fig_p', 'fig_r', 'fig_tv', 'imp', 'kind_txt',
    'kinds', 'm15', 'met', 'model_dict', 'n15', 'names',
    'o', 'oof15', 'p_lab', 'pipe', 'rows15', 'rows_ph',
    'stage_disp', 'stage_key', 't', 'target', 'target_disp', 'target_map',
    'topn_disp', 'v',
)


def render(ns):
    (
        CTX, MELTING_CLASS_ZH, MODEL_DATA_STALE, MODE_ID, ROOT, STAGE_FULL_LABELS,
        _a_, _an_c1, _an_c2, _an_c3, _c, _c1,
        _c2, _cancel_ev, _card, _cat15, _cc_md, _cdf,
        _clean, _cls, _cls_levels, _cnt, _cont15, _d_lopo,
        _d_pg, _d_ph, _dd, _df_an, _ev, _f_cc,
        _fails, _fi, _fn, _holder, _holder_prev, _imp,
        _imp_df, _imp_values, _iss, _kind, _kind_lbl, _line,
        _log, _lopo_err, _lopo_prev, _lopo_th, _lopo_worker, _m15_models,
        _melt_col, _mono, _mt, _mx, _n_, _n_an,
        _obs, _oof_all, _out_pg, _p_df, _pairs, _pairs_d,
        _pairs_p, _pg, _ph_res, _ph_st, _pipe, _pt,
        _q, _ratio, _rep, _res, _rows, _rule_rows,
        _s, _section, _sm, _t, _t0, _t1,
        _t2, _t_new, _tag, _tcol, _threading, _tr,
        _tt, _ttl, _vcol, _vl, _vv, a,
        a_lab, booster, bundle, c, calib_mod, classes,
        cm, cnt, current_df, cvm, d_an, datetime,
        dist_df, e, evidence_mod, f, fig, fig_c,
        fig_cm, fig_dist, fig_i, fig_p, fig_r, fig_tv,
        friendly_error, get_bundle, get_physics_guard, i, imp, kind_txt,
        kinds, load_table, lopo_mod, m15, met, model_dict,
        n15, names, np, o, oof15, p_lab,
        pd, pg_mod, phys_mod, pipe, pstyle, px,
        render_tab_header, rows15, rows_ph, s, schema, st,
        stage_disp, stage_key, t, target, target_disp, target_map,
        topn_disp, use_demo, v, x, zh, zh_short,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab4", CTX, "模型解析与关键因素分析")
    if get_bundle() is None:
        st.warning("请先训练模型。")
    else:
        bundle = get_bundle()
        if use_demo:
            pass  # 演示数据标记已常驻顶部状态行，页内不再重复

        _an_c1, _an_c2, _an_c3 = st.columns(3)
        stage_disp = _an_c1.selectbox("模型层级", list(STAGE_FULL_LABELS.values()))
        stage_key = {v: k for k, v in STAGE_FULL_LABELS.items()}[stage_disp]

        if stage_key == "stage3":
            st.info("当前模型暂不支持该解释方式。")
        else:
            model_dict = bundle[f"{stage_key}_models"]
            if not model_dict:
                st.info("当前模型暂不支持该解释方式。")
            else:
                target_map = {zh(t): t for t in model_dict.keys()}
                target_disp = _an_c2.selectbox("预测目标", list(target_map.keys()))
                target = target_map[target_disp]

                pipe = model_dict[target]
                booster = pipe.named_steps["model"]
                names = bundle[f"{stage_key}_features"]
                # V1.3.2：网页预览默认 Top 15 并限制图形宽度、减少右侧空白；
                # 论文导出图尺寸由 paper_output / paper_style 单独控制，不受网页预览影响。
                topn_disp = _an_c3.selectbox("网页预览特征数量（Top N）", [15, 10, 20, 30],
                                             index=0, key="an_topn")
                # 线性等学习器没有 feature_importances_（V1.10 新增 C3 后这里会让整页报错）
                _imp_values = getattr(booster, "feature_importances_", None)
                if _imp_values is None and hasattr(booster, "coef_"):
                    _imp_values = np.abs(np.asarray(booster.coef_, dtype=float).ravel())
                if _imp_values is None or len(_imp_values) != len(names):
                    st.info("当前学习器不提供特征重要性，可在「⑧ 结果输出 → C｜模型可解释性」查看 SHAP / PDP。")
                    imp = pd.DataFrame({"影响因素": [], "特征重要性": []})
                else:
                    imp = pd.DataFrame({
                        "影响因素": [zh(f) for f in names],
                        "特征重要性": _imp_values,
                    }).sort_values("特征重要性", ascending=False).head(topn_disp)

                _section(f"{(bundle.get('learner_config') or {}).get('descriptions', {}).get('stage1', 'XGBoost（梯度提升树）')} 特征重要性")
                # V1.6（P0-4/P1-4）：统一图入口 + 统计注脚 + Demo 水印 + 下载三件套
                fig = pstyle.importance_chart(
                    imp, title=f"{zh_short(target)}关键影响因素排序 Top {len(imp)}")
                # V1.8（方案 §2 诊断③）：n 取「该模型训练时的样本量」（fold_info 真实记录），
                # 当前数据未加载时如实标「未知」，严禁填 0 冒充有效统计。
                _df_an = current_df()
                _n_an = None
                try:
                    _fi = (get_bundle().get("chain_cv") or {}).get("fold_info") or []
                    if _fi:
                        _n_an = int(max(f.get("n_train", 0) for f in _fi))
                except Exception:
                    _n_an = None
                if _n_an is None and _df_an is not None:
                    _n_an = int(len(_df_an))
                pstyle.add_stat_note(fig, pstyle.stat_note(
                    n=_n_an,
                    cv_method=(get_bundle().get("chain_cv") or {}).get("method")))
                if _n_an is None:
                    st.caption("注脚样本量：未知（当前未加载数据，且模型未记录训练样本量）。")
                if use_demo:
                    pstyle.add_demo_watermark(fig)
                if len(imp):
                    st.plotly_chart(fig, width="stretch", key="an_imp_fig")
                    pstyle.fig_download_row(fig, imp, f"Fig_Importance_{target}", key="an_imp_dl")

        # ---------------- V1.4：颗粒熔融与沉积状态分析（Stage 1.5） ----------------
        st.markdown("---")
        _section("颗粒熔融与沉积状态分析")
        if not (bundle.get("stage15_enabled") and bundle.get("stage15_models")):
            st.info("当前数据缺少颗粒熔融状态标签，Stage 1.5 未启用。")
        else:
            st.success("Stage 1.5：已启用（数据本身具有熔融状态标签）")
            kinds = bundle.get("stage15_kind") or {}
            m15 = ((bundle.get("chain_cv") or {}).get("metrics") or {}).get("stage15") or {}
            _oof_all = (bundle.get("chain_cv") or {}).get("oof_predictions") or {}
            oof15 = _oof_all.get("stage15") if _oof_all.get("stage15") is not None else {}
            rows15 = []
            for t, met in m15.items():
                kind_txt = "回归" if kinds.get(t) == "regression" else "分类"
                n15 = int(oof15[t].dropna().shape[0]) if t in oof15 else "-"
                if "R2" in met:
                    rows15.append({"熔融目标": zh(t),
                                   "模型类型": (bundle.get("learner_config") or {})
                                   .get("descriptions", {}).get("stage15", "XGBoost（梯度提升树）") + " 回归",
                                   "CV 样本量": n15,
                                   "决定系数 R²": round(float(met["R2"]), 4),
                                   "均方根误差 RMSE": round(float(met["RMSE"]), 4),
                                   "平均绝对误差 MAE": round(float(met["MAE"]), 4)})
                else:
                    rows15.append({"熔融目标": zh(t),
                                   "模型类型": (bundle.get("learner_config") or {})
                                   .get("descriptions", {}).get("stage15_clf", "XGBoost（梯度提升树分类）") + " 分类",
                                   "CV 样本量": n15,
                                   "Accuracy": round(float(met["Accuracy"]), 4),
                                   "平衡准确率": round(float(met["Balanced_Accuracy"]), 4),
                                   "F1 (macro)": round(float(met["F1_macro"]), 4)})
            st.dataframe(pd.DataFrame(rows15), width="stretch", hide_index=True)
            cvm = (bundle.get("chain_cv") or {}).get("method") or "-"
            st.caption(f"CV 方式：{cvm}；评价仅使用折外（OOF）预测，与主链同一防泄漏原则。")

            d_an = current_df()
            if d_an is not None:
                # 核心图 1：颗粒温度—速度状态图（按真实类别着色；无类别则纯散点）
                _tcol = next((c for c in d_an.columns if "particle_temperature" in str(c).lower()), None)
                _vcol = next((c for c in d_an.columns if "particle_velocity" in str(c).lower()), None)
                _cls = next((c for c in ["melting_state_class", "splat_state_class"]
                             if c in d_an.columns and d_an[c].notna().sum() > 0), None)
                if _tcol and _vcol:
                    _tt = pd.to_numeric(d_an[_tcol], errors="coerce")
                    _vv = pd.to_numeric(d_an[_vcol], errors="coerce")
                    _dd = d_an.loc[_tt.notna() & _vv.notna()].copy()
                    _dd["_T"], _dd["_V"] = _tt[_dd.index], _vv[_dd.index]
                    if _cls:
                        _dd["_cls"] = _dd[_cls].astype(str).map(
                            lambda x: MELTING_CLASS_ZH.get(x, x))
                        _cls_levels = list(pd.unique(_dd["_cls"]))
                        fig_tv = px.scatter(_dd, x="_V", y="_T", color="_cls",
                                            labels={"_V": zh(_vcol), "_T": zh(_tcol), "_cls": "熔融状态"},
                                            title="颗粒温度—速度状态图（按熔融状态类别着色，类别来自数据标签）",
                                            color_discrete_map=pstyle.discrete_map(_cls_levels),
                                            hover_data=[c for c in ["melting_index", "melting_fraction_pct"]
                                                        if c in _dd.columns])
                    else:
                        fig_tv = px.scatter(_dd, x="_V", y="_T",
                                            labels={"_V": zh(_vcol), "_T": zh(_tcol)},
                                            title="颗粒温度—速度状态图（无熔融类别标签，仅散点，不划分熔融区）")
                    pstyle.nature_layout(fig_tv, height=pstyle.HERO_HEIGHT)
                    if use_demo:
                        pstyle.add_demo_watermark(fig_tv)
                    st.plotly_chart(fig_tv, width="stretch", key="h_tv_map")
                else:
                    st.caption("当前数据不足，无法生成该图。（颗粒温度—速度状态图需要粒子温度/速度列）")

                # 核心图 2：熔融状态分布（仅有真实类别标签时）
                if _cls:
                    cnt = d_an[_cls].dropna().astype(str).value_counts()
                    dist_df = pd.DataFrame({
                        "熔融状态": [MELTING_CLASS_ZH.get(c, c) for c in cnt.index],
                        "样本数": cnt.values,
                    })
                    dist_df["百分比（%）"] = (dist_df["样本数"] / dist_df["样本数"].sum() * 100).round(1)
                    fig_dist = px.bar(dist_df, x="熔融状态", y="样本数", color="熔融状态",
                                      title="颗粒熔融状态分布（类别来自数据/文献标签）",
                                      text=dist_df["百分比（%）"].astype(str) + "%",
                                      color_discrete_map=pstyle.discrete_map(list(dist_df["熔融状态"])))
                    pstyle.nature_layout(fig_dist, height=pstyle.SUB_HEIGHT, legend=None)
                    if use_demo:
                        pstyle.add_demo_watermark(fig_dist)
                    st.plotly_chart(fig_dist, width="stretch", key="h_dist")
                else:
                    st.caption("当前数据不足，无法生成该图。（熔融状态分布需要类别标签列）")

                # 核心图 3：熔融模型评价（连续→Parity OOF；分类→混淆矩阵 OOF）——次级证据区
                with st.expander("次级证据：熔融模型评价（Parity / 混淆矩阵，OOF）", expanded=False):
                    if MODEL_DATA_STALE:
                        st.caption("当前数据与模型训练数据不一致，折外预测无法逐行对照；重新训练后可查看。")
                    _cont15 = [t for t, k in kinds.items() if k == "regression" and t in oof15
                               and not MODEL_DATA_STALE]
                    for t in _cont15:
                        o = oof15[t].dropna()
                        a = pd.to_numeric(d_an.loc[o.index, t], errors="coerce") if t in d_an.columns else None
                        if a is None or a.notna().sum() < 2:
                            st.caption(f"当前数据不足，无法生成 {zh(t)} 的 Parity 图。")
                            continue
                        met = m15.get(t) or {}
                        _p_df = pd.DataFrame({"实验值": a.values, "OOF 预测值": o.values}).dropna()
                        fig_p = pstyle.parity_chart(_p_df, x="实验值", y="OOF 预测值",
                                                    x_label="实验值", y_label="OOF 预测值",
                                                    title=f"{zh(t)}：实验值 vs OOF 预测值")
                        pstyle.add_stat_note(fig_p, pstyle.stat_note(
                            n=int(len(_p_df)), r2=met.get("R2"), rmse=met.get("RMSE"),
                            mae=met.get("MAE"), cv_method=cvm))
                        if use_demo:
                            pstyle.add_demo_watermark(fig_p)
                        st.plotly_chart(fig_p, width="stretch", key=f"h_parity_{t}")
                    _cat15 = [t for t, k in kinds.items() if k == "classification" and t in oof15
                              and not MODEL_DATA_STALE]
                    for t in _cat15:
                        o = oof15[t].dropna()
                        if t not in d_an.columns:
                            continue
                        a_lab = d_an.loc[o.index, t].astype(str)
                        p_lab = o.astype(str)
                        classes = sorted(set(a_lab.unique()) | set(p_lab.unique()))
                        cm = pd.crosstab(a_lab, p_lab).reindex(index=classes, columns=classes, fill_value=0)
                        fig_cm = px.imshow(cm.values, x=classes, y=classes, text_auto=True,
                                           labels={"x": "OOF 预测类别", "y": "真实类别"},
                                           title=f"{zh(t)}：混淆矩阵（OOF，非训练集拟合值）",
                                           color_continuous_scale="Blues")
                        pstyle.nature_layout(fig_cm, height=pstyle.SUB_HEIGHT)
                        if use_demo:
                            pstyle.add_demo_watermark(fig_cm)
                        st.plotly_chart(fig_cm, width="stretch", key=f"h_cm_{t}")

                # 核心图 4/5：熔融 → 缺陷 / 性能（关联趋势，非因果）——次级证据区
                _melt_col = "melting_index" if "melting_index" in d_an.columns else \
                    ("melting_fraction_pct" if "melting_fraction_pct" in d_an.columns else None)
                if _melt_col:
                    _pairs_d = [c for c in ["porosity_pct", "lamellar_gap_pct",
                                            "unmelted_particle_pct", "defect_connectivity_index"]
                                if c in d_an.columns]
                    _pairs_p = [c for c in ["bond_strength_MPa", "hardness_HV",
                                            "wear_rate_mg_m", "coupled_damage_rate"]
                                if c in d_an.columns]
                    for _tag, _pairs, _ttl in [
                            ("def", _pairs_d, "熔融指数 → 缺陷指标（关联趋势，非因果）"),
                            ("perf", _pairs_p, "熔融指数 → 涂层性能（关联趋势，非因果）")]:
                        if not _pairs:
                            st.caption(f"当前数据不足，无法生成该图。（{_ttl}：缺少对应列）")
                            continue
                        _mx = pd.to_numeric(d_an[_melt_col], errors="coerce")
                        _rows = {"_mx": _mx}
                        for _c in _pairs:
                            _rows[zh(_c)] = pd.to_numeric(d_an[_c], errors="coerce")
                        _cdf = pd.DataFrame(_rows).dropna()
                        if _cdf.empty:
                            st.caption(f"当前数据不足，无法生成该图。（{_ttl}）")
                            continue
                        with st.expander(f"次级证据：{_ttl}", expanded=False):
                            fig_c = px.scatter(_cdf, x="_mx", y=list(_cdf.columns[1:]),
                                               labels={"_mx": zh(_melt_col), "value": "指标值", "variable": "指标"},
                                               title=_ttl)
                            pstyle.nature_layout(fig_c, height=pstyle.SUB_HEIGHT)
                            if use_demo:
                                pstyle.add_demo_watermark(fig_c)
                            st.plotly_chart(fig_c, width="stretch", key=f"h_corr_{_tag}")
                else:
                    st.caption("当前数据不足，无法生成该图。（缺少 melting_index / melting_fraction_pct）")

                # V1.4 spec 18：多材料归一化热状态 temperature_ratio（仅热状态指标，非熔融分数）
                if "melting_temperature_C" in d_an.columns and _tcol:
                    _mt = pd.to_numeric(d_an["melting_temperature_C"], errors="coerce")
                    _pt = pd.to_numeric(d_an[_tcol], errors="coerce")
                    _ratio = (_pt + 273.15) / (_mt + 273.15)
                    if _ratio.notna().sum() >= 3:
                        fig_r = px.histogram(x=_ratio.dropna(), nbins=30,
                                             labels={"x": "粒子温度 / 材料熔点温度比",
                                                     "y": "样本数"},
                                             title="粒子温度 / 材料熔点温度比（归一化热状态指标，非熔融分数）")
                        pstyle.nature_layout(fig_r, height=pstyle.SUB_HEIGHT, legend=None)
                        if use_demo:
                            pstyle.add_demo_watermark(fig_r)
                        st.plotly_chart(fig_r, width="stretch", key="h_ratio")
                        st.caption("temperature_ratio = T_particle(K) / T_melting(K)，"
                                   "仅作为热状态归一化指标，不得解释为熔融分数。")

                # Stage 1.5 特征重要性（按实际学习器）
                _m15_models = bundle.get("stage15_models") or {}
                _t0 = next((t for t, k in kinds.items() if k == "regression"
                            and hasattr(_m15_models.get(t), "named_steps")
                            and hasattr(_m15_models[t].named_steps.get("model"),
                                        "feature_importances_")), None)
                if _t0:
                    _pipe = _m15_models[_t0]
                    _imp = pd.Series(_pipe.named_steps["model"].feature_importances_,
                                     index=bundle.get("stage15_features") or []).sort_values(ascending=False).head(15)
                    _imp_df = pd.DataFrame({"影响因素": [zh(f) for f in _imp.index],
                                            "特征重要性": _imp.values})
                    fig_i = pstyle.importance_chart(
                        _imp_df, title=f"影响{zh(_t0)}的因素（Stage 1.5 "
                                       f"{(bundle.get('learner_config') or {}).get('descriptions', {}).get('stage1_clf', 'XGBoost（梯度提升树分类）')}"
                                       f" 重要性 Top {len(_imp)}）")
                    if use_demo:
                        pstyle.add_demo_watermark(fig_i)
                    st.plotly_chart(fig_i, width="stretch", key="h_imp")

        # ---------------- V1.7 · L4 物理一致性检验（核心价值验证第四层） ----------------
        st.markdown("---")
        with st.container(border=True, key=_card()):
            _section("L4 · 物理合理性诊断（模型规律是否符合喷涂物理）")
            st.caption("对每条物理期望（config/physics_expectations.yaml，可自定义）做两类证据交叉诊断："
                       "① 事实行 Spearman 相关符号（直接观测）；② 对应层级模型 PDP 部分依赖曲线的"
                       " Theil-Sen 稳健斜率符号（模型推断）。四级判定：支持 / 证据不足 / 局部相反 / 超出适用域。"
                       "两类证据同源（同一数据、同一模型），不构成独立机理验证；"
                       "期望方向本身是待检验假设，非预写结论。")
            _ph_st = phys_mod.physics_status(
                (bundle or {}).get("model_version") if bundle else None,
                (CTX.get("dataset_hash") if isinstance(CTX, dict) else None))
            if _ph_st.get("done") and _ph_st.get("freshness") == "fresh":
                _s = _ph_st["summary"]
                st.markdown(evidence_mod.badge_span(
                    f"支持 {_s['SUPPORT']} ｜ 证据不足 {_s['INSUFFICIENT']}"
                    f" ｜ 局部相反 {_s['OPPOSITE']} ｜ {_ph_st['generated_at']}",
                    source_class="model", demo=use_demo), unsafe_allow_html=True)
            elif _ph_st.get("done"):
                st.markdown(evidence_mod.badge_span(
                    f"历史诊断结果 ｜ {_ph_st.get('freshness_note', '')}",
                    source_class="model", demo=use_demo), unsafe_allow_html=True)
            if st.button("运行 L4 物理合理性诊断", key="phys_run", icon=":material/play_arrow:"):
                _d_ph = current_df()
                if _d_ph is None:
                    st.info("请先在「② 数据管理」加载数据。")
                else:
                    try:
                        with st.spinner("逐条计算 Spearman 与 PDP 稳健斜率…"):
                            _ph_res = phys_mod.run_physics_check(_d_ph, bundle, schema)
                        rows_ph = []
                        for v in _ph_res["verdicts"]:
                            rows_ph.append({
                                "#": v["idx"] + 1,
                                "物理期望": f"{zh(v['x'])} → {zh(v['y'])}（期望{v['dir']}）",
                                "Spearman ρ": (f"{v['spearman']:+.2f}" if v["spearman"] is not None else "不可用"),
                                "n": v["n_pairs"] or "—",
                                "PDP 斜率": (f"{v['pdp_slope']:+.3g}" if v["pdp_slope"] is not None else "不可用"),
                                "判定": phys_mod.VERDICT_ZH.get(v["verdict"], v["verdict"]),
                                "适用范围": v.get("scope", "—"),
                            })
                        st.dataframe(pd.DataFrame(rows_ph), width="stretch", hide_index=True)
                        _s = _ph_res["summary"]
                        st.markdown(evidence_mod.badge_span(
                            f"n={_s['n_checkable']} 可检验 ｜ 支持 {_s['SUPPORT']}"
                            f" ｜ 证据不足 {_s['INSUFFICIENT']}"
                            + f" ｜ 局部相反 {_s['OPPOSITE']}"
                            + (f" ｜ 双证据支持率 {_s['support_ratio']*100:.0f}%"
                               if _s.get("support_ratio") is not None else ""),
                            source_class="model", demo=use_demo), unsafe_allow_html=True)
                        st.caption("计算方式：physics_check.run_physics_check；数据证据仅统计"
                                   " experimental / literature / CFD 事实行；模型证据对 GPR / RF / XGBoost "
                                   "统一采用 PDP（GPR 无 TreeSHAP 的严谨替代）。"
                                   "完整报告：outputs/physics/物理合理性诊断报告.md（含局部相反项原因与补实验建议）。"
                                   "两类证据同源，本检验为合理性诊断，不构成独立机理验证。")
                        _fails = [v for v in _ph_res["verdicts"] if v["verdict"] == "OPPOSITE"]
                        if _fails:
                            with st.expander(f"局部相反条目原因分析与补实验建议（{len(_fails)} 条）",
                                             expanded=True):
                                for v in _fails:
                                    st.markdown(f"**{zh(v['x'])} → {zh(v['y'])}**")
                                    for _n_ in v["notes"]:
                                        st.caption(f"可能原因：{_n_}")
                                    for _a_ in v["advice"]:
                                        st.caption(f"补实验建议：{_a_}")
                        if use_demo:
                            evidence_mod.demo_banner()
                    except Exception as e:
                        st.error(friendly_error(e, current_df(), schema))

        # ---------------- V1.9 · 物理边界约束（平台核心逻辑控制器） ----------------
        st.markdown("---")
        with st.container(border=True, key=_card()):
            _section("物理边界约束审查")
            st.caption("规则来源：config/physics_constraints.yaml（逐行约束）+ "
                       "config/physics_expectations.yaml（单调规律）。三值判定：满足 / 违反 / 不可检验"
                       "（缺列或缺值不计为通过）。预测页、逆向设计与本页共用同一套规则与规则版本号。")
            try:
                _pg = get_physics_guard(bundle)
                st.markdown(evidence_mod.badge_span(
                    f"规则版本 {_pg.version} ｜ 逐行约束 {len(_pg.constraints)} 条 ｜ "
                    f"单调规律 {len(_pg.monotonic)} 条", source_class="model", demo=use_demo),
                    unsafe_allow_html=True)
                for _iss in _pg.config_issues:
                    (st.error if _iss.startswith("[ERROR]") else st.warning)("规则配置：" + _iss)
                with st.expander("规则清单（物理依据与证据等级）", expanded=False):
                    _rule_rows = [{"编号": c.id, "名称": c.name, "强度": "硬" if c.severity == "hard" else "软",
                                   "层级": c.layer, "约束": c.describe(),
                                   "预测越界处置": {"project": "小幅投影/大幅拦截", "reject": "拦截",
                                                "flag": "标记"}[c.on_prediction],
                                   "依据": c.basis} for c in _pg.constraints]
                    st.dataframe(pd.DataFrame(_rule_rows), width="stretch", hide_index=True)
                    if _pg.untestable_by_schema:
                        st.caption("当前模式 Schema 中不存在其变量（数据未提供时判为不可检验）："
                                   + "；".join(f"{i}（{'、'.join(v)}）" for i, v in _pg.untestable_by_schema))
                _c1, _c2 = st.columns(2)
                if _c1.button("当前数据物理筛查", key="pg_screen", icon=":material/rule:"):
                    _d_pg = current_df()
                    if _d_pg is None:
                        st.info("请先加载数据。")
                    else:
                        _clean, _q, _rep = _pg.screen(_d_pg)
                        _cnt = _rep.counts()
                        st.markdown(f"检查 {_cnt['n_checks']} 项（{_cnt['n_rows']} 行 × 适用约束）；"
                                    f"违反 {_cnt['n_violations']} 项，其中硬约束 {_cnt['n_hard_violations']} 项；"
                                    f"**{len(_q)} 行触发硬约束，训练时将被隔离复核**（隔离 ≠ 删除）。")
                        _vl = _rep.violations_long()
                        if len(_vl):
                            st.dataframe(_vl, width="stretch", hide_index=True)
                        else:
                            st.success("当前数据未发现违反物理约束的记录。")
                if _c2.button("模型规律层审计（链式敏感性）", key="pg_mono", icon=":material/monitoring:"):
                    _d_pg = current_df()
                    if _d_pg is None or not bundle:
                        st.info("请先加载数据并训练模型。")
                    else:
                        with st.spinner("对三级链逐条做有限差分敏感性检验…"):
                            _pg.fit_scales(_d_pg, bundle)
                            _mono = _pg.audit_monotonic(bundle, _d_pg, schema)
                        st.dataframe(_mono.drop(columns=["物理依据"]), width="stretch", hide_index=True)
                        st.caption("判定：符合（反向率 ≤ 允许上限）/ 违反 / 不敏感（模型对该输入无响应，"
                                   "证据不足）/ 不可检验。与上方 L4 的区别：L4 看平均斜率符号，"
                                   "本审计看逐点方向一致率，可发现局部反向。")
                with st.expander("交叉反证：文献数据验证 / 实际数据输出验证 / 仿真建模结果预测试",
                                 expanded=False):
                    st.caption("上传与当前模式字段一致的表格（需含模型输入列，以及至少一个可对照的输出列；"
                               "可选 <目标>_std 列表示观测不确定度）。判定为物理 × 观测 × 模型三方互检；"
                               "三方一致只表示相容，不构成机理的独立证明。")
                    _kind_lbl = st.radio("场景", ["文献数据验证", "实际数据输出验证", "仿真建模结果预测试"],
                                         horizontal=True, key="pg_cc_kind")
                    _kind = {"文献数据验证": "literature", "实际数据输出验证": "experiment",
                             "仿真建模结果预测试": "simulation"}[_kind_lbl]
                    _f_cc = st.file_uploader("上传对照数据（CSV / XLSX）", type=["csv", "xlsx", "xls"],
                                             key="pg_cc_file")
                    if _f_cc is not None and st.button("执行交叉反证", key="pg_cc_run",
                                                       icon=":material/play_arrow:"):
                        if not bundle:
                            st.info("请先训练模型。")
                        else:
                            from src.physics_guard.crosscheck import to_markdown as _cc_md
                            _obs = load_table(_f_cc)
                            _res = pg_mod.crosscheck(_kind, _obs, bundle, _pg, schema,
                                                     calib_factors=calib_mod.load_factors() or {})
                            _sm = _res["summary"]
                            (st.success if _sm["release_decision"].startswith("可发布") else st.warning)(
                                "发布判定：" + _sm["release_decision"])
                            st.markdown(f"可检验对 {_sm['n_testable']} / {_sm['n_pairs']}；一致率 "
                                        + ("—" if _sm["consistency_rate"] is None
                                           else f"{_sm['consistency_rate'] * 100:.0f}%"))
                            st.dataframe(_res["pairs"], width="stretch", hide_index=True)
                            if len(_res["directions"]):
                                _section("单调规律方向三角检验（物理 × 观测 × 模型）")
                                st.dataframe(_res["directions"], width="stretch", hide_index=True)
                            if len(_res["observation_violations"]):
                                _section("观测数据违反物理约束明细")
                                st.dataframe(_res["observation_violations"], width="stretch",
                                             hide_index=True)
                            _out_pg = ROOT / "outputs" / "physics_guard"
                            _out_pg.mkdir(parents=True, exist_ok=True)
                            _fn = _out_pg / f"交叉反证_{_kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                            _fn.write_text(_cc_md(_res), encoding="utf-8")
                            st.caption(f"报告已保存：{_fn.relative_to(ROOT)}")
            except Exception as e:
                st.error(friendly_error(e, current_df(), schema))

        # ---------------- V1.9.1（B4）：留一文献评价 + 文献间交叉反证（LOPO，核心外） ----------------
        st.markdown("")
        with st.expander("留一文献评价与文献间交叉反证（LOPO，核心外）", expanded=False):
            st.caption("评价口径：按 source_id 逐篇留出（每篇恰好作为一次外层验证集），内层沿用 V1.9 的 "
                       "OOF 逻辑；主指标 = 留出文献上的全集原始预测 R²/RMSE/MAE；物理关拦截率并列报告。"
                       "source_id 永不写入 batch_id；每篇在独立临时目录训练（不覆盖正式模型）。"
                       "文献少于 3 篇时只给逐篇结果，不汇总跨文献可迁移性结论。")
            _d_lopo = current_df()
            if _d_lopo is None or "source_id" not in _d_lopo.columns:
                st.info("当前数据未提供 source_id 列——请先在「② 数据管理」导入含文献元数据字段"
                        "（source_id 等）的数据，再运行留一文献评价。")
            else:
                _lopo_th = st.session_state.get("lopo_thread")
                if _lopo_th is not None and _lopo_th.is_alive():
                    st.info("留一文献评价运行中……（每篇独立临时目录训练，不覆盖正式模型）")
                    if st.button("请求取消（当前折完成后停止并清理临时目录）", key="lopo_cancel",
                                 icon=":material/stop:"):
                        _ev = st.session_state.get("lopo_cancel")
                        if _ev is not None:
                            _ev.set()
                        st.warning("已请求取消：当前折完成后停止并清理临时目录。")
                    for _line in (st.session_state.get("lopo_log") or [])[-12:]:
                        st.caption(_line)
                    if st.button("刷新进度", key="lopo_refresh", icon=":material/refresh:"):
                        pass  # 点击本身触发重跑，刷新进度显示
                else:
                    _holder_prev = st.session_state.get("lopo_holder") or {}
                    if _holder_prev.get("result") and not st.session_state.get("lopo_result"):
                        st.session_state["lopo_result"] = _holder_prev["result"]
                    if _holder_prev.get("error") and not st.session_state.get("lopo_error"):
                        st.session_state["lopo_error"] = _holder_prev["error"]
                    _lopo_prev = st.session_state.get("lopo_result")
                    if _lopo_prev:
                        _t1, _t2 = lopo_mod.to_tables(_lopo_prev)
                        _section("留一文献评价表")
                        st.dataframe(_t1, width="stretch", hide_index=True)
                        _section("文献间一致性矩阵")
                        st.dataframe(_t2, width="stretch", hide_index=True)
                        for _t, _tr in (_lopo_prev.get("transferability") or {}).items():
                            st.caption(f"{_t}：LOPO R²={_tr['R2_lopo']:.3f} vs 按行 CV "
                                       f"R²={_tr['R2_row_cv']:.3f}（Δ={_tr['delta']:+.3f}）—— {_tr['note']}")
                        if _lopo_prev.get("summary_limited"):
                            st.caption("文献少于 3 篇：仅提供逐篇结果，不汇总「跨文献可迁移性」结论。")
                        st.caption(_lopo_prev.get("declaration", ""))
                        st.caption(_lopo_prev.get("evaluation_note", ""))
                    if st.button("运行留一文献评价（逐篇训练，耗时较长）", key="lopo_run",
                                 icon=":material/play_arrow:"):
                        import threading as _threading
                        _cancel_ev = _threading.Event()
                        _log = []
                        _holder = {}
                        st.session_state["lopo_cancel"] = _cancel_ev
                        st.session_state["lopo_log"] = _log
                        st.session_state["lopo_holder"] = _holder
                        st.session_state.pop("lopo_error", None)
                        st.session_state.pop("lopo_result", None)

                        def _lopo_worker():
                            try:
                                _holder["result"] = lopo_mod.leave_one_literature_out(
                                    _d_lopo.copy(), schema, mode_id=MODE_ID,
                                    work_root=ROOT / "outputs" / "lopo",
                                    bundle_ref=bundle,
                                    progress_cb=lambda s, st_, m="":
                                        _log.append(f"[{st_}] {s}" + (f" — {m}" if m else "")),
                                    cancel_flag=_cancel_ev.is_set)
                            except Exception as _e:  # noqa: BLE001
                                _holder["error"] = f"{type(_e).__name__}: {_e}"
                            _log.append("[完成] 运行结束（临时目录已清理）")

                        _t_new = _threading.Thread(target=_lopo_worker, daemon=True)
                        st.session_state["lopo_thread"] = _t_new
                        _t_new.start()
                        st.rerun()
                    _lopo_err = st.session_state.get("lopo_error")
                    if _lopo_err:
                        st.error(f"留一文献评价失败：{_lopo_err}")
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
