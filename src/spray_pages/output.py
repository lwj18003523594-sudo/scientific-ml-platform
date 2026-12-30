# -*- coding: utf-8 -*-
"""喷涂模板 · ⑧ 结果输出（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab7: spray_pages.run_page("⑧ 结果输出", output.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'ACTIVE_QUICK_ID', 'CTX', 'MODE_ID', 'OUTPUT_PREFIX', 'PARETO_OUT', 'PaperExporter',
    'PaperOutputError', 'Path', 'ROOT', 'STAGE_FULL_LABELS', '_', '_bir',
    '_card', '_code', '_cvr_path', '_exporter', '_f', '_k_paths',
    '_k_skipped', '_make_bundle', '_o_fmt', '_o_lang', '_quick_zip', '_run_dir',
    '_run_dir_i', '_section', '_show_saved', '_why', '_zip_f', 'b1',
    'b2', 'b3', 'bundle7', 'c1', 'c2', 'c3',
    'c4', 'c_e', 'calib_mod', 'context_cv_short', 'ctop1', 'ctop2',
    'ctype_c', 'current_df', 'cv', 'cvr_mod', 'd7', 'data_export',
    'datetime', 'df_b', 'df_e', 'e', 'e1', 'e2',
    'e3', 'ensure_output_tree', 'evidence_mod', 'ex', 'f', 'feat_c',
    'feats_c', 'fmt', 'fn', 'friendly_error', 'get_bundle', 'items',
    'lang', 'md_i', 'out', 'p', 'p2', 'pformats',
    'plang', 'ptype_b', 'qa', 'render_tab_header', 's', 'save_snapshot',
    'schema', 'snap', 'st', 'stage_b', 'stage_c', 't',
    'targets_b', 'targets_c', 'tgt_b', 'tgt_c', 'tgt_f', 'topn_c',
    'ui', 'use_demo', 'x_e', 'xlsx_i', 'y_e', 'zh',
)

_STORES = (
    '_', '_bir', '_code', '_cvr_path', '_exporter', '_f',
    '_k_paths', '_k_skipped', '_make_bundle', '_o_fmt', '_o_lang', '_quick_zip',
    '_run_dir', '_run_dir_i', '_show_saved', '_why', '_zip_f', 'b1',
    'b2', 'b3', 'bundle7', 'c1', 'c2', 'c3',
    'c4', 'c_e', 'ctop1', 'ctop2', 'ctype_c', 'cv',
    'd7', 'df_b', 'df_e', 'e', 'e1', 'e2',
    'e3', 'ex', 'feat_c', 'feats_c', 'fmt', 'fn',
    'lang', 'md_i', 'out', 'p', 'p2', 'pformats',
    'plang', 'ptype_b', 's', 'snap', 'stage_b', 'stage_c',
    't', 'targets_b', 'targets_c', 'tgt_b', 'tgt_c', 'tgt_f',
    'topn_c', 'x_e', 'xlsx_i', 'y_e',
)


def render(ns):
    (
        ACTIVE_QUICK_ID, CTX, MODE_ID, OUTPUT_PREFIX, PARETO_OUT, PaperExporter,
        PaperOutputError, Path, ROOT, STAGE_FULL_LABELS, _, _bir,
        _card, _code, _cvr_path, _exporter, _f, _k_paths,
        _k_skipped, _make_bundle, _o_fmt, _o_lang, _quick_zip, _run_dir,
        _run_dir_i, _section, _show_saved, _why, _zip_f, b1,
        b2, b3, bundle7, c1, c2, c3,
        c4, c_e, calib_mod, context_cv_short, ctop1, ctop2,
        ctype_c, current_df, cv, cvr_mod, d7, data_export,
        datetime, df_b, df_e, e, e1, e2,
        e3, ensure_output_tree, evidence_mod, ex, f, feat_c,
        feats_c, fmt, fn, friendly_error, get_bundle, items,
        lang, md_i, out, p, p2, pformats,
        plang, ptype_b, qa, render_tab_header, s, save_snapshot,
        schema, snap, st, stage_b, stage_c, t,
        targets_b, targets_c, tgt_b, tgt_c, tgt_f, topn_c,
        ui, use_demo, x_e, xlsx_i, y_e, zh,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab7", CTX, "结果输出")
    ensure_output_tree()
    bundle7 = get_bundle()
    if bundle7 is None:
        st.warning("请先在「模型训练」页完成训练。")
    else:
        if ACTIVE_QUICK_ID:
            st.success(f"已加载快速运行 {ACTIVE_QUICK_ID} 的结果（与 ③、⑤、⑥ 使用同一数据与模型）。")
            _quick_zip = qa.QUICK_ROOT / ACTIVE_QUICK_ID / "results" / "results.zip"
            if _quick_zip.exists():
                with _quick_zip.open("rb") as _zip_f:
                    st.download_button("下载本次智能分析结果包 ZIP", _zip_f,
                                       file_name=f"{ACTIVE_QUICK_ID}_results.zip",
                                       mime="application/zip", key=f"quick_tab8_zip_{ACTIVE_QUICK_ID}",
                                       on_click="ignore", icon=":material/download:")
            else:
                st.info("本次运行未生成 ZIP；可使用下方图表工具重新生成。")
            if not bundle7.get("stage3_models"):
                st.caption("本数据只有过程状态实测值；性能、Pareto 与实验验证图不适用，"
                           "现有结果包包含可计算的过程层图表与洞察。")
        if use_demo:
            evidence_mod.demo_banner()

        d7 = current_df()
        # V1.6（P1-2）：指标区与 status-pill 同源去重——n/数据版本/模型版本/CV 均来自同一 CTX
        with st.container(border=True, key=_card()):
            _section("导出设置")
            st.markdown(ui.meta_grid_html([
                ("当前数据集", "模拟数据" if use_demo else "真实数据"),
                ("数据版本", CTX.get("dataset_version") or "未知（旧模型）"),
                ("模型版本", CTX.get("model_version") or "未知（旧模型）"),
                ("样本数", CTX.get("sample_count") or (len(d7) if d7 is not None else "-")),
                ("独立批次数", d7["batch_id"].nunique() if d7 is not None and "batch_id" in d7 else "-"),
                ("交叉验证方法", context_cv_short(CTX) if context_cv_short(CTX) != "—" else "-"),
            ]), unsafe_allow_html=True)
            _o_lang, _o_fmt = st.columns(2)
            lang = _o_lang.radio("图表语言", ["中文", "English"], horizontal=True)
            fmt = _o_fmt.radio("图片格式", ["PNG", "SVG", "PNG + SVG"], horizontal=True)

        # 源数据 Excel：图表背后的全部数值，供 Origin / Prism / matplotlib 自行重绘
        with st.container(border=True, key=_card()):
            _section("源数据（Excel）")
            st.caption("一个工作簿包含：数据集、交叉验证指标、折外预测与实测对照（含残差）、特征重要性、"
                       "逐折记录、训练数据范围、Pareto 方案、不确定度校准。只读取现有结果，不重新训练。")
            st.download_button(
                "下载全部源数据 Excel",
                data=lambda _df=d7, _b=bundle7: data_export.build_workbook(
                    _df, _b, context=CTX, pareto_path=PARETO_OUT, calib_path=calib_mod.CALIB_FILE,
                    demo=bool(use_demo)),
                file_name=f"{OUTPUT_PREFIX}源数据_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_source_excel", on_click="ignore", icon=":material/table_view:")
        plang = "zh" if lang == "中文" else "en"
        pformats = {"PNG": ("png",), "SVG": ("svg",), "PNG + SVG": ("png_svg",)}[fmt]

        # ---------------- V1.7 · 核心价值验证总报告（L1→L4 汇总） ----------------
        st.markdown("---")
        with st.container(border=True, key=_card()):
            _section("核心价值验证总报告（L1→L4 汇总）")
            st.caption("汇总四个证据维度（V1.8 独立判定，非闯关）：L1 不确定度校准 ｜ "
                       "L2 推荐即命中（区间覆盖 + 工程达标）｜ L3 离线策略评估 ｜ "
                       "L4 物理合理性诊断；一页式结论回答「当前上下文下哪些维度有效、"
                       "还缺哪条证据、下一步做什么实验」。缺失维度明确写「暂无证据」，不编造；"
                       "历史结果（旧模型/数据）单独标注，不计入当前状态。")
            if st.button("生成 / 刷新核心价值验证总报告", key="cvr_gen", icon=":material/summarize:"):
                try:
                    with st.spinner("汇总 L1–L4 产物…"):
                        _cvr_path, _ = cvr_mod.generate_core_value_report(
                            trigger="⑧ 结果输出 · 手动生成",
                            current_model_version=(bundle7 or {}).get("model_version") if bundle7 else None,
                            current_dataset_hash=(CTX.get("dataset_hash") if isinstance(CTX, dict) else None))
                    st.success(f"总报告已生成：{_cvr_path}")
                    st.markdown(_cvr_path.read_text(encoding="utf-8"))
                    with open(_cvr_path, "rb") as _f:
                        st.download_button("下载总报告（Markdown）", _f, file_name=_cvr_path.name,
                                           key="cvr_download", on_click="ignore",
                                           icon=":material/download:")
                except Exception as e:
                    st.error(friendly_error(e, current_df(), schema))
            else:
                if cvr_mod.REPORT_PATH.exists():
                    st.caption(f"已有总报告：{cvr_mod.REPORT_PATH.name}（点击上方按钮刷新 / 预览）。")

        def _run_dir():
            ts = st.session_state.get("out_run_ts")
            if ts is None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.session_state["out_run_ts"] = ts
            if ACTIVE_QUICK_ID:
                return qa.QUICK_ROOT / ACTIVE_QUICK_ID / "manual_reports" / f"Run_{ts}"
            return ROOT / "outputs" / "reports" / f"Run_{ts}"

        def _exporter():
            return PaperExporter(current_df(), schema, bundle7, lang=plang,
                                 formats=pformats, demo=use_demo, prefix=OUTPUT_PREFIX,
                                 run_dir=_run_dir(), mode_id=MODE_ID)  # V1.9.1 B2

        def _show_saved(out):
            items = out[0]
            for p in items:
                sp = str(p)
                if sp.endswith(".png"):
                    st.image(sp)
                    st.caption(f"已保存：{p.name}")
                elif sp.endswith(".svg") or sp.endswith(".pdf"):
                    st.caption(f"已保存：{p.name}")
                elif sp.endswith(".csv"):
                    st.caption(f"数据文件：{p.name}")
                elif sp.endswith(".json"):
                    st.caption(f"元数据：{p.name}")
                elif sp.endswith(".xlsx"):
                    st.caption(f"表格文件：{p.name}")

        def _make_bundle():
            with st.spinner("正在生成完整科研结果包（A–I：性能 / Parity / 重要性 / SHAP / 熔融 / "
                            "Pareto / 不确定性 / 数据洞察 / 图表科研解读 / 元数据 / ZIP）..."):
                try:
                    ex = PaperExporter(current_df(), schema, bundle7, lang=plang,
                                       formats=pformats, demo=use_demo, prefix=OUTPUT_PREFIX,
                                       mode_id=MODE_ID,  # V1.9.1 B2
                                       **({"run_dir": _run_dir() / "complete"} if ACTIVE_QUICK_ID
                                          else {"run_prefix": "Paper_Output"}))
                    run_dir, zip_path, paths = ex.build_bundle(n_candidates=2500)
                    st.session_state["last_zip"] = str(zip_path)
                    st.success(f"论文图表包已生成：{run_dir.name}（图 {len(paths['figures'])} 张 / "
                               f"表 {len(paths['tables'])} 份 / 数据 {len(paths['data'])} 份 / "
                               f"元数据 {len(paths['metadata'])} 份）")
                    st.caption("结果包内含证据清单（evidence_manifest.json），报告中每条结论均可按 eid 溯源到数据与模型版本。")
                    st.caption(f"目录：{run_dir}")
                    st.caption(f"摘要：{paths.get('summary', '')}")
                    if Path(zip_path).exists():
                        with open(zip_path, "rb") as f:
                            st.download_button("下载完整论文结果包（ZIP）", f,
                                               file_name=Path(zip_path).name,
                                               mime="application/zip", key="dl_zip",
                                               on_click="ignore", icon=":material/download:")
                except Exception as e:
                    import traceback
                    st.error(f"生成失败：{e}\n\n```\n{traceback.format_exc()}\n```")

        # V1.5：置顶醒目入口——一键生成完整科研结果包（复用既有 A–I 模块）
        st.markdown("---")
        with st.container(border=True, key=_card()):
            ctop1, ctop2 = st.columns([3, 2])
            ctop1.markdown(ui.section_title_html("完整科研结果包（推荐入口）"), unsafe_allow_html=True)
            ctop1.caption("一键生成全部模块：A 数据概况 / B 模型性能 / C 可解释性 / D 全链预测 / "
                          "E Pareto / F 不确定性 / G 验证模板 / H 熔融状态 / I 数据洞察 / "
                          "K 学习过程与综合图，按 Nature 图表规范排版（Arial、6–8 pt、600 dpi、可编辑 SVG），"
                          "附图注建议、科研解读、元数据与 ZIP 打包。")
            if ctop2.button("生成完整科研结果包", key="btn_bundle_top", type="primary",
                            icon=":material/inventory_2:", width="stretch"):
                _make_bundle()
        st.markdown("---")

        with st.expander("A｜数据集与变量概况", expanded=False):
            if st.button("生成 A 模块输出", key="btn_a"):
                try:
                    ex = _exporter()
                    p, _ = ex.table_a1()
                    st.caption(f"Table_A1 已保存：{Path(p).name}")
                    for fn in [ex.fig_a1_completeness, ex.fig_a2_distributions, ex.fig_a3_correlation]:
                        _show_saved(fn())
                    st.caption(f"输出目录：{ex.run_dir}")
                except Exception as e:
                    st.error(f"生成失败：{e}")

        with st.expander("B｜模型预测性能"):
            st.caption("严格 OOF / grouped-CV，非训练集拟合值")
            cv = bundle7.get("chain_cv") or {}
            if not (cv.get("metrics") or {}).get("stage1") or not cv.get("oof_predictions"):
                st.info("当前模型缺少逐行 OOF 预测记录，请重新训练一次模型后再生成本节。")
            else:
                b1, b2, b3 = st.columns(3)
                stage_b = b1.selectbox("模型层级", ["stage1", "stage2", "stage3"],
                                       format_func=lambda s: STAGE_FULL_LABELS.get(s, s), key="b_stage")
                targets_b = list((cv.get("metrics") or {}).get(stage_b, {}).keys())
                if not targets_b:
                    st.info("该层级暂无可用目标。")
                else:
                    tgt_b = b2.selectbox("目标指标", targets_b,
                                         format_func=lambda t: zh(t), key="b_tgt")
                    ptype_b = b3.selectbox("图类型", ["Actual vs Predicted", "Residual"], key="b_type")
                    if st.button("生成图表", key="btn_b"):
                        try:
                            ex = _exporter()
                            if ptype_b == "Actual vs Predicted":
                                _show_saved(ex.fig_parity(stage_b, tgt_b))
                            else:
                                _show_saved(ex.fig_residual(stage_b, tgt_b))
                        except Exception as e:
                            st.error(f"生成失败：{e}")
                if st.button("生成 B 模块全部输出（指标表 + 全部 Parity/Residual + R² 总览）", key="btn_b_all"):
                    try:
                        ex = _exporter()
                        p, df_b = ex.table_b1()
                        st.caption(f"Table_B1 已保存：{Path(p).name}")
                        st.dataframe(df_b, width="stretch", hide_index=True)
                        for s in ["stage1", "stage2", "stage3"]:
                            for t in list((cv.get("metrics") or {}).get(s, {}).keys()):
                                _show_saved(ex.fig_parity(s, t))
                                _show_saved(ex.fig_residual(s, t))
                        _show_saved(ex.fig_b_overview())
                    except Exception as e:
                        st.error(f"生成失败：{e}")

        with st.expander("C｜模型可解释性"):
            st.caption("特征重要性 / SHAP / PDP")
            c1, c2, c3, c4 = st.columns(4)
            stage_c = c1.selectbox("模型层级", ["stage1", "stage2"],
                                   format_func=lambda s: STAGE_FULL_LABELS.get(s, s), key="c_stage")
            targets_c = list(bundle7.get(f"{stage_c}_models", {}).keys())
            tgt_c = c2.selectbox("目标指标", targets_c or ["-"], format_func=lambda t: zh(t), key="c_tgt")
            ctype_c = c3.selectbox("分析类型", ["Feature Importance", "SHAP Summary",
                                                "SHAP Dependence", "PDP"], key="c_type")
            feats_c = bundle7.get(f"{stage_c}_features", [])
            feat_c = c4.selectbox("特征（Dependence/PDP 用）", feats_c, format_func=lambda f: zh(f), key="c_feat")
            topn_c = c2.selectbox("重要性 Top N", [10, 15, 20], key="c_topn") if ctype_c == "Feature Importance" else 15
            if st.button("生成图表", key="btn_c") and tgt_c in targets_c:
                try:
                    ex = _exporter()
                    if ctype_c == "Feature Importance":
                        _show_saved(ex.fig_c_importance(stage_c, tgt_c, topn=topn_c))
                    elif ctype_c == "SHAP Summary":
                        _show_saved(ex.fig_c_shap_summary(stage_c, tgt_c))
                    elif ctype_c == "SHAP Dependence":
                        _show_saved(ex.fig_c_shap_dependence(stage_c, tgt_c, feat_c))
                    else:
                        _show_saved(ex.fig_c_pdp(stage_c, tgt_c, feat_c))
                except PaperOutputError as e:
                    st.info(str(e))
                except Exception as e:
                    st.error(f"生成失败：{e}")

        with st.expander("D｜全链预测结果"):
            st.caption("使用中值输入条件生成全链预测示意图（含三级不确定性）。")
            if st.button("生成 D 模块输出", key="btn_d"):
                try:
                    ex = _exporter()
                    _show_saved(ex.fig_d_chain())
                except Exception as e:
                    st.error(f"生成失败：{e}")

        with st.expander("E｜Pareto 优化结果"):
            e1, e2, e3 = st.columns(3)
            x_e = e1.selectbox("X 轴目标", ["porosity_pct"], format_func=lambda t: zh(t), key="e_x")
            y_e = e2.selectbox("Y 轴目标", ["bond_strength_MPa"], format_func=lambda t: zh(t), key="e_y")
            c_e = e3.selectbox("颜色目标", ["coupled_damage_rate"], format_func=lambda t: zh(t), key="e_c")
            if st.button("生成 Pareto 前沿", key="btn_e"):
                try:
                    ex = _exporter()
                    out = ex.fig_e_pareto(n_candidates=2500)
                    _show_saved(out[0:2])
                    st.caption(f"Pareto 解数量：{out[2]['n_pareto']}（候选 {out[2]['n_candidates']}，"
                               f"满足约束 {out[2]['n_feasible']}）")
                except Exception as e:
                    st.error(f"生成失败：{e}")
            if st.button("生成 Pareto 方案表 + 参数范围", key="btn_e2"):
                try:
                    ex = _exporter()
                    p, df_e, _ = ex.table_e1(2500)
                    st.caption(f"Table_E1 已保存：{Path(p).name}")
                    st.dataframe(df_e.head(20), width="stretch", hide_index=True)
                    p2, _ = ex.table_e2_ranges(2500)
                    st.caption(f"Table_E2 已保存：{Path(p2).name}")
                    _show_saved(ex.fig_e2_ranges(2500))
                except Exception as e:
                    st.error(f"生成失败：{e}")

        with st.expander("F｜预测不确定性"):
            st.caption("GP 标准差 / 预测区间")
            tgt_f = st.selectbox("目标指标", list(bundle7.get("stage3_models", {}).keys()) or ["-"],
                                 format_func=lambda t: zh(t), key="f_tgt")
            if st.button("生成不确定性图", key="btn_f"):
                try:
                    ex = _exporter()
                    _show_saved(ex.fig_f_uncertainty(tgt_f))
                except PaperOutputError as e:
                    st.info(str(e))
                except Exception as e:
                    st.error(f"生成失败：{e}")

        with st.expander("G｜实验验证"):
            st.caption("接口预留")
            st.caption("当前阶段仅提供数据模板接口；平台不生成虚假实验验证数据。"
                       "Demo 模式下禁用正式实验验证结论。")
            if st.button("下载验证数据模板（Table_G1）", key="btn_g"):
                try:
                    ex = _exporter()
                    p = ex.table_g1_template()
                    st.caption(f"模板已保存：{Path(p).name}")
                except Exception as e:
                    st.error(f"生成失败：{e}")

        # V1.4 H｜颗粒熔融与沉积状态（可选模块；不修改已有 A–G）
        with st.expander("H｜颗粒熔融与沉积状态（可选，Stage 1.5）"):
            if not (bundle7.get("stage15_enabled") and bundle7.get("stage15_models")):
                st.info("当前数据缺少颗粒熔融状态标签，Stage 1.5 未启用，无 H 模块输出。")
            else:
                st.caption("输出：Particle T–V Map / 熔融状态分布 / 熔融模型评价 / "
                           "熔融-缺陷关联 / 熔融-性能关联 / 熔融特征重要性；"
                           "文件前缀按模式自动命名（DEMO_/DUAL_/APS_/CASCADE_/LIT_，Fig_Hxx_）。")
                if st.button("生成 H 模块全部输出", key="btn_h_all"):
                    try:
                        ex = _exporter()
                        for fn in [ex.fig_h_tv_map, ex.fig_h_melting_distribution,
                                   ex.fig_h_melting_performance, ex.fig_h_melting_vs_defects,
                                   ex.fig_h_melting_vs_performance, ex.fig_h_melting_importance]:
                            try:
                                _show_saved(fn())
                            except PaperOutputError as e:
                                st.info(str(e))
                    except Exception as e:
                        st.error(f"生成失败：{e}")

        # V1.11 K｜学习过程（学习曲线 / 训练收敛 / 逐折表现 / 综合图）
        with st.expander("K｜学习过程与综合图（学习曲线 / 训练收敛 / 逐折表现）", expanded=False):
            st.caption("K0 综合多面板图（a 逐折表现 · b 代表性目标实测–预测 · c 学习曲线）；"
                       "K1 一级模型学习曲线；K2 XGBoost 训练收敛；K3 全部目标逐折 R²。"
                       "学习曲线与收敛曲线在内存中按部署超参数重训（约 1 分钟），不覆盖已保存模型。")
            if st.button("生成 K 模块输出", key="btn_k", icon=":material/insights:"):
                try:
                    with st.spinner("正在生成学习过程图…"):
                        ex = _exporter()
                        _k_paths, _k_skipped = ex.module_k_learning()
                    _show_saved((_k_paths, None))
                    for _code, _why in _k_skipped:
                        st.info(f"{_code} 未生成：{_why}")
                    st.caption(f"输出目录：{ex.run_dir}")
                except Exception as e:
                    st.error(f"生成失败：{friendly_error(e)}")

        # V1.5 I｜数据洞察与实验反馈
        with st.expander("I｜数据洞察与实验反馈", expanded=False):
            st.caption("数据覆盖 / 相关趋势 / 模型规律 / 值得复核的数据 / 建议补充实验区域。"
                       "三源分级：直接观测 / 模型推断 / 优化建议。")
            if st.button("生成 I 模块（Insight_Report + Evidence）", key="btn_i"):
                try:
                    from src.insights import build_insight_report as _bir
                    _run_dir_i = _run_dir()
                    md_i, xlsx_i = _bir(CTX, current_df(), schema, bundle7,
                                        _run_dir_i / "insights")
                    st.success("Insight_Report 已生成")
                    st.caption(f"报告：{md_i}")
                    st.caption(f"证据表：{xlsx_i}")
                except Exception as e:
                    st.error(f"生成失败：{friendly_error(e)}")

        st.markdown("---")
        if st.button("保存当前研究快照", key="btn_snapshot", icon=":material/save:"):
            try:
                snap = save_snapshot(current_df(), schema, bundle7)
                st.success(f"研究快照已保存：{snap}")
                st.caption("包含 dataset_info / model_info / metrics / Pareto 结果 / config 副本 / 可复现 manifest。")
            except Exception as e:
                st.error(f"快照保存失败：{friendly_error(e)}")

        if st.button("生成完整科研结果包", key="btn_bundle", icon=":material/inventory_2:"):
            _make_bundle()
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
