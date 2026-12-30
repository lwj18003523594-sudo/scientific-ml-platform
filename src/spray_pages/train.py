# -*- coding: utf-8 -*-
"""喷涂模板 · ③ 模型训练（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab2: spray_pages.run_page("③ 模型训练", train.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'ACTIVE_QUICK_ID', 'CTX', 'MODE', 'MODEL', 'MODEL_KIND_LABELS', 'MODE_ID',
    'Path', 'ROOT', 'STAGE3_KINDS', 'STAGE_LABELS', '_act', '_arch_cb',
    '_arch_lines', '_arch_res', '_arch_st', '_badge_vals', '_cal_bundle', '_cal_cb',
    '_cal_lines', '_cal_res', '_cal_status', '_can_train', '_card', '_col_dl',
    '_crit', '_cv_method', '_d_arch', '_d_cal', '_df_rec', '_dv_names',
    '_dv_note', '_fig_cal', '_flash', '_i', '_k', '_kind',
    '_lab', '_lc_active', '_lc_cfg', '_lc_choice', '_lc_confirm', '_lc_desc',
    '_lc_labels', '_lc_now', '_lc_reason', '_mc_dl', '_mime', '_mres',
    '_msg', '_n_t', '_nom', '_ok_t', '_oof_s', '_pg_audit',
    '_pg_screen', '_pgi', '_preset_names', '_presets', '_prev_mc', '_prog',
    '_pth', '_resolve_learner_cfg', '_rows_cal', '_rs_now', '_section', '_stage_cfg',
    '_sugg', '_t', '_t_note', '_train_blocked', '_train_cards', '_warn',
    'arch_mod', 'bundle', 'c', 'calib_mod', 'current_df', 'cv',
    'cv_metrics', 'd', 'data_readiness_issues', 'df_rows', 'e', 'evidence_mod',
    'fig_r2', 'friendly_error', 'get_bundle', 'get_physics_guard', 'go', 'has_cv',
    'i', 'info', 'info_lines', 'kind', 'learners_mod', 'log_event',
    'm15', 'met', 'model_compare_mod', 'n', 'pd', 'pg_mod',
    'pstyle', 'px', 'r', 'render_tab_header', 'rows', 'rows15',
    'rows_arch', 'rp', 'rs_mod', 's', 'schema', 'st',
    'stage', 't', 'ui', 'use_demo', 'v', 'w',
    'weak', 'zh', 'zh_short',
)

_STORES = (
    'STAGE3_KINDS', '_act', '_arch_cb', '_arch_lines', '_arch_res', '_arch_st',
    '_badge_vals', '_cal_bundle', '_cal_cb', '_cal_lines', '_cal_res', '_cal_status',
    '_can_train', '_col_dl', '_crit', '_cv_method', '_d_arch', '_d_cal',
    '_df_rec', '_dv_names', '_dv_note', '_fig_cal', '_flash', '_i',
    '_k', '_kind', '_lab', '_lc_active', '_lc_cfg', '_lc_choice',
    '_lc_confirm', '_lc_desc', '_lc_labels', '_lc_now', '_lc_reason', '_mc_dl',
    '_mime', '_mres', '_msg', '_n_t', '_nom', '_ok_t',
    '_oof_s', '_pg_audit', '_pg_screen', '_pgi', '_preset_names', '_presets',
    '_prev_mc', '_prog', '_pth', '_rows_cal', '_rs_now', '_stage_cfg',
    '_t', '_t_note', '_train_blocked', '_train_cards', '_warn', 'bundle',
    'c', 'cv', 'cv_metrics', 'd', 'data_readiness_issues', 'df_rows',
    'e', 'fig_r2', 'go', 'has_cv', 'info', 'info_lines',
    'kind', 'm15', 'met', 'r', 'rows', 'rows15',
    'rows_arch', 'rp', 'stage', 't', 'w', 'weak',
)


def render(ns):
    (
        ACTIVE_QUICK_ID, CTX, MODE, MODEL, MODEL_KIND_LABELS, MODE_ID,
        Path, ROOT, STAGE3_KINDS, STAGE_LABELS, _act, _arch_cb,
        _arch_lines, _arch_res, _arch_st, _badge_vals, _cal_bundle, _cal_cb,
        _cal_lines, _cal_res, _cal_status, _can_train, _card, _col_dl,
        _crit, _cv_method, _d_arch, _d_cal, _df_rec, _dv_names,
        _dv_note, _fig_cal, _flash, _i, _k, _kind,
        _lab, _lc_active, _lc_cfg, _lc_choice, _lc_confirm, _lc_desc,
        _lc_labels, _lc_now, _lc_reason, _mc_dl, _mime, _mres,
        _msg, _n_t, _nom, _ok_t, _oof_s, _pg_audit,
        _pg_screen, _pgi, _preset_names, _presets, _prev_mc, _prog,
        _pth, _resolve_learner_cfg, _rows_cal, _rs_now, _section, _stage_cfg,
        _sugg, _t, _t_note, _train_blocked, _train_cards, _warn,
        arch_mod, bundle, c, calib_mod, current_df, cv,
        cv_metrics, d, data_readiness_issues, df_rows, e, evidence_mod,
        fig_r2, friendly_error, get_bundle, get_physics_guard, go, has_cv,
        i, info, info_lines, kind, learners_mod, log_event,
        m15, met, model_compare_mod, n, pd, pg_mod,
        pstyle, px, r, render_tab_header, rows, rows15,
        rows_arch, rp, rs_mod, s, schema, st,
        stage, t, ui, use_demo, v, w,
        weak, zh, zh_short,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab2", CTX, "三级代理模型训练")
    st.caption("结构 / 工艺 / 材料 → 过程状态 → 缺陷 → 性能 ｜ "
               f"当前模式：{MODE['label']}（{MODE['train_desc']}）")

    # 学习器描述取当前下拉选择，保证与下方配置区一致
    _lc_now = (st.session_state.get(f"learner_preset_{MODE_ID}")
               or st.session_state.get("learner_config") or "C0")
    _lc_cfg = _resolve_learner_cfg(_lc_now)
    if MODE_ID == "dual_anode":
        _lc_labels = learners_mod.method_labels({"learner_config": {"config": _lc_cfg}})
        _train_cards = [
            ("一级模型：射流与粒子状态", "结构/工艺参数（+材料属性，若有） → 射流与粒子状态",
             f"方法：{_lc_labels['stage1']} + 按喷涂批次分组交叉验证 + OOF（折外预测）",
             "预测：电弧电压、射流温度、射流速度、粒子温度、粒子速度"),
            ("Stage 1.5（可选）：颗粒熔融与沉积", "粒子热动力状态 + 材料属性 + 关键工艺参数 → 熔融状态/熔融指数/铺展状态",
             f"方法：{learners_mod.registry.learner_description(_lc_cfg.get('stage15', 'xgb'))}回归 / "
             f"{learners_mod.registry.learner_description(_lc_cfg.get('stage1_clf', 'xgb_clf'))}",
             "数据本身具有熔融标签时自动启用；无标签自动跳过"),
            ("二级模型：涂层缺陷网络", "工艺参数 + 一级模型 OOF 过程状态（+ 熔融层 OOF，若启用） → 涂层缺陷网络",
             "预测：孔隙率、层间未结合率、未熔颗粒比例、裂纹密度、缺陷连通度"),
            ("三级模型：涂层性能", "预测过程状态 + 预测缺陷网络（+ 预测熔融状态，若启用） + 关键工艺参数 → 涂层性能",
             f"方法：{_lc_labels['stage3']}，并按学习器能力输出预测不确定性"),
        ]
        st.markdown(ui.spec_cards_html(_train_cards), unsafe_allow_html=True)
    else:
        st.markdown(f"当前模式：**{MODE['label']}**。"
                    "链条按可用数据自动裁剪：无过程状态列时直接从输入预测缺陷/性能；"
                    "无熔融标签时 Stage 1.5 自动跳过。")

    d = current_df()
    if d is None:
        st.warning("请先导入数据。")
    else:
        if use_demo:
            pass  # 演示数据标记已常驻顶部状态行，页内不再重复
        # V1.5 spec 六十六/六十七：小样本提示 + 数据准备检查（禁止直接 traceback）
        from src.quick_analysis import data_readiness_issues
        _crit, _warn = data_readiness_issues(d, schema)
        if _crit or _warn:
            with st.expander("【数据准备检查】", expanded=bool(_crit)):
                for c in _crit:
                    st.error(c)
                for w in _warn:
                    st.warning(w)
        if len(d) < 10:
            st.warning("当前数据量极少，结果仅适合作为软件功能测试或探索性分析。")
        elif len(d) <= 25:
            st.info("样本量较小（n ≤ 25）：文献/无批次数据将自动使用 LOOCV。")

        if MODE_ID == "literature" and not st.session_state.get("lit_schema") and not ACTIVE_QUICK_ID:
            st.warning("文献模式请先在「数据管理」页完成变量选择并构建运行时 Schema。")
        if ACTIVE_QUICK_ID:
            st.info(f"已载入快速运行 {ACTIVE_QUICK_ID} 的模型；训练新正式模型请在左侧切换到「正式数据与模型」。")
        _can_train = not _crit and not ACTIVE_QUICK_ID
        _pg_screen = st.checkbox(
            "训练前物理筛查：隔离违反物理硬约束的数据行（推荐；隔离行导出至 outputs/physics_guard/ 供复核）",
            value=True, key=f"pg_screen_{MODE_ID}",
            help="规则见 config/physics_constraints.yaml。隔离 ≠ 删除：原始数据文件不被修改；"
                 "训练算法（GroupKFold / OOF / 三级链）本身不变，仅训练样本集排除物理上不可能的记录。")

        # ---- V1.10（T4.5）：学习器配置区（默认 C0；非默认需二次确认 + 理由入模型历史） ----
        with st.expander("学习器配置（默认 C0 = 平台基线学习器）", expanded=False,
                         icon=":material/tune:"):
            _presets = learners_mod.load_yaml_presets()
            _preset_names = sorted(_presets.keys())
            def _preset_label(_n, _p=_presets):
                # V2.1：预设里引用的模型库模型未安装时，在名称后标注
                from src import model_zoo as _zoo
                _keys = {s.key for s in _zoo.all_specs()}
                _miss = sorted({v for v in _p[_n].values() if v in _keys and not _zoo.available(v)})
                return _n + (f"（需安装：{'、'.join(_miss)}）" if _miss else "")

            _lc_choice = st.selectbox(
                "学习器预设",
                _preset_names, format_func=_preset_label,
                index=_preset_names.index(st.session_state.get("learner_config") or "C0")
                if (st.session_state.get("learner_config") or "C0") in _preset_names else 0,
                key=f"learner_preset_{MODE_ID}",
                help="C0=现有学习器（XGBoost/GP/RF）；C1=全随机森林；C2=全 XGBoost；"
                     "C3=线性基线；C4=RF+GP；C5=TabPFN（表格基础模型，小样本专长）。"
                     "config/learners.yaml 可自定义预设，逐级写模型库中的任何注册名（如 et、hgb、svr、tabpfn）。")
            _lc_desc = learners_mod.method_labels({"learner_config": {"config": _presets[_lc_choice]}})
            st.caption(f"Stage1：{_lc_desc['stage1']}；Stage2：{_lc_desc['stage2']}；"
                       f"Stage3：{_lc_desc['stage3']}；不确定度：{_lc_desc['uncertainty']}")
            if _lc_choice != "C0":
                st.warning("非默认学习器配置：结果仅用于与 C0 对照评估，正式采用需研究者确认；"
                           "单调约束训练策略（monotone）仅支持 XGBoost，与非 xgb 配置不兼容。")
                if "tabpfn" in set(_presets[_lc_choice].values()):
                    st.info("TabPFN 在 CPU 上训练较慢：三级链全链交叉验证需要反复重训，演示数据"
                            "（280 行、17 个目标、3 折）实测约 23 分钟；数据更多时相应更久。"
                            "TabPFN 没有原生特征重要性，⑤ 模型解析使用置换重要性与 KernelExplainer。",
                            icon=":material/schedule:")
                _lc_confirm = st.checkbox("我确认使用非默认学习器配置训练（原因将写入模型历史）",
                                          key=f"learner_confirm_{MODE_ID}")
                _lc_reason = st.text_input("选择理由（必填，写入模型历史）",
                                           key=f"learner_reason_{MODE_ID}",
                                           value=st.session_state.get("learner_reason", ""))
            else:
                _lc_confirm, _lc_reason = True, ""

        _lc_active = (st.session_state.get(f"learner_preset_{MODE_ID}") or "C0")
        if _lc_active != "C0":
            st.session_state["learner_config"] = _lc_active
            st.session_state["learner_reason"] = _lc_reason
        else:     # 切回 C0 时清掉旧选择，否则方法说明继续显示上一个非默认学习器
            st.session_state.pop("learner_config", None)
            st.session_state.pop("learner_reason", None)

        _train_blocked = (_lc_active != "C0" and not _lc_confirm)
        if _train_blocked:
            st.info("非默认学习器配置已选择但未勾选确认——训练将使用 C0 默认学习器。")
            _lc_active = "C0"

        # ---- V1.10（T6）：派生物理特征（默认关闭；按研究阶段给出推荐提示） ----
        _rs_now = st.session_state.get("research_stage") or _sugg
        _df_rec = (_rs_now == "experimental_early")
        _dv_names = st.multiselect(
            "派生物理特征（默认关闭；开启后追加到全部三级特征集，预测路径自动保持一致）",
            ["nozzle_area_ratio_sq", "H2_volume_fraction",
             "electrical_power_per_gas_mass_flow", "thermal_efficiency",
             "plasma_specific_enthalpy"],
            default=[], key=f"derived_feats_{MODE_ID}",
            help="每个特征的定义（公式/单位/假设/证据等级）见 src/features.load_derived_library() 与 "
                 "config/derived_features.yaml。冷却水相关特征需要实测数据。"
                 "需要额外假设的量（出口马赫数、等熵关系）未实现——等室压/背压数据再议。")
        if _df_rec and not _dv_names:
            st.info(f"研究阶段建议：实测初期推荐开启派生物理特征（当前 {_rs_now} 阶段推荐 derived_features=recommended）。")

        # ---- V1.10（T4.5）：模型对照入口（只出报告，不自动换模型） ----
        with st.expander("模型对照（比较多个学习器候选；只出报告与推荐，不自动切换）", expanded=False,
                         icon=":material/compare_arrows:"):
            st.caption("评价口径：有真实批次 → 分组交叉验证；文献数据 → 留一文献（与 V1.9.1 相同划分）。"
                       "规则在 config/model_selection.yaml 中运行前固定；满足条件的候选也只是「推荐」，"
                       "切换需研究者确认。小样本下候选差异常在折间波动范围内；多模型比较存在选优偏差；"
                       "文献数据不是本设备实测。")
            if st.button("运行模型对照", key=f"mcomp_run_{MODE_ID}", icon=":material/play_arrow:",
                         disabled=not _can_train):
                try:
                    _mres = model_compare_mod.run_comparison(
                        d, schema, MODE_ID, get_physics_guard(None),
                        ROOT / "outputs" / "model_compare",
                        progress_cb=lambda c, k, n: None)
                    if _mres.get("needs_confirmation"):
                        st.warning(f"预估耗时 {_mres['estimated_minutes']} 分钟（超过 30 分钟上限）——"
                                   "请确认是否继续（减少候选或划分后再试），本次未运行。")
                    elif _mres.get("cancelled"):
                        st.info("模型对照已取消，临时目录已清理。")
                    else:
                        st.session_state["model_compare_result"] = _mres
                        st.success(f"对照完成：{_mres['verdict'].get('verdict')}")
                except Exception as e:
                    st.error(friendly_error(e, d, schema))
            _prev_mc = st.session_state.get("model_compare_result")
            if _prev_mc and _prev_mc.get("report"):
                rp = _prev_mc["report"]
                st.caption(f"最近一次对照：{_prev_mc.get('verdict', {}).get('verdict')}；"
                           f"报告 {Path(rp['md']).name}")
                # 下载按钮替代 V1.10 的页面链接：Streamlit 不托管本地文件，那些链接点开是 404
                _mc_dl = st.columns(2)
                for _col_dl, _k, _lab, _mime in (
                        (_mc_dl[0], "md", "下载对照报告（Markdown）", "text/markdown"),
                        (_mc_dl[1], "xlsx", "下载对照结果（Excel）",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")):
                    _pth = Path(rp[_k]) if rp.get(_k) else None
                    if _pth is not None and _pth.exists():
                        _col_dl.download_button(_lab, _pth.read_bytes(), file_name=_pth.name,
                                                mime=_mime, key=f"mcomp_dl_{_k}", on_click="ignore",
                                                icon=":material/download:", width="stretch")
                if rp.get("fig") and Path(rp["fig"]).exists():
                    st.image(rp["fig"])

        # 训练完成后 rerun，让顶部状态条和侧边栏立即反映新模型；结果提示存到这里跨越 rerun
        for _kind, _msg in st.session_state.pop("train_flash", []):
            getattr(st, _kind)(_msg)

        if _can_train and st.button("开始模型训练", type="primary",
                                    icon=":material/rocket_launch:"):
            st.session_state[f"train_status_{MODE_ID}"] = "running"
            _flash = []
            with st.spinner("正在训练与全链交叉验证（每个折叠重新训练各级模型，约需 1-3 分钟，请保持页面打开）..."):
                try:
                    # V1.9：训练经物理边界约束控制器（audit 策略：训练路径与 V1.8 一致，
                    # 前加数据物理筛查，后加物理审计；结果写入 bundle["physics_guard"]）
                    # V1.10（T3）：学习器配置接入（C0 不注入；非默认需二次确认，理由入模型历史）
                    bundle, _pg_audit = pg_mod.train_with_guard(
                        d, schema, MODEL, get_physics_guard(None), strategy="audit",
                        screen=_pg_screen,
                        learner_config=None if _lc_active == "C0" else _lc_active,
                        learner_reason=None if _lc_active == "C0" else _lc_reason,
                        derived_features=_dv_names or None)
                    _pgi = bundle.get("physics_guard") or {}
                    if _pgi.get("n_quarantined"):
                        _flash.append(("warning", f"物理筛查：{_pgi['n_quarantined']} 行违反物理硬约束，已隔离复核、未参与训练"
                                       "（明细见「⑤ 模型解析 → 物理边界约束审查」与 outputs/physics_guard/）。"))
                    if _pgi.get("n_monotonic_violations"):
                        _flash.append(("warning", f"物理审计：{_pgi['n_monotonic_violations']} 条单调规律在模型中出现超限反向，"
                                       "详见「⑤ 模型解析 → 模型规律层审计」。"))
                    rs_mod.attach_to_bundle(bundle,
                                            st.session_state.get("research_stage") or _sugg)
                    _t_note = rs_mod.stage_transition_notice(
                        st.session_state.get("research_stage_prev"), 
                        st.session_state.get("research_stage") or _sugg)
                    if _t_note:
                        _flash.append(("info", _t_note))
                    st.session_state["research_stage_prev"] = st.session_state.get("research_stage") or _sugg
                    st.session_state[f"bundle_{MODE_ID}"] = bundle
                    st.session_state[f"train_status_{MODE_ID}"] = "done"
                    log_event("train", f"mode={MODE_ID} model={bundle.get('model_version')} "
                                       f"stage15={bundle.get('stage15_enabled')} "
                                       f"dataset_hash={bundle.get('dataset_hash', '')[:16]}")
                    _dv_note = (f"（派生物理特征 {len(bundle.get('derived_features', {}).get('enabled', []))} 项已启用）"
                                if bundle.get("derived_features") else "")
                    _flash.append(("success", "模型训练完成"
                                   + ("（Stage 1.5 熔融层已启用）" if bundle.get("stage15_enabled")
                                      else "（当前数据缺少熔融标签，Stage 1.5 未启用，主链不受影响）")
                                   + _dv_note))
                    st.session_state["train_flash"] = _flash
                    st.rerun()
                except Exception as e:
                    st.session_state[f"train_status_{MODE_ID}"] = "fail"
                    st.error(friendly_error(e, d, schema))

        bundle = get_bundle()
        if bundle is not None:
            cv = bundle.get("chain_cv") or {}
            cv_metrics = cv.get("metrics") or {}
            _cv_method = cv.get("method") or "未记录"
            st.markdown(f"**外层交叉验证指标（{_cv_method}）**")
            rows, weak = [], []
            has_cv = any(cv_metrics.get(s) for s in ["stage1", "stage2", "stage3"])
            if has_cv:
                for stage in ["stage1", "stage2", "stage3"]:
                    for t, met in (cv_metrics.get(stage) or {}).items():
                        if stage == "stage3":
                            kind = bundle["stage3_models"].get(t, {}).get("kind", "-")
                        else:
                            from src.learners.registry import STAGE3_KINDS
                            _stage_cfg = {"stage1": "stage1", "stage2": "stage2"}.get(stage, "stage1")
                            kind = STAGE3_KINDS.get(
                                ((bundle.get("learner_config") or {}).get("config") or {})
                                .get(_stage_cfg, "xgb"), "XGBoost")
                        rows.append({
                            "模型层级": STAGE_LABELS.get(stage, stage),
                            "预测指标": zh(t),
                            "决定系数 R²": round(float(met["R2"]), 4),
                            "均方根误差 RMSE": round(float(met["RMSE"]), 4),
                            "平均绝对误差 MAE": round(float(met["MAE"]), 4),
                            "模型类型": MODEL_KIND_LABELS.get(kind, kind),
                        })
                        if float(met["R2"]) < 0:
                            weak.append(zh(t))
            else:
                # 兼容 V1.1 旧模型文件：一级/二级仍为分组 OOF 指标
                st.caption("当前加载的是旧版本模型（无全链交叉验证记录），以下仅显示一级/二级分组 OOF 指标；建议重新训练。")
                for stage in ["stage1", "stage2"]:
                    for t, met in (bundle.get("metrics", {}).get(stage) or {}).items():
                        rows.append({
                            "模型层级": STAGE_LABELS.get(stage, stage),
                            "预测指标": zh(t),
                            "决定系数 R²": round(float(met["R2"]), 4),
                            "均方根误差 RMSE": round(float(met["RMSE"]), 4),
                            "平均绝对误差 MAE": round(float(met["MAE"]), 4),
                            "模型类型": MODEL_KIND_LABELS["XGBoost"],   # 旧版模型一、二级固定为 XGBoost
                        })
                        if float(met["R2"]) < 0:
                            weak.append(zh(t))
            if rows:
                df_rows = pd.DataFrame(rows)
                # V1.6（P0-4）：R² 总览改走 plot_style 统一色板（QUAL_CYCLE 按 Stage 语义）
                fig_r2 = px.bar(df_rows, x="决定系数 R²", y="预测指标", color="模型层级",
                                orientation="h", title="各预测目标交叉验证 R² 总览",
                                color_discrete_map=pstyle.discrete_map(
                                    ["一级模型", "二级模型", "三级模型"]),
                                custom_data=["均方根误差 RMSE", "平均绝对误差 MAE"])
                fig_r2.update_yaxes(categoryorder="array",
                                    categoryarray=list(df_rows["预测指标"])[::-1])
                fig_r2.add_vline(x=0, line_width=1, line_dash="dot",
                                 line_color=pstyle.GRAY_REF)
                fig_r2.update_traces(text=[f"{v:.3f}" for v in df_rows["决定系数 R²"]],
                                     textposition="outside", cliponaxis=False,
                                     hovertemplate="%{y}<br>R²=%{x:.4f}"
                                                   "<br>RMSE=%{customdata[0]:.4g}<br>MAE=%{customdata[1]:.4g}<extra></extra>")
                # V1.6（P0-4 验收 2）：统计诚信注脚（CV 方式）+ Demo 水印
                pstyle.nature_layout(fig_r2, height=max(pstyle.HERO_HEIGHT - 100,
                                                        34 * len(df_rows) + 90))
                pstyle.add_stat_note(fig_r2, pstyle.stat_note(
                    n=int(len(d)), cv_method=cv.get("method")))
                if use_demo:
                    pstyle.add_demo_watermark(fig_r2)
                st.plotly_chart(fig_r2, width="stretch", key="cv_r2_overview")
                st.dataframe(df_rows, width="stretch", hide_index=True)
                # V1.6（P0-2）：CV 指标表旁挂证据徽标（model 类：R²/RMSE/n/CV）
                _badge_vals = []
                for stage in ["stage1", "stage2", "stage3"]:
                    for t, met in (cv_metrics.get(stage) or {}).items():
                        _oof_s = (cv.get("oof_predictions") or {}).get(stage)
                        _n_t = int(_oof_s[t].dropna().shape[0]) if (
                            _oof_s is not None and hasattr(_oof_s, "columns")
                            and t in getattr(_oof_s, "columns", [])) else int(len(d))
                        _badge_vals.append(f"{zh_short(t)} R²={float(met['R2']):.3f} (n={_n_t})")
                st.markdown(
                    evidence_mod.badge_span(
                        "CV: " + (cv.get("method") or "—") + " ｜ " + " ｜ ".join(_badge_vals[:4])
                        + ("…" if len(_badge_vals) > 4 else ""),
                        source_class="model", demo=use_demo),
                    unsafe_allow_html=True)
                st.caption("徽标数值来自 model_chain.train_chain_full 的全链分组交叉验证"
                           "（OOF 折外预测）；Quick Run 的结论可在首页摘要卡逐条溯源。")
                if st.button("复制模型信息", key="btn_copy_info", icon=":material/content_copy:"):
                    info_lines = [
                        f"模型层级：{r['模型层级']}｜目标：{r['预测指标']}｜模型类型：{r['模型类型']}｜"
                        f"R²：{r['决定系数 R²']}｜RMSE：{r['均方根误差 RMSE']}｜MAE：{r['平均绝对误差 MAE']}｜"
                                      f"CV 方法：{_cv_method}"
                        for r in rows]
                    info_lines.append(f"数据版本：{(bundle.get('dataset_hash') or '-')[:16]}｜"
                                      f"模型版本：{bundle.get('model_version', '-')}")
                    st.code("\n".join(info_lines), language=None)
            if cv.get("method") and cv["method"] != "none":
                st.caption(f"指标均为外层 {_cv_method} 交叉验证结果（每个折叠重新训练已启用模型后仅预测验证集），"
                           "非训练集拟合值；最终部署模型使用全部数据单独训练，用于实际预测。")
            if weak:
                st.warning(f"数据显示{'、'.join(weak)}在当前交叉验证设置下预测能力较弱"
                           "（R² < 0）；建议后续检查样本量、变量覆盖范围及数据噪声。")

            # V1.4：Stage 1.5 熔融层指标（启用时单独展示，不混入三级主链指标表）
            m15 = cv_metrics.get("stage15") or {}
            if m15:
                _section("Stage 1.5 颗粒熔融与沉积状态（可选层，已启用）")
                rows15 = []
                for t, met in m15.items():
                    if "R2" in met:
                        rows15.append({"熔融目标": zh(t), "类型": "回归",
                                       "决定系数 R²": round(float(met["R2"]), 4),
                                       "均方根误差 RMSE": round(float(met["RMSE"]), 4),
                                       "平均绝对误差 MAE": round(float(met["MAE"]), 4)})
                    else:
                        rows15.append({"熔融目标": zh(t), "类型": "分类",
                                       "Accuracy": round(float(met["Accuracy"]), 4),
                                       "平衡准确率": round(float(met["Balanced_Accuracy"]), 4),
                                       "F1 (macro)": round(float(met["F1_macro"]), 4)})
                st.dataframe(pd.DataFrame(rows15), width="stretch", hide_index=True)
                st.caption("Stage 1.5 与主链使用同一套按批次分组的防泄漏交叉验证；"
                           "类别不平衡时请重点参考平衡准确率而非 Accuracy。")
            elif bundle.get("stage15_enabled") is False:
                st.caption("当前数据缺少颗粒熔融状态标签，Stage 1.5 未启用。")

        # ---------------- V1.8 P1 · 架构消融对照（直连 vs 双层 vs 缺陷增强链） ----------------
        with st.expander("架构消融对照（课题双层主链 vs 直连基线 vs 缺陷增强三级链）",
                         expanded=False):
            st.caption("在**完全相同的外层分组交叉验证**下比较三种代理模型架构的端到端性能："
                       "① 直连（工艺→性能）；② 双层（工艺→过程状态 OOF→性能，课题主线）；"
                       "③ 缺陷增强链（工艺→过程→缺陷→性能，V1.7 三级链）。"
                       "按方案 §5.2 晋级规则：缺陷层须在多数目标稳定降低误差才晋级为正式路径，"
                       "否则三级链保留为研究支路。")
            _arch_st = arch_mod.architecture_status()
            if _arch_st.get("done"):
                st.markdown(evidence_mod.badge_span(
                    f"晋级判定：{_arch_st.get('promote')} ｜ {_arch_st['generated_at']}"
                    + ("（历史结果）" if _arch_st.get("freshness") != "fresh" else ""),
                    source_class="model", demo=use_demo), unsafe_allow_html=True)
            _d_arch = current_df()
            if _d_arch is None:
                st.info("请先在「② 数据管理」加载数据。")
            elif bundle is None:     # 新模式首次导入数据时还没有模型，这里不能访问 bundle
                st.info("请先完成模型训练，再运行架构对照。")
            elif not bundle.get("stage3_models"):
                st.info("本次数据没有涂层性能实测目标，暂无法进行三种性能预测架构的对照。")
            elif st.button("运行架构消融对照（约 3–8 分钟，三种架构各跑一轮外层 CV）",
                           key="arch_run", icon=":material/play_arrow:"):
                _prog = st.status("架构消融对照运行中…", expanded=True)
                _arch_lines = []

                def _arch_cb(name, frac=None):
                    _arch_lines.append(f"· {name}")
                    _prog.write("\n".join(_arch_lines[-8:]))

                try:
                    with st.spinner(""):
                        _arch_res = arch_mod.compare_architectures(
                            _d_arch, schema, progress_cb=_arch_cb)
                    rows_arch = []
                    for t, r in _arch_res["comparison"].items():
                        rows_arch.append({
                            "性能目标": zh(t),
                            "直连 R²": r.get("direct"),
                            "双层 R²": r.get("two_layer"),
                            "缺陷增强 R²": r.get("three_chain"),
                            "双层增益": r.get("two_layer_gain"),
                            "缺陷层增益": r.get("defect_gain"),
                            "胜者": {"direct": "直连", "two_layer": "双层",
                                     "three_chain": "缺陷增强"}.get(r.get("winner"), "—"),
                        })
                    st.dataframe(pd.DataFrame(rows_arch), width="stretch", hide_index=True)
                    st.info(_arch_res["promote_text"])
                    st.caption("选型证据声明：本对照分数用于选择正式预测路径（同轮比较），"
                               "非无偏最终性能；被选架构的最终性能以独立外层验证为准。"
                               "完整报告：outputs/architecture/架构对照报告.md")
                    if use_demo:
                        evidence_mod.demo_banner()
                except Exception as e:
                    _prog.update(label="架构对照失败", state="error")
                    st.error(friendly_error(e, current_df(), schema))

        # ---------------- V1.7 · L1 不确定度校准（核心价值验证第一层） ----------------
        st.markdown("---")
        with st.container(border=True, key=_card()):
            _section("L1 · 不确定度校准（模型给出的 σ 是否可信）")
            st.caption("带 σ 的全链交叉验证（折划分规则与平台全链 CV 一致）→ 逐目标 1σ/2σ 实际覆盖率"
                       "（期望 ≈68% / ≈95%）→ 校准因子。校准后工艺预测与逆向设计的 σ 自动乘以该因子；"
                       "这是 L2 命中判定与 L3 悲观惩罚的基础。")
            # V1.8（方案 §6.3/§10）：k=1 仅表示未缩放 ≠ 已可信；状态含时效性
            _cal_bundle = get_bundle()
            _cal_status = calib_mod.calibration_status(
                (_cal_bundle or {}).get("model_version") if _cal_bundle else None,
                (CTX.get("dataset_hash") if isinstance(CTX, dict) else None))
            if _cal_status.get("done") and _cal_status.get("freshness") == "fresh":
                st.markdown(evidence_mod.badge_span(
                    f"已校准（当前模型/数据） ｜ {_cal_status['n_targets']} 目标"
                    f"（校准良好 {_cal_status['n_good']}） ｜ {_cal_status['generated_at']}",
                    source_class="model", demo=use_demo), unsafe_allow_html=True)
            elif _cal_status.get("done"):
                st.markdown(evidence_mod.badge_span(
                    f"历史校准结果 ｜ {_cal_status.get('freshness_note', '')}",
                    source_class="model", demo=use_demo), unsafe_allow_html=True)
            else:
                st.caption("当前未校准（无校准文件；k=1 仅表示 σ 未做缩放，不代表不确定度已可信）——"
                           "建议运行校准后再采信区间结论。")
            _d_cal = current_df()
            if _d_cal is None:
                st.info("请先在「② 数据管理」加载数据后再运行校准。")
            elif st.button("运行 L1 校准（约 1–2 分钟）", key="cal_run", icon=":material/play_arrow:"):
                _prog = st.status("L1 校准运行中（带 σ 全链交叉验证）…", expanded=True)
                _cal_lines = []

                def _cal_cb(name, frac=None):
                    _cal_lines.append(f"· {name}")
                    _prog.write("\n".join(_cal_lines[-10:]))

                try:
                    _cal_res = calib_mod.run_calibration(
                        _d_cal, schema, bundle=_cal_bundle,
                        dataset_hash=(CTX.get("dataset_hash") if isinstance(CTX, dict) else None),
                        progress_cb=lambda n, f=None: _cal_cb(n))
                    _rows_cal = []
                    for t, info in _cal_res["targets"].items():
                        if "cov_1sigma" in info:
                            _rows_cal.append({
                                "性能目标": zh(t), "有效 n": info["n"],
                                "1σ 覆盖率": f"{info['cov_1sigma']*100:.1f}%",
                                "2σ 覆盖率": f"{info['cov_2sigma']*100:.1f}%",
                                "z 方差": info["z_var"], "校准因子 k": info["factor"],
                                "判定": info["verdict"]})
                        else:
                            _rows_cal.append({"性能目标": zh(t), "有效 n": info.get("n", 0),
                                              "判定": info.get("verdict", "样本不足")})
                    _prog.update(label="L1 校准完成", state="complete")
                    st.dataframe(pd.DataFrame(_rows_cal), width="stretch", hide_index=True)
                    # 校准曲线（网页交互版，plotly 统一模板）
                    import plotly.graph_objects as go
                    _fig_cal = go.Figure()
                    _ok_t = [t for t, i in _cal_res["targets"].items() if "cov_1sigma" in i]
                    for _i, _t in enumerate(_ok_t):
                        _nom, _act = calib_mod.calibration_curve_points(
                            _cal_res["oof_with_std"], _t)
                        if _nom is None:
                            continue
                        _fig_cal.add_trace(go.Scatter(
                            x=_nom, y=_act, mode="lines+markers", name=zh(_t),
                            line=dict(color=pstyle.QUAL_CYCLE[_i % len(pstyle.QUAL_CYCLE)], width=2),
                            marker=dict(size=4)))
                    _fig_cal.add_trace(go.Scatter(
                        x=[0, 100], y=[0, 100], mode="lines", name="理想校准线",
                        line=dict(color=pstyle.GRAY_REF, width=1.5, dash="dash")))
                    pstyle.nature_layout(_fig_cal, title="校准曲线（名义置信度 vs 实际覆盖率）",
                                         height=400)
                    _fig_cal.update_xaxes(title_text="名义置信度 / %", range=[0, 100])
                    _fig_cal.update_yaxes(title_text="实际覆盖率 / %", range=[0, 100])
                    st.plotly_chart(_fig_cal, width="stretch", key="cal_curve_fig")
                    st.markdown(evidence_mod.badge_span(
                        " ".join(f"{zh(t)}: 1σ={i['cov_1sigma']*100:.0f}%, k={i['factor']:.2f}"
                                 for t, i in _cal_res["targets"].items() if "cov_1sigma" in i),
                        source_class="model", demo=use_demo), unsafe_allow_html=True)
                    st.caption("计算方式：calibration.run_calibration（带 σ 全链 CV，折外预测）；"
                               "因子已写入 models/calibration.json，④ 工艺预测 / ⑦ 逆向设计 / "
                               "L3 效率基准的 σ 自动乘以该因子。完整报告：outputs/calibration/校准报告.md")
                    if use_demo:
                        evidence_mod.demo_banner()
                except Exception as e:
                    _prog.update(label="L1 校准失败", state="error")
                    st.error(friendly_error(e, _d_cal, schema))
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
