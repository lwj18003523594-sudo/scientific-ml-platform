# -*- coding: utf-8 -*-
"""喷涂模板 · ⑦ 逆向设计（V2.1 从 app.py 原样拆出，页面逻辑未改动）

调用方式：app.py 中 `with tab6: spray_pages.run_page("⑦ 逆向设计", inverse.render, globals())`。
render(ns) 的约定（与拆分前同一命名空间的语义一致）：
- 函数开头从 ns（app.py 的模块命名空间）取出本页用到的 app 级名称（_NEEDS）；
- 本页在顶层新赋值的名称（_STORES）在结束时写回 ns，供后续页面与辅助函数使用。
修改本页时如果用到 app.py 里新的名称，把它加进 _NEEDS 即可（scripts/spray_pages_test.py 会检查）。
"""

_NEEDS = (
    'ACTIVE_QUICK_ID', 'CTX', 'MODE_ID', 'PARETO_OUT', '_active_constraints', '_active_objectives',
    '_available_constraints', '_cal_f', '_card', '_defaults_opt', '_e_pg', '_f',
    '_i', '_m15m', '_mf', '_mi', '_obj_call', '_oh',
    '_opt_pred_cols', '_opt_res', '_opt_sig', '_pg_failed', '_pg_opt', '_pinputs',
    '_section', '_skipped_constraints', '_vt_blocked', '_vt_cand', '_vt_guard', '_vt_n',
    '_vt_path', '_vt_ver', 'bundle', 'c', 'calib_mod', 'col',
    'cols', 'compute_default_inputs', 'current_df', 'd_ev', 'disp', 'domain6',
    'e', 'ev', 'evidence_mod', 'evr', 'fixed', 'friendly_error',
    'front', 'get_bundle', 'get_physics_guard', 'i', 'insight_mod', 'log_event',
    'melt_constraints', 'n', 'obj_cfg', 'pareto_row_support', 'pd', 'pg_mod',
    'pred_rename', 'random_pareto_search', 'rename', 'render_tab_header', 's', 's1',
    's2', 's3', 's4', 'schema', 'sd', 'search_domain_disp',
    'show_cols', 'spec', 'st', 'stats', 'support_label', 't',
    'trainable_optimization_objectives', 'use_demo', 'v', 'vtrack_mod', 'win', 'zh',
)

_STORES = (
    '_active_constraints', '_active_objectives', '_available_constraints', '_cal_f', '_defaults_opt', '_e_pg',
    '_f', '_i', '_m15m', '_mf', '_mi', '_obj_call',
    '_oh', '_opt_pred_cols', '_opt_res', '_opt_sig', '_pg_failed', '_pg_opt',
    '_pinputs', '_skipped_constraints', '_vt_blocked', '_vt_cand', '_vt_guard', '_vt_n',
    '_vt_path', '_vt_ver', 'bundle', 'c', 'col', 'cols',
    'd_ev', 'disp', 'domain6', 'e', 'ev', 'evr',
    'fixed', 'front', 'i', 'melt_constraints', 'n', 'pred_rename',
    'rename', 's', 's1', 's2', 's3', 's4',
    'sd', 'search_domain_disp', 'show_cols', 'spec', 'stats', 'win',
)


def render(ns):
    (
        ACTIVE_QUICK_ID, CTX, MODE_ID, PARETO_OUT, _active_constraints, _active_objectives,
        _available_constraints, _cal_f, _card, _defaults_opt, _e_pg, _f,
        _i, _m15m, _mf, _mi, _obj_call, _oh,
        _opt_pred_cols, _opt_res, _opt_sig, _pg_failed, _pg_opt, _pinputs,
        _section, _skipped_constraints, _vt_blocked, _vt_cand, _vt_guard, _vt_n,
        _vt_path, _vt_ver, bundle, c, calib_mod, col,
        cols, compute_default_inputs, current_df, d_ev, disp, domain6,
        e, ev, evidence_mod, evr, fixed, friendly_error,
        front, get_bundle, get_physics_guard, i, insight_mod, log_event,
        melt_constraints, n, obj_cfg, pareto_row_support, pd, pg_mod,
        pred_rename, random_pareto_search, rename, render_tab_header, s, s1,
        s2, s3, s4, schema, sd, search_domain_disp,
        show_cols, spec, st, stats, support_label, t,
        trainable_optimization_objectives, use_demo, v, vtrack_mod, win, zh,
    ) = tuple(ns.get(_n) for _n in _NEEDS)
    render_tab_header("tab6", CTX, "多目标工艺逆向设计")
    if get_bundle() is None:
        st.warning("请先训练模型。")
    elif len(trainable_optimization_objectives(get_bundle(), obj_cfg)) < 2:
        st.info("当前运行已生成过程模型，但没有满足多目标涂层性能寻优的条件。"
                "需补充涂层性能实测数据（如孔隙率、结合强度、耦合腐蚀指标），训练性能层，"
                "并对至少两个已训练的目标设定最大化或最小化方向；当前不会生成 Pareto 方案。")
        st.caption("本次仍可在 ③ 查看过程层交叉验证，⑤ 查看特征贡献，⑥ 查看数据洞察，⑧ 下载结果包。")
    else:
        bundle = get_bundle()
        if use_demo:
            pass  # 演示数据标记已常驻顶部状态行，页内不再重复

        _active_objectives = trainable_optimization_objectives(bundle, obj_cfg)
        st.markdown('<div class="flow-wrap">' + "".join(
            f'<div class="flow-card"><h4>{zh(_name)}</h4>'
            f'<p>{"↑ 最大化" if _direction == "maximize" else "↓ 最小化"}</p></div>'
            for _name, _direction in _active_objectives.items()) + "</div>",
            unsafe_allow_html=True)
        _available_constraints = (set(bundle.get("stage2_models") or {}) |
                                  set(bundle.get("stage3_models") or {}) |
                                  set(schema.get("process_inputs") or {}) |
                                  set(schema.get("structure_inputs") or {}))
        _active_constraints = {name: spec for name, spec in
                               (obj_cfg.get("constraints") or {}).items()
                               if name in _available_constraints}
        _skipped_constraints = set(obj_cfg.get("constraints") or {}) - set(_active_constraints)
        if _active_constraints:
            st.caption("当前可执行工程约束：" + "；".join(
                f"{zh(name)} " + "、".join(f"{'≥' if bound == 'min' else '≤'} {value:g}"
                                         for bound, value in spec.items() if bound in ('min', 'max'))
                for name, spec in _active_constraints.items()))
        if _skipped_constraints:
            st.warning("以下工程约束没有对应输入或预测模型，已跳过：" +
                       "、".join(zh(c) for c in sorted(_skipped_constraints)))

        # V1.3.2：固定结构参数默认值同样优先使用当前训练数据中位数，避免默认即外推
        _defaults_opt = compute_default_inputs(schema, current_df())
        fixed = {}
        _section("固定喷枪结构参数")
        cols = st.columns(3)
        for i, (col, spec) in enumerate(schema["structure_inputs"].items()):
            if spec.get("categorical") or "min" not in spec or "max" not in spec:
                continue
            fixed[col] = cols[i % 3].number_input(
                zh(col),
                min_value=float(spec["min"]), max_value=float(spec["max"]),
                value=float(_defaults_opt[col]),
                key="opt_" + col)

        n = st.slider("全局候选工艺点数量", 500, 5000, 2500, 500)
        st.caption("候选点越多，搜索越充分，但计算时间会增加。")

        # V1.3.2：优化搜索域选择——默认在训练数据支持域内寻优，杜绝默认无提示外推测优
        search_domain_disp = st.radio(
            "优化搜索域",
            ["当前训练数据支持域（默认）", "设备允许可行域（探索性，存在外推风险）"],
            index=0, horizontal=False,
            help="训练数据支持域：全部候选点位于模型训练数据覆盖范围内，无外推；"
                 "设备允许可行域：候选点扩展到设备允许范围，仅用于探索性分析。")
        sd = "device" if search_domain_disp.startswith("设备") else "training"
        if sd == "device":
            st.warning("已选择设备允许可行域（探索性）：部分候选点将位于训练数据覆盖范围之外，"
                       "属于外推预测。所有外推候选方案会被明确标记“存在外推风险”，请谨慎解读。")
        else:
            st.caption("当前在训练数据支持域内寻优：所有候选方案均位于模型训练数据覆盖范围内，不产生外推。")

        # V1.4 spec 27/28：可选熔融状态约束（默认关闭；不假设熔融越高越好）
        melt_constraints = {}
        if bundle.get("stage15_enabled") and bundle.get("stage15_models"):
            with st.expander("熔融状态约束（可选，默认关闭）"):
                st.caption("平台不假设“熔融越高越好”——过热、飞溅、破碎同样可能降低涂层质量；"
                           "如需寻找适宜熔融状态窗口，建议同时设置下限与过热风险上限。")
                if st.checkbox("启用熔融状态约束", key="opt_melt_enable"):
                    _m15m = bundle["stage15_models"]
                    if "melting_index" in _m15m:
                        _mi = st.slider("熔融指数下限（melting_index ≥ x）", 0.0, 2.0, 0.6, 0.05, key="opt_mi")
                        melt_constraints["melting_index"] = {"min": float(_mi)}
                    if "melting_fraction_pct" in _m15m:
                        _mf = st.slider("熔融比例下限（melting_fraction_pct ≥ x，%）", 0.0, 100.0, 60.0, 5.0, key="opt_mf")
                        melt_constraints["melting_fraction_pct"] = {"min": float(_mf)}
                    if "overheating_risk" in _m15m:
                        _oh = st.slider("过热风险上限（overheating_risk ≤ x）", 0.0, 1.0, 0.5, 0.05, key="opt_oh")
                        melt_constraints["overheating_risk"] = {"max": float(_oh)}

        # 结果按「模式 + 分析 + 模型」绑定存入会话。V1.10 把结果和「导出验证任务单」都放在
        # 按钮分支里：一点导出页面就刷新，按钮分支不再执行，结果消失，任务单也导不出来。
        _opt_sig = (MODE_ID, ACTIVE_QUICK_ID, bundle.get("model_version"))
        if st.button("开始多目标逆向寻优", type="primary", icon=":material/explore:"):
            with st.spinner("正在搜索 Pareto 工艺窗口..."):
                _obj_call = {"objectives": _active_objectives,
                             "constraints": {**_active_constraints, **melt_constraints}}
                # V1.9.1（B1）：物理关不可用 → 不运行优化（审查失败即关闭，不静默回退）
                _pg_failed = None
                try:
                    _pg_opt = get_physics_guard(bundle)
                except Exception as _e_pg:  # noqa: BLE001 —— 任何构建异常都视为物理关不可用
                    _pg_failed = f"{type(_e_pg).__name__}: {_e_pg}"
                    log_event("physics_guard_error", f"optimize: {_e_pg}")
                if _pg_failed is not None:
                    st.error("物理边界约束控制器不可用，逆向寻优**已停止**——"
                             "不运行无物理关的多目标优化。原因：`" + _pg_failed + "`。"
                             "详细错误见 `outputs/logs/` 下最新日志（physics_guard_error 条目）。")
                    front, stats = pd.DataFrame(), {"physics_unavailable": True}
                else:
                    front, stats = random_pareto_search(
                        bundle, schema, _obj_call, fixed_values=fixed, n_candidates=n,
                        return_stats=True, search_domain=sd, physics_guard=_pg_opt)
                    if not front.empty:
                        PARETO_OUT.parent.mkdir(parents=True, exist_ok=True)
                        front.to_excel(PARETO_OUT, index=False)
            st.session_state["opt_result"] = {"sig": _opt_sig, "front": front, "stats": stats,
                                              "domain": sd}
        _opt_res = st.session_state.get("opt_result")
        if _opt_res and _opt_res.get("sig") == _opt_sig:
            front, stats, sd = _opt_res["front"], _opt_res["stats"], _opt_res["domain"]
            if stats.get("n_physics_rejected"):
                st.info(f"物理边界审查：{stats['n_physics_rejected']} 个候选工况因输入不可行或预测违反"
                        f"物理硬约束被剔除；{stats.get('n_physics_projected', 0)} 个候选的个别预测小幅越界"
                        "已投影回边界（规则版本 " + str(stats.get("physics_rule_version")) + "）。")
            if front.empty:
                if stats.get("physics_unavailable"):
                    pass  # 物理关不可用的专用错误已在上方显示，不再显示误导性的"放宽约束"提示
                else:
                    st.error("没有找到满足当前约束的候选点，请放宽约束或扩大参数范围。")
            else:
                if sd == "device":
                    s1, s2, s3, s4 = st.columns(4)
                else:
                    s1, s2, s3 = st.columns(3)
                s1.metric("本次搜索候选点数量", stats["n_candidates"])
                s2.metric("满足工程约束点数量", stats["n_feasible"])
                s3.metric("Pareto 非支配方案数量", stats["n_pareto"])
                if sd == "device":
                    s4.metric("标记外推风险方案数", stats.get("n_extrap", 0))

                _section("Pareto 非支配工艺方案")
                # 优化目标不固定（文献 / 快速运行由用户指定），都要出现在方案表里
                _pinputs = [c for c in schema["process_inputs"] if c in front.columns]
                _opt_pred_cols = ["pred_porosity_pct", "pred_bond_strength_MPa",
                                  "pred_coupled_damage_rate", "pred_deposition_efficiency_pct"]
                _opt_pred_cols += [f"pred_{t}" for t in _active_objectives
                                   if f"pred_{t}" not in _opt_pred_cols]
                show_cols = _pinputs + [c for c in _opt_pred_cols if c in front.columns]
                disp = front[show_cols].copy()
                pred_rename = {
                    "pred_porosity_pct": "预测孔隙率（%）",
                    "pred_bond_strength_MPa": "预测结合强度（MPa）",
                    "pred_coupled_damage_rate": "预测耦合损伤",
                    "pred_deposition_efficiency_pct": "预测沉积效率（%）",
                }
                rename = {c: zh(c) for c in _pinputs}
                rename.update({c: f"预测{zh(c[len('pred_'):])}" for c in disp.columns
                               if c.startswith("pred_")})
                rename.update({k: v for k, v in pred_rename.items() if k in disp.columns})
                disp = disp.rename(columns=rename).round(2)
                disp.insert(0, "方案编号", range(1, len(disp) + 1))
                domain6 = bundle.get("training_domain") or {}
                if domain6:
                    disp.insert(1, "数据支持状态", [
                        support_label(pareto_row_support(
                            {c: front.iloc[i][c] for c in _pinputs}, domain6))
                        for i in range(len(disp))])
                # V1.3.2：设备允许域模式下展示逐方案外推风险标记
                if "extrapolation_risk" in front.columns:
                    disp.insert(2 if domain6 else 1, "外推风险",
                                list(front["extrapolation_risk"]))
                st.dataframe(disp.head(30), width="stretch")

                _section("Pareto 工艺参数范围")
                win = []
                for c in _pinputs:
                    s = front[c]
                    win.append({"工艺参数": zh(c),
                                "最小值": round(float(s.min()), 2),
                                "最大值": round(float(s.max()), 2),
                                "中位数": round(float(s.median()), 2)})
                st.dataframe(pd.DataFrame(win), width="stretch", hide_index=True)
                if sd == "training":
                    st.caption("以上为当前模型与当前约束条件下的 Pareto 工艺参数范围。"
                               "本次搜索域为当前训练数据支持域，全部方案均无外推。")
                else:
                    st.caption("以上为当前模型与当前约束条件下的 Pareto 工艺参数范围。"
                               "本次搜索域为设备允许可行域（探索性），标记“存在外推风险”的方案为外推预测结果。")

                # V1.5 spec 四十二/四十三 + V1.6 四段式：Pareto 证据支持收进次级证据区
                d_ev = current_df()
                if d_ev is not None:
                    ev = insight_mod.pareto_evidence(front, d_ev, bundle.get("training_domain") or {},
                                                     bundle, list(schema["process_inputs"].keys()),
                                                     max_rows=10)
                    if len(ev):
                        with st.expander("次级证据：Pareto 方案证据支持（数据支持度 / 邻近实验 / 不确定性）",
                                         expanded=False):
                            st.dataframe(ev, width="stretch", hide_index=True)
                            st.caption("数据支持程度与邻近实验来自训练数据（直接观测）；预测不确定性为模型输出"
                                       "（模型推断）；证据不包含材料机理判断。")
                            with st.expander("为什么推荐这个点（逐方案推荐依据）", expanded=False):
                                for _i, evr in ev.iterrows():
                                    st.markdown(f"**{evr['方案']}**")
                                    st.caption(insight_mod.recommendation_basis(evr))
                                    st.markdown("---")

                st.caption(f"结果已自动导出：{PARETO_OUT.name}")

                # ---------------- V1.7 · L2 联动：导出验证任务单（推荐即命中入口） ----------------
                st.markdown("---")
                with st.container(border=True, key=_card()):
                    _section("导出验证任务单（L2 推荐-验证闭环第 1 步）")
                    st.caption("从前沿取 Top-N 推荐候选生成实验任务单（输入参数已预填、状态/缺陷/性能列"
                               "留空待实验填写、experiment_id 按 REC- 编号）。实验完成后回「⑥ 数据洞察 → "
                               "推荐-验证闭环」上传判定命中率；任务单格式与平台数据模板同构，也可在"
                               "「② 数据管理」直接并入训练数据。")
                    _vt_n = st.number_input("导出候选数（Top N）", 3, 20, 8, key="vt_n")
                    if st.button("导出验证任务单", key="vt_export", icon=":material/assignment:"):
                        try:
                            # V1.9.1（B2.5/D4）：验证任务单属「发布类」——候选先过物理关；
                            # 物理关不可用时不导出（审查失败即关闭）。
                            try:
                                _vt_guard = get_physics_guard(bundle)
                            except Exception as _e_pg:
                                raise pg_mod.PhysicsGuardUnavailable(
                                    f"{type(_e_pg).__name__}: {_e_pg}") from _e_pg
                            _vt_path, _vt_ver, _vt_cand, _vt_blocked = \
                                vtrack_mod.export_validation_sheet(
                                    front, schema, n_top=int(_vt_n), bundle=bundle,
                                    demo=use_demo, physics_guard=_vt_guard)
                            if _vt_blocked:
                                st.warning(f"物理关拦截：{_vt_blocked} 个候选方案因违反物理硬约束"
                                           "未进入任务单（不发布未经物理审查的推荐方案）。")
                            st.success(f"验证任务单已导出：{_vt_path.name}")
                            st.caption(f"版本号 {_vt_ver} ｜ 实际导出 {len(_vt_cand)} 个候选"
                                       + (f"（前沿共 {len(front)} 个方案，请求 Top {_vt_n}）"
                                          if len(_vt_cand) < _vt_n else "")
                                       + f" ｜ 候选预测存档：outputs/validation/candidates_{_vt_ver}.csv（判定基准）。")
                            with open(_vt_path, "rb") as _f:
                                st.download_button("下载验证任务单（Excel）", _f,
                                                   file_name=_vt_path.name,
                                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                                   key="vt_download", on_click="ignore",
                                                   icon=":material/download:")
                            _cal_f = calib_mod.load_factors()
                            st.caption(("σ 已按 L1 校准因子修正（k 见 ③ 模型训练 → L1）。"
                                        if _cal_f else "当前无 L1 校准文件，σ 因子=1；"
                                        "建议先运行校准使命中判定更可信。"))
                            if use_demo:
                                evidence_mod.demo_banner()
                        except Exception as e:
                            st.error(friendly_error(e, current_df(), schema))
    _loc = locals()
    ns.update({_k: _loc[_k] for _k in _STORES if _k in _loc})
