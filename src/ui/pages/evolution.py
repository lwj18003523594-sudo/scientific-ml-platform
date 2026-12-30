# -*- coding: utf-8 -*-
"""等离子喷涂（送粉 APS / 送丝 PTWA）颗粒与液滴全过程物理演化工作台（V3.4.1）。

覆盖五阶段耦合机理：
  ① 电弧气相射流与冷空气卷吸衰减 → ② 送粉注入或送丝气动剥离二次雾化及曳力加速 →
  ③ 径向非等温传热（T_surf / T_core）、固液潜热相变与表面沸腾蒸发自限 →
  ④ 基体撞击黏性-毛细-快速凝固耦合扁平铺展与飞溅判据 → ⑤ 多约束工艺窗口与归因诊断。
"""
from __future__ import annotations

import io
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core.spray_evolution import (
    FEEDING_MODES,
    GAS_REF_STANDARDS,
    POWDER_LIBRARY,
    PowderSpec,
    TORCH_PRESETS,
    calibrate_torch_parameters,
    estimate_arc_voltage,
    generate_multistage_benchmark_dataset,
    simulate_particle_evolution,
    trajectory_dataframe,
)

from .. import components as C
from ..theme.plotly_theme import colors as theme_colors, template as plotly_template
from . import common as K


def _query_ml_models(run_id: str | None, params_row: dict) -> dict:
    """只读查询指定运行下已训练的数据模型在当前工艺条件下的预测值。"""
    if not run_id:
        return {}
    try:
        from src.core.packages import resolve_path
        from .predict import _model
        pk = K.ledger().q("SELECT target, path FROM packages WHERE run_id=?", (run_id,))
        ws = str(K.workspace().root)
        out = {}
        for rec in pk:
            p = resolve_path(str(rec["path"]), ws)
            if not p.exists():
                continue
            lm = _model(str(p), ws)
            row = {}
            for c, (lo, hi) in lm.training_ranges().items():
                row[c] = float(params_row.get(c, (float(lo) + float(hi)) / 2.0))
            for c in lm.manifest["feature_contract"]["categorical"]:
                levels = lm.manifest["feature_contract"]["categories"].get(c, [])
                if c in params_row and params_row[c] in levels:
                    row[c] = params_row[c]
                elif levels:
                    row[c] = levels[0]
            res = lm.predict(pd.DataFrame([row]))
            tab = res["table"].iloc[0]
            if tab.get("shown"):
                out[rec["target"]] = {
                    "pred": float(tab["prediction"]),
                    "lo": float(tab["lower"]) if pd.notna(tab.get("lower")) else None,
                    "hi": float(tab["upper"]) if pd.notna(tab.get("upper")) else None,
                    "domain": str(tab.get("domain", "")),
                    "unit": lm.manifest.get("unit") or K.col_unit(rec["target"]),
                }
        return out
    except Exception:  # noqa: BLE001
        return {}


def _smart_marker_positions(pts: list[tuple[str, float, float]], y_span: float) -> dict[str, str]:
    """为相图散点分配水平侧翼标签方位，避开垂直误差棒与边界，确保零遮挡。"""
    ordered = sorted(pts, key=lambda item: item[2])
    pos: dict[str, str] = {}
    crowded = False
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            if abs(ordered[i][1] - ordered[j][1]) < 16.0 and abs(ordered[i][2] - ordered[j][2]) < 0.22 * max(y_span, 0.3):
                crowded = True
    if crowded:
        alt = ["middle right", "middle left", "middle right"]
        for idx, (tag, xv, _) in enumerate(ordered):
            if xv > 88.0:
                pos[tag] = "middle left"
            elif xv < 14.0:
                pos[tag] = "middle right"
            else:
                pos[tag] = alt[idx % 3]
    else:
        for tag, xv, _ in ordered:
            pos[tag] = "middle left" if xv > 82.0 else "middle right"
    return pos


def _active_domain_supports_spray() -> tuple[bool, str | None]:
    """排雷 F：检查当前选中的 ML 分析或流程草稿是否属于非热喷涂领域（如 laval_2d_cold），若是则给出友好引导卡片而非抛错。"""
    from src.core.domain_config import load_domain

    flow_obj = st.session_state.get("ml.flow") or st.session_state.get("flow")
    if isinstance(flow_obj, dict) and flow_obj.get("domain"):
        try:
            dom = load_domain(str(flow_obj["domain"]))
            if not dom.supports_spray_evolution:
                return False, dom.id
        except Exception:  # noqa: BLE001
            pass

    rid = st.session_state.get("ml.res_run") or st.session_state.get("res_run")
    if not rid:
        rs = K.finished_runs(1)
        rid = rs[0]["id"] if rs else None
    if not rid:
        return True, None
    try:
        _, man = K.read_run(rid)
        dom_name = (man or {}).get("domain") or ((man or {}).get("config") or {}).get("domain")
        if dom_name:
            dom = load_domain(str(dom_name))
            return bool(dom.supports_spray_evolution), dom.id
    except Exception:  # noqa: BLE001
        pass
    return True, None


def render(expert: bool = False):
    C.page_header(
        "等离子喷涂物理演化",
        "送粉 APS 与送丝 PTWA 双模式实时推演。",
        eyebrow="PLASMA SPRAY PHYSICS · APS / PTWA",
    )
    spray_ok, cur_dom_id = _active_domain_supports_spray()
    if not spray_ok:
        C.notice(
            f"当前最近一次机器学习分析属于「{K.domain_label(cur_dom_id or 'generic')}」领域，不包含热喷涂颗粒相变与铺展特征。",
            "平台已自动禁用跨领域的颗粒演化模型锚定，防止物理量纲错配报错。",
            "下方仍可独立推演 19 种标准粉末与 10 种丝材的受热、熔化与铺展演化过程。",
            "info",
        )

    # ---------------- 1. 送粉 / 送丝双模切换与工艺控制区 ----------------
    with C.sheet("evo_controls"):
        mode_choice = st.segmented_control(
            "工艺模式",
            options=["powder", "wire"],
            default="powder",
            format_func=lambda m: (
                "送粉 APS（19 种粉末）"
                if m == "powder"
                else "送丝 PTWA（10 种丝材）"
            ),
            key="evo_feedstock_mode",
            label_visibility="collapsed",
            required=True,
        ) or "powder"
        is_wire_mode = (mode_choice == "wire")

        if is_wire_mode:
            avail_materials = [k for k, sp in POWDER_LIBRARY.items() if sp.wire_capable] + ["CUSTOM"]
            avail_torches = ["PTWA_Gun", "TriplexPro", "SG100", "F4_MB"]
            avail_feedings = ["wire_arc"]
        else:
            avail_materials = list(POWDER_LIBRARY) + ["CUSTOM"]
            avail_torches = ["9MB", "TriplexPro", "F4_MB", "SG100", "DAPJet"]
            avail_feedings = [k for k, cfg in FEEDING_MODES.items() if cfg["kind"] == "powder"]

        c_mat, c_gun, c_feed = st.columns([1.35, 1.15, 1.15])
        with c_mat:
            pkey = st.selectbox(
                "丝材体系" if is_wire_mode else "粉末材料",
                avail_materials,
                format_func=lambda k: "自定义物性…" if k == "CUSTOM" else POWDER_LIBRARY[k].name_zh,
                placeholder="请选择材料",
                key="evo_mat_wire" if is_wire_mode else "evo_powder",
            ) or avail_materials[0]
        with c_gun:
            tkey = st.selectbox(
                "喷枪构型",
                avail_torches,
                format_func=lambda k: TORCH_PRESETS[k]["label"],
                placeholder="请选择喷枪",
                key="evo_torch_wire" if is_wire_mode else "evo_torch",
            ) or avail_torches[0]
        with c_feed:
            fkey = st.selectbox(
                "雾化方式" if is_wire_mode else "注入方式",
                avail_feedings,
                format_func=lambda k: FEEDING_MODES[k]["label"],
                placeholder="请选择注入方式",
                key="evo_feed_wire" if is_wire_mode else "evo_feeding",
            ) or avail_feedings[0]

        default_base_key = "Fe08C_PTWA" if is_wire_mode else "8YSZ"
        base_p = POWDER_LIBRARY[default_base_key] if pkey == "CUSTOM" else POWDER_LIBRARY[pkey]
        if pkey == "CUSTOM":
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            tm_c = m1.number_input("熔点 (°C)", min_value=300.0, max_value=4000.0, value=1650.0 if is_wire_mode else 2050.0, step=20.0, key="evo_c_tm")
            tdeg_c = m2.number_input("沸点 (°C)", min_value=600.0, max_value=5000.0, value=2950.0, step=50.0, key="evo_c_tdeg")
            rho_c = m3.number_input("密度 (kg/m³)", min_value=1000.0, max_value=18000.0, value=7800.0 if is_wire_mode else 4500.0, step=100.0, key="evo_c_rho")
            cp_c = m4.number_input("比热 (J/kg·K)", min_value=150.0, max_value=2200.0, value=520.0 if is_wire_mode else 800.0, step=20.0, key="evo_c_cp")
            kp_c = m5.number_input("导热 (W/m·K)", min_value=0.5, max_value=200.0, value=25.0 if is_wire_mode else 6.0, step=1.0, key="evo_c_kp")
            lm_c = m6.number_input("潜热 (kJ/kg)", min_value=50.0, max_value=2500.0, value=300.0 if is_wire_mode else 650.0, step=25.0, key="evo_c_lm")
            powder = PowderSpec(
                "CUSTOM",
                "自定义丝材" if is_wire_mode else "自定义粉末",
                "自定义",
                "Custom",
                float(rho_c),
                float(tm_c),
                float(max(tdeg_c, tm_c + 200.0)),
                float(cp_c),
                float(kp_c),
                float(lm_c) * 1000.0,
                5.5e6,
                0.065,
                0.008 if is_wire_mode else 0.035,
                1.45 if is_wire_mode else 0.75,
                0.55 if is_wire_mode else 0.78,
                18.0,
                38.0,
                62.0,
                720.0 if is_wire_mode else 600.0,
                bool(is_wire_mode),
                "按自定义热物性参数执行推演。",
            )
        else:
            powder = base_p
            C.caption(
                f"{powder.formula} · 熔点 {powder.melting_temp_C:.0f} °C · 沸点 {powder.degradation_temp_C:.0f} °C · "
                f"密度 {powder.density_kg_m3:.0f} kg/m³ · 导热 {powder.thermal_cond_W_mK:.1f} W/(m·K)"
            )

        p1, p2, p3, p4 = st.columns(4, gap="medium")
        s_sfx = "_w" if is_wire_mode else "_p"
        with p1:
            cur_A = C.param_slider_input("弧电流 (A)", 220, 800, 380 if is_wire_mode else 630, 1, key=f"evo_I{s_sfx}")
        with p2:
            ar_slpm = C.param_slider_input("Ar 主气 (L/min)", 20.0, 85.0, 48.0 if is_wire_mode else 42.0, 0.5, key=f"evo_Ar{s_sfx}", fmt="%.1f")
        with p3:
            h2_slpm = C.param_slider_input("H₂ 辅气 (L/min)", 0.0, 20.0, 4.0 if is_wire_mode else 12.0, 0.5, key=f"evo_H2{s_sfx}", fmt="%.1f")
        with p4:
            dist_mm = C.param_slider_input("喷涂距离 (mm)", 55.0, 190.0, 100.0 if is_wire_mode else 115.0, 1.0, key=f"evo_L{s_sfx}", fmt="%.1f")

        wire_diam = 1.6
        wire_feed = 3.2
        atom_gas = 150.0
        d10 = float(powder.default_d10_um)
        d50 = float(powder.default_d50_um)
        d90 = float(powder.default_d90_um)
        feed_rate = 30.0
        carrier_slpm = 3.5

        if is_wire_mode:
            C.caption("送丝与雾化控制参数")
            w1, w2, w3 = st.columns(3, gap="medium")
            with w1:
                wire_diam = C.param_slider_input("丝径 (mm)", 0.8, 3.2, 1.6, 0.1, key="evo_wire_d", fmt="%.1f")
            with w2:
                wire_feed = C.param_slider_input("送丝速度 (m/min)", 0.8, 8.0, 3.2, 0.1, key="evo_wire_v", fmt="%.1f")
            with w3:
                atom_gas = C.param_slider_input("雾化气 (L/min)", 50.0, 260.0, 150.0, 1.0, key="evo_atom_gas", fmt="%.1f")

        with st.expander("高级参数与物性说明", expanded=False):
            if pkey != "CUSTOM":
                C.caption(
                    f"比热 {powder.specific_heat_J_kgK:.0f} J/(kg·K) · 熔化潜热 {powder.latent_heat_J_kg / 1e3:.0f} kJ/kg。{powder.note_zh}"
                )
            if not is_wire_mode:
                g1, g2, g3, g4 = st.columns(4, gap="medium")
                d10 = g1.number_input("细粉 d10 (μm)", 3.0, 120.0, float(powder.default_d10_um), step=0.5, key=f"evo_d10_{pkey}")
                d50 = g2.number_input("中位 d50 (μm)", 5.0, 150.0, float(powder.default_d50_um), step=0.5, key=f"evo_d50_{pkey}")
                d90 = g3.number_input("粗粉 d90 (μm)", 8.0, 200.0, float(powder.default_d90_um), step=0.5, key=f"evo_d90_{pkey}")
                with g4:
                    feed_rate = float(C.param_slider_input("送粉率 (g/min)", 5.0, 90.0, 30.0, 0.5, key="evo_feedrate", fmt="%.1f"))
                h1, h2c, h3, h4 = st.columns(4, gap="medium")
                with h1:
                    n2_slpm = C.param_slider_input("N₂ (L/min)", 0.0, 40.0, 0.0, 0.5, key="evo_N2", fmt="%.1f")
                with h2c:
                    he_slpm = C.param_slider_input("He (L/min)", 0.0, 60.0, 0.0, 0.5, key="evo_He", fmt="%.1f")
                with h3:
                    carrier_slpm = C.param_slider_input("载气 (L/min)", 1.5, 10.0, 3.5, 0.1, key="evo_carrier", fmt="%.1f")
                with h4:
                    sub_T = C.param_slider_input("基体预热 (°C)", 25, 400, 180, 1, key="evo_Tsub")
            else:
                h1, h2c, h4 = st.columns(3, gap="medium")
                with h1:
                    n2_slpm = C.param_slider_input("N₂ (L/min)", 0.0, 40.0, 0.0, 0.5, key="evo_N2", fmt="%.1f")
                with h2c:
                    he_slpm = C.param_slider_input("He (L/min)", 0.0, 60.0, 0.0, 0.5, key="evo_He", fmt="%.1f")
                with h4:
                    sub_T = C.param_slider_input("基体预热 (°C)", 25, 400, 180, 1, key="evo_Tsub")
            auto_u = estimate_arc_voltage(cur_A, ar_slpm, h2_slpm, n2_slpm, he_slpm, tkey)
            u_col1, u_col2 = st.columns([1.0, 1.55], gap="medium")
            manual_u = u_col1.number_input("炬端电压 (V，0 = 自动估算)", 0.0, 130.0, 0.0, step=0.5, key="evo_U")
            ref_key = u_col2.selectbox(
                "气体流量参考标准态",
                options=list(GAS_REF_STANDARDS),
                format_func=lambda k: GAS_REF_STANDARDS[k]["label"],
                key="evo_gas_ref_std",
            ) or next(iter(GAS_REF_STANDARDS))
            if ref_key == "CUSTOM":
                rc1, rc2 = st.columns(2, gap="medium")
                gas_ref_t = float(rc1.number_input("自定义参考温度 (°C)", -20.0, 60.0, 20.0, step=0.5, key="evo_gas_ref_t_custom"))
                gas_ref_kpa = float(rc2.number_input("自定义参考气压 (kPa)", 50.0, 120.0, 101.325, step=0.1, format="%.3f", key="evo_gas_ref_p_custom"))
                gas_ref_p_pa = gas_ref_kpa * 1000.0
            else:
                gas_ref_t = float(GAS_REF_STANDARDS[ref_key]["temp_C"])
                gas_ref_p_pa = float(GAS_REF_STANDARDS[ref_key]["pressure_Pa"])
            voltage_V = float(manual_u) if manual_u > 10.0 else auto_u

        # 可选联动已训练数据模型
        runs = [r["id"] for r in K.finished_runs(20)]
        use_ml = False
        sel_run = None
        if runs:
            mcol1, mcol2 = st.columns([1.5, 2.5], vertical_alignment="center")
            with mcol1:
                use_ml = st.toggle("联动已训练数据模型对照", value=False, key="evo_use_ml")
            with mcol2:
                if use_ml:
                    sel_run = st.selectbox("历史分析记录", runs, format_func=K.run_label,
                                           placeholder="请选择历史分析", key="evo_ml_run")

    ml_preds = {}
    ml_anchor = None
    if spray_ok and use_ml and sel_run:
        ml_preds = _query_ml_models(sel_run, {
            "arc_current_A": cur_A,
            "Ar_flow_slpm": ar_slpm,
            "H2_flow_slpm": h2_slpm,
            "N2_flow_slpm": n2_slpm,
            "He_flow_slpm": he_slpm,
            "powder_feed_g_min": feed_rate,
            "spray_distance_mm": dist_mm,
            "powder_d50_um": d50,
            "substrate_temperature_C": sub_T,
            "plume_y_mm": 0.0,
            "powder_type": pkey,
            "feeding_type": "Internal" if fkey == "internal" else "External",
        })
        ml_anchor = {
            k: ml_preds[k]["pred"]
            for k in ("particle_velocity_m_s", "particle_temperature_C")
            if k in ml_preds
        }

    if not is_wire_mode:
        d10, d50, d90 = sorted((float(d10), float(d50), float(d90)))
    cal_state_key = f"evo_cal_{tkey}_{fkey}"
    active_cal = st.session_state.get(cal_state_key)
    dpv_tmin_cur = float(st.session_state.get("evo_dpv_tmin", 1400))
    dpv_fov_cur = float(st.session_state.get("evo_dpv_fov", 2.8))
    sim = simulate_particle_evolution(
        powder,
        torch_key=tkey,
        feeding_mode=fkey,
        arc_current_A=cur_A,
        arc_voltage_V=voltage_V,
        ar_flow_slpm=ar_slpm,
        h2_flow_slpm=h2_slpm,
        n2_flow_slpm=n2_slpm,
        he_flow_slpm=he_slpm,
        gas_ref_temp_C=float(gas_ref_t),
        gas_ref_pressure_Pa=float(gas_ref_p_pa),
        carrier_gas_slpm=carrier_slpm,
        powder_feed_g_min=feed_rate,
        d10_um=d10,
        d50_um=d50,
        d90_um=d90,
        wire_diameter_mm=wire_diam,
        wire_feed_m_min=wire_feed,
        atomizing_gas_slpm=atom_gas,
        spray_distance_mm=dist_mm,
        substrate_temp_C=sub_T,
        ml_anchor=ml_anchor,
        dpv_T_min_C=dpv_tmin_cur,
        dpv_fov_mm=dpv_fov_cur,
        calibration=active_cal,
    )

    pl = sim["plasma"]
    imp10 = sim["impacts"]["d10"]
    imp50 = sim["impacts"]["d50"]
    imp90 = sim["impacts"]["d90"]
    ct = sim["coating_tendency"]
    win = ct["recommended_distance_window_mm"]
    wire_info = sim.get("wire_info")

    # 实时记录上一次推演快照，向研究者直观反馈参数调整前后的物理量同步变化
    cur_snap = {
        "sig": (mode_choice, pkey, tkey, fkey, cur_A, ar_slpm, h2_slpm, n2_slpm, he_slpm, carrier_slpm,
                dist_mm, wire_diam, wire_feed, atom_gas, d10, d50, d90, feed_rate, sub_T, round(voltage_V, 2)),
        "P_eff": pl["effective_power_kW"],
        "T50": imp50["impact_temp_C"],
        "v50": imp50["impact_velocity_m_s"],
        "fm50": imp50["melt_fraction_pct"],
        "xi50": imp50["spread_factor"],
    }
    prev_snap = st.session_state.get("_evo_prev_snap")
    if prev_snap and prev_snap["sig"] != cur_snap["sig"]:
        dT = cur_snap["T50"] - prev_snap["T50"]
        dv = cur_snap["v50"] - prev_snap["v50"]
        dxi = cur_snap["xi50"] - prev_snap["xi50"]
        C.caption(f"参数已同步：ΔT {dT:+.0f} °C · Δv {dv:+.0f} m/s · Δξ {dxi:+.2f}")
    st.session_state["_evo_prev_snap"] = cur_snap

    if is_wire_mode and wire_info:
        C.caption(
            f"送丝雾化：We_g = {wire_info['We_gas']:.0f} · 液滴谱 {wire_info['d10_um']:.0f}/{wire_info['d50_um']:.0f}/{wire_info['d90_um']:.0f} μm · "
            f"质量送进率 {wire_info['mass_feed_g_min']:.1f} g/min"
        )

    # ---------------- 2. 五阶段核心演化概览条与三维实时交互视窗 ----------------
    xi_lo50, xi_hi50 = imp50["spread_factor_band"]
    C.evo_flow_banner([
        ("bolt", "① 电弧射流", f"{pl['effective_power_kW']:.1f} kW",
         f"η={pl['thermal_efficiency']*100:.0f}% · 喷口 ~{pl['exit_temp_C']:.0f} °C"),
        ("flight_takeoff", "② 雾化加速" if is_wire_mode else "② 横流穿透",
         f"{imp50['impact_velocity_m_s']:.0f} m/s",
         f"驻留 {imp50['flight_time_ms']:.2f} ms"),
        ("local_fire_department", "③ 核壳相变", f"{imp50['melt_fraction_pct']:.0f}% ({imp50['internal_state_code']})",
         f"表 {round(imp50['surface_temp_C'], -1):.0f}±{imp50['surface_temp_unc_C']} °C"),
        ("compress", "④ 撞击铺展", f"ξ = {imp50['spread_factor']:.2f}",
         f"模型带 {xi_lo50:.2f}–{xi_hi50:.2f}"),
        ("layers", "⑤ 推荐靶距", f"{win[0]:.0f}–{win[1]:.0f} mm",
         f"孔隙倾向 {ct['porosity_index_pct']:.1f}%"),
    ])

    dark = st.session_state.get("theme_mode") == "dark"
    if active_cal:
        C.caption(
            f"当前已激活 L1 实验室多工况定标态：有效热效率 η = {pl['thermal_efficiency']*100:.1f}% "
            f"（效率倍率 ×{active_cal['eta_scale']:.3f} · 势流核倍率 ×{active_cal['core_scale']:.3f} · 速度耦合 ×{active_cal['vel_scale']:.3f}）"
        )
    C.spray_animation(sim, dark=dark)

    # ---------------- 2.5 虚拟 DPV 在线探头滤波与多工况反演标定（L0 → L1 实验室定标） ----------------
    dpv = sim["virtual_dpv"]
    cw_dpv = dpv["class_weights_pct"]
    with st.expander("虚拟 DPV 在线探头视角与实验多工况标定（L0 → L1 实验室定标）", expanded=False):
        dc1, dc2 = st.columns(2, gap="medium")
        with dc1:
            C.param_slider_input("双色高温计光电触发下限 T_min (°C)", 1000, 2100, 1400, 10, key="evo_dpv_tmin")
        with dc2:
            C.param_slider_input("光学狭缝视场半宽 FOV (mm)", 1.0, 6.0, 2.8, 0.1, key="evo_dpv_fov", fmt="%.1f")
        C.caption(
            f"虚拟 DPV 表观读数：{dpv['dpv_temp_C']:.0f} °C / {dpv['dpv_vel_m_s']:.0f} m/s · "
            f"全羽流真实均值：{dpv['true_surf_temp_C']:.0f} °C / {dpv['true_vel_m_s']:.0f} m/s · "
            f"冷粗粉漏检与视场偏差：ΔT {dpv['temp_bias_C']:+.1f} °C, Δv {dpv['vel_bias_m_s']:+.1f} m/s · "
            f"触发捕获率 {dpv['capture_fraction_pct']:.1f}%（细/中/粗权重 {cw_dpv['d10']:.0f}%/{cw_dpv['d50']:.0f}%/{cw_dpv['d90']:.0f}%）"
        )
        C.heading("多工况 DPV 实测表反演标定（自动拟合并升级至 L1 定标态）")
        up_cal = st.file_uploader("可选：上传实测温速对标表（CSV 或 Excel，至少 2 行）", type=["csv", "xlsx"], key="evo_cal_up")
        default_cal_df = pd.DataFrame([
            {"弧电流_A": max(260, cur_A - 80), "Ar_L_min": ar_slpm, "H2_L_min": max(0, h2_slpm - 3), "喷距_mm": dist_mm,
             "实测温度_C": round(dpv["dpv_temp_C"] - 115.0, 0), "实测速度_m_s": round(dpv["dpv_vel_m_s"] - 22.0, 0)},
            {"弧电流_A": cur_A, "Ar_L_min": ar_slpm, "H2_L_min": h2_slpm, "喷距_mm": dist_mm,
             "实测温度_C": round(dpv["dpv_temp_C"] + 35.0, 0), "实测速度_m_s": round(dpv["dpv_vel_m_s"] + 8.0, 0)},
            {"弧电流_A": min(780, cur_A + 60), "Ar_L_min": max(22, ar_slpm - 4), "H2_L_min": min(20, h2_slpm + 2), "喷距_mm": dist_mm,
             "实测温度_C": round(dpv["dpv_temp_C"] + 125.0, 0), "实测速度_m_s": round(dpv["dpv_vel_m_s"] + 18.0, 0)},
            {"弧电流_A": cur_A, "Ar_L_min": ar_slpm, "H2_L_min": h2_slpm, "喷距_mm": min(180, dist_mm + 25),
             "实测温度_C": round(dpv["dpv_temp_C"] - 85.0, 0), "实测速度_m_s": round(dpv["dpv_vel_m_s"] - 19.0, 0)},
        ])
        if up_cal is not None:
            try:
                cal_in_df = pd.read_excel(up_cal) if up_cal.name.lower().endswith(".xlsx") else pd.read_csv(up_cal)
            except Exception as exc:  # noqa: BLE001
                C.notice("标定文件读取失败。", f"原因：{K.error_zh(exc)}。", "请检查表格编码或列名后重试。", "warn")
                cal_in_df = default_cal_df
        else:
            cal_in_df = default_cal_df
        edited_cal_df = st.data_editor(cal_in_df, num_rows="dynamic", width="stretch", key=f"evo_cal_ed_{pkey}_{tkey}")
        use_dpv_cal = st.checkbox("按虚拟 DPV 探头光学滤波模型反演（自动扣除冷颗粒漏检偏差）", value=True, key="evo_cal_dpv_chk")
        cb1, cb2 = st.columns(2)
        with cb1:
            if C.secondary("拟合喷枪标定参数并激活 L1 定标态", "evo_run_cal", icon=":material/tune:", width="stretch"):
                try:
                    cal_res = calibrate_torch_parameters(
                        edited_cal_df,
                        powder,
                        torch_key=tkey,
                        feeding_mode=fkey,
                        use_dpv_filter=use_dpv_cal,
                        dpv_T_min_C=float(st.session_state.get("evo_dpv_tmin", 1400)),
                        dpv_fov_mm=float(st.session_state.get("evo_dpv_fov", 2.8)),
                    )
                    st.session_state[cal_state_key] = cal_res["calibration"]
                    st.session_state[f"{cal_state_key}_rep"] = {
                        "before": cal_res["metrics_before"],
                        "after": cal_res["metrics_after"],
                        "comp": cal_res["comparison"],
                    }
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    C.notice("参数反演未完成。", str(exc)[:240], "请至少填写 2 组有效的实测温度或速度数值。", "warn")
        with cb2:
            if active_cal:
                if C.secondary("清除标定（恢复 L0 文献基准参数）", "evo_reset_cal", icon=":material/restart_alt:", width="stretch"):
                    st.session_state.pop(cal_state_key, None)
                    st.session_state.pop(f"{cal_state_key}_rep", None)
                    st.rerun()
        cal_rep = st.session_state.get(f"{cal_state_key}_rep")
        if cal_rep:
            mb, ma = cal_rep["before"], cal_rep["after"]
            t_msg = f"温度 RMSE：{mb['temp_rmse_C']} → {ma['temp_rmse_C']} °C" if mb.get("temp_rmse_C") is not None else ""
            v_msg = f"速度 RMSE：{mb['vel_rmse_m_s']} → {ma['vel_rmse_m_s']} m/s" if mb.get("vel_rmse_m_s") is not None else ""
            C.caption("L1 反演对标结果：" + " · ".join(x for x in (t_msg, v_msg) if x))
            C.table(cal_rep["comp"], key="evo_cal_comp_tbl")

    if ml_preds:
        parts = [
            f"{K.col_label(k)} = {v['pred']:.4g} {v['unit']}"
            + (f"（90% 区间 {v['lo']:.4g}–{v['hi']:.4g}）" if v.get("lo") is not None else "")
            for k, v in ml_preds.items()
        ]
        C.notice(
            "已联动数据模型对照。",
            "；".join(parts) + "。",
            "定量结论以分组折外检验为准。",
            "ok",
        )

    # ---------------- 3. 四幅零遮挡同步演化曲线（移除图内遮挡胶囊框，图例统一置于横轴下方） ----------------
    pal = theme_colors(dark)
    tpl = plotly_template(dark)
    z = sim["z_mm"]
    t10, t50, t90 = sim["trajectories"]["d10"], sim["trajectories"]["d50"], sim["trajectories"]["d90"]
    eff_d10, eff_d50, eff_d90 = imp10["d_um"], imp50["d_um"], imp90["d_um"]
    p_noun = "液滴" if is_wire_mode else "颗粒"
    chart_margin = dict(l=54, r=18, t=16, b=82)
    chart_legend = dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5)

    r1c1, r1c2 = st.columns(2, gap="large")
    with r1c1:
        with C.sheet("evo_fig_temp"):
            C.heading(f"{p_noun}温度演化 T(z)")
            C.caption(f"参考线：熔点 Tm = {powder.melting_temp_C:.0f} °C（虚线） · 沸点上限 {powder.degradation_temp_C:.0f} °C（点线） · 靶距 {dist_mm} mm")
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(
                x=z, y=t50["Tp_surf_C"], mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ))
            fig_t.add_trace(go.Scatter(
                x=z, y=t50["Tp_core_C"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor=pal["accent-soft"],
                name="d50 核壳温差带",
            ))
            fig_t.add_trace(go.Scatter(
                x=z, y=t10["Tp_C"], name=f"d10 ({eff_d10:.0f}μm)",
                line=dict(color=pal["warn"], width=2.0),
            ))
            fig_t.add_trace(go.Scatter(
                x=z, y=t50["Tp_C"], name=f"d50 ({eff_d50:.0f}μm)",
                line=dict(color=pal["accent"], width=3.0),
            ))
            fig_t.add_trace(go.Scatter(
                x=z, y=t90["Tp_C"], name=f"d90 ({eff_d90:.0f}μm)",
                line=dict(color=pal["ok"], width=2.0),
            ))
            fig_t.add_hline(y=powder.melting_temp_C, line_dash="dash", line_color=pal["text-2"], line_width=1.3)
            fig_t.add_hline(y=powder.degradation_temp_C, line_dash="dot", line_color=pal["stop"], line_width=1.4)
            fig_t.add_vline(x=dist_mm, line_dash="solid", line_color=pal["accent"], line_width=1.6)
            y_t_top = max(powder.degradation_temp_C * 1.14, float(t10["Tp_surf_C"].max()) * 1.14)
            fig_t.update_layout(
                template=tpl, height=370, margin=chart_margin, legend=chart_legend,
                xaxis_title="轴向喷涂距离 z (mm)", yaxis_title=f"{p_noun}温度 (°C)",
                yaxis_range=[0, y_t_top],
            )
            st.plotly_chart(fig_t, width="stretch", config={"displayModeBar": False}, key="plt_evo_t")

    with r1c2:
        with C.sheet("evo_fig_vel"):
            C.heading(f"{p_noun}飞行速度 v(z)")
            C.caption(f"当前靶距 z = {dist_mm} mm 处中位 d50 撞击速度：{imp50['impact_velocity_m_s']:.0f} m/s（竖实线）")
            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(
                x=z, y=t50["ug_m_s"], name="射流气速",
                line=dict(color=pal["text-3"], dash="dot", width=1.6),
            ))
            fig_v.add_trace(go.Scatter(
                x=z, y=t10["vp_m_s"], name=f"d10 ({eff_d10:.0f}μm)",
                line=dict(color=pal["warn"], width=2.0),
            ))
            fig_v.add_trace(go.Scatter(
                x=z, y=t50["vp_m_s"], name=f"d50 ({eff_d50:.0f}μm)",
                line=dict(color=pal["accent"], width=3.0),
            ))
            fig_v.add_trace(go.Scatter(
                x=z, y=t90["vp_m_s"], name=f"d90 ({eff_d90:.0f}μm)",
                line=dict(color=pal["ok"], width=2.0),
            ))
            fig_v.add_vline(x=dist_mm, line_dash="solid", line_color=pal["accent"], line_width=1.6)
            y_v_top = max(float(t50["ug_m_s"].max()), float(t10["vp_m_s"].max())) * 1.14
            fig_v.update_layout(
                template=tpl, height=370, margin=chart_margin, legend=chart_legend,
                xaxis_title="轴向喷涂距离 z (mm)", yaxis_title="飞行速度 (m/s)",
                yaxis_range=[0, y_v_top],
            )
            st.plotly_chart(fig_v, width="stretch", config={"displayModeBar": False}, key="plt_evo_v")

    r2c1, r2c2 = st.columns(2, gap="large")
    with r2c1:
        with C.sheet("evo_fig_melt"):
            C.heading("熔融比例与推荐靶距")
            win_fill = pal["warn-soft"] if ct["window_note"] == "low_enthalpy" else pal["ok-soft"]
            win_lbl = f"色带：最高熔融区 {win[0]:.0f}–{win[1]:.0f} mm" if ct["window_note"] == "low_enthalpy" else f"色带：推荐窗口 {win[0]:.0f}–{win[1]:.0f} mm"
            C.caption(f"{win_lbl} · 当前靶距 z = {dist_mm} mm（d50 体积熔融 {imp50['melt_fraction_pct']:.1f}%）")
            fig_m = go.Figure()
            fig_m.add_vrect(x0=win[0], x1=win[1], fillcolor=win_fill, line_width=0)
            fig_m.add_trace(go.Scatter(
                x=z, y=t10["melt_fraction"] * 100.0, name="d10 熔融度",
                line=dict(color=pal["warn"], width=2.0),
            ))
            fig_m.add_trace(go.Scatter(
                x=z, y=t50["melt_fraction"] * 100.0, name="d50 熔融度",
                line=dict(color=pal["accent"], width=3.0),
            ))
            fig_m.add_trace(go.Scatter(
                x=z, y=t90["melt_fraction"] * 100.0, name="d90 熔融度",
                line=dict(color=pal["ok"], width=2.0),
            ))
            fig_m.add_vline(x=dist_mm, line_dash="solid", line_color=pal["accent"], line_width=1.6)
            fig_m.update_layout(
                template=tpl, height=370, margin=chart_margin, legend=chart_legend,
                xaxis_title="轴向喷涂距离 z (mm)", yaxis_title="体积液相比例 χl (%)",
                yaxis_range=[-6, 110],
            )
            st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False}, key="plt_evo_m")

    with r2c2:
        with C.sheet("evo_fig_splat"):
            C.heading("撞击铺展比与多模型区间")
            C.caption("分区：<30% 未熔反弹 · 30–85% 半熔荷包蛋 · >85% 全熔铺展（误差棒为 PF–Madejski 模型区间）")
            fig_s = go.Figure()
            fig_s.add_vline(x=30, line_dash="dot", line_color=pal["stop"], line_width=1.3)
            fig_s.add_vline(x=85, line_dash="dash", line_color=pal["ok"], line_width=1.3)

            raw_pts = []
            y_all = []
            for tag in ("d10", "d50", "d90"):
                im = sim["impacts"][tag]
                xi_v = float(im["spread_factor"])
                lo_b, hi_b = im.get("spread_factor_band", (xi_v, xi_v))
                raw_pts.append((tag, float(im["melt_fraction_pct"]), xi_v))
                y_all.extend([float(lo_b), float(hi_b), xi_v])
            span_y = max(1.2, max(y_all) - min(y_all))
            y_lo = max(0.80, min(y_all) - 0.22 * span_y)
            y_hi = max(3.6, max(y_all) + 0.24 * span_y)
            lbl_pos = _smart_marker_positions(raw_pts, y_hi - y_lo)

            for tag, lbl, col_c in (
                ("d10", f"d10 ({eff_d10:.0f}μm)", pal["warn"]),
                ("d50", f"d50 ({eff_d50:.0f}μm)", pal["accent"]),
                ("d90", f"d90 ({eff_d90:.0f}μm)", pal["ok"]),
            ):
                im = sim["impacts"][tag]
                xi_val = float(im["spread_factor"])
                lo_b, hi_b = im.get("spread_factor_band", (xi_val, xi_val))
                fig_s.add_trace(go.Scatter(
                    x=[im["melt_fraction_pct"]],
                    y=[xi_val],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[max(0.0, float(hi_b) - xi_val)],
                        arrayminus=[max(0.0, xi_val - float(lo_b))],
                        color=col_c,
                        thickness=1.8,
                        width=5,
                    ),
                    mode="markers+text",
                    name=lbl,
                    text=[f"  {tag.upper()}  "],
                    textposition=lbl_pos[tag],
                    marker=dict(size=14 if tag == "d50" else 11, color=col_c, line=dict(width=1.5, color=pal["surface"])),
                ))
            fig_s.update_layout(
                template=tpl, height=370, margin=chart_margin, legend=chart_legend,
                xaxis_title="撞击瞬间体积熔融比例 χl (%)", yaxis_title="外径扁平铺展比 ξout",
                xaxis_range=[-12, 118], yaxis_range=[y_lo, y_hi],
            )
            st.plotly_chart(fig_s, width="stretch", config={"displayModeBar": False}, key="plt_evo_s")

    # ---------------- 4. 三粒径撞击铺展明细卡片与过程诊断 ----------------
    C.section("三粒径撞击铺展对比")
    cards_payload = []
    for tag, prefix in (("d10", "细径 d10"), ("d50", "中位 d50"), ("d90", "粗径 d90")):
        im = sim["impacts"][tag]
        xi_lo_i, xi_hi_i = im.get("spread_factor_band", (im["spread_factor"], im["spread_factor"]))
        thick_lbl = (
            ("固芯/液环", f"{im['center_height_um']:.1f}/{im['splat_thickness_um']:.2f} μm")
            if im["regime_code"] == "semi_molten" and im.get("unmelted_core_ratio_pct", 0.0) > 8.0
            else ("片厚 e", f"{im['splat_thickness_um']:.2f} μm")
        )
        cards_payload.append({
            "title": f"{prefix}（{im['d_um']:.0f} μm · {im['internal_state_code']}）",
            "splat_regime": im["splat_regime"],
            "regime_code": im["regime_code"],
            "kpis": [
                ("表面/球心", f"{round(im['surface_temp_C'], -1):.0f}/{round(im['core_temp_C'], -1):.0f} °C"),
                ("法向速度 vn", f"{im['impact_vn_m_s']:.0f} m/s"),
                ("体积液相 χl", f"{im['melt_fraction_pct']:.1f}%"),
                ("毕奥数 Bi", f"{im['Biot']:.2f}"),
                ("铺展比 ξ", f"{im['spread_factor']:.2f} ({xi_lo_i:.1f}–{xi_hi_i:.1f})"),
                thick_lbl,
            ],
        })
    C.splat_cards(cards_payload)

    with C.sheet("evo_diag"):
        C.heading("工艺诊断")
        C.bullets(sim["diagnosis"])
        inv = sim.get("invariants", {})
        meta = sim.get("metadata", {})
        with st.expander(
            f"物理守恒自检（{inv.get('passed_count', 14)}/{inv.get('total_count', 14)} 通过）与无量纲数明细",
            expanded=False,
        ):
            C.caption(
                f"模型层级：{meta.get('fidelity_level', 'L0')}·{meta.get('radial_thermal_level', 'R2')}（{meta.get('model_version', '')}） · "
                f"参考态 {meta.get('gas_reference_state', '')} · Thring–Newby 等效直径 {pl.get('thring_newby_deff_mm', 0):.2f} mm · "
                f"负载比 Πm={pl['loading_ratio']:.2f} / ΠE={pl.get('Pi_E_pct', 0):.1f}% · "
                f"基体射流热流 {pl.get('substrate_jet_heat_flux_W_cm2', 0):.0f} W/cm² · "
                f"淬火/热失配应力倾向 {ct.get('quenching_stress_MPa', 0):.0f} / {ct.get('thermal_mismatch_MPa', 0):+.0f} MPa"
            )
            inv_df = pd.DataFrame([
                {
                    "约束编号": c["code"],
                    "物理一致性检查项": c["desc"],
                    "状态": "通过" if c["passed"] else "越界告警",
                }
                for c in inv.get("checks", [])
            ])
            C.table(inv_df, key="evo_inv_tbl")
        C.caption("物理推演提供守恒约束先验与趋势参考，不改动任何实验数据集或模型检验指标。")

    # ---------------- 5. 数据导出与一键生成多材料五阶段建模数据 ----------------
    traj_df = trajectory_dataframe(sim)
    buf = io.BytesIO()
    traj_df.to_excel(buf, index=False)
    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "导出演化轨迹 (Excel)",
            buf.getvalue(),
            file_name=f"等离子喷涂演化轨迹_{powder.key}_{cur_A}A_{dist_mm}mm.xlsx",
            key="evo_dl_traj",
            icon=":material/download:",
            width="stretch",
        )
    with e2:
        if C.secondary("生成多材料演示数据集", "evo_gen_bench", icon=":material/science:", width="stretch"):
            bench_df = generate_multistage_benchmark_dataset()
            csv_bytes = bench_df.to_csv(index=False).encode("utf-8-sig")
            saved = K.store_upload("等离子喷涂_8种粉末_五阶段全链演示数据.csv", csv_bytes)
            K.ml_set(flow={"step": 1, "path": str(saved), "sheet": None, "demo": True, "domain": "generic"})
            K.go("start")

    with C.action_bar("上传真实实验数据开展分组机器学习建模。", lead="下一步"):
        if C.primary("进入机器学习建模", "evo_to_ml", icon=":material/arrow_forward:", width="stretch"):
            K.ml_set(flow={"step": 0})
            K.go("start")
