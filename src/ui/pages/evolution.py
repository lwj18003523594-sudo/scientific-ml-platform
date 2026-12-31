# -*- coding: utf-8 -*-
"""等离子喷涂（送粉 APS / 送丝 PTWA）颗粒与液滴全过程物理演化工作台（V3.4.1）。

覆盖五阶段耦合机理：
  ① 电弧气相射流与冷空气卷吸衰减 → ② 送粉注入或送丝气动剥离二次雾化及曳力加速 →
  ③ 径向非等温传热（T_surf / T_core）、固液潜热相变与表面沸腾蒸发自限 →
  ④ 基体撞击黏性-毛细-快速凝固耦合扁平铺展与飞溅判据 → ⑤ 多约束工艺窗口与归因诊断。
"""
from __future__ import annotations

import io
import hashlib
import json
from src.core.spray_catalog import ELEMENTS
from src.core.spray_screen import screen,reference_rows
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
            if lm.manifest.get("is_demo") or not str(lm.manifest.get("grade","")).startswith(("A","B")):
                continue
            fc = lm.manifest["feature_contract"]
            needed=set(fc["features"])-set(fc.get("mechanistic_cols") or [])
            if not needed.issubset(params_row) or any(params_row[c] is None for c in needed):
                continue
            row={c:params_row[c] for c in needed}
            res = lm.predict(pd.DataFrame([row]))
            tab = res["table"].iloc[0]
            if tab.get("shown") and tab["domain"]=="域内":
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
        "先核对材料、设备和气体基准，再比较颗粒温速、液相与过喷风险。三维图仅作机理示意。",
        eyebrow="PLASMA SPRAY PHYSICS · APS / PTWA",
    )
    spray_ok, cur_dom_id = _active_domain_supports_spray()
    if not spray_ok:
        C.notice(
            f"当前最近一次机器学习分析属于「{K.domain_label(cur_dom_id or 'generic')}」领域，不包含热喷涂颗粒相变与铺展特征。",
            "平台已自动禁用跨领域的颗粒演化模型锚定，防止物理量纲错配报错。",
            "下方仍可独立推演粉末与丝材的受热、熔化与铺展演化过程。",
            "info",
        )

    # ---------------- 1. 送粉 / 送丝双模切换与工艺控制区 ----------------
    powder_list=[k for k in POWDER_LIBRARY if k!="AISI1010"]
    wire_list=[k for k,sp in POWDER_LIBRARY.items() if sp.wire_capable]
    if "_evo_transfer" in st.session_state:
        st.warning(st.session_state["_evo_transfer"])
        if st.button("收起带入说明",key="evo_dismiss"):
            del st.session_state["_evo_transfer"]
            st.rerun()
    with C.sheet("evo_controls"):
        mode_choice = st.segmented_control(
            "工艺模式",
            options=["powder", "wire"],
            default=None if "evo_feedstock_mode" in st.session_state else "powder",
            format_func=lambda m: (
                f"送粉 APS（{len(powder_list)} 种粉末）"
                if m == "powder"
                else f"送丝 PTWA（{len(wire_list)} 种丝材）"
            ),
            key="evo_feedstock_mode",
            label_visibility="collapsed",
            required=True,
        ) or "powder"
        is_wire_mode = (mode_choice == "wire")

        avail_materials = (wire_list if is_wire_mode else powder_list)+["CUSTOM"]
        first = "PTWA_Gun" if is_wire_mode else "DAPJet"
        avail_torches = [first]+[k for k,t in TORCH_PRESETS.items()
                                 if (("wire_arc" in t["modes"])==is_wire_mode) and k!=first]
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
        gun=TORCH_PRESETS[tkey]
        avail_feedings=list(gun["modes"])
        key_feed="evo_feed_wire" if is_wire_mode else "evo_feeding"
        if st.session_state.get(key_feed) not in [None]+avail_feedings:
            st.session_state[key_feed]=avail_feedings[0]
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
            if tdeg_c<=tm_c:
                st.error("降解上限必须高于熔点，请检查单位。")
                return
            powder = PowderSpec(
                "CUSTOM",
                "自定义丝材" if is_wire_mode else "自定义粉末",
                "自定义",
                "Custom",
                float(rho_c),
                float(tm_c),
                float(tdeg_c),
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
                f"{powder.formula} · 熔点 {powder.melting_temp_C:.0f} °C · 模型热损上限 {powder.degradation_temp_C:.0f} °C · "
                f"密度 {powder.density_kg_m3:.0f} kg/m³ · 导热 {powder.thermal_cond_W_mK:.1f} W/(m·K)"
            )

        from src.core.dual_stage import FIELDS
        stage_inputs=None
        wire_tip=None
        dual_arc=None
        dual=False
        if tkey=="DAPJet":
            dual=st.toggle("分两路输入电流、电压",value=False,key="evo_dual")
            if dual:
                c1,c2,c3,c4=st.columns(4)
                i1=c1.number_input("阳极 1 电流 (A)",0.,1500.,value=None,key="evo_I1",format="%.3f")
                u1=c2.number_input("阳极 1 电压 (V)",0.,500.,value=None,key="evo_U1")
                i2=c3.number_input("阳极 2 电流 (A)",0.,1500.,value=None,key="evo_I2",format="%.3f")
                u2=c4.number_input("阳极 2 电压 (V)",0.,500.,value=None,key="evo_U2")
                if not all((i1,u1,i2,u2)):
                    st.info("请补齐两路正值后再计算。单路估算电压不会代填。")
                    return
                dual_arc=(i1,u1,i2,u2)
                cur_A=i1+i2
                st.caption(f"按稳定直流估算总功率 {(i1*u1+i2*u2)/1000:.2f} kW。波动工况应按同步瞬时功率求平均。")
                use_stage=st.toggle("按两级通道计算换热",key="evo_stages",value=False)
                if use_stage:
                    st.caption("按一级喉口、二级喉口、出口建两段通道。效率按扣除通道散热前的入气能量填写，勿重复扣热。没有测量或明确的试算依据时，请关闭分段计算。")
                    fields=[("一级入气效率 (0–1)",1.),("二级入气效率 (0–1)",1.),
                            ("阳极间距 (mm)",None),("一级喉径 (mm)",None),
                            ("二级喉径 (mm)",None),("二级长度 (mm)",None),
                            ("壁温 (K)",None),("换热系数 (W/m²·K)",None)]
                    stage_inputs={}
                    for n,(k,(label,upper)) in enumerate(zip(FIELDS,fields)):
                        if not n%4: cols=st.columns(4)
                        stage_inputs[k]=cols[n%4].number_input(label,0.,upper,value=None,format="%.4f",key="evo_stage_"+k)
                else:
                    st.caption("按总功率合并到出口。要分析间距、喉径或两路效率的差异，请开启两级换热。")
            else:
                st.caption("当前为单电流等效预览。要核对实际双弧总功率，请打开两路输入。")
        chamber_p_atm = None
        if gun.get("nozzle_profile") == "laval":
            use_laval_p = st.toggle("计入拉瓦尔弧室滞止压比（可压缩膨胀加速）", value=False, key="evo_laval_p_on")
            if use_laval_p:
                chamber_p_atm = st.number_input(
                    "弧室滞止压力 P₀ (atm，环境背压 1 atm)",
                    min_value=1.10, max_value=8.00, value=2.40, step=0.10, format="%.2f", key="evo_chamber_p_atm",
                )
        s_sfx="_w" if is_wire_mode else "_p"
        if dual:
            p2,p3,p4=st.columns(3,gap="medium")
        else:
            p1,p2,p3,p4=st.columns(4,gap="medium")
            with p1:
                cur_A=C.param_slider_input("等效电流 (A)" if gun.get("proxy") or tkey=="DAPJet" else "弧电流 (A)",220,800,380 if is_wire_mode else 650,1,key=f"evo_I{s_sfx}")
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

        with st.expander("设备边界与文献依据 · 喷口、热效率、适用范围",expanded=False):
            if gun.get("reference_note"):
                st.write(gun["reference_note"])
            if gun.get("power_max"):
                st.caption(f"资料功率 {str(gun['power_min'])+'–' if gun.get('power_min') else ''}{gun['power_max']} kW。超出所引范围时仅保留模拟排查。")
            if gun.get("proxy"):
                st.caption(f"该选项借用 {gun['proxy']} 的出口和衰减系数。使用本机实测值前，多个同类枪型可得到相同轨迹。")
            n1,n2=st.columns(2)
            nozzle=n1.number_input("等效出口直径 (mm)",2.,35.,float(gun["nozzle_mm"]),step=.1,format="%.3f",key="evo_nozzle_"+tkey)
            if stage_inputs is None:
                efficiency=n2.number_input("有效热效率 (%)",5.,95.,100.*float(gun["efficiency"]),step=.5,key="evo_eta_"+tkey)
            else:
                n2.caption("等效热效率将由两段能量平衡计算。")
                efficiency=100.*float(gun["efficiency"])
            if is_wire_mode:
                wire_tip=st.number_input("实测丝端吸收功率 (W，可留空)",min_value=0.,value=None,key="evo_wtip_"+tkey)
                st.caption("留空按熔化并过热 85 °C 所需功率试算。气体只使用剩余功率。")
            if pkey in ELEMENTS:
                st.caption("密度、比热与导热为纯元素固态参照。摩尔相变焓已除以摩尔质量。黏度、表面张力和发射率为估计，粒径、飞溅与应力参数沿用钼模板。")
            if pkey in ("YAG","Y2O3","AISI1010"):
                st.caption("仅替换有出处的热物性，热损上限、汽化及润湿参数等沿用近似模板（陶瓷用氧化铝，1010 用原钢丝）。")
            if is_wire_mode:
                st.caption("导电性只支持初步选材。丝材的牌号、直径、刚度和雾化适配仍需设备验证。")
            for ref in reference_rows({"powder":{"key":pkey},"torch":gun,"is_wire":is_wire_mode}):
                st.markdown(f"[{ref['资料']}]({ref['链接']})")
            st.caption("原有条目未逐项溯源。模型不含低压腔、液滴溶剂或前驱体反应，不能外推至 VPS、LPPS、SPS、SPPS 或 PS-PVD。")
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
                    feed_rate = st.number_input("送粉率 (g/min)", 5.0, 90.0, 30.0, step=0.5, key="evo_feedrate", format="%.3f")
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
            if dual:
                manual_u=(i1*u1+i2*u2)/cur_A
                u_col1.caption(f"按功率折算等效电压 {manual_u:.2f} V")
            else:
                manual_u=u_col1.number_input("等效电压 (V，0 为估算)",0.,500.,0.,step=.5,key="evo_U_"+tkey)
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
            voltage_V = float(manual_u) if manual_u > 0 else auto_u

        # 可选联动已训练数据模型
        runs = [r["id"] for r in K.finished_runs(20)]
        use_ml = False
        sel_run = None
        if runs and not is_wire_mode:
            mcol1, mcol2 = st.columns([1.5, 2.5], vertical_alignment="center")
            with mcol1:
                use_ml = st.toggle("联动已训练数据模型对照", value=False, key="evo_use_ml")
            with mcol2:
                if use_ml:
                    sel_run = st.selectbox("历史分析记录", runs, format_func=K.run_label,
                                           placeholder="请选择历史分析", key="evo_ml_run")

    if stage_inputs and any(v is None for v in stage_inputs.values()):
        st.info("请补齐两级参数。关闭分段计算可回到合并出口预览。")
        return
    ml_preds = {}
    if spray_ok and use_ml and sel_run:
        ml_preds = _query_ml_models(sel_run, {
            "arc_current_A": cur_A,
            **{FIELDS[k]:v for k,v in (stage_inputs or {}).items()},
            "anode1_voltage_V": u1 if dual else None, "anode2_voltage_V": u2 if dual else None,
            "anode1_current_A": i1 if dual else None, "anode2_current_A": i2 if dual else None,
            "nozzle_exit_mm":nozzle,"powder_d10_um":d10,"powder_d90_um":d90,
            "carrier_gas_slpm":carrier_slpm,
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
            "feeding_type": fkey.title(),
        })
        if not ml_preds:
            st.info("无可比结果。仅对照输入齐全、处于域内的 A/B 级非演示模型，且不改写物理轨迹。")
    if not is_wire_mode and not d10<=d50<=d90:
        st.error("粒度顺序有误。请检查 d10 ≤ d50 ≤ d90 及单位，已暂停本次计算。")
        return
    dpv_tmin_cur = float(st.session_state.get("evo_dpv_tmin", 1400))
    dpv_fov_cur = float(st.session_state.get("evo_dpv_fov", 2.8))
    cal_fixed=dict(nozzle_exit_mm=nozzle,thermal_efficiency=efficiency/100.,n2_flow_slpm=n2_slpm,
                   he_flow_slpm=he_slpm,gas_ref_temp_C=gas_ref_t,gas_ref_pressure_Pa=gas_ref_p_pa,
                   carrier_gas_slpm=carrier_slpm,powder_feed_g_min=feed_rate,substrate_temp_C=sub_T,
                   psd_um=(d10,d50,d90),wire_diameter_mm=wire_diam,wire_feed_m_min=wire_feed,atomizing_gas_slpm=atom_gas)
    if wire_tip is not None:
        cal_fixed["wire_tip_power_W"]=wire_tip
    if manual_u:
        cal_fixed["arc_voltage_V"]=voltage_V
    signature=(tkey,fkey,vars(powder),cal_fixed,dpv_tmin_cur,dpv_fov_cur,st.session_state.get("evo_cal_dpv_chk",True))
    cal_state_key="evo_cal_"+hashlib.sha256(repr(signature).encode()).hexdigest()[:16]
    active_cal=None if dual else st.session_state.get(cal_state_key)
    inputs={"材料":pkey,"喷枪":tkey,"送进":fkey,"电功率依据":"双弧输入" if dual else ("输入电压" if manual_u else "经验估算"),
        "输入电功率_kW":cur_A*voltage_V/1000,"等效电流_A":cur_A,"等效电压_V":voltage_V,"喷口_mm":nozzle,
        "输入效率_pct":efficiency,"距离_mm":dist_mm,"Ar_L_min":ar_slpm,"H2_L_min":h2_slpm,"N2_L_min":n2_slpm,
        "He_L_min":he_slpm,"气体参考温度_C":gas_ref_t,"气体参考压力_Pa":gas_ref_p_pa,"基体_C":sub_T,
        "探测门限_C":dpv_tmin_cur,"视场半宽_mm":dpv_fov_cur}
    if dual:
        inputs.update(I1_A=i1,U1_V=u1,I2_A=i2,U2_V=u2)
    if is_wire_mode:
        inputs.update(丝径_mm=wire_diam,送丝_m_min=wire_feed,雾化气_L_min=atom_gas)
    else:
        inputs.update(d10_um=d10,d50_um=d50,d90_um=d90,送粉_g_min=feed_rate,载气_L_min=carrier_slpm)
    sim_args = dict(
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
        nozzle_exit_mm=nozzle, thermal_efficiency=efficiency/100., dual_arc=dual_arc,
        dpv_T_min_C=dpv_tmin_cur,
        dpv_fov_mm=dpv_fov_cur,
        calibration=active_cal,
    )

    sim_args.update(stage_inputs=stage_inputs,voltage_source=inputs["电功率依据"],wire_tip_power_W=wire_tip,chamber_pressure_atm=chamber_p_atm)
    try:
        sim = simulate_particle_evolution(powder, **sim_args)
    except (ValueError,ArithmeticError) as exc:
        st.error("已暂停计算。"+str(exc))
        return
    key0 = sim["metadata"]["config_hash"]
    inputs["轴向节点数"] = len(sim["z_mm"])
    pl = sim["plasma"]
    imp10 = sim["impacts"]["d10"]
    imp50 = sim["impacts"]["d50"]
    imp90 = sim["impacts"]["d90"]
    ct = sim["coating_tendency"]
    win = ct["recommended_distance_window_mm"]
    wire_info = sim.get("wire_info")
    checks=screen(sim,inputs)
    if stage_inputs:
        stage=pl["stage_balance"]
        inputs.pop("输入效率_pct")
        inputs.update({FIELDS[k]:v for k,v in stage_inputs.items()})
        st.markdown("**双阳极能量平衡**　参考压近似")
        st.dataframe(pd.DataFrame([{"通道":label,"入口余热_kW":carry/1e3,
              "电输入_kW":stage[f"electrical{n}_W"]/1e3,"入气_kW":stage[f"gas{n}_W"]/1e3,
              "壁损_kW":stage[f"wall{n}_W"]/1e3,"出口_kW":end/1e3,"停留_μs":stage[f"dwell{n}_us"]}
            for n,label,carry,end in [(1,"一级",0.,stage["into_stage2_W"]),(2,"二级",stage["into_stage2_W"],stage["exit_W"])]]),
            hide_index=True,width="stretch")
        st.caption(f"合成效率 {stage['exit_W']/(i1*u1+i2*u2):.2%} · 分段加密差 {stage['refinement_error']:.4%} · 未求解电弧相互作用、压力场与激波。")
    if wire_info:
        inputs.update(丝端实测_W=wire_tip,初态所需_W=wire_info["required_tip_W"],气体预算_W=pl["gas_budget_W"])
        st.caption(f"液滴初态需 {wire_info['required_tip_W']:.1f} W · 丝端分配 {wire_info['allocated_tip_W']:.1f} W · 气体预算 {pl['gas_budget_W']:.1f} W")
        if not wire_info["droplets_supported"]:
            st.error("丝端能量或雾化判据未满足，已暂停液滴动画、温速和沉积估算。")
            st.caption(f"We = {wire_info['We_gas']:.2f} · 经验临界 {wire_info['We_crit']:.2f}。请核实丝头和雾化谱。")
            st.dataframe(pd.DataFrame(checks),hide_index=True,width="stretch")
            return
        if wire_tip is None:
            st.warning("丝端吸收功率未测。动画以初始全液态为假设，不能证明丝端已熔化。")
    if ct.get("uncertain_channels"):
        st.warning("、".join(ct["uncertain_channels"])+" 接近分类阈值。保留液相数值，暂停沉积判定和靶距建议。")
    sensitivity = st.session_state.get("evo_resolution_check", {})
    grid_rows = sensitivity.get("rows", []) if sensitivity.get("key")==key0 else []
    if grid_rows:
        ok = sensitivity["passed"]
        diff = max(abs(row["液相差_百分点"]) for row in grid_rows)
        change = sorted({row["粒径"] for row in grid_rows if row["相态或撞击分类改变"]})
        checks.insert(0,dict(级别="复核" if ok and not change and diff<=1. else "拦截",检查项="步长敏感性",
            依据=f"以 241 点为基准，1921 与 3841 点的靶面液相最大差 {diff:.1f} 个百分点。"+
                 ("分类改变于 "+"、".join(change)+"。" if change else "三个粒径的分类相同。")+
                 ("" if ok else "加密后仍接近分类阈值或自检未通过。"),
            复核方法="核对下表。分类改变或液相差超过 1 个百分点时暂停采用候选靶距。网格差异不能作为实测误差或收敛证明。"))
    blocked=[r["检查项"] for r in checks if r["级别"]=="拦截"]
    review=[r["检查项"] for r in checks if r["级别"]=="复核"]
    status="暂缓采用" if blocked else "待复核" if review else "未触发筛查项"
    if not sim["invariants"]["all_passed"]:
        st.error("出口或颗粒自检未通过。以下画面仅用于排查，禁止将数值作为实验依据。")
    if blocked:
        win=None
        sim["coating_tendency"]["screen_blocked"]=True
    with st.expander(f"实验前筛查 · {status}　{len(blocked)} 项拦截 / {len(review)} 项复核",expanded=bool(grid_rows)):
        st.caption("筛查会标出模型矛盾和待核实条件。设备安全与开机许可请依据本机规程。")
        for r in checks:
            st.markdown(f"**{r['级别']} · {r['检查项']}**　{r['依据']} {r['复核方法']}")
        st.caption("候选靶距按三粒径加权 25% / 50% / 25%。此范围来自当前靶面下的轨迹，换靶距后需重新计算，端点可能变化。动画净热流计入对流、辐射与蒸发相变吸热（飞行氧化增重单独统计）。表中分列各项。要求气温 ≤3500 °C、加权液相 ≥80%、中径液相 ≥85%、中径速度 ≥峰值的 76%，并满足模型距离范围。采用最长连续段。")
        st.caption(f"出口质量偏差 {pl['exit_mass_balance_err']:.4%}，总能量偏差 {pl['exit_total_energy_balance_err']:.4%}。含热焓 {pl['exit_thermal_kW']:.2f} kW 和动能 {pl['exit_kinetic_kW']:.2f} kW。")
        if not grid_rows:
            st.caption("临近相变或沉积阈值时请先复算步长敏感性。14 项内部自检未比较不同网格。")
        if st.button("复算步长敏感性",key="evo_grid_check",help="固定工况与靶面，分别计算 1921 与 3841 点。主图仍为 241 点。"):
            with st.spinner("固定靶面位置，正在加密网格…"):
                rows = []
                passed = True
                for nodes in (1921, 3841):
                    fine = simulate_particle_evolution(powder, axial_nodes=nodes, **sim_args)
                    passed = passed and fine["invariants"]["all_passed"] and not fine["coating_tendency"]["uncertain_channels"]
                    for k, coarse in sim["impacts"].items():
                        refined = fine["impacts"][k]
                        x0 = 100.0 * sim["trajectories"][k]["melt_fraction"][sim["idx_impact"]]
                        x1 = 100.0 * fine["trajectories"][k]["melt_fraction"][fine["idx_impact"]]
                        rows.append(dict(粒径=k, 加密节点数=nodes, 液相241_pct=round(float(x0), 4),
                            加密液相_pct=round(float(x1), 4), 液相差_百分点=round(float(x1-x0), 4),
                            表温差_C=round(refined["surface_temp_C"]-coarse["surface_temp_C"], 1),
                            速度差_m_s=round(refined["impact_velocity_m_s"]-coarse["impact_velocity_m_s"], 2),
                            相态或撞击分类改变=any(coarse[c] != refined[c] for c in
                                ("internal_state_code", "regime_code", "pre_impact_class", "deposition_possible", "is_bonded")),
                            原相态=coarse["internal_state_code"], 加密相态=refined["internal_state_code"],
                            原撞击=coarse["splat_regime"], 加密撞击=refined["splat_regime"],
                            加密自检=fine["invariants"]["all_passed"], 加密配置=fine["metadata"]["config_hash"]))
                st.session_state["evo_resolution_check"] = dict(key=key0, rows=rows, passed=passed)
            st.rerun()
        if grid_rows:
            st.caption("差值均为加密网格减去原网格。主图保留 241 点，复算表随本次轨迹导出。")
            st.dataframe(pd.DataFrame(grid_rows),hide_index=True,width="stretch")
    wall_saved=st.session_state.get("evo_wall_records",{})
    wall_rows=wall_saved.get("rows",[]) if wall_saved.get("key")==key0 else []
    if ct["recommended_distance_window_mm"] and sim["invariants"]["all_passed"]:
        lo,hi=ct["recommended_distance_window_mm"]
        with st.expander("逐点变更靶面复算",expanded=bool(wall_rows)):
            st.caption("对单条轨迹的候选端点、中点和当前距离分别移动基体，重算近壁减速、温度和撞击。三个网格需一致。仅报告离散点，不能据此推断连续区间。")
            if st.button("复算四个靶面位置",key="evo_walls"):
                from src.core.spray_screen import verify_wall_points
                with st.spinner("正在移动靶面并加密网格…"):
                    wall_rows=verify_wall_points(powder,sim_args,inputs,[lo,(lo+hi)/2,hi,dist_mm])
                    st.session_state["evo_wall_records"]=dict(key=key0,rows=wall_rows)
            if wall_rows:
                st.dataframe(pd.DataFrame(wall_rows),hide_index=True,width="stretch")
    if grid_rows and change:
        st.warning("网格加密后 " + "、".join(change) + " 的相态、撞击或结合判断发生变化。已暂停候选靶距，主图保留粗网格，仅供排查。")
    if blocked or review:
        st.caption("优先检查　"+" · ".join((blocked+review)[:4])+"　｜　所有提示与物性来源可随轨迹导出")
    if powder.category=="金属陶瓷":
        st.warning("以下液相与核壳图以黏结相为代理，硬质相未单独建模。100% 不代表整颗碳化物液化。")


    # 实时记录上一次推演快照，向研究者直观反馈参数调整前后的物理量同步变化
    cur_snap = {
        "sig": sim["metadata"]["config_hash"],
        "P_eff": pl["effective_power_kW"],
        "T50": imp50["impact_temp_C"],
        "v50": imp50["impact_velocity_m_s"],
        "fm50": imp50["melt_fraction_pct"],
        "xi50": imp50["spread_factor"],"deposits":imp50["deposition_possible"],
    }
    prev_snap = st.session_state.get("_evo_prev_snap")
    if prev_snap and prev_snap["sig"] != cur_snap["sig"]:
        dT = cur_snap["T50"] - prev_snap["T50"]
        dv = cur_snap["v50"] - prev_snap["v50"]
        dxi = cur_snap["xi50"] - prev_snap["xi50"]
        C.caption(f"相对上一工况　ΔT {dT:+.0f} °C · Δv {dv:+.0f} m/s"
                  +(f" · Δξ {dxi:+.2f}" if imp50["deposition_possible"] and prev_snap.get("deposits") else ""))
    st.session_state["_evo_prev_snap"] = cur_snap

    if is_wire_mode and wire_info:
        C.caption(
            f"送丝雾化：We_g = {wire_info['We_gas']:.0f} · 液滴谱 {wire_info['d10_um']:.0f}/{wire_info['d50_um']:.0f}/{wire_info['d90_um']:.0f} μm · "
            f"经验临界 We = {wire_info['We_crit']:.2f} · 质量送进率 {wire_info['mass_feed_g_min']:.1f} g/min"
        )

    # ---------------- 2. 五阶段核心演化概览条与三维实时交互视窗 ----------------
    xi_lo50, xi_hi50 = imp50["spread_factor_band"]
    C.evo_flow_banner([
        ("bolt", "① 电弧射流", f"{pl['effective_power_kW']:.1f} kW",
         f"η={pl['thermal_efficiency']*100:.0f}% · 喷口 ~{pl['exit_temp_C']:.0f} °C"),
        ("flight_takeoff", "② 雾化加速" if is_wire_mode else ("② 轴向送粉" if fkey=="axial" else "② 横流穿透"),
         f"{imp50['impact_velocity_m_s']:.0f} m/s",
         f"驻留 {imp50['flight_time_ms']:.2f} ms"),
        ("local_fire_department", "③ 核壳相变", f"{imp50['melt_fraction_pct']:.0f}% ({imp50['internal_state_code']})",
         f"表 {round(imp50['surface_temp_C'], -1):.0f}±{imp50['surface_temp_unc_C']} °C"),
        ("compress", "④ 撞击铺展", f"ξ = {imp50['spread_factor']:.2f}" if imp50["deposition_possible"] else ("待复核" if imp50.get("unresolved") else "不计沉积"),
         f"模型带 {xi_lo50:.2f}–{xi_hi50:.2f}" if imp50["deposition_possible"] else "假设接触量不适用"),
        ("layers", "⑤ 凝固成形与初筛", f"{win[0]:.0f}–{win[1]:.0f} mm" if win else "暂无可用区间",
         f"实验前 · {status}"),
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
    with st.expander("虚拟 DPV 在线探头视角与实验多工况标定（L0 → L1 实验室定标）", expanded=False):
        dc1, dc2 = st.columns(2, gap="medium")
        with dc1:
            C.param_slider_input("双色高温计光电触发下限 T_min (°C)", 1000, 2100, 1400, 10, key="evo_dpv_tmin")
        with dc2:
            C.param_slider_input("光学狭缝视场半宽 FOV (mm)", 1.0, 6.0, 2.8, 0.1, key="evo_dpv_fov", fmt="%.1f")
        if dpv["valid"]:
            C.caption(f"虚拟 DPV 表观值 {dpv['dpv_temp_C']:.0f} °C / {dpv['dpv_vel_m_s']:.0f} m/s · 模型群体均值 {dpv['true_surf_temp_C']:.0f} °C / {dpv['true_vel_m_s']:.0f} m/s · 捕获率 {dpv['capture_fraction_pct']:.1f}%")
        else:
            st.warning("虚拟 DPV 无有效信号，不能报告观测温速。")
        C.heading("多工况实测反演")
        if manual_u and not dual:
            st.caption("本页已手动指定电压，该数值将用于表中全部工况。")
        st.caption("需提供 2–16 个不同工况和至少 3 个有效温速观测。反演仅支持基础热效率 30%–88%。核对本页粒度、气路与送进条件，拟合误差仅为样本内结果。双路输入暂不支持反演。")
        up_cal=st.file_uploader("导入实测数据，或手动填写下表",type=["csv","xlsx"],key=cal_state_key+"_up")
        default_cal_df=pd.DataFrame(columns=["弧电流_A","Ar_L_min","H2_L_min","喷距_mm","实测温度_C","实测速度_m_s"],dtype=float)
        if up_cal is not None:
            try:
                cal_in_df = pd.read_excel(up_cal) if up_cal.name.lower().endswith(".xlsx") else pd.read_csv(up_cal)
            except Exception as exc:  # noqa: BLE001
                C.notice("标定文件读取失败。", f"原因：{K.error_zh(exc)}。", "请检查表格编码或列名后重试。", "warn")
                cal_in_df = default_cal_df
        else:
            cal_in_df = default_cal_df
        edited_cal_df = st.data_editor(cal_in_df, num_rows="dynamic", width="stretch", key=cal_state_key+"_ed_"+(hashlib.sha256(up_cal.getvalue()).hexdigest()[:12] if up_cal else "manual"))
        use_dpv_cal = st.checkbox("按虚拟 DPV 探头响应反演", value=True, key="evo_cal_dpv_chk")
        confirmed=st.checkbox("确认数据来自本机实测，且表外参数与本页一致",key=cal_state_key+"_ok")
        cb1, cb2 = st.columns(2)
        with cb1:
            if st.button("拟合实测参数并激活 L1",key="evo_run_cal",width="stretch",disabled=dual or not confirmed or len(edited_cal_df)<2 or (up_cal is not None and cal_in_df is default_cal_df)):
                try:
                    cal_res = calibrate_torch_parameters(
                        edited_cal_df,
                        powder,
                        torch_key=tkey,
                        feeding_mode=fkey,
                        fixed_conditions=cal_fixed,use_dpv_filter=use_dpv_cal,
                        dpv_T_min_C=float(st.session_state.get("evo_dpv_tmin", 1400)),
                        dpv_fov_mm=float(st.session_state.get("evo_dpv_fov", 2.8)),
                    )
                    if not cal_res["converged"]:
                        raise ValueError("优化未收敛，已保留原标定。")
                    cal_res["calibration"]["data_sha256"]=hashlib.sha256(edited_cal_df.to_csv(index=False).encode()).hexdigest()
                    st.session_state[cal_state_key] = cal_res["calibration"]
                    st.session_state[f"{cal_state_key}_rep"] = {
                        "quality":cal_res["identifiability"],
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
        if cal_rep and not dual:
            quality=cal_rep.get("quality",{})
            if quality:
                st.caption(f"数据灵敏度秩 {quality['rank']} · 条件数 {quality['condition']:.2g}。仍需独立验证。")
                if quality["near_boundary"]:
                    st.warning("参数靠近标定边界，请增加独立工况复核。")
            mb, ma = cal_rep["before"], cal_rep["after"]
            t_msg = f"温度 RMSE：{mb['temp_rmse_C']} → {ma['temp_rmse_C']} °C" if mb.get("temp_rmse_C") is not None else ""
            v_msg = f"速度 RMSE：{mb['vel_rmse_m_s']} → {ma['vel_rmse_m_s']} m/s" if mb.get("vel_rmse_m_s") is not None else ""
            C.caption("L1 样本内拟合误差 · " + " · ".join(x for x in (t_msg, v_msg) if x))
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
            "仅作并列对照，未改写物理轨迹。",
            "ok",
        )

    # ---------------- 3. 四幅零遮挡同步演化曲线（移除图内遮挡胶囊框，图例统一置于横轴下方） ----------------
    pal = theme_colors(dark)
    tpl = plotly_template(dark)
    z = sim["z_mm"]
    t10, t50, t90 = sim["trajectories"]["d10"], sim["trajectories"]["d50"], sim["trajectories"]["d90"]
    eff_d10, eff_d50, eff_d90 = imp10["d_um"], imp50["d_um"], imp90["d_um"]
    p_noun = "液滴" if is_wire_mode else "颗粒"
    chart_margin = dict(l=54, r=18, t=16, b=98)
    chart_legend = dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)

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
            C.heading("熔融比例与单轨迹初筛")
            win_fill = pal["warn-soft"] if review else pal["ok-soft"]
            win_lbl=f"候选区间 {win[0]:.0f}–{win[1]:.0f} mm" if win else "无可用候选区间"
            C.caption(f"{win_lbl} · 当前靶距 z = {dist_mm} mm（d50 体积熔融 {imp50['melt_fraction_pct']:.1f}%）")
            fig_m = go.Figure()
            if win: fig_m.add_vrect(x0=win[0], x1=win[1], fillcolor=win_fill, line_width=0)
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
            C.caption("液相 30% 与 85% 为经验分区。误差棒表示模型间差异。")
            fig_s = go.Figure()
            fig_s.add_vline(x=30, line_dash="dot", line_color=pal["stop"], line_width=1.3)
            fig_s.add_vline(x=85, line_dash="dash", line_color=pal["ok"], line_width=1.3)

            raw_pts = []
            y_all = []
            for tag in ("d10", "d50", "d90"):
                im = sim["impacts"][tag]
                if not im["deposition_possible"]: continue
                xi_v = float(im["spread_factor"])
                lo_b, hi_b = im.get("spread_factor_band", (xi_v, xi_v))
                raw_pts.append((tag, float(im["melt_fraction_pct"]), xi_v))
                y_all.extend([float(lo_b), float(hi_b), xi_v])
            if not y_all: y_all=[1.,3.]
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
                if not im["deposition_possible"]: continue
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
            "regime_code": "unresolved" if im.get("unresolved") else im["regime_code"],
            "kpis": [
                ("表面/球心", f"{round(im['surface_temp_C'], -1):.0f}/{round(im['core_temp_C'], -1):.0f} °C"),
                ("法向速度 vn", f"{im['impact_vn_m_s']:.0f} m/s"),
                ("体积液相 χl", f"{im['melt_fraction_pct']:.1f}%"),
                ("毕奥数 Bi", f"{im['Biot']:.2f}"),
                ("铺展比 ξ", f"{im['spread_factor']:.2f} ({xi_lo_i:.1f}–{xi_hi_i:.1f})" if im["deposition_possible"] else ("待复核" if im.get("unresolved") else "不计沉积")),
                thick_lbl if im["deposition_possible"] else ("层片厚度","不适用"),
            ],
        })
    C.splat_cards(cards_payload)

    with C.sheet("evo_diag"):
        C.heading("工艺诊断")
        C.bullets([r["依据"] for r in checks if r["级别"]!="说明"] or ["未触发规则，仍需实测。"])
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
    traj_df["位置说明"]=["基体后虚拟延长" if z0>dist_mm else "撞击截面" if z0==dist_mm else "飞行" for z0 in sim["z_mm"]]
    compare=st.session_state.setdefault("screen_history",{})
    with st.expander(f"工况对比 · 本次会话已保留 {len(compare)} 组"):
        a1,a2=st.columns(2)
        if a1.button("保留当前工况",key="save_screen",width="stretch"):
            compare[key0]=dict(工况=key0,筛查=status,拦截="、".join(blocked),复核="、".join(review),**inputs,
                              温度_C=imp50["surface_temp_C"],速度_m_s=imp50["impact_velocity_m_s"],
                              **{k+"_液相_pct":v["melt_fraction_pct"] for k,v in sim["impacts"].items()})
            st.rerun()
        if a2.button("移除当前工况",disabled=key0 not in compare,key="remove_screen",width="stretch"):
            compare.pop(key0,None)
            st.rerun()
        if compare:
            st.dataframe(pd.DataFrame(compare.values()),hide_index=True,width="stretch")
        st.caption("仅在当前会话保存。导出演化轨迹时会附带对比表，模型值不能替代实测。")
    inputs.update(筛查结论=status,候选靶距_mm=str(win) if win else "无可用区间",通过检查=sim["invariants"]["passed_count"],
                  标定依据=cal_state_key if active_cal else "未标定")
    with pd.ExcelWriter(buf,engine="openpyxl") as writer:
        if wall_rows:
            pd.DataFrame(wall_rows).to_excel(writer,sheet_name="逐点变更靶面",index=False)
        if pl["stage_balance"]:
            pd.DataFrame([pl["stage_balance"]]).to_excel(writer,sheet_name="双级换热",index=False)
        traj_df.to_excel(writer,sheet_name="模拟轨迹",index=False)
        pd.DataFrame(checks).to_excel(writer,sheet_name="实验前筛查",index=False)
        if grid_rows:
            pd.DataFrame(grid_rows).to_excel(writer,sheet_name="步长敏感性",index=False)
        pd.DataFrame([dict(用途="模型试算，未验证",**inputs,**sim["metadata"])]).to_excel(writer,sheet_name="工况",index=False)
        pd.DataFrame([dict(对象=k,参数=a,值=str(v)) for k in ("powder","torch","plasma","virtual_dpv","calibration_applied") for a,v in (sim[k] or {}).items()]).to_excel(writer,sheet_name="参数与假设",index=False)
        pd.DataFrame(reference_rows(sim)).to_excel(writer,sheet_name="资料来源",index=False)
        pd.DataFrame(sim["invariants"]["checks"]).to_excel(writer,sheet_name="内部自检",index=False)
        if compare:
            pd.DataFrame(compare.values()).to_excel(writer,sheet_name="工况对比",index=False)
    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "导出演化轨迹 (Excel)",
            buf.getvalue(),
            file_name=f"等离子喷涂演化轨迹_{powder.key}_{cur_A}A_{dist_mm}mm.xlsx",
            key="evo_dl_traj", on_click="ignore",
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
