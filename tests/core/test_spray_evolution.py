# -*- coding: utf-8 -*-
"""五阶段等离子喷涂（送粉 APS / 送丝 PTWA）全过程演化内核测试（V3.4.1）。"""
import numpy as np
import pandas as pd

from src.core.spray_evolution import (
    POWDER_LIBRARY,
    chen_pfender_knudsen_factors,
    enrich_powder_properties,
    gas_mass_flow_rate,
    generate_multistage_benchmark_dataset,
    lee_pfender_nusselt_h,
    match_powder,
    simulate_particle_evolution,
    stagnation_impaction_parameter,
    trajectory_dataframe,
)


def test_powder_library_complete_and_valid():
    assert len(POWDER_LIBRARY) >= 19
    wire_count = sum(1 for p in POWDER_LIBRARY.values() if p.wire_capable)
    assert wire_count >= 9
    for k, p in POWDER_LIBRARY.items():
        assert p.key == k
        assert p.density_kg_m3 > 1000.0
        assert 500.0 < p.melting_temp_C < p.degradation_temp_C
        assert p.latent_heat_J_kg > 1e4
        assert p.vapor_latent_J_kg > 1e6
        assert p.default_d10_um < p.default_d50_um < p.default_d90_um


def test_five_stage_physical_monotonicity_and_size_ordering():
    ysz = POWDER_LIBRARY["8YSZ"]
    low = simulate_particle_evolution(ysz, arc_current_A=420, h2_flow_slpm=3, spray_distance_mm=110)
    high = simulate_particle_evolution(ysz, arc_current_A=680, h2_flow_slpm=13, spray_distance_mm=110)

    # 更高电流与氢气含量提升等离子体比焓与颗粒熔融度
    assert high["plasma"]["specific_enthalpy_MJ_kg"] > low["plasma"]["specific_enthalpy_MJ_kg"]
    assert high["impacts"]["d50"]["melt_fraction_pct"] >= low["impacts"]["d50"]["melt_fraction_pct"]
    assert high["impacts"]["d50"]["impact_temp_C"] >= low["impacts"]["d50"]["impact_temp_C"]

    # 同一工况下，细粉 d10 比粗粉 d90 更容易熔透，峰值速度更高
    assert np.max(high["trajectories"]["d10"]["vp_m_s"]) > np.max(high["trajectories"]["d90"]["vp_m_s"])
    assert high["impacts"]["d10"]["melt_fraction_pct"] >= high["impacts"]["d90"]["melt_fraction_pct"]


def test_boiling_self_limit_and_solidification_arrested_splat():
    """验证高比焓下 Mo 细粉受表面蒸发潜热钳制绝不超沸点，且铺展比落在真实金相范围。"""
    mo = POWDER_LIBRARY["Mo"]
    sim = simulate_particle_evolution(
        mo, torch_key="TriplexPro", feeding_mode="external",
        arc_current_A=490, ar_flow_slpm=54, h2_flow_slpm=8, spray_distance_mm=140,
    )
    for k in ("d10", "d50", "d90"):
        tr = sim["trajectories"][k]
        imp = sim["impacts"][k]
        assert float(np.max(tr["Tp_surf_C"])) <= mo.degradation_temp_C
        assert float(np.max(tr["Tp_C"])) <= mo.degradation_temp_C
        assert 1.05 <= imp["spread_factor"] <= 6.2
        assert imp["splat_thickness_um"] >= 0.75

    # 高导热 Mo 的近等温相变验证：0.05 < f_m < 0.95 时平均温度锚定熔点，表面与球心温差 < 20 °C
    tr50 = sim["trajectories"]["d50"]
    mid_melt = (tr50["melt_fraction"] > 0.05) & (tr50["melt_fraction"] < 0.95)
    assert np.any(mid_melt)
    assert np.allclose(tr50["Tp_C"][mid_melt], mo.melting_temp_C, atol=1.5)
    assert float(np.max(np.abs(tr50["Tp_surf_C"] - tr50["Tp_core_C"]))) < 20.0

    # TriplexPro 推荐靶距窗口绝不给出贴近喷嘴的 50–70 mm 过烧距离
    win = sim["coating_tendency"]["recommended_distance_window_mm"]
    assert win[0] >= 95.0


def test_radial_biot_gradient_ceramic_vs_metal():
    """验证低导热 8YSZ 陶瓷毕奥数与径向温差远大于高导热 Mo 金属，且未熔核球心不超熔点。"""
    sim_ysz = simulate_particle_evolution(POWDER_LIBRARY["8YSZ"], torch_key="9MB", arc_current_A=620, h2_flow_slpm=12, spray_distance_mm=115)
    sim_mo = simulate_particle_evolution(POWDER_LIBRARY["Mo"], torch_key="9MB", arc_current_A=620, h2_flow_slpm=12, spray_distance_mm=115)

    tr_ysz = sim_ysz["trajectories"]["d50"]
    tr_mo = sim_mo["trajectories"]["d50"]
    assert float(np.max(tr_ysz["Bi"])) > 10.0 * float(np.max(tr_mo["Bi"]))
    assert float(np.max(tr_ysz["Tp_surf_C"] - tr_ysz["Tp_core_C"])) > 250.0
    unmelted_core_mask = tr_ysz["melt_fraction"] < 0.99
    assert np.all(tr_ysz["Tp_core_C"][unmelted_core_mask] <= POWDER_LIBRARY["8YSZ"].melting_temp_C + 0.5)


def test_wire_plasma_spray_atomization_monotonicity():
    """验证送丝等离子雾化模式（PTWA）随雾化气流量增加液滴谱单调细化，随送丝速度增加质量流量线性上升。"""
    steel = POWDER_LIBRARY["Fe08C_PTWA"]
    s_low_gas = simulate_particle_evolution(
        steel, torch_key="PTWA_Gun", feeding_mode="wire_arc",
        wire_diameter_mm=1.6, wire_feed_m_min=3.0, atomizing_gas_slpm=70.0, arc_current_A=420,
    )
    s_high_gas = simulate_particle_evolution(
        steel, torch_key="PTWA_Gun", feeding_mode="wire_arc",
        wire_diameter_mm=1.6, wire_feed_m_min=4.5, atomizing_gas_slpm=230.0, arc_current_A=420,
    )
    assert s_low_gas["is_wire"] and s_high_gas["is_wire"]
    assert s_high_gas["wire_info"]["d50_um"] < s_low_gas["wire_info"]["d50_um"]
    assert s_high_gas["wire_info"]["mass_feed_g_min"] > s_low_gas["wire_info"]["mass_feed_g_min"]
    assert s_high_gas["impacts"]["d50"]["melt_fraction_pct"] >= 95.0


def test_enrich_powder_properties_never_fabricates_unknown_materials():
    df = pd.DataFrame({
        "powder_type": ["Al2O3_ALO101", "NiCrAlY", "UnknownMysteryAlloy"],
        "arc_current_A": [500, 550, 600],
    })
    out, info = enrich_powder_properties(df)
    assert info["matched_rows"] == 2
    assert "UnknownMysteryAlloy" in info["unmatched_powders"]
    assert out.loc[0, "melting_temperature_C"] == POWDER_LIBRARY["Al2O3"].melting_temp_C
    assert out.loc[1, "melting_temperature_C"] == POWDER_LIBRARY["NiCrAlY"].melting_temp_C
    assert pd.isna(out.loc[2, "melting_temperature_C"])
    assert pd.isna(out.loc[2, "latent_heat_J_kg"])


def test_trajectory_export_and_multistage_benchmark():
    sim = simulate_particle_evolution(POWDER_LIBRARY["Al2O3"], arc_current_A=560, h2_flow_slpm=9, spray_distance_mm=120)
    tdf = trajectory_dataframe(sim)
    assert len(tdf) == 241
    assert "中位d50表面温度_C" in tdf.columns and "中位d50球心温度_C" in tdf.columns
    assert not tdf.isna().any().any()

    bench = generate_multistage_benchmark_dataset(n_batches=8, per_batch=3)
    assert len(bench) == 24
    for col in ("particle_temperature_C", "particle_velocity_m_s", "melting_fraction_pct",
                "spread_factor", "unmelted_particle_pct", "porosity_pct", "bond_strength_MPa"):
        assert col in bench.columns
        assert not bench[col].isna().any()
    assert match_powder("Al2O3_ALO101").key == "Al2O3"


def test_carrier_gas_radial_penetration_bell_curve_and_cermet_rheology():
    """验证径向送粉载气欠穿透->中心穿透->过穿透规律，以及金属陶瓷浓相悬浊黏度对铺展比的约束。"""
    ysz = POWDER_LIBRARY["8YSZ"]
    base = simulate_particle_evolution(ysz, torch_key="9MB", feeding_mode="internal", arc_current_A=620, h2_flow_slpm=12, carrier_gas_slpm=3.5)
    opt_c = base["plasma"]["optimal_carrier_slpm"]
    s_opt = simulate_particle_evolution(ysz, torch_key="9MB", feeding_mode="internal", arc_current_A=620, h2_flow_slpm=12, carrier_gas_slpm=opt_c)
    s_under = simulate_particle_evolution(ysz, torch_key="9MB", feeding_mode="internal", arc_current_A=620, h2_flow_slpm=12, carrier_gas_slpm=max(1.0, opt_c * 0.42))
    s_over = simulate_particle_evolution(ysz, torch_key="9MB", feeding_mode="internal", arc_current_A=620, h2_flow_slpm=12, carrier_gas_slpm=opt_c * 1.85)
    assert s_opt["impacts"]["d50"]["melt_fraction_pct"] > s_under["impacts"]["d50"]["melt_fraction_pct"]
    assert s_opt["impacts"]["d50"]["melt_fraction_pct"] > s_over["impacts"]["d50"]["melt_fraction_pct"]
    assert s_opt["impacts"]["d50"]["impact_velocity_m_s"] > s_under["impacts"]["d50"]["impact_velocity_m_s"]
    assert s_opt["impacts"]["d50"]["impact_velocity_m_s"] > s_over["impacts"]["d50"]["impact_velocity_m_s"]
    assert any("欠穿透" in d for d in s_under["diagnosis"])
    assert any("过穿透" in d for d in s_over["diagnosis"])

    # WC-12Co 金属陶瓷硬质相固态包覆：铺展比不得超过 2.65
    wc = simulate_particle_evolution(POWDER_LIBRARY["WC12Co"], torch_key="TriplexPro", arc_current_A=380, h2_flow_slpm=2, spray_distance_mm=120)
    assert 1.05 <= wc["impacts"]["d50"]["spread_factor"] <= 2.65


def test_predict_and_optimize_enforce_physical_bounds():
    """验证预测区间绝不出现负孔隙率或 >100% 熔融率，且逆向寻优自动剔除违反 d10<=d50 或 H2/Ar<=0.5 的非物理候选点。"""
    from src.core.optimize import candidates
    from src.core.predict import _hard_target_bounds

    hb = _hard_target_bounds()
    assert hb["porosity_pct"] == (0.0, 100.0)
    assert hb["melting_fraction_pct"] == (0.0, 100.0)
    assert hb["particle_velocity_m_s"][0] == 0.0
    assert hb["bond_strength_MPa"][0] == 0.0

    existing = pd.DataFrame({
        "Ar_flow_slpm": [45.0, 50.0, 55.0],
        "H2_flow_slpm": [6.0, 8.0, 10.0],
        "powder_d10_um": [15.0, 18.0, 20.0],
        "powder_d50_um": [35.0, 38.0, 42.0],
        "powder_d90_um": [58.0, 62.0, 68.0],
    })
    cands = candidates(
        {
            "Ar_flow_slpm": (30.0, 60.0),
            "H2_flow_slpm": (0.0, 25.0),
            "powder_d10_um": (10.0, 45.0),
            "powder_d50_um": (25.0, 55.0),
            "powder_d90_um": (45.0, 80.0),
        },
        existing,
        n=500,
        seed=42,
    )
    assert len(cands) > 0
    assert (cands["powder_d10_um"] <= cands["powder_d50_um"]).all()
    assert (cands["powder_d50_um"] <= cands["powder_d90_um"]).all()
    assert (cands["H2_flow_slpm"] <= 0.50 * cands["Ar_flow_slpm"]).all()


def test_spec_benchmarks_t6_t7_t8_b7_and_reference_state():
    """验证物理规格书 §5.4 (T6)、§6.2 (T7)、§8.1 (T8)、§17.3 参考态转换与 §15.2 (B7) 文献基准。"""
    # M1 / §11.5 / §17.3: 0 °C NLPM 与 20 °C SLPM 质量流量精确相差 7.32%
    m_0, d_0 = gas_mass_flow_rate(45.0, 15.0, ref_temp_C=0.0)
    m_20, _ = gas_mass_flow_rate(45.0, 15.0, ref_temp_C=20.0)
    assert abs((m_0 / m_20) - (293.15 / 273.15)) < 1e-6
    assert abs(d_0["Ar"] * 1e3 - 1.337) < 0.003
    assert abs(d_0["H2"] * 1e3 - 0.0225) < 0.0005

    # T6: Chen-Pfender 直径定义 Knudsen 温度跳跃与滑移阻力成对因子
    fh05, fd05 = chen_pfender_knudsen_factors(0.05, accommodation=0.8, gamma=5.0 / 3.0, Pr_s=0.67)
    fh10, fd10 = chen_pfender_knudsen_factors(0.10, accommodation=0.8, gamma=5.0 / 3.0, Pr_s=0.67)
    fh30, fd30 = chen_pfender_knudsen_factors(0.30, accommodation=0.8, gamma=5.0 / 3.0, Pr_s=0.67)
    assert abs(fh05 - 0.781) < 0.01 and abs(fd05 - 0.895) < 0.01
    assert abs(fh10 - 0.641) < 0.01 and abs(fd10 - 0.819) < 0.01
    assert abs(fh30 - 0.373) < 0.01 and abs(fd30 - 0.642) < 0.01

    # T7: Lee-Pfender 强物性修正对流换热系数复现 arXiv:1002.2370 表 3/4 (55 000 W/(m^2·K), ±3%)
    Nu_bench, h_bench = lee_pfender_nusselt_h(50e-6, 8.59, 0.29, 0.0284, 2.42e-4, 1.75, 0.390, 5.65e-5)
    assert abs(Nu_bench - 1.573) < 0.01
    assert abs(h_bench - 55000.0) / 55000.0 < 0.02

    # T8: 线性驻点流小颗粒惯性撞击阈值 α * τ_p = 1/4
    _, hit_24 = stagnation_impaction_parameter(0.24e-3, 1000.0)
    _, hit_26 = stagnation_impaction_parameter(0.26e-3, 1000.0)
    assert hit_24 is False and hit_26 is True

    # B7 (JTST 2001, DPV-2000): Ar 主气流量增加使颗粒速度上升而温度下降（唯一反向作用参数）
    ysz = POWDER_LIBRARY["8YSZ"]
    s_low_ar = simulate_particle_evolution(ysz, torch_key="9MB", arc_current_A=600, ar_flow_slpm=35, h2_flow_slpm=10)
    s_high_ar = simulate_particle_evolution(ysz, torch_key="9MB", arc_current_A=600, ar_flow_slpm=65, h2_flow_slpm=10)
    assert s_high_ar["impacts"]["d50"]["impact_velocity_m_s"] > s_low_ar["impacts"]["d50"]["impact_velocity_m_s"]
    assert s_high_ar["impacts"]["d50"]["surface_temp_C"] < s_low_ar["impacts"]["d50"]["surface_temp_C"]


def test_all_hard_invariants_h_s_i_x_and_size_segregation():
    """验证跨材料体系 14 项硬物理一致性断言（H/S/I/X）100% 通过，以及径向注入真实尺寸分离与半熔层片固芯高度。"""
    cases = [
        simulate_particle_evolution(POWDER_LIBRARY["8YSZ"], torch_key="9MB", feeding_mode="internal", arc_current_A=630, h2_flow_slpm=12, spray_distance_mm=115),
        simulate_particle_evolution(POWDER_LIBRARY["Mo"], torch_key="TriplexPro", feeding_mode="external", arc_current_A=520, h2_flow_slpm=8, spray_distance_mm=130),
        simulate_particle_evolution(POWDER_LIBRARY["Ti6Al4V"], torch_key="F4_MB", feeding_mode="internal", arc_current_A=560, h2_flow_slpm=6, spray_distance_mm=120),
        simulate_particle_evolution(POWDER_LIBRARY["WC12Co"], torch_key="DAPJet", feeding_mode="axial", arc_current_A=420, h2_flow_slpm=3, spray_distance_mm=115),
        simulate_particle_evolution(POWDER_LIBRARY["Fe08C_PTWA"], torch_key="PTWA_Gun", feeding_mode="wire_arc", arc_current_A=420, atomizing_gas_slpm=160, spray_distance_mm=100),
    ]
    for sim in cases:
        inv = sim["invariants"]
        assert inv["all_passed"], f"{sim['powder']['key']} 违反物理断言: {[c for c in inv['checks'] if not c['passed']]}"
        assert inv["passed_count"] == inv["total_count"] == 14

    # 验证径向注入（从 +y 向 -y 穿透）天然产生粒径尺寸分离：y(d10) > y(d50) > y(d90)，轴向注入则完全同轴对称
    ysz_rad = cases[0]
    assert ysz_rad["impacts"]["d10"]["impact_y_mm"] > ysz_rad["impacts"]["d50"]["impact_y_mm"] > ysz_rad["impacts"]["d90"]["impact_y_mm"]
    wc_ax = cases[3]
    assert abs(wc_ax["impacts"]["d50"]["impact_y_mm"]) < 0.3

    # 验证半熔陶瓷颗粒（I-3）严格区分中心固芯高度与外围液环片厚，金属颗粒记录飞行氧化分数（§6.8）
    imp50_ysz = ysz_rad["impacts"]["d50"]
    if imp50_ysz["regime_code"] == "semi_molten":
        assert imp50_ysz["center_height_um"] > imp50_ysz["splat_thickness_um"]
    assert cases[2]["impacts"]["d10"]["oxide_mass_pct"] > 0.0


def test_ml_anchor_calibrates_surface_temperature_dpv_observable():
    """验证 ml_anchor 严格对齐双色测温仪（DPV-2000）实测可观测量 T_surf，而非体均焓反算温度。"""
    ysz = POWDER_LIBRARY["8YSZ"]
    base = simulate_particle_evolution(
        ysz, torch_key="9MB", arc_current_A=630, ar_flow_slpm=42, h2_flow_slpm=12, spray_distance_mm=65,
    )
    base_surf = base["impacts"]["d50"]["surface_temp_C"]
    base_bulk = base["impacts"]["d50"]["impact_temp_C"]
    assert base_surf > base_bulk + 50.0  # 加热段陶瓷液壳过热而固芯未熔，表面温度显著高于体均温度

    # 当实测表面温度恰好等于基准表面温度时，物理场零偏移（旧版误对比体均温度会错误抬高电弧温度）
    sim_exact = simulate_particle_evolution(
        ysz, torch_key="9MB", arc_current_A=630, ar_flow_slpm=42, h2_flow_slpm=12, spray_distance_mm=65,
        ml_anchor={"particle_temperature_C": base_surf},
    )
    assert sim_exact["anchor_applied"]["particle_temperature_C"] == round(base_surf, 1)
    assert abs(sim_exact["impacts"]["d50"]["surface_temp_C"] - base_surf) < 1.0
    assert sim_exact["invariants"]["all_passed"]

    # 当实测表面温度与速度高于基准时，单步守恒边界修正单调推高撞击表面温度与速度且保持 14/14 守恒通过
    sim_up = simulate_particle_evolution(
        ysz, torch_key="9MB", arc_current_A=630, ar_flow_slpm=42, h2_flow_slpm=12, spray_distance_mm=65,
        ml_anchor={"particle_temperature_C": base_surf + 260.0, "particle_velocity_m_s": base["impacts"]["d50"]["impact_velocity_m_s"] + 35.0},
    )
    assert sim_up["impacts"]["d50"]["surface_temp_C"] > base_surf
    assert sim_up["impacts"]["d50"]["impact_velocity_m_s"] > base["impacts"]["d50"]["impact_velocity_m_s"]
    assert sim_up["invariants"]["all_passed"]


def test_virtual_dpv_sensor_censoring_and_multi_condition_calibration():
    """验证虚拟 DPV 双色测温仪冷粗粉漏检正偏差物理效应，以及多工况参数反演标定（L0 → L1-Calibrated）。"""
    import pandas as pd
    from src.core.spray_evolution import calibrate_torch_parameters

    ysz = POWDER_LIBRARY["8YSZ"]
    # 低功率大粒径差下：d10 已熔高温，d90 低于 1550 °C 光电触发门限被漏检 -> DPV 读数高于全羽流真实均值
    sim_low = simulate_particle_evolution(
        ysz, torch_key="9MB", arc_current_A=360, ar_flow_slpm=55, h2_flow_slpm=3,
        d10_um=14.0, d50_um=42.0, d90_um=88.0, spray_distance_mm=130, dpv_T_min_C=1600.0,
    )
    dpv = sim_low["virtual_dpv"]
    assert dpv["temp_bias_C"] > 15.0
    assert dpv["capture_fraction_pct"] < 98.0

    # 构造一组已知真实硬件偏移（eta_scale=1.14, core_scale=1.08, vel_scale=0.91）的多工况虚拟实测表并反演
    true_cal = {"eta_scale": 1.14, "core_scale": 1.08, "vel_scale": 0.91}
    conds = [(480, 46, 8, 105), (560, 42, 11, 115), (640, 40, 13, 120), (560, 50, 9, 140)]
    rows = []
    for cur_i, ar_i, h2_i, dist_i in conds:
        s_gt = simulate_particle_evolution(
            ysz, torch_key="9MB", feeding_mode="internal",
            arc_current_A=cur_i, ar_flow_slpm=ar_i, h2_flow_slpm=h2_i, spray_distance_mm=dist_i,
            calibration=true_cal,
        )
        rows.append({
            "arc_current_A": cur_i, "Ar_flow_slpm": ar_i, "H2_flow_slpm": h2_i, "spray_distance_mm": dist_i,
            "particle_temperature_C": s_gt["virtual_dpv"]["dpv_temp_C"],
            "particle_velocity_m_s": s_gt["virtual_dpv"]["dpv_vel_m_s"],
        })
    cal_res = calibrate_torch_parameters(pd.DataFrame(rows), ysz, torch_key="9MB", feeding_mode="internal")
    assert cal_res["metrics_after"]["temp_rmse_C"] < cal_res["metrics_before"]["temp_rmse_C"] * 0.25
    assert cal_res["metrics_after"]["vel_rmse_m_s"] < cal_res["metrics_before"]["vel_rmse_m_s"] * 0.25

    sim_l1 = simulate_particle_evolution(ysz, torch_key="9MB", calibration=cal_res["calibration"])
    assert sim_l1["metadata"]["fidelity_level"] == "L1-Calibrated"
    assert sim_l1["invariants"]["all_passed"]


def test_zero_leakage_mechanistic_priors_pipeline_predict_optimize_replay(tmp_path):
    """验证零泄漏 L0 物理机理先验特征在训练管线、单参数自动耦合预测、逆向寻优与精确回放中的全链路闭环。"""
    from src.core.optimize import optimize
    from src.core.pipeline import RunConfig, run
    from src.core.predict import LoadedModel
    from src.core.replay import replay
    from src.core.spray_evolution import (
        MECHANISTIC_PRIOR_COLS,
        compute_mechanistic_priors,
        generate_multistage_benchmark_dataset,
    )

    df = generate_multistage_benchmark_dataset(seed=20261126, n_batches=8, per_batch=3)
    # 检验零泄漏性质：篡改目标列数值绝不改变任何 sim_* 物理先验列
    m1, info1 = compute_mechanistic_priors(df)
    df_tampered = df.copy()
    df_tampered["porosity_pct"] = 99.9
    df_tampered["particle_temperature_C"] = 0.0
    m2, _ = compute_mechanistic_priors(df_tampered)
    assert info1["applicable"] is True
    for col in MECHANISTIC_PRIOR_COLS:
        assert np.allclose(m1[col].to_numpy(), m2[col].to_numpy())

    ws = tmp_path / "ws_v35"
    cfg = RunConfig(
        data=df[["batch_id", "powder_type", "feeding_type", "powder_d50_um", "arc_current_A",
                 "Ar_flow_slpm", "H2_flow_slpm", "spray_distance_mm", "porosity_pct"]],
        targets=["porosity_pct"],
        domain="generic",
        mode="L3",
        only_models=["ridge", "rf"],
        nested=False,
        stability=False,
        tune=False,
        is_demo=True,
        mechanistic_priors=True,
        workspace=str(ws),
        master_seed=42,
    )
    res = run(cfg)
    pkg_info = res["results"]["porosity_pct"]["package"]
    assert pkg_info is not None

    lm = LoadedModel(pkg_info["path"], str(ws))
    fc = lm.manifest["feature_contract"]
    assert fc["mechanistic_priors"] is True
    assert set(MECHANISTIC_PRIOR_COLS) <= set(fc["mechanistic_cols"])
    # 交互滑块与寻优搜索空间只暴露可控原始参数，自动隐藏派生 sim_* 列
    raw_ranges = lm.training_ranges()
    assert not (set(MECHANISTIC_PRIOR_COLS) & set(raw_ranges))
    assert {"arc_current_A", "Ar_flow_slpm", "H2_flow_slpm", "spray_distance_mm", "powder_d50_um"} <= set(raw_ranges)

    # 仅传入原始可控参数预测，LoadedModel 自动在内部耦合计算全部 6 项机理先验，与显式传入完全一致
    raw_test = df[["powder_type", "feeding_type", "powder_d50_um", "arc_current_A",
                   "Ar_flow_slpm", "H2_flow_slpm", "spray_distance_mm"]].iloc[:3].copy()
    full_test, _ = compute_mechanistic_priors(raw_test)
    p_auto = lm.predict(raw_test)["table"]["prediction"].to_numpy()
    p_full = lm.predict(full_test)["table"]["prediction"].to_numpy()
    assert np.allclose(p_auto, p_full, rtol=1e-9, atol=1e-9)

    # 逆向寻优直接在可控空间采样并耦合推理
    bounds = {c: (float(lo), float(hi)) for c, (lo, hi) in raw_ranges.items()}
    opt_res = optimize(
        {"porosity_pct": lm},
        {"porosity_pct": "min"},
        bounds,
        df.head(0),
        seed=7,
        n_candidates=120,
        fixed={"powder_type": "8YSZ", "feeding_type": "Internal"},
    )
    assert "recommend" in opt_res

    # 账本回放逐位一致
    rep = replay(res["run_id"], workspace=str(ws))
    assert rep["identical"] is True
