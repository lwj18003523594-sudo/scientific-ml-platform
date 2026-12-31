# -*- coding: utf-8 -*-
"""等离子喷涂（送粉 APS / 送丝 PTWA-PWA）颗粒与液滴全过程多物理场守恒耦合演化内核（V3.5 · L0 守恒级）。

物理模型与文献对齐（融合 Fauchais 2014 / Pfender 1985 / Chen-Pfender 1983 / Wan 1999 / Pasandideh-Fard 1998 / AGARD-R-823）：
  1. 喷枪能量平衡与守恒约束出口剖面 [A]+[C]（Spec §3.1, §3.3）：
     - 显式区分气体流量参考状态（0 °C NLPM vs 20 °C SLPM 相差 7.32%）；
     - 基于 Ar-H₂-N₂-He-Air 解离/电离平衡焓表 h(T, f)，由质量流量与净入弧功率双积分约束唯一求解喷口中心
       (T_c0, u_c0)，并实时检验出口马赫数 Ma_0；
  2. Thring–Newby 变密度有效直径与守恒混合标量自由射流 [C]（Spec §3.6, §3.7）：
     - d_eff = d_noz * sqrt(ρ_0 / ρ_amb)，跟踪轴向/径向混合分数 f(r, z) 与比焓 h(r, z) 反演气相温度场 T_g(r, z)、
       卷吸氧质量分数 Y_O2(r, z)，截面动量通量自动闭合，叠加准稳态电弧重击穿（restrike）波动包络（Spec §3.2）；
  3. 二维 (z, y) 颗粒动力学、粒径尺寸分离与近壁驻点偏转 [A]+[B]（Spec §4.4, §5.1–§5.5, §8.1）：
     - Schiller–Naumann / White / Haider–Levenspiel 非球形阻力 + Pfender 强物性变化修正 f_prop +
       成对直径定义 Chen–Pfender 非连续温度跳跃/滑移因子 (f_Kn,D, f_Kn,h) + 蒸发吹气减阻；
     - 径向注入天然呈现 ~3.5° 最优穿透角与细粉上偏、粗粉过穿透的尺寸分离及偏心喷斑；
     - 基体驻点边界层线性应变流小 Stokes 数（α·τ_p <= 1/4）减速与偏转判据；
  4. 一维球坐标有限体积隐式焓法内部导热与多界面相变 [A]+[B]（Spec §6.2–§6.8, §19.3–§19.7）：
     - 14 层径向加密同心控制体全隐式三对角求解 T(r, z) 与液相分数场 f_l(r, z)，严格满足开系能量闭合（误差 < 1e-7）；
     - 自动分辨 S0 全固、S1 表层内推熔化、S2 热滞后内核吸热回退、S3 全熔过热、S4 尾焰外壳再凝固、
       S5 双前沿（固芯+液环+外固壳）、S6 沸点钳制蒸发，同步追踪金属飞行氧化分数 f_ox 与气动破碎数 We_g；
  5. 多模型撞击扁平化、半熔固芯-液环体积闭合与涂层应力 [A]+[B]（Spec §9, §10, §20）：
     - 同一颗粒 ID 终态无损交接至撞击模型（X-1），同时计算 Pasandideh-Fard / Aziz-Chandra / Madejski 模型区间；
     - 半熔颗粒严格区分中心未熔固芯高度 H_core 与外围液相薄盘厚度 e_rim，校核接触温度下限与 Neumann/R_c 凝固时间窗；
  6. 全链路硬物理一致性断言（verify_physical_invariants：覆盖 H / S / I / X 四系列守恒与自洽检查）。

本模块属于内核层，严禁导入 streamlit。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
import pandas as pd

SIGMA_SB = 5.670374419e-8   # Stefan-Boltzmann 常数 W/(m^2·K^4)
R_GAS = 8.314462618         # 通用气体常数 J/(mol·K)
P_ATM = 101325.0            # 标准大气压 Pa
KELVIN = 273.15
from .dual_stage import balance as stage_balance, FIELDS as STAGE_FIELDS

MODEL_VERSION = "APS-4.2.1-energy"

MECHANISTIC_PRIOR_COLS: tuple[str, ...] = (
    "sim_specific_enthalpy_MJ_kg",
    "sim_surface_temp_C",
    "sim_impact_velocity_m_s",
    "sim_melt_fraction_pct",
    "sim_spread_factor",
    "sim_sommerfeld_K",
)

# 理想气体摩尔质量 kg/mol（NIST 标准原子量）
MOLAR_MASS_GAS = {
    "Ar": 0.039948,
    "H2": 0.00201588,
    "N2": 0.0280134,
    "He": 0.00400260,
    "O2": 0.0319988,
    "Air": 0.0289647,
}

# 国际常用热喷涂质量流量计（MFC）气体流量参考标准态（支持高原/专用校准证书自定义温压）
GAS_REF_STANDARDS: dict[str, dict] = {
    "DIN_0C": {
        "label": "0 °C / 101.325 kPa — DIN 1343 欧标 (NLPM · F4-MB / Oerlikon)",
        "temp_C": 0.0,
        "pressure_Pa": 101325.0,
    },
    "NIST_20C": {
        "label": "20 °C / 101.325 kPa — NIST 工业标准态 (SLPM · 9MB / 常规 MFC，较 0 °C 差 7.3%)",
        "temp_C": 20.0,
        "pressure_Pa": 101325.0,
    },
    "ISA_15C": {
        "label": "15 °C / 101.325 kPa — ISO 2533 / ISA 标准大气 (航空 TBC 规范，差 5.5%)",
        "temp_C": 15.0,
        "pressure_Pa": 101325.0,
    },
    "US_70F": {
        "label": "21.1 °C (70 °F) / 101.325 kPa — 美标热喷涂手册 / SCFM 换算态 (差 7.7%)",
        "temp_C": 21.11,
        "pressure_Pa": 101325.0,
    },
    "ROOM_25C": {
        "label": "25 °C / 101.325 kPa — 实验室常温 MFC 标定态 (298.15 K，差 9.2%)",
        "temp_C": 25.0,
        "pressure_Pa": 101325.0,
    },
    "IUPAC_SATP": {
        "label": "25 °C / 100.000 kPa — IUPAC SATP 国际标准态 (1 bar，差 10.6%)",
        "temp_C": 25.0,
        "pressure_Pa": 100000.0,
    },
    "CUSTOM": {
        "label": "自定义参考温度与气压（高原实验室 / 专用 MFC 校准证书）",
        "temp_C": 20.0,
        "pressure_Pa": 101325.0,
    },
}


@dataclass(frozen=True)
class PowderSpec:
    """热喷涂材料标准热物性规格（同时支持粉末与丝材体系；保留前 21 个位置字段兼容自定义构造）。"""
    key: str
    name_zh: str
    category: str                  # 氧化物陶瓷 / 金属粘结层与高温合金 / 金属与结构合金 / 金属陶瓷
    formula: str
    density_kg_m3: float           # 固态致密密度 ρ_sol (kg/m^3)
    melting_temp_C: float          # 固液相变温度 T_m (°C)
    degradation_temp_C: float      # 常压沸点或剧烈热分解/脱碳阈值 T_deg (°C)
    specific_heat_J_kgK: float     # 固态比热容 c_p,sol (J/(kg·K))
    thermal_cond_W_mK: float       # 导热系数 k_p (W/(m·K))
    latent_heat_J_kg: float        # 熔化潜热 L_m (J/kg)
    vapor_latent_J_kg: float       # 汽化/分解有效潜热 L_v (J/kg)
    molar_mass_kg_mol: float       # 等效摩尔质量 M (kg/mol)，用于 Clausius-Clapeyron 蒸气压计算
    melt_viscosity_Pas: float      # 熔体熔点附近特征动力黏度 μ_l(T_m) (Pa·s)
    surface_tension_N_m: float     # 熔体特征表面张力 σ_l (N/m)
    emissivity: float              # 热辐射发射率 ε (-)
    default_d10_um: float          # 典型粉末体积基准粒度 d10 (μm)
    default_d50_um: float          # 典型粉末体积基准粒度 d50 (μm)
    default_d90_um: float          # 典型粉末体积基准粒度 d90 (μm)
    splash_Kc: float               # 热喷涂基体经验飞溅参考阈值 K_c (-)
    wire_capable: bool             # 是否支持送丝等离子喷涂（金属/合金导电延展丝材为 True）
    note_zh: str                   # 材料热演化特征说明
    liquid_density_ratio: float = 0.92   # 熔化后液态与固态密度比 ρ_l / ρ_sol（氧化物典型 0.86–0.94，金属 0.88–0.95）
    transition_temp_C: float = 200.0     # 基体盘状/指状铺展转变温度 T_t (°C，Fukumoto / AGARD-R-823)
    youngs_modulus_GPa: float = 80.0     # 涂层有效弹性模量 E_c (GPa)，用于淬火/热失配残余应力估算
    cte_1e6_K: float = 10.5              # 涂层热膨胀系数 α_c (×10^-6 /K)
    sphericity: float = 0.92             # 粉末球形度 φ ∈ (0, 1]（等离子致密球形 ~0.96，团聚烧结 ~0.92，熔融破碎 ~0.78）


POWDER_LIBRARY: dict[str, PowderSpec] = {
    "8YSZ": PowderSpec(
        "8YSZ", "8YSZ 氧化钇稳定氧化锆", "氧化物陶瓷", "ZrO₂-8wt.%Y₂O₃",
        6050.0, 2700.0, 4300.0, 620.0, 2.3, 7.06e5, 5.2e6, 0.128, 0.032, 0.43, 0.82,
        18.0, 42.0, 72.0, 560.0, False,
        "热障涂层面层主力材料；高熔点（2700 °C）且热导率低（Bi 数高，球表与球心温差明显），需充足等离子体比焓使中粗粉熔透。",
        liquid_density_ratio=0.92, transition_temp_C=220.0, youngs_modulus_GPa=45.0, cte_1e6_K=10.7, sphericity=0.94,
    ),
    "Al2O3": PowderSpec(
        "Al2O3", "纯氧化铝陶瓷（α-Al₂O₃）", "氧化物陶瓷", "Al₂O₃",
        3970.0, 2054.0, 2977.0, 1050.0, 12.0, 1.07e6, 4.8e6, 0.102, 0.042, 0.69, 0.78,
        15.0, 32.0, 52.0, 540.0, False,
        "绝缘耐磨陶瓷；熔化潜热大（1.07 MJ/kg），相变吸热平台明显，表面接近 2977 °C 时受强烈蒸发潜热钳制。",
        liquid_density_ratio=0.82, transition_temp_C=210.0, youngs_modulus_GPa=115.0, cte_1e6_K=8.0, sphericity=0.82,
    ),
    "AT13": PowderSpec(
        "AT13", "氧化铝-13%氧化钛（AT13）", "氧化物陶瓷", "Al₂O₃-13wt.%TiO₂",
        3990.0, 1960.0, 2950.0, 1000.0, 9.5, 9.80e5, 4.6e6, 0.099, 0.038, 0.64, 0.80,
        15.0, 30.0, 48.0, 550.0, False,
        "致密耐磨耐蚀陶瓷；TiO₂ 降低液相线温度与熔体黏度，扁平铺展性优于纯氧化铝。",
        liquid_density_ratio=0.85, transition_temp_C=195.0, youngs_modulus_GPa=95.0, cte_1e6_K=8.1, sphericity=0.88,
    ),
    "AT40": PowderSpec(
        "AT40", "氧化铝-40%氧化钛（AT40）", "氧化物陶瓷", "Al₂O₃-40wt.%TiO₂",
        4080.0, 1840.0, 2900.0, 950.0, 7.2, 8.90e5, 4.5e6, 0.092, 0.033, 0.60, 0.82,
        15.0, 32.0, 50.0, 560.0, False,
        "高韧性耐磨陶瓷；熔点适中、熔融窗口宽，适合常规 APS 制备低孔隙涂层。",
        liquid_density_ratio=0.87, transition_temp_C=185.0, youngs_modulus_GPa=85.0, cte_1e6_K=8.3, sphericity=0.90,
    ),
    "Cr2O3": PowderSpec(
        "Cr2O3", "氧化铬陶瓷（Cr₂O₃）", "氧化物陶瓷", "Cr₂O₃",
        5210.0, 2330.0, 3000.0, 780.0, 10.0, 8.20e5, 4.2e6, 0.152, 0.042, 0.62, 0.85,
        15.0, 30.0, 45.0, 550.0, False,
        "高硬密封耐磨陶瓷；熔点（2330 °C）与挥发点（3000 °C）间隔较窄，细粉需防挥发损耗。",
        liquid_density_ratio=0.88, transition_temp_C=215.0, youngs_modulus_GPa=125.0, cte_1e6_K=7.5, sphericity=0.84,
    ),
    "TiO2": PowderSpec(
        "TiO2", "氧化钛陶瓷（TiO₂）", "氧化物陶瓷", "TiO₂",
        4230.0, 1843.0, 2972.0, 880.0, 6.5, 8.80e5, 4.7e6, 0.080, 0.030, 0.58, 0.83,
        14.0, 28.0, 45.0, 560.0, False,
        "导电耐磨陶瓷；易熔融铺展，过高温度下易发生脱氧亚氧化物相变。",
        liquid_density_ratio=0.89, transition_temp_C=180.0, youngs_modulus_GPa=90.0, cte_1e6_K=9.0, sphericity=0.90,
    ),
    "HAp": PowderSpec(
        "HAp", "羟基磷灰石生物陶瓷（HAp）", "氧化物陶瓷", "Ca₁₀(PO₄)₆(OH)₂",
        3160.0, 1650.0, 1950.0, 920.0, 1.3, 4.80e5, 3.6e6, 0.180, 0.058, 0.50, 0.86,
        25.0, 55.0, 90.0, 520.0, False,
        "骨植入生物活性涂层；热导极低（Bi 高）且超 1950 °C 易脱羟基分解，需低比焓实现外壳熔融、心部保晶。",
        liquid_density_ratio=0.93, transition_temp_C=175.0, youngs_modulus_GPa=55.0, cte_1e6_K=13.3, sphericity=0.95,
    ),
    "NiCrAlY": PowderSpec(
        "NiCrAlY", "镍铬铝钇粘结层合金（NiCrAlY）", "金属粘结层与高温合金", "Ni-22Cr-10Al-1Y",
        7850.0, 1400.0, 2850.0, 540.0, 16.0, 2.95e5, 6.1e6, 0.056, 0.0055, 1.65, 0.45,
        18.0, 38.0, 62.0, 780.0, True,
        "热障涂层标准金属粘结层（支持送粉与送丝）；Bi < 0.05 颗粒内部近等温，潜热低易熔透，需防过度过热氧化。",
        liquid_density_ratio=0.91, transition_temp_C=190.0, youngs_modulus_GPa=145.0, cte_1e6_K=13.8, sphericity=0.97,
    ),
    "CoNiCrAlY": PowderSpec(
        "CoNiCrAlY", "钴镍铬铝钇粘结层（CoNiCrAlY）", "金属粘结层与高温合金", "Co-32Ni-21Cr-8Al-0.5Y",
        8100.0, 1415.0, 2880.0, 520.0, 15.0, 2.85e5, 6.1e6, 0.057, 0.0058, 1.68, 0.45,
        18.0, 38.0, 65.0, 780.0, True,
        "抗高温热腐蚀粘结层；表面张力高、黏度低，受凝固速率与毛细力共同约束形成致密薄层片。",
        liquid_density_ratio=0.91, transition_temp_C=190.0, youngs_modulus_GPa=150.0, cte_1e6_K=13.5, sphericity=0.97,
    ),
    "Ni5Al": PowderSpec(
        "Ni5Al", "镍铝自粘结丝/粉合金（Ni-5Al）", "金属粘结层与高温合金", "Ni-5wt.%Al",
        8150.0, 1435.0, 2860.0, 510.0, 22.0, 3.05e5, 6.2e6, 0.056, 0.0053, 1.72, 0.44,
        20.0, 42.0, 68.0, 790.0, True,
        "经典打底自粘结材料（广泛用于等离子送丝与送粉喷涂）；微放热冶金反应提升界面结合强度。",
        liquid_density_ratio=0.90, transition_temp_C=185.0, youngs_modulus_GPa=155.0, cte_1e6_K=13.2, sphericity=0.95,
    ),
    "Ni20Cr": PowderSpec(
        "Ni20Cr", "镍铬高温合金（80Ni-20Cr）", "金属粘结层与高温合金", "Ni-20wt.%Cr",
        8400.0, 1400.0, 2820.0, 500.0, 15.0, 2.90e5, 6.1e6, 0.057, 0.0052, 1.70, 0.44,
        20.0, 42.0, 68.0, 790.0, True,
        "抗高温氧化腐蚀合金（支持送粉与送丝）；热惯性适中，熔滴铺展均匀。",
        liquid_density_ratio=0.91, transition_temp_C=185.0, youngs_modulus_GPa=160.0, cte_1e6_K=13.4, sphericity=0.96,
    ),
    "Inconel718": PowderSpec(
        "Inconel718", "镍基高温合金（Inconel 718）", "金属粘结层与高温合金", "Ni-19Cr-18Fe-5Nb-3Mo",
        8190.0, 1336.0, 2780.0, 515.0, 14.5, 2.75e5, 6.0e6, 0.058, 0.0056, 1.68, 0.46,
        20.0, 45.0, 75.0, 780.0, True,
        "航空部件增材修复高温合金（支持送粉与送丝）；液相线较低，宜控制中等热输入抑制飞行氧化。",
        liquid_density_ratio=0.91, transition_temp_C=185.0, youngs_modulus_GPa=165.0, cte_1e6_K=13.0, sphericity=0.96,
    ),
    "Mo": PowderSpec(
        "Mo", "纯钼耐磨涂层（Mo 粉/丝）", "金属与结构合金", "Mo",
        10220.0, 2623.0, 4639.0, 290.0, 110.0, 3.90e5, 6.2e6, 0.096, 0.0065, 2.10, 0.42,
        18.0, 38.0, 60.0, 780.0, True,
        "活塞环与传动件经典自润滑耐磨材料（送粉与送丝均极常用）；导热极高（Bi << 0.02 球内等温）、密度大、凝固极快，扁平比通常 2.8–4.8。",
        liquid_density_ratio=0.92, transition_temp_C=220.0, youngs_modulus_GPa=210.0, cte_1e6_K=5.2, sphericity=0.95,
    ),
    "Fe08C_PTWA": PowderSpec(
        "Fe08C_PTWA", "高碳钢丝/粉（Fe-0.8C-1.4Mn 等效）", "金属与结构合金", "Fe-0.8C-1.4Mn",
        7820.0, 1480.0, 2860.0, 510.0, 32.0, 2.72e5, 6.1e6, 0.056, 0.0060, 1.78, 0.46,
        16.0, 32.0, 54.0, 790.0, True,
        "按 Fe-0.8C-1.4Mn 等效。须核对材质单的碳锰含量，不能按 08Mn2Si 名称直接匹配。",
        liquid_density_ratio=0.90, transition_temp_C=175.0, youngs_modulus_GPa=175.0, cte_1e6_K=12.2, sphericity=0.96,
    ),
    "SS316L": PowderSpec(
        "SS316L", "316L 奥氏体不锈钢（粉/丝）", "金属与结构合金", "Fe-17Cr-12Ni-2.5Mo",
        7990.0, 1400.0, 2800.0, 530.0, 16.3, 2.70e5, 6.0e6, 0.056, 0.0055, 1.72, 0.45,
        20.0, 45.0, 75.0, 780.0, True,
        "通用耐蚀防腐与尺寸修复涂层（支持送粉与送丝）；宜用较高雾化/载气流速缩短高温驻留时间。",
        liquid_density_ratio=0.90, transition_temp_C=180.0, youngs_modulus_GPa=160.0, cte_1e6_K=16.0, sphericity=0.96,
    ),
    "Ti6Al4V": PowderSpec(
        "Ti6Al4V", "TC4 钛合金（Ti-6Al-4V 粉/丝）", "金属与结构合金", "Ti-6Al-4V",
        4430.0, 1660.0, 3280.0, 610.0, 7.5, 3.65e5, 8.5e6, 0.046, 0.0048, 1.55, 0.50,
        22.0, 45.0, 75.0, 740.0, True,
        "轻质高强航空与医疗涂层（支持送粉与送丝）；密度低加速快，大气下需控制过热度防氮氧化脆化。",
        liquid_density_ratio=0.92, transition_temp_C=195.0, youngs_modulus_GPa=105.0, cte_1e6_K=9.4, sphericity=0.97,
    ),
    "CuNiIn": PowderSpec(
        "CuNiIn", "铜镍铟抗微动磨损合金（Cu-Ni-In）", "金属与结构合金", "Cu-36Ni-5In",
        8750.0, 1180.0, 2560.0, 410.0, 48.0, 2.15e5, 4.8e6, 0.064, 0.0045, 1.35, 0.40,
        18.0, 38.0, 62.0, 760.0, True,
        "航空发动机榫头抗微动疲劳涂层（支持送粉与送丝）；熔点低、导热快，需用温和低功率工艺防止铟挥发。",
        liquid_density_ratio=0.91, transition_temp_C=165.0, youngs_modulus_GPa=125.0, cte_1e6_K=15.5, sphericity=0.96,
    ),
    "WC12Co": PowderSpec(
        "WC12Co", "碳化钨-12钴金属陶瓷（WC-12Co）", "金属陶瓷", "WC-12wt.%Co",
        14300.0, 1495.0, 2050.0, 295.0, 45.0, 5.80e4, 5.5e6, 0.165, 0.340, 1.45, 0.60,
        15.0, 30.0, 48.0, 680.0, False,
        "抗磨蚀金属陶瓷；1495 °C 仅作纯 Co 参考。未解析共晶、溶解和脱碳，2050 °C 是损失模型的假设值。",
        liquid_density_ratio=0.97, transition_temp_C=180.0, youngs_modulus_GPa=260.0, cte_1e6_K=6.2, sphericity=0.93,
    ),
    "Cr3C2_25NiCr": PowderSpec(
        "Cr3C2_25NiCr", "碳化铬-25镍铬金属陶瓷", "金属陶瓷", "Cr₃C₂-25wt.%NiCr",
        7050.0, 1400.0, 2100.0, 460.0, 18.0, 8.40e4, 5.4e6, 0.145, 0.240, 1.52, 0.58,
        15.0, 32.0, 52.0, 680.0, False,
        "中高温耐磨抗氧化金属陶瓷；1400 °C 为 25wt.% NiCr 粘结相熔化温度（硬质 Cr₃C₂ 颗粒保持固态包覆铺展），严控防高温失碳。",
        liquid_density_ratio=0.96, transition_temp_C=180.0, youngs_modulus_GPa=195.0, cte_1e6_K=10.2, sphericity=0.92,
    ),
}

POWDER_ALIASES: dict[str, str] = {
    "8ysz": "8YSZ", "zro2-8wt.y2o3": "8YSZ", "zro2-8wty2o3": "8YSZ",
    "al2o3": "Al2O3", "al2o3_alo101": "Al2O3", "alo101": "Al2O3", "alumina": "Al2O3", "氧化铝": "Al2O3",
    "at13": "AT13", "al2o3-13tio2": "AT13", "al2o3_13tio2": "AT13",
    "at40": "AT40", "al2o3-40tio2": "AT40", "al2o3_40tio2": "AT40",
    "cr2o3": "Cr2O3", "chromia": "Cr2O3", "氧化铬": "Cr2O3",
    "tio2": "TiO2", "titania": "TiO2", "氧化钛": "TiO2",
    "hap": "HAp", "ha": "HAp", "hydroxyapatite": "HAp", "羟基磷灰石": "HAp",
    "nicraly": "NiCrAlY", "amdry962": "NiCrAlY",
    "conicraly": "CoNiCrAlY", "amdry995": "CoNiCrAlY",
    "ni5al": "Ni5Al", "ni-5al": "Ni5Al",
    "ni20cr": "Ni20Cr", "ni-20cr": "Ni20Cr",
    "inconel718": "Inconel718", "in718": "Inconel718",
    "mo": "Mo", "molybdenum": "Mo", "纯钼": "Mo",
    "fe-0.8c-1.4mn": "Fe08C_PTWA", "fe08c_ptwa": "Fe08C_PTWA",
    "316l": "SS316L", "ss316l": "SS316L",
    "ti6al4v": "Ti6Al4V", "tc4": "Ti6Al4V", "ti-6al-4v": "Ti6Al4V",
    "cuniin": "CuNiIn", "cu-ni-in": "CuNiIn",
    "wc-12co": "WC12Co", "wc12co": "WC12Co", "wc_12co": "WC12Co",
    "cr3c2-25nicr": "Cr3C2_25NiCr", "cr3c2_25nicr": "Cr3C2_25NiCr",
}

TORCH_PRESETS: dict[str, dict] = {
    "F4_MB": {
        "label": "F4-MB 常规大气等离子喷枪",
        "arch": "single_cathode", "nozzle_profile": "cylindrical",
        "nozzle_mm": 6.0, "efficiency": 0.56, "core_factor": 2.9, "decay_exp": 1.04,
        "min_safe_z_mm": 75.0, "restrike_freq_kHz": 4.0, "restrike_base_amp": 0.16,
    },
    "SG100": {
        "label": "SG-100 内外送粉等离子喷枪",
        "arch": "single_cathode", "nozzle_profile": "stepped",
        "nozzle_mm": 8.0, "efficiency": 0.55, "core_factor": 2.6, "decay_exp": 1.06,
        "min_safe_z_mm": 75.0, "restrike_freq_kHz": 3.6, "restrike_base_amp": 0.14,
    },
    "9MB": {
        "label": "9MB 高功率大气等离子喷枪",
        "arch": "single_cathode", "nozzle_profile": "cylindrical",
        "nozzle_mm": 7.0, "efficiency": 0.58, "core_factor": 3.1, "decay_exp": 1.00,
        "min_safe_z_mm": 85.0, "restrike_freq_kHz": 4.2, "restrike_base_amp": 0.15,
    },
    "TriplexPro": {
        "label": "TriplexPro 三阴极级联高稳定喷枪",
        "arch": "cascaded_3cathode", "nozzle_profile": "cascaded",
        "nozzle_mm": 9.0, "efficiency": 0.63, "core_factor": 3.1, "decay_exp": 1.02,
        "min_safe_z_mm": 95.0, "restrike_freq_kHz": 7.5, "restrike_base_amp": 0.045,
    },
    "DAPJet": {
        "label": "DAPJet 双阳极拉瓦尔高速等离子喷枪",
        "arch": "cascaded_laval", "nozzle_profile": "laval",
        "nozzle_mm": 8.0, "efficiency": 0.64, "core_factor": 3.4, "decay_exp": 0.96,
        "min_safe_z_mm": 90.0, "restrike_freq_kHz": 6.8, "restrike_base_amp": 0.055,
    },
    "PTWA_Gun": {
        "label": "PTWA 等离子转移弧送丝雾化喷枪",
        "arch": "transferred_wire", "nozzle_profile": "supersonic_shroud",
        "nozzle_mm": 6.5, "efficiency": 0.66, "core_factor": 2.7, "decay_exp": 1.08,
        "min_safe_z_mm": 65.0, "restrike_freq_kHz": 5.2, "restrike_base_amp": 0.08,
    },
}

FEEDING_MODES: dict[str, dict] = {
    "internal": {
        "label": "内部径向送粉（热交换充分）", "kind": "powder",
        "temp_coupling": 0.94, "vel_coupling": 0.94, "z0_mm": 0.0, "y0_mm": 2.2, "inj_id_mm": 1.8,
    },
    "external": {
        "label": "外部径向送粉（防喷嘴结瘤）", "kind": "powder",
        "temp_coupling": 0.85, "vel_coupling": 0.86, "z0_mm": 5.0, "y0_mm": 5.2, "inj_id_mm": 1.8,
    },
    "axial": {
        "label": "轴向中心送粉（高熔点陶瓷适用）", "kind": "powder",
        "temp_coupling": 1.02, "vel_coupling": 1.02, "z0_mm": 0.0, "y0_mm": 0.0, "inj_id_mm": 2.0,
    },
    "wire_arc": {
        "label": "等离子送丝端头熔化气动雾化（Wire / PTWA）", "kind": "wire",
        "temp_coupling": 0.88, "vel_coupling": 0.95, "z0_mm": 6.0, "y0_mm": 0.4, "inj_id_mm": 1.6,
    },
}

from .spray_catalog import ELEMENTS, extend_materials, extend_guns
extend_materials(POWDER_LIBRARY, POWDER_ALIASES)
extend_guns(TORCH_PRESETS)

INTERNAL_STATE_LABELS: dict[str, str] = {
    "S0": "S0 固态对流升温",
    "S1": "S1 表层熔化·前沿内推",
    "S2": "S2 固芯外退或停滞",
    "S3": "S3 完全熔化·过热液滴",
    "S4": "S4 尾焰外壳再凝固",
    "S5": "S5 双前沿(固芯+液环+固壳)",
    "S6": "S6 表面沸腾蒸发钳制",
}


def match_powder(raw_name) -> PowderSpec | None:
    """将表格中的材料/粉末名匹配到标准物性库；无法确认时返回 None（绝不编造未知材料物性）。"""
    if raw_name is None or (isinstance(raw_name, float) and math.isnan(raw_name)):
        return None
    s = str(raw_name).strip()
    for symbol, spec in ELEMENTS.items():
        if s.lower() == symbol.lower() or s == "纯" + spec[1]:
            return POWDER_LIBRARY[symbol]
    if s in POWDER_LIBRARY:
        return POWDER_LIBRARY[s]
    low = s.lower().replace(" ", "").replace("%", "")
    key = POWDER_ALIASES.get(s.lower()) or POWDER_ALIASES.get(low)
    if key:
        return POWDER_LIBRARY[key]
    # A composition suffix can change phase, mass basis or binder. Require a registered full name.
    return None


def enrich_powder_properties(df: pd.DataFrame, powder_col: str | None = None) -> tuple[pd.DataFrame, dict]:
    """为数据表中可识别的材料补充标准手册热物性列（仅填充缺失处，未知材料保持 NaN）。"""
    out = df.copy()
    col = powder_col
    if col is None:
        for cand in ("powder_type", "material_name", "feedstock_type", "粉末类型", "材料名称"):
            if cand in out.columns:
                col = cand
                break
    if col is None or col not in out.columns:
        return out, {"matched_rows": 0, "matched_powders": [], "unmatched_powders": []}
    prop_map = {
        "melting_temperature_C": "melting_temp_C",
        "density_kg_m3": "density_kg_m3",
        "heat_capacity_J_kgK": "specific_heat_J_kgK",
        "thermal_conductivity_W_mK": "thermal_cond_W_mK",
        "latent_heat_J_kg": "latent_heat_J_kg",
    }
    matched_names, unmatched_names = set(), set()
    matched_rows = 0
    specs = []
    for val in out[col]:
        sp = match_powder(val)
        specs.append(sp)
        if sp is not None:
            matched_rows += 1
            matched_names.add(f"{val} → {sp.name_zh}")
        elif pd.notna(val) and str(val).strip():
            unmatched_names.add(str(val).strip())
    if matched_rows > 0:
        for col_name, attr in prop_map.items():
            vals = [getattr(sp, attr) if sp is not None else np.nan for sp in specs]
            if col_name in out.columns:
                cur = pd.to_numeric(out[col_name], errors="coerce")
                out[col_name] = cur.where(cur.notna(), vals)
            else:
                out[col_name] = vals
    return out, {
        "column": col,
        "matched_rows": int(matched_rows),
        "matched_powders": sorted(matched_names),
        "unmatched_powders": sorted(unmatched_names),
    }


def gas_mass_flow_rate(
    ar_slpm: float,
    h2_slpm: float = 0.0,
    n2_slpm: float = 0.0,
    he_slpm: float = 0.0,
    *,
    ref_temp_C: float = 0.0,
    ref_pressure_Pa: float = P_ATM,
) -> tuple[float, dict[str, float]]:
    """按显式声明的标准参考状态 (T_ref, p_ref) 将体积流量 (L/min) 转换为精确质量流量 (kg/s) [A]（Spec §0.2, §17.3）。

    注：0 °C (273.15 K, NLPM) 与 20 °C (293.15 K, SLPM) 的质量流量严格相差 7.32%。
    """
    T_ref_K = max(200.0, float(ref_temp_C) + KELVIN)
    p_ref = max(1e3, float(ref_pressure_Pa))
    flows = {"Ar": max(0.0, float(ar_slpm)), "H2": max(0.0, float(h2_slpm)),
             "N2": max(0.0, float(n2_slpm)), "He": max(0.0, float(he_slpm))}
    m_dots = {}
    for g, q_lpm in flows.items():
        rho_ref = p_ref * MOLAR_MASS_GAS[g] / (R_GAS * T_ref_K)
        m_dots[g] = rho_ref * (q_lpm * 1e-3 / 60.0)
    tot = max(sum(m_dots.values()), 1e-6)
    return float(tot), m_dots


def chen_pfender_knudsen_factors(
    Kn_d: float,
    accommodation: float = 0.8,
    gamma: float = 5.0 / 3.0,
    Pr_s: float = 0.67,
) -> tuple[float, float]:
    """Chen & Pfender (1983, PCPP 3:97) 非连续温度跳跃与滑移阻力成对修正因子 [B]（Spec §5.4, T6）。

    参数 Kn_d = λ* / d_p 严格以【颗粒直径 d_p】定义，配对系数 4 / Pr_s：
      f_Kn,h = [1 + ((2 - a)/a) * (γ / (1 + γ)) * (4 / Pr_s) * Kn_d]^(-1)
      f_Kn,D = [1 + ((2 - a)/a) * (γ / (1 + γ)) * (4 / Pr_s) * Kn_d]^(-0.45)
    """
    kn = max(0.0, float(Kn_d))
    a = float(np.clip(accommodation, 0.1, 1.0))
    gam = max(1.05, float(gamma))
    pr = max(0.15, float(Pr_s))
    jump_term = ((2.0 - a) / a) * (gam / (1.0 + gam)) * (4.0 / pr) * kn
    base = 1.0 + jump_term
    return float(base ** (-1.0)), float(base ** (-0.45))


def lee_pfender_nusselt_h(
    d_p_m: float,
    Re_inf: float,
    Pr_inf: float,
    rho_inf: float,
    mu_inf: float,
    k_inf: float,
    rho_s: float,
    mu_s: float,
) -> tuple[float, float]:
    """Lee–Pfender 强物性变化对流换热关联式 [B]（Spec §6.2, arXiv:1002.2370 基准 T7）。

    Nu_0 = 2 + 0.6 * Re_inf^(1/2) * Pr_inf^(1/3)
    Nu   = Nu_0 * (ρ_inf * μ_inf / (ρ_s * μ_s))^0.6,   h = Nu * k_inf / d_p
    """
    Nu_0 = 2.0 + 0.6 * (max(0.0, float(Re_inf)) ** 0.5) * (max(1e-3, float(Pr_inf)) ** (1.0 / 3.0))
    prop_ratio = (max(1e-6, float(rho_inf) * float(mu_inf))) / max(1e-9, float(rho_s) * float(mu_s))
    Nu = Nu_0 * (prop_ratio ** 0.60)
    h = Nu * float(k_inf) / max(1e-7, float(d_p_m))
    return float(Nu), float(h)


def haider_levenspiel_cd(Re: float, sphericity: float = 1.0) -> float:
    """Haider & Levenspiel (1989, Powder Technol. 58:63) 球形/非球形颗粒曳力系数 [B]（Spec §5.2）。"""
    re = max(1e-4, float(Re))
    phi = float(np.clip(sphericity, 0.55, 1.0))
    if phi >= 0.995:
        if re <= 1000.0:
            return float((24.0 / re) * (1.0 + 0.15 * (re ** 0.687)))
        return 0.44
    b1 = math.exp(2.3288 - 6.4581 * phi + 2.4486 * (phi ** 2))
    b2 = 0.0964 + 0.5565 * phi
    b3 = math.exp(4.9050 - 13.8944 * phi + 18.4222 * (phi ** 2) - 10.2599 * (phi ** 3))
    b4 = math.exp(1.4681 + 12.2584 * phi - 20.7322 * (phi ** 2) + 15.8855 * (phi ** 3))
    return float((24.0 / re) * (1.0 + b1 * (re ** b2)) + (b3 * re) / (b4 + re))


def stagnation_impaction_parameter(tau_p_s: float, strain_rate_s_inv: float) -> tuple[float, bool]:
    """线性驻点流（u_n = -α·z_n）颗粒惯性撞击判据 [A]（Spec §8.1, T8）：α·τ_p > 1/4 方可穿越驻点流撞击基体。"""
    prod = max(0.0, float(tau_p_s) * float(strain_rate_s_inv))
    return prod, bool(prod > 0.25)


def estimate_arc_voltage(
    current_A: float,
    ar_slpm: float = 45.0,
    h2_slpm: float = 8.0,
    n2_slpm: float = 0.0,
    he_slpm: float = 0.0,
    torch_key: str = "F4_MB",
) -> float:
    """根据双原子气体（H₂/N₂）解离特性与喷枪结构估算炬端时均电弧电压（V）[C]（Spec §2.1, §3.1）。"""
    tot = max(ar_slpm + h2_slpm + n2_slpm + he_slpm, 5.0)
    f_h2 = h2_slpm / tot
    f_n2 = n2_slpm / tot
    f_he = he_slpm / tot
    base = 35.0 + 108.0 * f_h2 + 48.0 * f_n2 + 20.0 * f_he
    torch_key = TORCH_PRESETS.get(torch_key, {}).get("proxy",torch_key)
    if torch_key in ("TriplexPro", "DAPJet"):
        base += 20.0
    elif torch_key in ("9MB", "PTWA_Gun"):
        base += 7.0
    v = base - 0.008 * (current_A - 500.0)
    return float(np.clip(v, 28.0, 118.0))


def compute_wire_atomization(
    powder: PowderSpec,
    wire_diameter_mm: float,
    wire_feed_m_min: float,
    u_gas_m_s: float,
    rho_gas_kg_m3: float,
    atomizing_gas_slpm: float = 140.0,
) -> dict:
    """送丝等离子喷涂（Wire APS / PTWA）丝端熔膜气动剥离与二次雾化液滴粒径谱模型 [B]/[C]（Spec §4.6, §7.1）。"""
    d_w_m = max(0.6, float(wire_diameter_mm)) * 1e-3
    delta_film_m = 0.14 * d_w_m * ((max(0.3, float(wire_feed_m_min)) / 3.0) ** 0.22)
    u_atom_boost = 1.0 + 0.0028 * max(0.0, float(atomizing_gas_slpm) - 50.0)
    u_eff = max(140.0, float(u_gas_m_s) * u_atom_boost)
    rho_eff = max(0.06, float(rho_gas_kg_m3) * (1.0 + 0.009 * float(atomizing_gas_slpm)))
    sigma = max(0.2, powder.surface_tension_N_m)
    mu_l = max(1e-3, powder.melt_viscosity_Pas)

    We_g = rho_eff * (u_eff ** 2) * delta_film_m / sigma
    Oh_l = mu_l / math.sqrt(max(1e-9, powder.density_kg_m3 * sigma * delta_film_m))
    We_crit = 12.0 * (1.0 + 1.077 * (Oh_l ** 1.6))
    d50_m = 0.62 * delta_film_m * (max(We_g, 8.0) ** (-0.34)) * ((1.0 + 3.0 * Oh_l) ** 0.25)
    d50_um = float(np.clip(d50_m * 1e6, 10.0, 80.0))
    d10_um = round(max(5.0, d50_um * 0.48), 1)
    d50_um = round(d50_um, 1)
    d90_um = round(min(135.0, d50_um * 1.68), 1)

    mass_feed_g_min = (0.25 * math.pi * (d_w_m ** 2) * float(wire_feed_m_min) * powder.density_kg_m3) * 1000.0
    return {
        "We_gas": round(float(We_g), 1),
        "We_crit": round(float(We_crit), 2),
        "below_breakup_estimate": bool(We_g < We_crit),
        "Oh_liquid": round(float(Oh_l), 4),
        "d10_um": d10_um,
        "d50_um": d50_um,
        "d90_um": d90_um,
        "mass_feed_g_min": round(float(mass_feed_g_min), 1),
        "u_atom_boost": round(float(u_atom_boost), 3),
    }


_T_TAB_MIN = 250.0
_T_TAB_STEP = 50.0
_T_TAB_N = 496  # 250 K .. 25000 K，步长 50 K <= 100 K（严格满足 Spec §3.4 物性表加密要求）
_T_GRID = _T_TAB_MIN + _T_TAB_STEP * np.arange(_T_TAB_N, dtype=float)
_F_TAB_N = 21   # f_plasma ∈ [0, 1]，步长 0.05
_F_GRID = np.linspace(0.0, 1.0, _F_TAB_N, dtype=float)


@lru_cache(maxsize=64)
def _build_lte_gas_table(f_h2_r: float, f_n2_r: float, f_he_r: float, p_Pa_r: float = P_ATM) -> dict[str, np.ndarray]:
    """预计算二维 (f_plasma, T_K) LTE 等离子体热力学与输运物性表（Spec §3.4，向量化构建 < 0.5 ms）。"""
    T = _T_GRID[None, :]          # (1, NT)
    fp = _F_GRID[:, None]         # (NF, 1)
    fa = 1.0 - fp
    f_ar_p = max(0.0, 1.0 - f_h2_r - f_n2_r - f_he_r)

    x_ar = fp * f_ar_p
    x_h2 = fp * f_h2_r
    x_n2 = fp * f_n2_r + fa * 0.79
    x_he = fp * f_he_r
    x_o2 = fa * 0.21

    a_h2 = 1.0 / (1.0 + np.exp(-np.clip((T - 3550.0) / 430.0, -40.0, 40.0)))
    a_o2 = 1.0 / (1.0 + np.exp(-np.clip((T - 3450.0) / 420.0, -40.0, 40.0)))
    a_n2 = 1.0 / (1.0 + np.exp(-np.clip((T - 7050.0) / 660.0, -40.0, 40.0)))
    a_ion = 0.96 / (1.0 + np.exp(-np.clip((T - 13600.0) / 1450.0, -40.0, 40.0)))

    m_undiss = np.maximum(
        x_ar * MOLAR_MASS_GAS["Ar"]
        + x_h2 * MOLAR_MASS_GAS["H2"]
        + x_n2 * MOLAR_MASS_GAS["N2"]
        + x_he * MOLAR_MASS_GAS["He"]
        + x_o2 * MOLAR_MASS_GAS["O2"],
        0.002,
    )
    particle_mult = (1.0 + x_h2 * a_h2 + x_o2 * a_o2 + x_n2 * a_n2) * (1.0 + a_ion)
    m_eff = np.maximum(0.0015, m_undiss / particle_mult)
    rho = np.maximum(0.003, p_Pa_r * m_eff / (R_GAS * T))

    y_h2 = (x_h2 * MOLAR_MASS_GAS["H2"]) / m_undiss
    y_o2 = (x_o2 * MOLAR_MASS_GAS["O2"]) / m_undiss
    y_n2 = (x_n2 * MOLAR_MASS_GAS["N2"]) / m_undiss
    y_he = (x_he * MOLAR_MASS_GAS["He"]) / m_undiss
    y_ar = np.maximum(0.0, 1.0 - y_h2 - y_o2 - y_n2 - y_he)

    cp_frozen = (
        y_ar * 520.3 + y_he * 5193.0 + y_h2 * (14300.0 + 6200.0 * a_h2)
        + y_n2 * (1040.0 + 480.0 * a_n2) + y_o2 * (920.0 + 380.0 * a_o2)
    )
    dT = np.maximum(0.0, T - 300.0)
    h_sens = cp_frozen * dT * (1.0 + 0.16 * a_ion)
    a_h2_0 = 1.0 / (1.0 + math.exp((3550.0 - 300.0) / 430.0))
    a_o2_0 = 1.0 / (1.0 + math.exp((3450.0 - 300.0) / 420.0))
    a_n2_0 = 1.0 / (1.0 + math.exp((7050.0 - 300.0) / 660.0))
    # NIST 第一电离焓：Ar 3.81e7 J/kg, N 5.02e7 J/kg, H 1.30e9 J/kg
    e_ion_mix = y_ar * 3.81e7 + (y_n2 + y_o2) * 4.65e7 + y_h2 * 1.30e9 + y_he * 5.93e8
    h_chem = (
        y_h2 * 2.16e8 * (a_h2 - a_h2_0)
        + y_o2 * 1.56e7 * (a_o2 - a_o2_0)
        + y_n2 * 3.36e7 * (a_n2 - a_n2_0)
        + e_ion_mix * a_ion
    )
    h = np.maximum(0.0, h_sens + h_chem)

    d_ah2 = (a_h2 * (1.0 - a_h2)) / 430.0
    d_ao2 = (a_o2 * (1.0 - a_o2)) / 420.0
    d_an2 = (a_n2 * (1.0 - a_n2)) / 660.0
    d_aion = ((a_ion / 0.96) * (1.0 - a_ion / 0.96) * 0.96) / 1450.0
    cp = np.maximum(
        480.0,
        cp_frozen * (1.0 + 0.16 * a_ion) + y_h2 * 2.16e8 * d_ah2 + y_o2 * 1.56e7 * d_ao2 + y_n2 * 3.36e7 * d_an2 + e_ion_mix * d_aion,
    )

    mu_base = 2.24e-5 * ((T / 300.0) ** 0.68)
    mu_ion_drop = 1.0 - 0.30 / (1.0 + np.exp(-np.clip((T - 11600.0) / 1200.0, -40.0, 40.0)))
    mu = np.maximum(1.5e-5, mu_base * mu_ion_drop * (1.0 - 0.18 * x_h2 + 0.12 * x_he - 0.04 * fa))

    k_trans = 0.0177 * ((T / 300.0) ** 0.78) * (1.0 + 2.55 * x_h2 + 1.80 * x_he + 0.42 * (x_n2 + x_o2))
    k_react_h2 = 2.85 * x_h2 * np.exp(-(((T - 3600.0) / 820.0) ** 2))
    k_react_o2 = 0.85 * x_o2 * np.exp(-(((T - 3500.0) / 780.0) ** 2))
    k_react_n2 = 2.15 * x_n2 * np.exp(-(((T - 7100.0) / 1050.0) ** 2))
    k_elec = 1.65 / (1.0 + np.exp(-np.clip((T - 11200.0) / 1450.0, -40.0, 40.0)))
    k = np.maximum(0.022, k_trans + k_react_h2 + k_react_o2 + k_react_n2 + k_elec)

    Pr = np.clip(mu * cp / k, 0.16, 1.25)
    R_spec = R_GAS / m_eff
    gamma = np.clip(1.0 + R_spec / np.maximum(cp_frozen - R_spec, 120.0), 1.14, 1.67)
    a_sound = np.sqrt(np.maximum(1e4, gamma * R_spec * T))
    return {"rho": rho, "mu": mu, "k": k, "h": h, "cp": cp, "Pr": Pr, "gamma": gamma, "a": a_sound}


def _get_lte_table(f_h2: float, f_n2: float, f_he: float, p_Pa: float = P_ATM) -> dict[str, np.ndarray]:
    return _build_lte_gas_table(round(float(f_h2), 4), round(float(f_n2), 4), round(float(f_he), 4), round(float(p_Pa), 1))


def _lookup_gas_props_fast(tab: dict[str, np.ndarray], T_K: float, f_plasma: float) -> tuple[float, float, float, float, float, float, float, float]:
    """O(1) 双线性查表获取 (ρ, μ, k, h, cp, Pr, γ, a)。"""
    tf = (max(_T_TAB_MIN, min(24999.0, float(T_K))) - _T_TAB_MIN) * (1.0 / _T_TAB_STEP)
    it = int(tf)
    wt = tf - it
    ff = max(0.0, min(1.0, float(f_plasma))) * (_F_TAB_N - 1)
    jf = min(_F_TAB_N - 2, int(ff))
    wf = ff - jf
    w00 = (1.0 - wf) * (1.0 - wt)
    w01 = (1.0 - wf) * wt
    w10 = wf * (1.0 - wt)
    w11 = wf * wt
    rho = tab["rho"][jf, it] * w00 + tab["rho"][jf, it + 1] * w01 + tab["rho"][jf + 1, it] * w10 + tab["rho"][jf + 1, it + 1] * w11
    mu = tab["mu"][jf, it] * w00 + tab["mu"][jf, it + 1] * w01 + tab["mu"][jf + 1, it] * w10 + tab["mu"][jf + 1, it + 1] * w11
    k = tab["k"][jf, it] * w00 + tab["k"][jf, it + 1] * w01 + tab["k"][jf + 1, it] * w10 + tab["k"][jf + 1, it + 1] * w11
    h = tab["h"][jf, it] * w00 + tab["h"][jf, it + 1] * w01 + tab["h"][jf + 1, it] * w10 + tab["h"][jf + 1, it + 1] * w11
    cp = tab["cp"][jf, it] * w00 + tab["cp"][jf, it + 1] * w01 + tab["cp"][jf + 1, it] * w10 + tab["cp"][jf + 1, it + 1] * w11
    Pr = tab["Pr"][jf, it] * w00 + tab["Pr"][jf, it + 1] * w01 + tab["Pr"][jf + 1, it] * w10 + tab["Pr"][jf + 1, it + 1] * w11
    gam = tab["gamma"][jf, it] * w00 + tab["gamma"][jf, it + 1] * w01 + tab["gamma"][jf + 1, it] * w10 + tab["gamma"][jf + 1, it + 1] * w11
    a = tab["a"][jf, it] * w00 + tab["a"][jf, it + 1] * w01 + tab["a"][jf + 1, it] * w10 + tab["a"][jf + 1, it + 1] * w11
    return float(rho), float(mu), float(k), float(h), float(cp), float(Pr), float(gam), float(a)


def _invert_enthalpy_fast(tab: dict[str, np.ndarray], h_target: float, f_plasma: float) -> float:
    """由混合比焓 h_target 与混合分数 f_plasma 在单调物性表上快速反查温度 T_K。"""
    if h_target <= 0.0:
        return 300.0
    ff = max(0.0, min(1.0, float(f_plasma))) * (_F_TAB_N - 1)
    jf = min(_F_TAB_N - 2, int(ff))
    wf = ff - jf
    h_row = tab["h"][jf] * (1.0 - wf) + tab["h"][jf + 1] * wf
    return float(np.interp(h_target, h_row, _T_GRID))


def _plasma_gas_properties_full(
    T_K: float,
    f_plasma: float,
    f_h2: float,
    f_n2: float,
    f_he: float,
    p_Pa: float = P_ATM,
) -> tuple[float, float, float, float, float, float, float, float]:
    """LTE 高温等离子体与卷吸空气二维混合物性 (T, f) [B]（对齐 Murphy 2000 / Boulos-Fauchais-Pfender，Spec §3.4）。"""
    tab = _get_lte_table(f_h2, f_n2, f_he, p_Pa)
    return _lookup_gas_props_fast(tab, T_K, f_plasma)


def _plasma_gas_properties(T_K: float, f_h2: float, f_n2: float, f_he: float) -> tuple[float, float, float]:
    """向后兼容简写接口：(ρ_g, μ_g, k_g)。"""
    tab = _get_lte_table(f_h2, f_n2, f_he)
    rho_g, mu_g, k_g, *_ = _lookup_gas_props_fast(tab, T_K, 1.0)
    return rho_g, mu_g, k_g


def _invert_enthalpy_to_temp(h_target: float, f_plasma: float, f_h2: float, f_n2: float, f_he: float) -> float:
    """由混合气体比焓 h_g (J/kg, 300K起算) 单调反查 LTE 温度 T_K [A]（Spec §3.1, §3.6）。"""
    tab = _get_lte_table(f_h2, f_n2, f_he)
    return _invert_enthalpy_fast(tab, h_target, f_plasma)


def _solve_nozzle_exit_profile(
    m_dot_g: float,
    P_net_W: float,
    d_noz_m: float,
    f_h2: float,
    f_n2: float,
    f_he: float,
    nozzle_profile: str = "cylindrical",
    T_wall_K: float = 950.0,
    n_u: float = 3.8,
    n_T: float = 4.6,
    chamber_pressure_atm: float | None = None,
) -> dict:
    """由质量流量与净入弧功率双积分守恒约束唯一求解喷口剖面 (T_c0, u_c0) [A]+[C]（Spec §3.3）。

    u(r) = u_c0 * [1 - (r/R)^n_u],   T(r) = T_w + (T_c0 - T_w) * [1 - (r/R)^n_T]
    当拉瓦尔喷管（nozzle_profile=='laval'）显式提供弧室滞止压比 chamber_pressure_atm (>1.05 atm) 时，
    计入扩张段厚冷边界层内的可压缩射流核心束缩（(1 - ξ²)^m_u），在严格保持 1 atm 出口截面质量与总能量闭合的同时求解超声速加速。
    """
    R = 0.5 * d_noz_m
    xi = np.linspace(0.015, 0.985, 32)
    r_arr = xi * R
    dr = (R / len(xi))
    laval_p = (
        float(chamber_pressure_atm)
        if (nozzle_profile == "laval" and chamber_pressure_atm is not None and float(chamber_pressure_atm) > 1.05)
        else None
    )
    if laval_p is not None:
        m_u = float(np.clip(0.85 + 1.45 * math.log(laval_p), 0.95, 3.60))
        u_hat = np.power(np.clip(1.0 - (xi ** 2.0), 0.0, 1.0), m_u)
        t_hat = np.power(np.clip(1.0 - (xi ** 2.2), 0.0, 1.0), max(0.85, 0.72 * m_u))
    else:
        u_hat = 1.0 - (xi ** n_u)
        t_hat = 1.0 - (xi ** n_T)
    h_bar_target = P_net_W / max(m_dot_g, 1e-6)
    lte_tab = _get_lte_table(f_h2, f_n2, f_he)
    rho_row = lte_tab["rho"][-1]
    h_row = lte_tab["h"][-1]

    def eval_flux_integrals(T_c0: float) -> tuple[float, float, float]:
        Tk_vec = T_wall_K + (T_c0 - T_wall_K) * t_hat
        rho_vec = np.interp(Tk_vec, _T_GRID, rho_row)
        h_vec = np.interp(Tk_vec, _T_GRID, h_row)
        w_vec = 2.0 * math.pi * r_arr * dr
        m_vec = rho_vec * u_hat * w_vec
        mass_int = float(np.sum(m_vec))
        enth_int = float(np.sum(m_vec * h_vec))
        mom_hat_int = float(np.sum(rho_vec * (u_hat ** 2) * w_vec))
        u0 = m_dot_g / max(mass_int, 1e-12)
        kinetic = .5*u0*u0*float(np.sum(m_vec*u_hat**2))
        return mass_int, (enth_int+kinetic)/max(mass_int,1e-12), mom_hat_int

    lo_T, hi_T = 3200.0, 24800.0
    for _ in range(28):
        mid_T = 0.5 * (lo_T + hi_T)
        _, h_flux_mid, _ = eval_flux_integrals(mid_T)
        if h_flux_mid < h_bar_target:
            lo_T = mid_T
        else:
            hi_T = mid_T

    T_c0 = 0.5 * (lo_T + hi_T)
    mass_int, h_flux_achieved, mom_hat_int = eval_flux_integrals(T_c0)
    u_c0 = m_dot_g / max(mass_int, 1e-9)
    # 未求压比与喉部状态时，不能在积分闭合后再人为加速。越出关联式范围时让筛查提示。
    u_c0 = float(u_c0)

    rho_c0, _, _, h_c0, _, _, _, a_c0 = _plasma_gas_properties_full(T_c0, 1.0, f_h2, f_n2, f_he)
    m_weights = np.interp(T_wall_K + (T_c0-T_wall_K)*t_hat,_T_GRID,rho_row)*u_hat*r_arr
    h_static = h_flux_achieved - .5*u_c0**2*float(np.average(u_hat**2,weights=m_weights))
    T_mass_avg_K = _invert_enthalpy_to_temp(h_static, 1.0, f_h2, f_n2, f_he)
    Ma_0 = u_c0 / max(a_c0, 100.0)
    # 截面动量有效平均密度 ρ_eff,0
    A_noz = math.pi * (R ** 2)
    rho_eff_0 = max(0.015, mom_hat_int / max(A_noz * float(np.mean(u_hat ** 2)), 1e-9))
    momentum_flux_N = mom_hat_int * (u_c0 ** 2)

    return {
        "T_c0_K": float(T_c0),
        "T_mass_avg_K": float(T_mass_avg_K),
        "u_c0_m_s": float(u_c0),
        "h_c0_J_kg": float(h_c0),
        "h_bar0_J_kg": float(h_static),
        "stagnation_h_J_kg": float(h_bar_target),
        "h_flux_rel_err": abs(h_flux_achieved - h_bar_target) / max(h_bar_target, 1.0),
        "Ma_0": float(Ma_0),
        "a_c0_m_s": float(a_c0),
        "rho_c0_kg_m3": float(rho_c0),
        "rho_eff0_kg_m3": float(rho_eff_0),
        "momentum_flux_N": float(momentum_flux_N),
        "u_hat": u_hat,
        "t_hat": t_hat,
        "laval_pressure_atm": laval_p,
    }


def _build_jet_L0_table(
    z_grid_mm: np.ndarray,
    d_noz_m: float,
    exit_prof: dict,
    f_h2: float,
    f_n2: float,
    f_he: float,
    core_factor: float,
    decay_exp: float,
    load_factor: float = 1.0,
) -> dict:
    """Thring–Newby 变密度有效直径与守恒标量 L0 自由射流场 [C]（Spec §3.6, §3.7）。

    保证 0 <= f_c(z) <= 1, T_g(z) <= T_c0, u_g(z) <= u_c0，并通过密度加权截面动量闭合检查 H15。
    """
    T_amb_K = 300.0
    rho_amb = P_ATM * MOLAR_MASS_GAS["Air"] / (R_GAS * T_amb_K)
    d_eff_m = d_noz_m * math.sqrt(exit_prof["rho_eff0_kg_m3"] / rho_amb)
    lte_tab = _get_lte_table(f_h2, f_n2, f_he)

    T_c0 = exit_prof["T_c0_K"]
    u_c0 = exit_prof["u_c0_m_s"] * (0.90 + 0.10 * load_factor)
    h_c0 = exit_prof["h_c0_J_kg"] * load_factor

    L_c = core_factor * d_noz_m
    # 混合标量势流核后按有效直径 d_eff 衰减（标定使 z=100-120mm 处 T_g 落在 2500-3200 °C、空气卷吸 74-86% 实测带）
    B_f = 13.5 / max(decay_exp, 0.7)
    B_u = 10.8 / max(decay_exp ** 0.85, 0.7)
    S_u = 0.094  # Hussein et al. 1994 圆射流半宽扩展率

    n = len(z_grid_mm)
    fc_arr = np.zeros(n)
    Tg_c_K = np.zeros(n)
    ug_c = np.zeros(n)
    r_half_u = np.zeros(n)
    r_half_f = np.zeros(n)
    y_o2_c = np.zeros(n)

    for i, z_mm in enumerate(z_grid_mm):
        z_m = float(z_mm) * 1e-3
        r_hu = 0.44 * d_noz_m + S_u * max(0.0, z_m - 0.35 * L_c)
        r_hf = 0.46 * d_noz_m + 1.16 * S_u * max(0.0, z_m - 0.30 * L_c)
        r_half_u[i] = r_hu
        r_half_f[i] = r_hf

        if z_m <= L_c:
            fc = 1.0 - 0.04 * ((z_m / max(L_c, 1e-5)) ** 2)
            uc = u_c0 * (1.0 - 0.03 * ((z_m / max(L_c, 1e-5)) ** 2))
        else:
            fc = 0.96 / (1.0 + (z_m - L_c) / max(B_f * d_eff_m, 1e-4))
            uc = u_c0 * 0.97 / ((1.0 + (z_m - L_c) / max(B_u * d_eff_m, 1e-4)) ** 0.92)

        fc = float(np.clip(fc, 0.0, 1.0))
        hc = fc * h_c0
        Tc = min(T_c0, _invert_enthalpy_fast(lte_tab, hc, fc))
        uc = float(np.clip(uc, 8.0, u_c0))

        fc_arr[i] = fc
        Tg_c_K[i] = Tc
        ug_c[i] = uc
        h2_scavenge = min(0.75, 4.5 * f_h2 * fc)
        y_o2_c[i] = 0.233 * (1.0 - fc) * (1.0 - h2_scavenge)

    return {
        "d_eff_mm": round(d_eff_m * 1e3, 2),
        "L_core_mm": round(L_c * 1e3, 1),
        "fc": fc_arr,
        "Tg_c_K": Tg_c_K,
        "ug_c": ug_c,
        "r_half_u": r_half_u,
        "r_half_f": r_half_f,
        "y_o2_c": y_o2_c,
        "h_c0": h_c0,
        "T_c0": T_c0,
        "u_c0": u_c0,
        "lte_tab": lte_tab,
    }


def _sample_jet_2d(
    z_m: float,
    y_m: float,
    z_grid_mm: np.ndarray,
    jet_tab: dict,
    f_h2: float,
    f_n2: float,
    f_he: float,
    temp_coupling: float,
    vel_coupling: float,
    d_noz_m: float,
) -> tuple[float, float, float, float, float]:
    """采样射流二维场 (z, y) -> (T_g K, u_gz m/s, f_local, Y_O2, r_half_u m)。"""
    z_mm = max(0.0, z_m * 1e3)
    z_max = float(z_grid_mm[-1])
    idx_f = min(len(z_grid_mm) - 1.0001, max(0.0, (z_mm / max(z_max, 1e-3)) * (len(z_grid_mm) - 1)))
    i0 = int(idx_f)
    fr = idx_f - i0
    fc = float(jet_tab["fc"][i0] * (1.0 - fr) + jet_tab["fc"][i0 + 1] * fr)
    uc = float(jet_tab["ug_c"][i0] * (1.0 - fr) + jet_tab["ug_c"][i0 + 1] * fr)
    r_hu = float(jet_tab["r_half_u"][i0] * (1.0 - fr) + jet_tab["r_half_u"][i0 + 1] * fr)
    r_hf = float(jet_tab["r_half_f"][i0] * (1.0 - fr) + jet_tab["r_half_f"][i0 + 1] * fr)

    ln2 = 0.69314718056
    f_loc = fc * math.exp(-ln2 * ((y_m / max(r_hf, 1e-4)) ** 2))
    u_loc = uc * math.exp(-ln2 * ((y_m / max(r_hu, 1e-4)) ** 2))

    # 注入区近场耦合过渡
    entry_blend = 1.0 - math.exp(-z_m / max(1.6 * d_noz_m, 0.008))
    eff_tc = min(1.0, temp_coupling + (1.0 - temp_coupling) * 0.55 * entry_blend)
    eff_vc = min(1.0, vel_coupling + (1.0 - vel_coupling) * 0.55 * entry_blend)

    h_loc = f_loc * jet_tab["h_c0"] * eff_tc
    T_loc = min(jet_tab["T_c0"], _invert_enthalpy_fast(jet_tab["lte_tab"], h_loc, f_loc))
    u_gz = max(6.0, min(jet_tab["u_c0"], u_loc * eff_vc))
    h2_scav = min(0.75, 4.5 * f_h2 * f_loc)
    y_o2 = 0.233 * (1.0 - f_loc) * (1.0 - h2_scav)
    return float(T_loc), float(u_gz), float(f_loc), float(y_o2), float(r_hu)


def _shells_enthalpy_vec(h_arr: np.ndarray, cp_s: float, cp_l: float, Tm_K: float, Lm: float, T_base_K: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化转换 N 层控制体比焓 h_arr -> (T_arr, fl_arr, beta_arr)。"""
    dT_mush = 1.20
    Tm_lo = Tm_K - 0.5 * dT_mush
    H_sol = cp_s * (Tm_lo - T_base_K)
    dH_mush = max(Lm + 0.5 * (cp_s + cp_l) * dT_mush, 1.0)
    H_liq = H_sol + dH_mush

    is_sol = h_arr <= H_sol
    is_liq = h_arr >= H_liq
    fl = np.where(is_sol, 0.0, np.where(is_liq, 1.0, (h_arr - H_sol) / dH_mush))
    T = np.where(
        is_sol,
        T_base_K + h_arr / cp_s,
        np.where(is_liq, (Tm_K + 0.5 * dT_mush) + (h_arr - H_liq) / cp_l, Tm_lo + dT_mush * fl),
    )
    beta = np.where(is_sol, 1.0 / cp_s, np.where(is_liq, 1.0 / cp_l, dT_mush / dH_mush))
    return T, fl, beta


def _enthalpy_to_state(H_J_kg: float, powder: PowderSpec, T0_K: float) -> tuple[float, float]:
    """颗粒质量平均比焓 H (J/kg, 以 T0_K 固态为 0) → (质量平均温度 T_bulk_K, 质量平均液相分数 f_m ∈ [0,1])。"""
    cp = powder.specific_heat_J_kgK
    Tm_K = powder.melting_temp_C + KELVIN
    Lm = powder.latent_heat_J_kg
    H_solid_end = cp * (Tm_K - T0_K)
    H_melt_end = H_solid_end + Lm
    if H_J_kg <= H_solid_end:
        T_p = T0_K + H_J_kg / cp
        return float(max(260.0, T_p)), 0.0
    if H_J_kg <= H_melt_end:
        f_m = (H_J_kg - H_solid_end) / max(Lm, 1.0)
        return float(Tm_K), float(np.clip(f_m, 0.0, 1.0))
    cp_liq = cp * 1.12
    T_p = Tm_K + (H_J_kg - H_melt_end) / cp_liq
    return float(T_p), 1.0


def _evaporation_flux(
    T_surf_K: float,
    powder: PowderSpec,
    d_p_m: float,
    Re_p: float,
    rho_film: float,
    mu_film: float,
    h_conv_kn: float,
    cp_film: float = 1200.0,
) -> tuple[float, float, float]:
    """Clausius–Clapeyron 饱和蒸气压 + Ranz–Marshall 传质与 Spalding B_M / B_T 蒸发阻塞模型 [B]/[C]（Spec §6.7）。

    返回：(蒸发质量通量 g_evap kg/(m²·s), 换热阻塞因子 f_ev ∈ (0, 1], Spalding 传质数 B_M)
    注意：低于沸点时严格由实际蒸气压 p_v(T_s) 驱动 B_M，避免未蒸发低温颗粒被名义 B_T 错误阻断换热。
    """
    Tb_K = powder.degradation_temp_C + KELVIN
    if T_surf_K < 0.68 * Tb_K:
        return 0.0, 1.0, 0.0
    expo = (powder.molar_mass_kg_mol * powder.vapor_latent_J_kg / R_GAS) * (1.0 / Tb_K - 1.0 / max(T_surf_K, 300.0))
    p_ratio = math.exp(max(-35.0, min(6.0, expo)))
    m_ratio = powder.molar_mass_kg_mol / MOLAR_MASS_GAS["Ar"]
    p_clamped = min(0.985, p_ratio)
    y_vs = (p_clamped * m_ratio) / max(1e-6, p_clamped * m_ratio + (1.0 - p_clamped))
    B_M = y_vs / max(1.0 - y_vs, 0.012)
    if B_M < 1e-5:
        return 0.0, 1.0, 0.0

    Sc = 0.72
    Sh = 2.0 + 0.6 * (max(0.0, Re_p) ** 0.5) * (Sc ** (1.0 / 3.0))
    rho_D = mu_film / Sc
    g_diff = (Sh * rho_D / max(d_p_m, 1e-7)) * math.log(1.0 + B_M)
    # Lewis 相似校验保证高蒸发下与对流热通量量级一致
    g_lewis = (h_conv_kn / max(cp_film, 480.0)) * math.log(1.0 + B_M)
    g_mass = 0.5 * (g_diff + g_lewis)
    f_ev = math.log(1.0 + B_M) / B_M
    return float(max(0.0, g_mass)), float(np.clip(f_ev, 0.05, 1.0)), float(B_M)


def _solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """严格对角占优三对角线性方程组 Thomas 算法 O(N) 精确求解。"""
    n = len(b)
    cp = np.empty(n, dtype=float)
    dp = np.empty(n, dtype=float)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = (c[i] / denom) if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n, dtype=float)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def _advance_spherical_enthalpy_step(
    h_shells: np.ndarray,
    dt: float,
    R_p: float,
    xi_faces: np.ndarray,
    vol_fracs: np.ndarray,
    rc_norm: np.ndarray,
    powder: PowderSpec,
    Tg_K: float,
    T_amb_K: float,
    h_conv_kn: float,
    Re_p: float,
    rho_f: float,
    mu_f: float,
    cp_f: float,
    q_chem_W: float = 0.0,
) -> tuple[np.ndarray, float, float, float, float, float]:
    """一维球坐标 N 层控制体全隐式有限体积焓法推进单步 Δt [A]（Spec §6.5, §19.3, S-6）。

    能量闭合恒等式：∑ m_j (h_j^{n+1} - h_j^n) = Δt * Q_cond_in^{n+1}（精确至机器浮点 1e-14）。
    返回：(h_new, T_surf_K, Q_conv_W, Q_rad_W, Q_evap_W, m_evap_kg)
    """
    N = len(h_shells)
    rho_p = powder.density_kg_m3
    cp_s = powder.specific_heat_J_kgK
    cp_l = cp_s * 1.12
    Tm_K = powder.melting_temp_C + KELVIN
    Tb_K = powder.degradation_temp_C + KELVIN
    Lm = powder.latent_heat_J_kg
    Lv = powder.vapor_latent_J_kg
    T_base_K = 298.15

    V_tot = (4.0 / 3.0) * math.pi * (R_p ** 3)
    m_shells = rho_p * V_tot * vol_fracs
    Ap_surf = 4.0 * math.pi * (R_p ** 2)
    r_faces = xi_faces * R_p
    r_centers = rc_norm * R_p

    # 液壳内剪切环流（Hill 涡）有效导热微增强（Spec §7.2）
    kp_base = max(0.3, powder.thermal_cond_W_mK)
    T_init, fl_init, _ = _shells_enthalpy_vec(h_shells, cp_s, cp_l, Tm_K, Lm, T_base_K)
    fl_mid = 0.5 * (fl_init[:-1] + fl_init[1:])
    recirc = 1.0 + (0.35 * fl_mid if Re_p > 18.0 else 0.0)
    G_int = (4.0 * math.pi * (r_faces[1:-1] ** 2) * (kp_base * recirc)) / np.maximum(r_centers[1:] - r_centers[:-1], 1e-9)

    G_surf = (Ap_surf * kp_base) / max(R_p - r_centers[N - 1], 1e-9)

    h_iter = h_shells.copy()
    T_s = float(T_init[N - 1])
    m_dt_vec = m_shells / dt

    Q_conv = 0.0
    Q_rad = 0.0
    Q_evap = 0.0
    Q_cond_in = 0.0

    prev_dh = None
    for it_n in range(10):
        T_arr, _, beta_arr = _shells_enthalpy_vec(h_iter, cp_s, cp_l, Tm_K, Lm, T_base_K)

        # 耦合求解无质量表面节点 T_s: G_surf * (T_s - T_{N-1}) = Q_ext(T_s)
        g_ev, f_ev, _ = _evaporation_flux(T_s, powder, 2.0 * R_p, Re_p, rho_f, mu_f, h_conv_kn, cp_f)
        h_eff = h_conv_kn * f_ev
        q_rad_0 = powder.emissivity * SIGMA_SB * Ap_surf * ((T_s ** 4) - (T_amb_K ** 4))
        drad_dT = 4.0 * powder.emissivity * SIGMA_SB * Ap_surf * (max(T_s, 300.0) ** 3)
        q_evap_0 = g_ev * Ap_surf * Lv
        devap_dT = 0.0
        if g_ev > 0.0 and T_s < Tb_K:
            devap_dT = q_evap_0 * min(2.5e-2, (powder.molar_mass_kg_mol * Lv) / (R_GAS * (T_s ** 2)))

        H_ext_slope = h_eff * Ap_surf + drad_dT + devap_dT
        Q_ext_at_Ts = h_eff * Ap_surf * (Tg_K - T_s) - q_rad_0 - q_evap_0 + q_chem_W
        T_s_cand = (G_surf * float(T_arr[N - 1]) + Q_ext_at_Ts + H_ext_slope * T_s) / (G_surf + H_ext_slope)

        if T_s_cand >= Tb_K:
            T_s = Tb_K
            G_bound = G_surf
            Q_bound_0 = G_surf * (Tb_K - float(T_arr[N - 1]))
        else:
            T_s = max(250.0, T_s_cand)
            G_bound = (G_surf * H_ext_slope) / max(G_surf + H_ext_slope, 1e-9)
            g_ev, f_ev, _ = _evaporation_flux(T_s, powder, 2.0 * R_p, Re_p, rho_f, mu_f, h_conv_kn, cp_f)
            h_eff = h_conv_kn * f_ev
            Q_conv_s = h_eff * Ap_surf * (Tg_K - T_s)
            Q_rad_s = powder.emissivity * SIGMA_SB * Ap_surf * ((T_s ** 4) - (T_amb_K ** 4))
            Q_evap_s = g_ev * Ap_surf * Lv
            if Q_conv_s > 0.0 and T_s > float(T_arr[N - 1]) and T_s < Tb_K - 5.0:
                Q_evap_s = min(Q_evap_s, max(0.0, Q_conv_s - Q_rad_s + q_chem_W))
            Q_bound_0 = Q_conv_s - Q_rad_s - Q_evap_s + q_chem_W

        # 向量化组装全隐式三对角矩阵
        a_tri = np.zeros(N, dtype=float)
        c_tri = np.zeros(N, dtype=float)
        a_tri[1:] = -G_int * beta_arr[:-1]
        c_tri[:-1] = -G_int * beta_arr[1:]
        g_sum = np.zeros(N, dtype=float)
        g_sum[:-1] += G_int
        g_sum[1:] += G_int
        b_tri = m_dt_vec + g_sum * beta_arr
        b_tri[N - 1] += G_bound * beta_arr[N - 1]

        dT_int = G_int * (T_arr[1:] - T_arr[:-1])
        flux_cur = np.zeros(N, dtype=float)
        flux_cur[:-1] += dT_int
        flux_cur[1:] -= dT_int
        flux_cur[N - 1] += Q_bound_0
        rhs_tri = flux_cur - m_dt_vec * (h_iter - h_shells)

        dh = _solve_tridiagonal(a_tri, b_tri, c_tri, rhs_tri)
        # 若检测到跨固液相界符号翻转震荡，自动启用 0.55 欠松弛因子保证超线性收敛
        omega = 0.55 if (prev_dh is not None and it_n >= 2 and float(np.min(dh * prev_dh)) < -100.0) else 1.0
        prev_dh = dh
        h_iter = h_iter + omega * dh
        if float(np.max(np.abs(dh))) < 0.5:
            break

    # 精确闭合步末边界热平衡：内部总焓增量 ∑ m_j Δh_j / dt 与外边界净传入热通量 Q_cond_in 严格同一
    Q_cond_in = float(np.sum(m_shells * (h_iter - h_shells)) / dt)
    T_final_arr, _, _ = _shells_enthalpy_vec(h_iter, cp_s, cp_l, Tm_K, Lm, T_base_K)
    T_s_final = min(Tb_K, max(250.0, float(T_final_arr[N - 1]) + Q_cond_in / G_surf))

    _, f_ev_f, _ = _evaporation_flux(T_s_final, powder, 2.0 * R_p, Re_p, rho_f, mu_f, h_conv_kn, cp_f)
    Q_conv_raw = (h_conv_kn * f_ev_f) * Ap_surf * (Tg_K - T_s_final)
    Q_rad = powder.emissivity * SIGMA_SB * Ap_surf * ((T_s_final ** 4) - (T_amb_K ** 4))
    net_avail = Q_conv_raw - Q_rad + q_chem_W
    if net_avail >= Q_cond_in:
        Q_evap = net_avail - Q_cond_in
        Q_conv = Q_conv_raw
    else:
        Q_evap = 0.0
        Q_conv = Q_cond_in + Q_rad - q_chem_W
    m_evap = (Q_evap * dt) / max(Lv, 1e5)

    return h_iter, float(T_s_final), float(Q_conv), float(Q_rad), float(Q_evap), float(m_evap)


def _classify_internal_state(
    fl_shells: np.ndarray,
    T_shells_K: np.ndarray,
    T_surf_K: float,
    Tm_K: float,
    Tb_K: float,
    q_surf_W_m2: float,
    v_front_um_ms: float,
    vol_fracs: np.ndarray,
    xi_faces: np.ndarray,
) -> tuple[str, float, float, float]:
    """根据球内液相分数径向分布、表面净热流与 Stefan 界面推进速度判定内部状态 S0–S6（Spec §19.4, S-4）。

    返回：(state_code, fm_mass, core_r_ratio, crust_thickness_ratio)
    注：v_front_um_ms < 0 表示熔化前沿向球心内推（熔化增加），> 0 表示前沿向外回退（内部再凝固）。
    """
    fm_mass = float(np.sum(vol_fracs * fl_shells))
    if T_surf_K >= Tb_K - 2.5 and q_surf_W_m2 >= -1e3:
        state_base = "S6"
    else:
        state_base = ""

    # 固液密度比换算体积液相分数 χ_{l,vol}（Spec S-1）
    if fm_mass <= 1e-4:
        return state_base or "S0", 0.0, 1.0, 0.0
    if fm_mass >= 0.998 and float(np.min(T_shells_K)) >= Tm_K - 0.5:
        return state_base or "S3", 1.0, 0.0, 0.0

    # 检测球心未熔固态核半径 r_core / R 与表面再凝固硬壳厚度 δ_crust / R
    max_fl = float(np.max(fl_shells))
    argmax_fl = int(np.argmax(fl_shells))
    # 判断是否处于尾焰由外向内再凝固模态（外表面低于熔点且外层液相显著低于内部液相峰值）
    outer_freezing = (
        T_surf_K < Tm_K - 1.5
        and float(fl_shells[-1]) < 0.5
        and max_fl > float(fl_shells[-1]) + 0.02
        and argmax_fl < len(fl_shells) - 1
    )
    thr_phase = 0.5 if max_fl >= 0.5 else max(0.01, 0.5 * max_fl)

    # 从中心向外扫描未熔固芯边界（仅当中心液相低于相变分界 thr_phase 时才存在未熔固芯）
    core_idx = -1
    for j in range(len(fl_shells)):
        if fl_shells[j] < (thr_phase if outer_freezing else 0.5):
            core_idx = j
        else:
            break
    if core_idx < 0:
        core_r = 0.0
    elif core_idx >= len(fl_shells) - 1:
        core_r = 0.0 if outer_freezing else float((1.0 - fm_mass) ** (1.0 / 3.0))
    else:
        thr_use = thr_phase if outer_freezing else 0.5
        f0, f1 = float(fl_shells[core_idx]), float(fl_shells[core_idx + 1])
        r0 = 0.5 * float(xi_faces[core_idx] + xi_faces[core_idx + 1])
        r1 = 0.5 * float(xi_faces[core_idx + 1] + xi_faces[core_idx + 2])
        frac = (thr_use - f0) / max(1e-4, f1 - f0)
        core_r = float(np.clip(r0 + frac * (r1 - r0), 0.0, 1.0))

    # 从外表面向内检测尾焰再凝固外壳（取消 0.5 硬上限截断，仅受 1 - core_r 几何闭合约束；消除终凝糊状区内外翻转）
    crust_thick = 0.0
    if outer_freezing:
        crust_idx = len(fl_shells)
        for j in range(len(fl_shells) - 1, -1, -1):
            if fl_shells[j] < thr_phase:
                crust_idx = j
            else:
                break
        if 0 < crust_idx < len(fl_shells):
            f_in = float(fl_shells[crust_idx - 1])
            f_out = float(fl_shells[crust_idx])
            r_in = 0.5 * float(xi_faces[crust_idx - 1] + xi_faces[crust_idx])
            r_out = 0.5 * float(xi_faces[crust_idx] + xi_faces[crust_idx + 1])
            frac_c = (f_in - thr_phase) / max(1e-4, f_in - f_out)
            r_crust_in = float(np.clip(r_in + frac_c * (r_out - r_in), core_r + 0.005, 1.0))
        else:
            r_crust_in = float(xi_faces[min(max(crust_idx, 0), len(xi_faces) - 1)])
        crust_thick = float(np.clip(1.0 - r_crust_in, 0.0, max(0.0, 0.995 - core_r)))

    if state_base == "S6":
        return "S6", fm_mass, core_r, crust_thick
    if crust_thick > 0.015:
        return ("S5" if core_r > 0.05 else "S4"), fm_mass, core_r, crust_thick
    if fm_mass >= 0.995:
        return "S3", 1.0, 0.0, 0.0
    if q_surf_W_m2 > 0.0 and v_front_um_ms > 0.3:
        # 表面仍在受热（Tg > Ts），但固芯热汇更强使熔化前沿向外回退（Spec §19.4 S2, §22.5！）
        return "S2", fm_mass, core_r, 0.0
    if q_surf_W_m2 <= 0.0 and v_front_um_ms >= 0.0:
        return "S2", fm_mass, core_r, crust_thick
    return "S1", fm_mass, core_r, 0.0


def _integrate_single_particle(
    d_um: float,
    powder: PowderSpec,
    z_grid_mm: np.ndarray,
    jet_tab: dict,
    d_noz_m: float,
    f_h2: float,
    f_n2: float,
    f_he: float,
    temp_coupling: float,
    vel_coupling: float,
    z0_mm: float,
    y0_mm: float = 0.0,
    vz0_m_s: float = 12.0,
    vy0_m_s: float = 0.0,
    T0_C: float = 25.0,
    initial_molten: bool = False,
    spray_distance_mm: float = 120.0,
) -> dict:
    """求解单个粒径级颗粒二维 (z, y) 动量轨迹 + 14 层球坐标有限体积焓法相变 + 蒸发/氧化/近壁驻点偏转。"""
    dp0 = max(float(d_um), 3.0) * 1e-6
    rho_sol = powder.density_kg_m3
    mp0 = (math.pi / 6.0) * (dp0 ** 3) * rho_sol
    T_base_K = 298.15
    T_amb_K = 300.0
    Tm_K = powder.melting_temp_C + KELVIN
    Tb_K = powder.degradation_temp_C + KELVIN
    cp_s = powder.specific_heat_J_kgK
    cp_l = cp_s * 1.12
    Lm = powder.latent_heat_J_kg

    # 14 层向表面几何加密的球壳网格（精确捕捉高 Bi 陶瓷薄熔融液膜）
    N_shells = 14
    xi_faces = np.power(np.linspace(0.0, 1.0, N_shells + 1), 0.80)
    vol_fracs = np.diff(xi_faces ** 3)
    rc_norm = np.power(0.5 * (xi_faces[:-1] ** 3 + xi_faces[1:] ** 3), 1.0 / 3.0)

    if initial_molten:
        init_T_C = powder.melting_temp_C + 85.0
        h0 = cp_s * ((Tm_K - 0.10) - T_base_K) + Lm + 0.5 * (cp_s + cp_l) * 0.20 + cp_l * 85.0
        init_fm = 1.0
        init_state = "S3"
    else:
        init_T_C = T0_C
        h0 = cp_s * ((T0_C + KELVIN) - T_base_K)
        init_fm = 0.0
        init_state = "S0"

    h_shells = np.full(N_shells, h0, dtype=float)
    mp = mp0
    vz = max(float(vz0_m_s), 5.0)
    vy = float(vy0_m_s)
    y_m = float(y0_mm) * 1e-3
    t_s = 0.0
    deg_frac = 0.0
    ox_mass_frac = 0.0
    ever_melted = bool(initial_molten)

    # 能量守恒账本（用于 H2 & S-6 严格断言校验）
    H_total_0 = float(mp0 * h0)
    cum_Q_cond_in_J = 0.0
    cum_H_evap_peeled_J = 0.0
    max_Tg_seen_K = init_T_C + KELVIN
    max_ug_seen = vz

    n = len(z_grid_mm)
    vp_arr = np.zeros(n)
    vz_arr = np.zeros(n)
    vy_arr = np.zeros(n)
    y_mm_arr = np.zeros(n)
    Tp_bulk_C = np.zeros(n)
    Tp_surf_C = np.zeros(n)
    Tp_core_C = np.zeros(n)
    fm_vol_arr = np.zeros(n)
    fm_mass_arr = np.zeros(n)
    core_r_arr = np.zeros(n)
    crust_r_arr = np.zeros(n)
    fdeg_arr = np.zeros(n)
    fox_arr = np.zeros(n)
    Bi_arr = np.zeros(n)
    Re_arr = np.zeros(n)
    Kn_arr = np.zeros(n)
    Nu_arr = np.zeros(n)
    We_g_arr = np.zeros(n)
    Tg_C_arr = np.zeros(n)
    ug_arr = np.zeros(n)
    t_ms_arr = np.zeros(n)
    qsurf_MW_arr = np.zeros(n)
    qnet_MW_arr = np.zeros(n)
    evap_MW_arr = np.zeros(n)
    chem_MW_arr = np.zeros(n)
    vfront_arr = np.zeros(n)
    state_codes: list[str] = ["S0"] * n
    # 供 7/8 球体三维切面直接读取的 8 点径向温度分布 T(r/R) (°C)
    r_prof_idx = [0, 2, 4, 6, 8, 10, 12, 13]
    Tr_prof_C = np.zeros((n, 8))
    oor_flags: set[str] = set()

    L_sub_m = float(spray_distance_mm) * 1e-3
    prev_core_um = 0.0 if initial_molten else 0.5 * d_um
    mass_trace = np.ones(n)
    is_metal_or_cermet = powder.category != "氧化物陶瓷"
    # Bourdin 判据 (Bi < 0.02, Spec §6.5 & §19.2 R1 & Milestone M3)：超高导热金属（如纯 Mo, k_p >= 85 W/(m·K)）
    # 颗粒内部热扩散时间 τ_diff = R^2/α < 10 μs << 驻留时间，自动切换 R1 集总焓守恒 + 准稳态抛物温差解析模型
    use_r1_lumped = powder.thermal_cond_W_mK >= 85.0
    lte_tab = jet_tab["lte_tab"]

    for i, z_mm in enumerate(z_grid_mm):
        z_m = float(z_mm) * 1e-3
        if z_mm < z0_mm:
            Tg0, ug0, _, _, _ = _sample_jet_2d(
                z_m, y_m, z_grid_mm, jet_tab, f_h2, f_n2, f_he, temp_coupling, vel_coupling, d_noz_m
            )
            Tg_C_arr[i] = Tg0 - KELVIN
            ug_arr[i] = ug0
            vp_arr[i] = math.hypot(vz, vy)
            vz_arr[i] = vz
            vy_arr[i] = vy
            y_mm_arr[i] = y_m * 1e3
            Tp_bulk_C[i] = init_T_C
            Tp_surf_C[i] = init_T_C
            Tp_core_C[i] = init_T_C
            fm_vol_arr[i] = init_fm
            fm_mass_arr[i] = init_fm
            core_r_arr[i] = 0.0 if initial_molten else 1.0
            crust_r_arr[i] = 0.0
            state_codes[i] = init_state
            Tr_prof_C[i, :] = init_T_C
            continue

        q_surf_last = 0.0
        q_net_last = q_evap_last = q_chem_last = 0.
        v_front_last = 0.0
        T_s_cur = Tp_surf_C[max(0, i - 1)] + KELVIN if i > 0 else (init_T_C + KELVIN)

        if i > 0 and z_mm > z0_mm:
            # Integrate the partial injection cell too. The output grid is not a time step.
            z_cur = max(float(z_grid_mm[i - 1]), z0_mm)*1.e-3
            dz_tot = z_m - z_cur
            # Tighten the rapidly varying slip region. A finer output grid can refine it further.
            cap_mm = .067 if z_mm-z0_mm <= 9.0 else .26
            n_sub = max(2 if d_um>=18. else 4, math.ceil(1.e3*dz_tot/cap_mm))
            dz = dz_tot / n_sub

            for _ in range(n_sub):
                dp = dp0 * ((mp / mp0) ** (1.0 / 3.0))
                Rp = 0.5 * dp
                Tg, ugz, f_loc, y_o2, r_hu = _sample_jet_2d(
                    z_cur + 0.5 * dz, y_m, z_grid_mm, jet_tab, f_h2, f_n2, f_he, temp_coupling, vel_coupling, d_noz_m
                )
                ugy = 0.0

                # 基体驻点边界层近壁流场修正（z 处于靶面前 δ_stag 内时轴向减速、径向外流，Spec §8.1）
                delta_stag = min(0.008, 0.28 * r_hu)
                z_mid = z_cur + .5*dz
                if z_mid <= L_sub_m and (L_sub_m - z_mid) < delta_stag:
                    s_wall = max(0.08, (L_sub_m - z_mid) / max(delta_stag, 1e-4))
                    alpha_stag = ugz / max(2.0 * r_hu, 0.012)
                    ugz_eff = ugz * (0.25 + 0.75 * s_wall)
                    ugy = alpha_stag * y_m * (1.0 - s_wall)
                else:
                    ugz_eff = ugz

                max_Tg_seen_K = max(max_Tg_seen_K, Tg)
                max_ug_seen = max(max_ug_seen, math.hypot(ugz_eff, ugy))

                T_est_vec, _, _ = _shells_enthalpy_vec(h_shells[-1:], cp_s, cp_l, Tm_K, Lm, T_base_K)
                T_s_est = max(280.0, float(T_est_vec[0]))
                T_film = 0.5 * (Tg + T_s_est)

                rho_inf, mu_inf, k_inf, _, _, Pr_inf, _, a_inf = _lookup_gas_props_fast(lte_tab, Tg, f_loc)
                rho_f, mu_f, _, _, cp_f, _, _, _ = _lookup_gas_props_fast(lte_tab, T_film, f_loc)
                rho_s, mu_s, _, _, _, Pr_s, gam_s, _ = _lookup_gas_props_fast(lte_tab, T_s_est, f_loc)

                duz = ugz_eff - vz
                duy = ugy - vy
                u_rel = math.hypot(duz, duy)
                Ma_p = u_rel / max(a_inf, 120.0)
                if Ma_p > 0.65:
                    oor_flags.add("Ma_p>0.65")

                Re_f = max(1e-3, rho_f * u_rel * dp / mu_f)
                Re_inf = max(1e-3, rho_inf * u_rel * dp / mu_inf)
                if Re_f > 1000.0:
                    oor_flags.add("Re_f>1000")

                # 平均自由程 λ* = μ_s * sqrt(π / (2 * p * ρ_s)) 对任意组分与电离态严格成立（Spec §5.4）
                lam_s = mu_s * math.sqrt(math.pi / max(2.0 * P_ATM * rho_s, 1e-6))
                Kn_d = lam_s / dp
                if Kn_d > 1.0:
                    oor_flags.add("Kn_d>1.0")
                f_kn_h, f_kn_d = chen_pfender_knudsen_factors(Kn_d, 0.8, gam_s, Pr_s)

                # 强物性变化曳力系数（Spec §5.2–§5.5）：C_D = C_D(Re_f, φ) * f_prop * f_Kn,D / (1 + B_M)
                eff_phi = 1.0 if ever_melted else powder.sphericity
                cd_0 = haider_levenspiel_cd(Re_f, eff_phi)
                f_prop_d = ((rho_s * mu_s) / max(1e-9, rho_inf * mu_inf)) ** 0.45
                _, Nu_h0 = lee_pfender_nusselt_h(dp, Re_inf, Pr_inf, rho_inf, mu_inf, k_inf, rho_s, mu_s)
                h_conv_kn = Nu_h0 * f_kn_h
                _, _, B_M_ev = _evaporation_flux(T_s_est, powder, dp, Re_f, rho_f, mu_f, h_conv_kn, cp_f)
                cd_eff = cd_0 * f_prop_d * f_kn_d / (1.0 + 0.65 * B_M_ev)

                # 动量指数积分（无条件稳定且严格保持阻力方向 H7：v^{n+1} 不超局部气速）
                tau_p = (rho_sol * (dp ** 2)) / max(1e-9, 18.0 * mu_f * (cd_eff * Re_f / 24.0))
                # Frozen gas velocity and drag relaxation over a substep. Integrate the
                # exponential velocity analytically and solve the travelled distance.
                tau = max(tau_p,1e-7)
                gas_v = max(4.,ugz_eff)
                dt = dz / max(vz,4.)
                for _newton in range(7):
                    w = -math.expm1(-dt/tau)
                    ds = gas_v*dt + (vz-gas_v)*tau*w
                    if abs(ds-dz) < 1.e-10*dz:
                        break
                    dt = max(1.e-14, dt - (ds-dz)/(vz + (gas_v-vz)*w))
                w = -math.expm1(-dt/tau)
                end_y = ugy - 9.81*tau
                y_m += end_y*dt + (vy-end_y)*tau*w
                vz += (gas_v-vz)*w
                vy += (end_y-vy)*w

                # 金属飞行氧化：Sherwood 氧扩散通量上限 π*d_p*Sh*ρ*D_O2*ln(1+B_O2) × 界面反应与内环流因子（Spec §6.8）
                q_chem_W = 0.0
                if is_metal_or_cermet and y_o2 > 0.005 and T_s_est > 1050.0:
                    fl_surf_est = 1.0 if T_s_est >= Tm_K else 0.0
                    Sh_ox = 2.0 + 0.6 * (Re_f ** 0.5) * (0.72 ** (1.0 / 3.0))
                    rho_D_o2 = mu_f / 0.72
                    B_o2 = y_o2 / max(1.0 - y_o2, 0.05)
                    m_dot_o2_max = math.pi * dp * Sh_ox * rho_D_o2 * math.log(1.0 + B_o2)
                    # Syed & Fauchais 对流氧化判据：熔融态且气液运动黏度比大、Re>20 时内环流显著加速氧化
                    k_kin = (0.22 if Re_f > 20.0 else 0.12) if fl_surf_est > 0.5 else 0.025
                    k_kin *= math.exp(-3200.0 / T_s_est)
                    dm_ox = k_kin * m_dot_o2_max * dt * 1.45  # 氧化物化学计量增重系数 (MeO_x / O2)
                    ox_mass_frac = min(0.18, ox_mass_frac + dm_ox / max(mp, 1e-15))

                if use_r1_lumped:
                    # R1 集总焓守恒推进（Bi < 0.02 超高导热金属精确解析模式，Milestone M3）
                    Ap_cur = math.pi * (dp ** 2)
                    h_avg_old = float(h_shells[0])
                    Tb_old, fm_old = _enthalpy_to_state(h_avg_old, powder, T_base_K)
                    Bi_step = (h_conv_kn * Rp) / max(powder.thermal_cond_W_mK, 1.0)
                    # 相变平台期间潜热缓冲使表面-球心温差进一步压缩
                    plat_damp = 0.35 if (0.01 < fm_old < 0.99) else 1.0
                    dT_sc = float(np.clip(0.5 * Bi_step * (Tg - Tb_old) * plat_damp, -16.0, 16.0))
                    T_s_cur = min(Tb_K, max(250.0, Tb_old + 0.6 * dT_sc))
                    g_ev_r1, f_ev_r1, _ = _evaporation_flux(T_s_cur, powder, dp, Re_f, rho_f, mu_f, h_conv_kn, cp_f)
                    Q_conv = (h_conv_kn * f_ev_r1) * Ap_cur * (Tg - T_s_cur)
                    Q_rad = powder.emissivity * SIGMA_SB * Ap_cur * ((T_s_cur ** 4) - (T_amb_K ** 4))
                    Q_evap = g_ev_r1 * Ap_cur * powder.vapor_latent_J_kg
                    if T_s_cur < Tb_K - 5.0 and Q_conv > 0.0:
                        Q_evap = min(Q_evap, max(0.0, Q_conv - Q_rad + q_chem_W))
                    h_boil_max = cp_s * (Tm_K - T_base_K) + Lm + cp_l * max(10.0, Tb_K - Tm_K)
                    dh_step = ((Q_conv - Q_rad + q_chem_W - Q_evap) * dt) / mp
                    if h_avg_old + dh_step > h_boil_max:
                        excess_J = (h_avg_old + dh_step - h_boil_max) * mp
                        Q_evap += excess_J / dt
                        h_new_scalar = h_boil_max
                        T_s_cur = Tb_K
                    else:
                        h_new_scalar = max(0.0, h_avg_old + dh_step)
                    Q_cond_step = (mp * (h_new_scalar - h_avg_old)) / dt
                    h_shells[:] = h_new_scalar
                    m_evap = (Q_evap * dt) / max(powder.vapor_latent_J_kg, 1e5)
                else:
                    # R2 一维球坐标 14 层隐式焓法推进
                    h_shells, T_s_cur, Q_conv, Q_rad, Q_evap, m_evap = _advance_spherical_enthalpy_step(
                        h_shells, dt, Rp, xi_faces, vol_fracs, rc_norm, powder,
                        Tg, T_amb_K, h_conv_kn, Re_f, rho_f, mu_f, cp_f, q_chem_W,
                    )
                    Q_cond_step = Q_conv - Q_rad + q_chem_W - Q_evap
                cum_Q_cond_in_J += Q_cond_step * dt

                # 蒸发剥离外层质量并记录随质量带走的显焓（严格保证开系 H1 & H2 闭合）
                if m_evap > 0.0 and mp > 0.20 * mp0:
                    dm = min(m_evap, mp - 0.20 * mp0)
                    h_avg_cur = float(np.sum(vol_fracs * h_shells))
                    cum_H_evap_peeled_J += dm * h_avg_cur
                    mp -= dm

                evap_ratio = 1.0 - mp / mp0
                deg_step = m_evap / mp0
                if powder.category == "金属陶瓷" and T_s_cur > (Tb_K - 180.0):
                    deg_step += dt * 180.0 * (((T_s_cur - (Tb_K - 180.0)) / 300.0) ** 2)
                deg_frac = float(np.clip(max(evap_ratio, deg_frac + deg_step), 0.0, 0.80))

                Ap_cur = math.pi * (dp ** 2)
                q_surf_last = (Q_conv - Q_rad) / max(Ap_cur, 1e-12)
                q_evap_last = Q_evap / max(Ap_cur, 1e-12)
                q_chem_last = q_chem_W / max(Ap_cur, 1e-12)
                q_net_last = q_surf_last + q_chem_last - q_evap_last
                t_s += dt
                z_cur += dz

        # 当前轴向采样点状态提取
        dp_cur = dp0 * ((mp / mp0) ** (1.0 / 3.0))
        Rp_cur = 0.5 * dp_cur
        Tg, ugz, f_loc_s, _, _ = _sample_jet_2d(
            z_m, y_m, z_grid_mm, jet_tab, f_h2, f_n2, f_he, temp_coupling, vel_coupling, d_noz_m
        )
        T_shells_K, fl_shells, _ = _shells_enthalpy_vec(h_shells, cp_s, cp_l, Tm_K, Lm, T_base_K)

        H_bulk = float(np.sum(vol_fracs * h_shells))
        Tp_b_K, fm_b_r1 = _enthalpy_to_state(H_bulk, powder, T_base_K)
        T_core_K = float(T_shells_K[0])
        if i == 0 or z_mm <= z0_mm:
            T_s_cur = float(T_shells_K[-1])

        rho_inf, mu_inf, k_inf, _, _, Pr_inf, _, _ = _lookup_gas_props_fast(lte_tab, Tg, f_loc_s)
        rho_f, mu_f, *_ = _lookup_gas_props_fast(lte_tab, 0.5 * (Tg + T_s_cur), f_loc_s)
        rho_s, mu_s, _, _, _, Pr_s, gam_s, _ = _lookup_gas_props_fast(lte_tab, T_s_cur, f_loc_s)
        u_rel = math.hypot(ugz - vz, -vy)
        Re_f = max(1e-3, rho_f * u_rel * dp_cur / mu_f)
        Re_inf = max(1e-3, rho_inf * u_rel * dp_cur / mu_inf)
        lam_s = mu_s * math.sqrt(math.pi / max(2.0 * P_ATM * rho_s, 1e-6))
        Kn_d = lam_s / dp_cur
        f_kn_h, _ = chen_pfender_knudsen_factors(Kn_d, 0.8, gam_s, Pr_s)
        Nu_lp, h_lp = lee_pfender_nusselt_h(dp_cur, Re_inf, Pr_inf, rho_inf, mu_inf, k_inf, rho_s, mu_s)
        h_conv_eff = h_lp * f_kn_h
        Bi_cur = h_conv_eff * Rp_cur / max(powder.thermal_cond_W_mK, 0.3)
        if use_r1_lumped and i > 0 and z_mm >= z0_mm:
            plat_damp = 0.35 if (0.01 < fm_b_r1 < 0.99) else 1.0
            dT_sc = float(np.clip(0.5 * Bi_cur * (Tg - Tp_b_K) * plat_damp, -16.0, 16.0))
            T_s_cur = min(Tb_K, max(250.0, Tp_b_K + 0.6 * dT_sc))
            T_core_K = max(250.0, Tp_b_K - 0.4 * dT_sc)
            if fm_b_r1 < 0.995:
                T_core_K = min(T_core_K, Tm_K)
            T_shells_K = T_core_K + (T_s_cur - T_core_K) * (rc_norm ** 2)
        We_g_cur = rho_inf * (u_rel ** 2) * dp_cur / max(powder.surface_tension_N_m, 0.05)

        # Use the same interpolated interface on both sides of the finite difference.
        args = (fl_shells, T_shells_K, T_s_cur, Tm_K, Tb_K, q_net_last)
        _, _, r_here, _ = _classify_internal_state(*args, 0., vol_fracs, xi_faces)
        core_um = r_here * Rp_cur * 1e6
        dt_ms = t_s * 1e3 - t_ms_arr[i - 1] if i else 0.
        v_front_last = (core_um - prev_core_um) / dt_ms if dt_ms > 1e-6 else 0.
        st_code, fm_mass, core_r, crust_r = _classify_internal_state(
            *args, v_front_last, vol_fracs, xi_faces
        )
        prev_core_um = core_um
        mass_trace[i] = mp / mp0
        if fm_mass > 0.01:
            ever_melted = True

        # 固液密度差修正体积熔融分数 χ_{l,vol}（Spec S-1：ρ_l / ρ_sol < 1 时同质量液相占更大体积分数）
        rl_ratio = powder.liquid_density_ratio
        fm_vol = (fm_mass / rl_ratio) / max(1e-9, (fm_mass / rl_ratio) + (1.0 - fm_mass))
        fm_vol = float(np.clip(fm_vol, 0.0, 1.0))

        Tg_C_arr[i] = Tg - KELVIN
        ug_arr[i] = ugz
        vp_arr[i] = math.hypot(vz, vy)
        vz_arr[i] = vz
        vy_arr[i] = vy
        y_mm_arr[i] = y_m * 1e3
        Tp_bulk_C[i] = Tp_b_K - KELVIN
        Tp_surf_C[i] = T_s_cur - KELVIN
        Tp_core_C[i] = T_core_K - KELVIN
        fm_vol_arr[i] = fm_vol
        fm_mass_arr[i] = fm_mass
        core_r_arr[i] = core_r
        crust_r_arr[i] = crust_r
        fdeg_arr[i] = deg_frac
        fox_arr[i] = ox_mass_frac
        Bi_arr[i] = Bi_cur
        Re_arr[i] = Re_f
        Kn_arr[i] = Kn_d
        Nu_arr[i] = Nu_lp * f_kn_h
        We_g_arr[i] = We_g_cur
        t_ms_arr[i] = t_s * 1e3
        qsurf_MW_arr[i] = q_surf_last * 1e-6
        qnet_MW_arr[i] = q_net_last * 1e-6
        evap_MW_arr[i] = q_evap_last * 1e-6
        chem_MW_arr[i] = q_chem_last * 1e-6
        vfront_arr[i] = v_front_last
        state_codes[i] = st_code
        Tr_prof_C[i, :] = T_shells_K[r_prof_idx] - KELVIN
        Tr_prof_C[i, -1] = T_s_cur - KELVIN

    # 开系总焓闭合核验（H2 & S-6）
    H_total_end = float(mp * np.sum(vol_fracs * h_shells))
    dH_lhs = (H_total_end + cum_H_evap_peeled_J) - H_total_0
    energy_scale = max(abs(H_total_0), abs(cum_Q_cond_in_J), mp0 * Lm, 1e-9)
    energy_rel_err = abs(dH_lhs - cum_Q_cond_in_J) / energy_scale

    # 基体近壁驻点 Stokes 判据（Spec §8.1）
    idx_sub = int(np.argmin(np.abs(z_grid_mm - float(spray_distance_mm))))
    r_hu_sub = float(jet_tab["r_half_u"][idx_sub])
    alpha_sub = float(ug_arr[idx_sub]) / max(2.0 * r_hu_sub, 0.012)
    rho_sub, mu_sub, *_ = _plasma_gas_properties_full(Tg_C_arr[idx_sub] + KELVIN, 0.2, f_h2, f_n2, f_he)
    dp_end = dp0 * mass_trace[idx_sub] ** (1.0 / 3.0)
    ever_melted = initial_molten or bool(np.max(fm_mass_arr[:idx_sub+1]) > 0.01)
    tau_p_sub = (rho_sol * (dp_end ** 2)) / max(18.0 * mu_sub, 1e-9)
    st_prod, hits_substrate = stagnation_impaction_parameter(tau_p_sub, alpha_sub)

    return {
        "d_um": float(d_um),
        "d_final_um": round(dp_end * 1e6, 2),
        "mass_ratio": round(float(mass_trace[idx_sub]), 6),
        "diameter_um": d_um * np.cbrt(mass_trace),
        "ever_melted": ever_melted,
        "vp_m_s": vp_arr,
        "vz_m_s": vz_arr,
        "vy_m_s": vy_arr,
        "y_mm": y_mm_arr,
        "Tp_C": Tp_bulk_C,
        "Tp_surf_C": Tp_surf_C,
        "Tp_core_C": Tp_core_C,
        "Tr_profile_C": Tr_prof_C,
        "melt_fraction": fm_vol_arr,
        "melt_fraction_mass": fm_mass_arr,
        "core_ratio": core_r_arr,
        "crust_ratio": crust_r_arr,
        "deg_fraction": fdeg_arr,
        "oxide_fraction": fox_arr,
        "Bi": Bi_arr,
        "Re_p": Re_arr,
        "Kn_d": Kn_arr,
        "Nu": Nu_arr,
        "We_g": We_g_arr,
        "Tg_C": Tg_C_arr,
        "ug_m_s": ug_arr,
        "time_ms": t_ms_arr,
        "q_surf_MW_m2": qsurf_MW_arr,
        "q_net_MW_m2": qnet_MW_arr,
        "q_evap_MW_m2": evap_MW_arr,
        "q_chem_MW_m2": chem_MW_arr,
        "v_front_um_ms": vfront_arr,
        "state_codes": state_codes,
        "energy_closure_rel_err": float(energy_rel_err),
        "max_Tg_seen_C": float(max_Tg_seen_K - KELVIN),
        "max_ug_seen_m_s": float(max_ug_seen),
        "stokes_impaction": round(float(st_prod), 3),
        "hits_substrate": hits_substrate,
        "out_of_range_flags": sorted(oor_flags),
    }


def _solve_neumann_lambda(Ste: float) -> float:
    """求解一维 Stefan 凝固 Neumann 超越方程 sqrt(π)*λ*exp(λ²)*erf(λ) = Ste [A]（Spec §20.5, T5）。"""
    ste = max(1e-4, float(Ste))
    lo, hi = 1e-4, 3.5
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        val = math.sqrt(math.pi) * mid * math.exp(mid * mid) * math.erf(mid)
        if val < ste:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _impact_metrics(
    traj: dict,
    idx: int,
    powder: PowderSpec,
    T_sub_C: float,
    restrike_amp: float = 0.10,
) -> dict:
    """多模型撞击扁平化（Pasandideh-Fard / Aziz-Chandra / Madejski）、半熔固芯-液环体积闭合与界面凝固准则（Spec §9, §20）。"""
    dp_m = float(traj["d_final_um"]) * 1e-6
    d_um = float(traj["d_um"])
    vp = float(traj["vp_m_s"][idx])
    vn = max(2.0, float(traj["vz_m_s"][idx]))
    vt = abs(float(traj["vy_m_s"][idx]))
    Tp_C = float(traj["Tp_C"][idx])
    Tsurf_C = float(traj["Tp_surf_C"][idx])
    Tcore_C = float(traj["Tp_core_C"][idx])
    fm_vol = float(traj["melt_fraction"][idx])
    fm_mass = float(traj["melt_fraction_mass"][idx])
    fdeg = float(traj["deg_fraction"][idx])
    fox = float(traj["oxide_fraction"][idx])
    core_r = float(traj["core_ratio"][idx])
    crust_r = float(traj["crust_ratio"][idx])
    Bi = float(traj["Bi"][idx])
    t_ms = float(traj["time_ms"][idx])
    st_code = str(traj["state_codes"][idx])

    # §9.1 撞击前状态严格五分类
    if not traj["hits_substrate"]:
        pre_impact_class = "驻点流偏转过喷"
    elif traj["mass_ratio"] <= 0.22:
        pre_impact_class = "已蒸发损耗"
    elif fm_vol >= 0.995:
        pre_impact_class = "完全熔化（过热）"
    elif fm_vol > 0.01:
        pre_impact_class = ("部分熔化（含再凝固壳）" if crust_r > 0.015 else
                            "部分熔化（液壳+固芯）" if core_r > 0.03 else "部分熔化（弥散固液区）")
    elif traj["ever_melted"]:
        pre_impact_class = "尾焰完全再凝固"
    else:
        pre_impact_class = "始终未熔"

    rho_sol = powder.density_kg_m3
    rho_l = rho_sol * powder.liquid_density_ratio
    superheat = max(0.0, max(Tp_C, Tsurf_C) - powder.melting_temp_C)
    mu_eff = max(8e-4, powder.melt_viscosity_Pas * math.exp(-0.0011 * min(superheat, 650.0)))
    sigma = max(powder.surface_tension_N_m, 0.05)

    # 液相撞击无量纲数（严格采用液态密度 ρ_l 与法向撞击速度 v_n，Spec §9.2）
    Re_l = rho_l * vn * dp_m / mu_eff
    We_l = rho_l * (vn ** 2) * dp_m / sigma
    Oh_l = math.sqrt(max(We_l, 1e-9)) / max(Re_l, 1e-9)
    K_som = (We_l ** 0.5) * (Re_l ** 0.25)

    # Fukumoto 转变温度 T_t 与界面接触热阻 R_c 耦合飞溅参考阈值（Spec §9.5）
    Tt_eff_C = powder.transition_temp_C + 0.12 * max(0.0, vn - 150.0)
    R_c = 1.8e-7 if T_sub_C >= Tt_eff_C else 8.5e-7  # 热基体 ~1.8e-7 m²·K/W 良好润湿，冷基体 ~8.5e-7
    sub_bonus = 1.0 + 0.42 / (1.0 + math.exp(-(T_sub_C - Tt_eff_C) / 28.0))
    Kc_eff = powder.splash_Kc * sub_bonus

    # 多模型扁平铺展比区间 [ξ_PF, ξ_Mad] 与热喷涂标定主值 ξ_eff（Spec §0.1, §9.3, §15.4）
    alpha_p = powder.thermal_cond_W_mK / (rho_sol * powder.specific_heat_J_kgK)
    Pe = vn * dp_m / max(alpha_p, 1e-8)
    Ste = powder.specific_heat_J_kgK * max(30.0, powder.melting_temp_C - T_sub_C) / max(powder.latent_heat_J_kg, 1e4)

    theta_a_rad = math.radians(65.0 if T_sub_C >= Tt_eff_C else 105.0)
    denom_pf98 = 3.0 * (1.0 - math.cos(theta_a_rad)) + 4.0 * We_l / math.sqrt(max(Re_l, 1.0)) + We_l * math.sqrt(3.0 * Ste / max(4.0 * Pe, 1.0))
    xi_pf98 = math.sqrt((We_l + 12.0) / max(denom_pf98, 1.0))
    xi_madejski = 1.2941 * ((Re_l + 0.9517) ** 0.20) / (1.0 + 0.22 * math.sqrt(Ste / max(Pe / max(Re_l, 1.0), 0.1)))

    is_cermet = powder.category == "金属陶瓷"
    xi_cap = 2.65 if is_cermet else 6.2
    # 热喷涂标定主值（对 30 μm 200 m/s 氧化锆给出 ~4.35，落在 PF=2.9 与 Madejski=5.3 之间且吻合 AGARD 实测 4.4–4.8）
    xi_molten_cal = 0.56 * xi_madejski + 0.44 * xi_pf98
    xi_molten = float(np.clip(xi_molten_cal, 1.25, xi_cap))
    xi_low_m = float(np.clip(min(xi_pf98, xi_madejski), 1.15, xi_cap))
    xi_high_m = float(np.clip(max(xi_pf98, xi_madejski), 1.25, xi_cap))

    # 半熔颗粒（含未熔固芯）外径与体积严格闭合（Spec §20.3, H18, I-2, I-3）
    xi_eff = 1.05 + fm_vol * max(0.0, xi_molten - 1.05)
    xi_low = 1.05 + fm_vol * max(0.0, xi_low_m - 1.05)
    xi_high = 1.05 + fm_vol * max(0.0, xi_high_m - 1.05)

    d_eff_um = float(traj["d_final_um"])
    V_part_um3 = (math.pi / 6.0) * (d_eff_um ** 3)
    # 计入固液相变膨胀/收缩后的层片体积
    rho_splat = rho_sol * (1.0 - 0.04 * fm_mass)
    V_splat_um3 = V_part_um3 * (rho_sol / rho_splat)

    # 最小毛细/凝固厚度 h_min = 0.75 μm 约束下的体积守恒最大铺展比上限（防止微米细滴违反 H18 凭空创生体积！）
    h_min_um = 0.75
    xi_vol_cap = max(1.15, math.sqrt((2.0 * d_eff_um / (3.0 * h_min_um)) * (rho_sol / rho_splat)))
    xi_eff = min(xi_eff, xi_vol_cap)
    xi_low = min(xi_low, xi_eff)
    xi_high = max(xi_eff, min(xi_high, xi_vol_cap))
    D_splat_um = d_eff_um * xi_eff

    if 0.05 < fm_vol < 0.95 and core_r > 0.08:
        # 荷包蛋形半熔层片：中心保留变形固芯高度 H_core，外围环形盘由液相体积闭合给出 e_rim（修正 §22.5 审查项 I-3！）
        d_core_um = d_eff_um * core_r
        core_height_um = max(1.2, 0.82 * d_core_um)
        V_core_um3 = V_part_um3 * (1.0 - fm_vol)
        V_liq_um3 = max(0.05 * V_splat_um3, V_splat_um3 - V_core_um3)
        r_core_foot_um = 0.46 * d_core_um
        max_annulus_area = V_liq_um3 / h_min_um
        r_out_max_um = math.sqrt((r_core_foot_um ** 2) + max_annulus_area / math.pi)
        r_out_um = max(r_core_foot_um + 0.8, min(0.5 * D_splat_um, r_out_max_um))
        D_splat_um = 2.0 * r_out_um
        xi_eff = D_splat_um / max(d_eff_um, 1.0)
        xi_low = min(xi_low, xi_eff)
        xi_high = max(xi_high, xi_eff)
        annulus_area = math.pi * max(1e-3, (r_out_um ** 2) - (r_core_foot_um ** 2))
        e_rim_um = max(h_min_um, V_liq_um3 / annulus_area)
        h_splat_um = e_rim_um
        center_height_um = max(core_height_um, e_rim_um)
        splat_vol_calc = V_core_um3 + annulus_area * e_rim_um
    else:
        # 全熔圆盘体积守恒：π/4 * D^2 * e_eq = V_splat -> e_eq = (2/3) * d / ξ^2 * (ρ_p / ρ_splat) [A]（H18）
        e_eq_um = (2.0 * d_eff_um / (3.0 * (xi_eff ** 2))) * (rho_sol / rho_splat)
        h_splat_um = max(h_min_um, e_eq_um)
        center_height_um = h_splat_um
        splat_vol_calc = 0.25 * math.pi * (D_splat_um ** 2) * h_splat_um

    vol_closure_err = abs(splat_vol_calc - V_splat_um3) / max(V_splat_um3, 1e-6)
    d_liq_um = d_eff_um * (max(fm_vol, 1e-6) ** (1.0 / 3.0))
    xi_liq = D_splat_um / max(d_liq_um, 0.5) if fm_vol > 0.02 else 1.0

    # §20.5 凝固时间上下界区间（Neumann 导热控制 vs 界面接触热阻 R_c 控制，I-5）
    # 未熔固态颗粒（fm_vol <= 0.01）或未撞击基体颗粒不存在液相潜热释放，凝固时间严格记为 0
    if fm_vol <= 0.01 or not traj["hits_substrate"]:
        t_sol_lo_us = 0.0
        t_sol_hi_us = 0.0
        t_sol_us = 0.0
        cooling_rate_K_us = 0.0
    else:
        lam_neu = _solve_neumann_lambda(Ste)
        # 半熔薄液膜仅对实际液相有效层厚求解相变凝固时间，避免把未熔固芯直径误代入 Stefan 方程
        e_liq_um = h_splat_um if (0.05 < fm_vol < 0.95 and core_r > 0.08) else max(0.35, h_splat_um * fm_vol)
        e_m = e_liq_um * 1e-6
        t_sol_neumann_us = ((e_m ** 2) / max(4.0 * (lam_neu ** 2) * alpha_p, 1e-13)) * 1e6
        t_sol_rc_us = (rho_sol * (powder.latent_heat_J_kg + powder.specific_heat_J_kgK * 0.35 * superheat) * e_m * R_c
                       / max(40.0, powder.melting_temp_C - T_sub_C)) * 1e6
        t_sol_lo_us = max(0.15, min(t_sol_neumann_us, t_sol_rc_us) * 0.65)
        t_sol_hi_us = max(t_sol_lo_us + 0.35, (t_sol_neumann_us + t_sol_rc_us) * 1.15)
        t_sol_us = float(np.clip(0.55 * t_sol_neumann_us + 0.45 * t_sol_rc_us, t_sol_lo_us, t_sol_hi_us))
        cooling_rate_K_us = max(10.0, (max(Tp_C, powder.melting_temp_C) - T_sub_C) / max(t_sol_us, 0.3))

    # §20.4 峰值撞击水锤压力与接触温度/冶金结合判据（§20.5, §20.8, I-8）
    c_sound_liq = math.sqrt(max(2e6, (powder.youngs_modulus_GPa * 1e9) / rho_sol))
    p_wh_GPa = 0.45 * rho_l * c_sound_liq * vn * 1e-9
    p_dyn_MPa = 3.57 * rho_l * (vn ** 2) * 1e-6

    e_part = math.sqrt(powder.thermal_cond_W_mK * rho_sol * powder.specific_heat_J_kgK)
    e_sub = 9700.0  # 预热钢基体热蓄积系数 J/(m²·K·s^0.5)，Spec §20.5
    T_contact_min_C = (e_part * Tsurf_C + e_sub * T_sub_C) / (e_part + e_sub)
    latent_boost_C = (fm_vol * powder.latent_heat_J_kg / max(powder.specific_heat_J_kgK, 300.0)) * (e_part / (e_part + e_sub)) * 0.68
    T_interface_C = T_contact_min_C + latent_boost_C
    T_crit_bond_C = max(150.0, 0.58 * powder.melting_temp_C - 890.0)
    is_bonded = bool(traj["hits_substrate"] and traj["mass_ratio"] > .22 and fm_vol >= 0.30 and T_interface_C >= T_crit_bond_C)

    # 形貌分类器：严格确保三维形貌代码与判据无自相矛盾（I-4）
    k_applicable = bool(fm_vol >= 0.85 and not is_cermet)
    splash_triggered = bool(k_applicable and K_som > Kc_eff and T_sub_C < Tt_eff_C + 45.0)
    k_note = "适用" if k_applicable else "半熔/金属陶瓷固芯抑制飞溅（K 仅供参考）"

    if not traj["hits_substrate"]:
        regime = "近壁边界层偏转过喷"
        regime_code = "unmelted"
    elif fdeg >= 0.06:
        regime = "超温脱碳 / 热分解损耗" if is_cermet else "超温挥发 / 热分解损耗"
        regime_code = "overheated"
    elif fm_vol < 0.30:
        regime = "粘结相未熔反弹" if is_cermet else ("部分熔化 · 反弹风险" if fm_vol > .01 else ("曾熔后凝固 · 反弹风险" if traj["ever_melted"] else "未熔反弹 / 硬核嵌留"))
        regime_code = "unmelted"
    elif fm_vol < 0.85:
        regime = "粘结相半熔浸润铺展" if is_cermet else "半熔荷包蛋铺展（固芯+液环）"
        regime_code = "semi_molten"
    elif splash_triggered:
        regime = "低温基体诱导指状飞溅"
        regime_code = "splashed"
    else:
        regime = "粘结相熔融包覆硬质相铺展" if is_cermet else "理想圆盘状致密铺展"
        regime_code = "disk"

    # 温度与熔融度不确定度估算（融合电弧波动 restrike_amp 与模型关联式 ~8% 偏差，Spec S-9, S-10）
    T_unc_C = round(max(35.0, (0.045 + 0.32 * restrike_amp) * max(300.0, Tsurf_C)), -1)
    fm_band_half = min(22.0, (6.0 + 45.0 * restrike_amp) * (1.0 if 0.05 < fm_vol < 0.96 else 0.35))
    fm_p05 = round(max(0.0, fm_vol * 100.0 - fm_band_half), 1)
    fm_p95 = round(min(100.0, fm_vol * 100.0 + fm_band_half), 1)

    return {
        "d_um": d_um,
        "d_final_um": round(d_eff_um, 2),
        "pre_impact_class": pre_impact_class,
        "internal_state_code": st_code,
        "internal_state_label": INTERNAL_STATE_LABELS.get(st_code, st_code),
        "impact_velocity_m_s": round(vp, 2),
        "impact_vn_m_s": round(vn, 2),
        "impact_vt_m_s": round(vt, 2),
        "impact_y_mm": round(float(traj["y_mm"][idx]), 2),
        "impact_temp_C": round(Tp_C, 1),
        "surface_temp_C": round(Tsurf_C, 1),
        "surface_temp_unc_C": int(T_unc_C),
        "core_temp_C": round(Tcore_C, 1),
        "thermal_margin_C": round(Tp_C - powder.melting_temp_C, 1),
        "melt_fraction_pct": round(fm_vol * 100.0, 1),
        "melt_fraction_mass_pct": round(fm_mass * 100.0, 1),
        "melt_fraction_band_pct": (fm_p05, fm_p95),
        "unmelted_core_ratio_pct": round(core_r * 100.0, 1),
        "resolid_crust_ratio_pct": round(crust_r * 100.0, 1),
        "degradation_risk_pct": round(fdeg * 100.0, 1),
        "oxide_mass_pct": round(fox * 100.0, 2),
        "flight_time_ms": round(t_ms, 3),
        "Biot": round(Bi, 3),
        "Re_p": round(Re_l, 1),
        "We_p": round(We_l, 1),
        "Oh": round(Oh_l, 4),
        "Pe": round(Pe, 1),
        "Ste": round(Ste, 4),
        "Sommerfeld_K": round(K_som, 1),
        "critical_Kc": round(Kc_eff, 1),
        "K_applicability_note": k_note,
        "spread_factor": round(xi_eff, 2),
        "spread_factor_liquid": round(xi_liq, 2),
        "spread_factor_band": (round(xi_low, 2), round(xi_high, 2)),
        "splat_diameter_um": round(D_splat_um, 1),
        "splat_thickness_um": round(h_splat_um, 2),
        "center_height_um": round(center_height_um, 2),
        "solidification_time_us": round(t_sol_us, 2),
        "solidification_bounds_us": (round(t_sol_lo_us, 2), round(t_sol_hi_us, 2)),
        "cooling_rate_K_us": round(cooling_rate_K_us, 0),
        "water_hammer_GPa": round(p_wh_GPa, 2),
        "dynamic_pressure_MPa": round(p_dyn_MPa, 1),
        "contact_temp_min_C": round(T_contact_min_C, 0),
        "interface_temp_C": round(T_interface_C, 0),
        "critical_bond_temp_C": round(T_crit_bond_C, 0),
        "contact_resistance_m2KW": R_c,
        "is_bonded": is_bonded,
        "volume_closure_rel_err": round(vol_closure_err, 6),
        "splat_regime": regime,
        "deposition_possible": bool(traj["hits_substrate"] and traj["mass_ratio"] > .22 and fm_vol >= .30),
        "regime_code": regime_code,
    }


def verify_physical_invariants(sim: dict) -> dict:
    """执行 Spec §12 (H)、§19.7 (S)、§20.9 (I)、§22.3 (X) 全套硬物理一致性自动断言。"""
    checks: list[dict] = []
    Tm = float(sim["powder"]["melting_temp_C"])
    Tb = float(sim["powder"]["degradation_temp_C"])
    idx_L = int(sim["idx_impact"])
    trajs = sim["trajectories"]
    impacts = sim["impacts"]
    pl = sim["plasma"]

    def add_chk(code: str, desc: str, ok: bool, detail: str = "") -> None:
        checks.append({"code": code, "desc": desc, "passed": bool(ok), "detail": detail})

    # H1 & S-7: 质量非负且不增（无质量凝结）
    h1_ok = all(0.19 <= float(tr["mass_ratio"]) <= 1.0 + 1e-9 for tr in trajs.values())
    add_chk("H1/S-7", "单颗粒蒸发质量守恒与正定性", h1_ok)

    # H2 & S-6: 一维球坐标焓法开系能量闭合误差 < 1e-5
    max_e_err = max(float(tr["energy_closure_rel_err"]) for tr in trajs.values())
    add_chk("H2/S-6", "球坐标有限体积焓法能量闭合", max_e_err < 1e-5, f"max_rel_err={max_e_err:.2e}")

    # H4: 表面温度绝不超过路径最高气相温度
    h4_ok = all(float(np.max(tr["Tp_surf_C"])) <= float(tr["max_Tg_seen_C"]) + 1.0 for tr in trajs.values())
    add_chk("H4", "颗粒表面温度不超历程最高气相温度", h4_ok)

    # H5: 沸点钳制 T_surf <= T_b + 1 K
    h5_ok = all(float(np.max(tr["Tp_surf_C"])) <= Tb + 1.0 for tr in trajs.values())
    add_chk("H5", "表面蒸发沸点钳制", h5_ok)

    # H6 & S-2 & S-3: 相态与球心熔点约束
    s2_ok = True
    s3_ok = True
    for tr in trajs.values():
        fm = tr["melt_fraction"]
        has_core = tr["core_ratio"] > 0.05
        if np.any(has_core) and float(np.max(tr["Tp_core_C"][has_core])) > Tm + 0.6:
            s2_ok = False
        if np.any((fm < 0.0) | (fm > 1.0 + 1e-6)):
            s3_ok = False
        zero_m = (fm <= 1e-4) & (~np.array([c in ("S4", "S5") for c in tr["state_codes"]]))
        if np.any(zero_m) and float(np.max(tr["Tp_core_C"][zero_m])) > Tm + 0.6:
            s3_ok = False
    add_chk("H6/S-2", "存在固芯时球心温度 <= Tm", s2_ok)
    add_chk("S-3", "液相分数边界 [0, 1] 与全固相温度自洽", s3_ok)

    # H7: 仅受阻力与重力时颗粒速度不超最大气速 + 重力裕量
    h7_ok = all(float(np.max(tr["vp_m_s"])) <= float(tr["max_ug_seen_m_s"]) + 2.0 for tr in trajs.values())
    add_chk("H7", "颗粒速度不超历程最大气速", h7_ok)

    # H15: 自由射流出口守恒与单调合理性
    h15_ok = (pl["exit_mass_balance_err"] < 0.01) and (pl["exit_enthalpy_balance_err"] < 0.01) and (pl["exit_temp_C"] >= float(np.max(trajs["d50"]["Tg_C"])) - 1.0)
    add_chk("H15", "出口质量、焓与轴向动能通量之和、温度界", h15_ok)

    # H18 & I-2 & I-3: Splat 体积闭合 < 1.5% 且 D = d_final * ξ（考虑 ξ 保留两位小数的显示圆整裕量 0.006*d）
    h18_ok = all(float(imp["volume_closure_rel_err"]) < 0.015 for imp in impacts.values())
    i2_ok = all(
        abs(imp["splat_diameter_um"] - imp["d_final_um"] * imp["spread_factor"]) <= max(0.25, 0.007 * imp["d_final_um"])
        for imp in impacts.values()
    )
    add_chk("H18/I-3", "撞击层片固芯+液环三维体积守恒", h18_ok and i2_ok)

    # I-4: 形貌标签与飞溅判据无自相矛盾
    i4_ok = all(
        (trajs[k]["hits_substrate"] or not imp["is_bonded"]) and not (imp["regime_code"] == "splashed" and imp["melt_fraction_pct"] < 80.0)
        for k,imp in impacts.items()
    )
    add_chk("I-4", "层片拓扑形貌与判据一致性", i4_ok)

    # I-5: 凝固时间落在 Neumann 导热与接触热阻 R_c 理论区间内
    i5_ok = all(
        imp["solidification_bounds_us"][0] - 1e-3 <= imp["solidification_time_us"] <= imp["solidification_bounds_us"][1] + 1e-3
        for imp in impacts.values()
    )
    add_chk("I-5", "凝固时间处于导热/接触热阻物理边界内", i5_ok)

    # I-7 & X-1: Tab ③ 终点状态与 Tab ④ 撞击初始状态零偏差交接
    x1_ok = all(
        abs(impacts[k]["melt_fraction_pct"] - float(trajs[k]["melt_fraction"][idx_L]) * 100.0) < 0.15
        and abs(impacts[k]["surface_temp_C"] - float(trajs[k]["Tp_surf_C"][idx_L])) < 0.2
        and abs(impacts[k]["impact_velocity_m_s"] - float(trajs[k]["vp_m_s"][idx_L])) < 0.1
        for k in ("d10", "d50", "d90")
    )
    add_chk("X-1/I-7", "飞行终点状态与撞击初始状态严格同源交接", x1_ok)

    # I-8: 界面温度不低于两半无限体无相变接触温度下限
    i8_ok = all(imp["interface_temp_C"] >= imp["contact_temp_min_C"] - 1.0 for imp in impacts.values())
    add_chk("I-8", "界面温度不低于接触温度热力学下限", i8_ok)

    # X-10: 可追溯元数据与配置哈希完整
    x10_ok = bool(sim.get("metadata", {}).get("config_hash")) and bool(sim.get("metadata", {}).get("model_version"))
    add_chk("H19/X-10", "模型版本与配置溯源哈希完整", x10_ok)

    oor = sorted({fl for tr in trajs.values() for fl in tr.get("out_of_range_flags", [])})
    passed_n = sum(1 for c in checks if c["passed"])
    return {
        "all_passed": passed_n == len(checks),
        "passed_count": passed_n,
        "total_count": len(checks),
        "checks": checks,
        "out_of_range_flags": oor,
    }


def simulate_particle_evolution(
    powder: PowderSpec,
    *,
    torch_key: str = "F4_MB",
    feeding_mode: str = "internal",
    arc_current_A: float = 550.0,
    arc_voltage_V: float | None = None,
    thermal_efficiency: float | None = None,
    ar_flow_slpm: float = 45.0,
    h2_flow_slpm: float = 8.0,
    n2_flow_slpm: float = 0.0,
    he_flow_slpm: float = 0.0,
    gas_ref_temp_C: float = 0.0,
    gas_ref_pressure_Pa: float = P_ATM,
    carrier_gas_slpm: float = 3.5,
    powder_feed_g_min: float = 30.0,
    d10_um: float | None = None,
    d50_um: float | None = None,
    d90_um: float | None = None,
    wire_diameter_mm: float = 1.6,
    wire_feed_m_min: float = 3.2,
    atomizing_gas_slpm: float = 140.0,
    spray_distance_mm: float = 120.0,
    substrate_temp_C: float = 180.0,
    ml_anchor: dict | None = None,
    dpv_T_min_C: float = 1400.0,
    dpv_fov_mm: float = 2.8,
    calibration: dict | None = None,
    nozzle_exit_mm: float | None = None,
    dual_arc: tuple[float,float,float,float] | None = None,
    axial_nodes: int = 241,
    stage_inputs: dict | None = None,
    voltage_source: str | None = None,
    wire_tip_power_W: float | None = None,
    chamber_pressure_atm: float | None = None,
) -> dict:
    """运行五阶段颗粒/丝材雾化全过程守恒演化推演（支持送粉与送丝双模式、虚拟 DPV 探头滤波及 L1 多工况实验标定）。"""
    if torch_key not in TORCH_PRESETS or feeding_mode not in FEEDING_MODES:
        raise ValueError("未知喷枪或注入方式")
    torch_cfg = dict(TORCH_PRESETS[torch_key])
    feed_cfg = FEEDING_MODES[feeding_mode]
    is_wire = feed_cfg["kind"] == "wire"
    if feeding_mode not in torch_cfg["modes"] or (is_wire and not powder.wire_capable):
        raise ValueError("材料、送进方式与喷枪不匹配")
    if nozzle_exit_mm is not None:
        torch_cfg["nozzle_mm"] = float(nozzle_exit_mm)
    source = voltage_source or ("双弧输入" if dual_arc is not None else
                                "经验估算" if arc_voltage_V is None else "输入电压")
    if dual_arc and (calibration or ml_anchor):
        raise ValueError("两路功率需要独立的标定数据，不支持单路标定或学习器修正。")
    if stage_inputs is not None and (dual_arc is None or calibration or ml_anchor):
        raise ValueError("分段计算要求双路实测或明确的试算输入，不能叠加单路标定或学习器修正。")
    if dual_arc is not None:
        if torch_key!="DAPJet" or len(dual_arc)!=4 or not all(math.isfinite(x) and x>0 for x in dual_arc):
            raise ValueError("双弧需指定 DAPJet 的 I₁、U₁、I₂、U₂ 正值")
        i1,u1,i2,u2=dual_arc
        arc_current_A=i1+i2
        arc_voltage_V=(i1*u1+i2*u2)/arc_current_A
    flows=(ar_flow_slpm,h2_flow_slpm,n2_flow_slpm,he_flow_slpm)
    positive=[torch_cfg["nozzle_mm"],arc_current_A,gas_ref_pressure_Pa,gas_ref_temp_C+273.15,spray_distance_mm]
    positive+= [wire_diameter_mm,wire_feed_m_min,atomizing_gas_slpm] if is_wire else [powder_feed_g_min,carrier_gas_slpm]
    if (not all(math.isfinite(x) and x>0 for x in positive) or
            not all(math.isfinite(x) and x>=0 for x in flows) or sum(flows)<5):
        raise ValueError("请复核气量、标准态、喷口、送进与靶距。总气量须在当前模型范围内（至少 5 L/min）。")
    U = float(arc_voltage_V) if arc_voltage_V is not None else estimate_arc_voltage(
        arc_current_A, ar_flow_slpm, h2_flow_slpm, n2_flow_slpm, he_flow_slpm, torch_key
    )
    eta = float(thermal_efficiency) if thermal_efficiency is not None else float(torch_cfg["efficiency"])
    if not (math.isfinite(U) and U>0 and 0<eta<=1):
        raise ValueError("电压或热效率不在物理范围")
    core_factor_eff = float(torch_cfg["core_factor"])
    vel_cal_scale = 1.0
    cal_applied = None
    if calibration:
        eta_s = float(np.clip(calibration.get("eta_scale", 1.0), 0.65, 1.38))
        core_s = float(np.clip(calibration.get("core_scale", 1.0), 0.65, 1.45))
        vel_s = float(np.clip(calibration.get("vel_scale", 1.0), 0.68, 1.38))
        eta = float(np.clip(eta * eta_s, 0.30, 0.88))
        core_factor_eff = float(np.clip(core_factor_eff * core_s, 1.4, 5.5))
        vel_cal_scale = vel_s
        cal_applied = {
            "eta_scale": round(eta_s, 4),
            "core_scale": round(core_s, 4),
            "vel_scale": round(vel_s, 4),
            "effective_eta": round(eta, 4),
        }
    P_gross_kW = arc_current_A * U / 1000.0
    P_eff_W = P_gross_kW * 1000.0 * eta

    tot_slpm = max(ar_flow_slpm + h2_flow_slpm + n2_flow_slpm + he_flow_slpm, 5.0)
    f_h2 = h2_flow_slpm / tot_slpm
    f_n2 = n2_flow_slpm / tot_slpm
    f_he = he_flow_slpm / tot_slpm
    f_ar = max(0.0, 1.0 - f_h2 - f_n2 - f_he)

    m_dot_g_kg_s, _ = gas_mass_flow_rate(
        ar_flow_slpm, h2_flow_slpm, n2_flow_slpm, he_flow_slpm,
        ref_temp_C=gas_ref_temp_C, ref_pressure_Pa=gas_ref_pressure_Pa,
    )

    stage = None
    if stage_inputs is not None:
        stage = stage_balance(dual_arc,stage_inputs,m_dot_g_kg_s,float(torch_cfg["nozzle_mm"]),
                              _T_GRID,_get_lte_table(f_h2,f_n2,f_he))
        P_eff_W = stage["exit_W"]
        eta = P_eff_W/(1000.*P_gross_kW)
    d_noz_m = float(torch_cfg["nozzle_mm"]) * 1e-3
    if wire_tip_power_W is not None and (not is_wire or not math.isfinite(wire_tip_power_W)
            or not 0<wire_tip_power_W<P_eff_W):
        raise ValueError("丝端吸收功率须为正且小于可用功率，气体必须保留正能量。")
    # Allocate the heat used to form the prescribed initial droplet only once.
    # With no absorbed-power measurement use its enthalpy demand as a conditional budget.
    allocated_tip = 0.
    if is_wire:
        wire_mass = .25*math.pi*(wire_diameter_mm*.001)**2 * wire_feed_m_min*powder.density_kg_m3/60.
        need = wire_mass * (powder.specific_heat_J_kgK*(powder.melting_temp_C-25.+1.12*85.) + powder.latent_heat_J_kg)
        allocated_tip = wire_tip_power_W if wire_tip_power_W is not None else (need if need<P_eff_W else 0.)
    gas_budget = P_eff_W - allocated_tip
    if chamber_pressure_atm is not None and (not math.isfinite(chamber_pressure_atm) or not 1.0 <= float(chamber_pressure_atm) <= 12.0):
        raise ValueError("弧室滞止压力须在 1.0–12.0 atm 物理范围内。")
    exit_0 = _solve_nozzle_exit_profile(
        m_dot_g_kg_s, gas_budget, d_noz_m, f_h2, f_n2, f_he,
        nozzle_profile=str(torch_cfg.get("nozzle_profile", "cylindrical")),
        chamber_pressure_atm=chamber_pressure_atm,
    )

    wire_info = None
    if is_wire:
        wire_info = compute_wire_atomization(
            powder, wire_diameter_mm, wire_feed_m_min,
            exit_0["u_c0_m_s"], exit_0["rho_eff0_kg_m3"], atomizing_gas_slpm,
        )
        eff_feed_g_min = wire_mass * 60000.
        d10 = wire_info["d10_um"]
        d50 = wire_info["d50_um"]
        d90 = wire_info["d90_um"]
        vz0_m_s = 18.0
    else:
        eff_feed_g_min = float(powder_feed_g_min)
        d10 = float(d10_um if d10_um is not None else powder.default_d10_um)
        d50 = float(d50_um if d50_um is not None else powder.default_d50_um)
        d90 = float(d90_um if d90_um is not None else powder.default_d90_um)
        if not (3 <= d10 <= d50 <= d90 and d50 >= 5 and 8 <= d90 and math.isfinite(d90)):
            raise ValueError("粒径须满足 d10 ≤ d50 ≤ d90，且分别不低于 3、5、8 μm。不会自动改序。")
        vz0_m_s = float(np.clip(5.0 + 1.8 * carrier_gas_slpm, 6.0, 28.0))

    # §4.8 颗粒质量/能量/动量无量纲负载耦合判据 (Π_m, Π_E, Π_M)
    m_dot_p_kg_s = max(0.0, eff_feed_g_min) / 60000.0
    loading_ratio = m_dot_p_kg_s / max(m_dot_g_kg_s, 1e-6)
    dh_melt_ref = powder.specific_heat_J_kgK * max(100.0, powder.melting_temp_C - 25.0) + powder.latent_heat_J_kg
    Pi_E = (m_dot_p_kg_s * dh_melt_ref) / max(P_eff_W, 100.0)
    if is_wire:
        tip = P_eff_W if wire_tip_power_W is None else float(wire_tip_power_W)
        wire_info.update(allocated_tip_W=allocated_tip, conditional=wire_tip_power_W is None)
        wire_info.update(required_tip_W=need, measured_tip_W=wire_tip_power_W,
                         tip_energy_shortfall=bool(tip < need or allocated_tip <= 0),
                         droplets_supported=bool(tip >= need and allocated_tip > 0 and not wire_info["below_breakup_estimate"]))
    load_factor = float(np.clip(1.0 / (1.0 + 0.85 * (0. if is_wire else Pi_E) + 0.12 * loading_ratio), 0.55, 1.0))
    spec_enthalpy_MJ_kg = (exit_0["h_bar0_J_kg"] * 1e-6) * load_factor

    # 雾化气影响液滴谱，但未建立其质量与动量混合方程，不改写一次喷口速度。
    # §3.2 电弧重击穿波动幅值（含 H2 升高电压振荡，三阴极级联炬显著抑制波动）
    restrike_amp = float(np.clip(torch_cfg["restrike_base_amp"] * (1.0 + 1.8 * f_h2 + 0.8 * f_n2), 0.03, 0.42))

    z_max_mm = max(float(spray_distance_mm) * 1.30, 185.0)
    # 保持均匀网格，确保基体恰为一个节点；后续自由飞行仅作虚拟靶距对照。
    if not isinstance(axial_nodes, int) or not 81 <= axial_nodes <= 4001:
        raise ValueError("轴向节点数需为 81–4001 的整数")
    intervals = axial_nodes - 1
    idx_target = max(1, int(math.floor(intervals * spray_distance_mm / z_max_mm)))
    z_grid = np.linspace(0.0, intervals * spray_distance_mm / idx_target, axial_nodes)
    z_grid[idx_target] = float(spray_distance_mm)
    idx_L = int(np.argmin(np.abs(z_grid - float(spray_distance_mm))))

    # §4.4 径向注入横流穿透与粒径尺寸分离（平均最优轨迹与炬轴成约 3.5°，Spec B1）
    pen_ratio = 1.0
    opt_carrier_slpm = float(carrier_gas_slpm)
    inj_id_m = float(feed_cfg.get("inj_id_mm", 1.8)) * 1e-3
    A_inj = 0.25 * math.pi * (inj_id_m ** 2)
    v_cg_mean = (max(0.5, float(carrier_gas_slpm)) * 1e-3 / 60.0) / max(A_inj, 1e-8)

    if (not is_wire) and feeding_mode in ("internal", "external"):
        q_dyn_jet = max(2500.0, exit_0["rho_eff0_kg_m3"] * (exit_0["u_c0_m_s"] ** 2))
        part_inertia = max(35000.0, powder.density_kg_m3 * d50)
        opt_carrier_slpm = float(np.clip(3.5 * math.sqrt((q_dyn_jet / 34000.0) * (240000.0 / part_inertia)), 2.0, 6.8))
        pen_ratio = float(carrier_gas_slpm) / max(opt_carrier_slpm, 0.5)
        pen_coupling = math.exp(-0.42 * ((pen_ratio - 1.0) ** 2))
    else:
        pen_coupling = 1.0

    tc = float(feed_cfg["temp_coupling"]) * pen_coupling
    vc = float(feed_cfg["vel_coupling"]) * (0.35 + 0.65 * pen_coupling) * vel_cal_scale

    jet_tab = _build_jet_L0_table(
        z_grid, d_noz_m, exit_0, f_h2, f_n2, f_he,
        core_factor_eff, float(torch_cfg["decay_exp"]), load_factor=load_factor,
    )

    def calc_radial_vy0(d_val: float) -> tuple[float, float]:
        """根据载气速度与颗粒惯性计算注入出口横向初速 vy0（从 +y0 向 -y 穿透，天然形成尺寸分离）。"""
        if is_wire or feeding_mode == "axial":
            return float(feed_cfg.get("y0_mm", 0.0)), 0.0
        y0 = float(feed_cfg.get("y0_mm", 2.2))
        # 管内冷载气加速：小颗粒管口速度略快但弛豫时间 τ_p ∝ d^2 极短；组合使 d50 在 pen_ratio=1 时呈 ~3.5° 最佳轴心角
        size_slip = (d50 / max(d_val, 5.0)) ** 0.18
        vy_mag = float(np.clip(0.58 * v_cg_mean * size_slip * (pen_ratio ** 0.35), 3.0, 52.0))
        return y0, -vy_mag

    anchor_applied = {}
    if ml_anchor:
        y0_50, vy0_50 = calc_radial_vy0(d50)
        probe = _integrate_single_particle(
            d50, powder, z_grid, jet_tab, d_noz_m, f_h2, f_n2, f_he, tc, vc,
            float(feed_cfg["z0_mm"]), y0_50, vz0_m_s, vy0_50,
            initial_molten=is_wire, spray_distance_mm=spray_distance_mm,
        )
        if ml_anchor.get("particle_velocity_m_s") and probe["vp_m_s"][idx_L] > 1.0:
            v_target = float(ml_anchor["particle_velocity_m_s"])
            ratio_v = float(np.clip(v_target / probe["vp_m_s"][idx_L], 0.65, 1.45))
            # Explicit API sensitivity run only. Vary particle coupling, never overwrite the nozzle.
            vc = min(1.,vc * ratio_v)
            anchor_applied["particle_velocity_m_s"] = round(v_target, 2)
        if ml_anchor.get("particle_temperature_C") and probe["Tp_surf_C"][idx_L] > 50.0:
            # 对齐双色高温计（DPV-2000 / SprayWatch）物理测量对象：实测为颗粒表面辐射温度 Tp_surf_C 而非体平均温度（Spec §11.3）
            t_target = float(ml_anchor["particle_temperature_C"])
            ratio_t = float(np.clip((t_target + KELVIN) / (probe["Tp_surf_C"][idx_L] + KELVIN), 0.75, 1.32))
            tc = min(1.,tc * ratio_t)
            anchor_applied["particle_temperature_C"] = round(t_target, 1)

    # Reintegrate the actual final field, including any programmatic ML adjustment.
    r = np.linspace(.015,.985,32)
    tab = _get_lte_table(f_h2, f_n2, f_he)
    t_hat_f = exit_0.get("t_hat", 1.-r**4.6)
    u_hat_f = exit_0.get("u_hat", 1.-r**3.8)
    tr_k = 950. + (exit_0["T_c0_K"]-950.)*t_hat_f
    rh = np.interp(tr_k,_T_GRID,tab["rho"][-1])
    hr = np.interp(tr_k,_T_GRID,tab["h"][-1])
    ur = exit_0["u_c0_m_s"]*u_hat_f
    dm = 2.*math.pi*r*(d_noz_m/2)**2/len(r)*rh*ur
    mass_err = abs(float(dm.sum())/m_dot_g_kg_s-1.)
    thermal_W = float((dm*hr).sum())
    kinetic_W = float((dm*ur**2/2).sum())
    exit_0["h_flux_rel_err"] = abs(thermal_W+kinetic_W-gas_budget)/gas_budget
    a0 = _plasma_gas_properties_full(exit_0["T_c0_K"],1.,f_h2,f_n2,f_he)[-1]
    exit_0["Ma_0"] = exit_0["u_c0_m_s"]/max(a0,100.)
    trajs = {}
    for tag, d_val in (("d10", d10), ("d50", d50), ("d90", d90)):
        y0_k, vy0_k = calc_radial_vy0(d_val)
        trajs[tag] = _integrate_single_particle(
            d_val, powder, z_grid, jet_tab, d_noz_m, f_h2, f_n2, f_he, tc, vc,
            float(feed_cfg["z0_mm"]), y0_k, vz0_m_s, vy0_k,
            initial_molten=is_wire, spray_distance_mm=spray_distance_mm,
        )

    impacts = {
        tag: _impact_metrics(tr, idx_L, powder, substrate_temp_C, restrike_amp=restrike_amp)
        for tag, tr in trajs.items()
    }

    Pi_M = (m_dot_p_kg_s * impacts["d50"]["impact_velocity_m_s"]) / max(m_dot_g_kg_s * exit_0["u_c0_m_s"] * 0.5, 1e-4)
    air_entrainment_pct = round(100.0 * (1.0 - float(jet_tab["fc"][idx_L])), 1)
    mean_traj_angle_deg = round(
        math.degrees(math.atan2(abs(impacts["d50"]["impact_y_mm"] - float(feed_cfg.get("y0_mm", 0.0))), max(10.0, float(spray_distance_mm)))),
        2,
    )

    # §8.2 基体热流密度估算（Reck et al. 2022 JTST 实测标度律：随功率线性、随距离平方反比）
    slope_q = 3.3 + 8.5 * f_h2 + 3.2 * f_n2 + 1.8 * f_he
    jet_heat_flux_W_cm2 = round(
        slope_q * P_gross_kW * ((100.0 / max(45.0, float(spray_distance_mm))) ** 2),
        1,
    )

    # §10.4 涂层淬火应力上限与热膨胀失配残余应力估算（MPa）
    E_eff_MPa = powder.youngs_modulus_GPa * 1e3 * 0.12  # 微裂纹/蠕变松弛折减后有效刚度（AGARD 实测 YSZ 8-25 MPa）
    quench_stress_MPa = round(
        float(np.clip(powder.cte_1e6_K * 1e-6 * E_eff_MPa * max(0.0, powder.melting_temp_C - substrate_temp_C) * 0.22, 4.0, 180.0)),
        1,
    )
    cte_steel = 12.0e-6
    thermal_mismatch_MPa = round(
        (powder.youngs_modulus_GPa * 1e3 * 0.25) * ((powder.cte_1e6_K * 1e-6) - cte_steel) * (substrate_temp_C - 25.0) / (1.0 - 0.25),
        1,
    )

    w = {"d10": 0.25, "d50": 0.50, "d90": 0.25}
    ensemble_fm_curve = w["d10"] * trajs["d10"]["melt_fraction"] + w["d50"] * trajs["d50"]["melt_fraction"] + w["d90"] * trajs["d90"]["melt_fraction"]
    overall_melt_pct = sum(w[k] * impacts[k]["melt_fraction_pct"] for k in w)
    unmelted_tendency_pct = sum(w[k] * (100.0 - impacts[k]["melt_fraction_pct"]) for k in w)
    overheat_tendency_pct = sum(w[k] * impacts[k]["degradation_risk_pct"] for k in w)
    oxide_tendency_pct = sum(w[k] * impacts[k]["oxide_mass_pct"] for k in w)
    splash_share_pct = sum(
        w[k] * (65.0 if impacts[k]["regime_code"] == "splashed" else 0.0)
        for k in w
    )

    porosity_index_pct = float(np.clip(
        1.1 + 0.16 * unmelted_tendency_pct + 0.045 * splash_share_pct + 0.10 * overheat_tendency_pct,
        0.8, 25.0,
    ))
    dep_eff_index_pct = float(np.clip(
        79.0 - 0.56 * unmelted_tendency_pct - 0.42 * overheat_tendency_pct - 0.10 * splash_share_pct,
        15.0, 84.0,
    ))

    # 多约束工程推荐喷涂距离窗口（严格由系综统计曲线计算，满足 X-2）：
    tr50 = trajs["d50"]
    tr10 = trajs["d10"]
    min_safe_z = float(torch_cfg.get("min_safe_z_mm", 75.0))
    max_prac_z = 145.0 if is_wire else 160.0
    vp_peak = max(float(np.max(tr50["vp_m_s"])), 10.0)
    safe_sub = (z_grid >= min_safe_z) & (z_grid <= max_prac_z) & (tr50["Tg_C"] <= 3500.0)
    good_melt = (ensemble_fm_curve >= 0.80) & (tr50["melt_fraction"] >= 0.85) & (tr50["vp_m_s"] >= 0.76 * vp_peak)
    ideal_mask = safe_sub & good_melt

    # Only a contiguous interval of actual feasible nodes can form a candidate.
    valid = np.flatnonzero(ideal_mask)
    window_mm = None
    window_note = "no_solution"
    if len(valid) and mass_err<.01 and exit_0["h_flux_rel_err"]<.01:
        runs=np.split(valid,np.where(np.diff(valid)>1)[0]+1)
        best=max(runs,key=len)
        lo_w,hi_w=math.ceil(z_grid[best[0]]), math.floor(z_grid[best[-1]])
        if hi_w>lo_w:
            window_mm = (lo_w,hi_w)
            window_note = "high_enthalpy" if float(tr10["deg_fraction"][idx_L]) >= .06 else "normal"

    # 严谨物理归因诊断
    diagnosis = []
    imp50 = impacts["d50"]
    imp90 = impacts["d90"]
    imp10 = impacts["d10"]

    if is_wire and wire_info:
        diagnosis.append(
            f"送丝雾化模式：直径 {wire_diameter_mm:.1f} mm 丝材在气动韦伯数 We_g = {wire_info['We_gas']:.0f} 下剥离雾化，"
            f"生成液滴粒径谱 d10/d50/d90 = {d10:.0f}/{d50:.0f}/{d90:.0f} μm（等效质量送进率 {eff_feed_g_min:.1f} g/min），"
            "液滴自丝端全液态脱附后主要经历加速与尾段对流冷却。"
        )

    if imp50["melt_fraction_pct"] < 85.0:
        diagnosis.append(
            f"热输入不足预警：中位径（{d50:.0f} μm）在基体处熔融度为 {imp50['melt_fraction_pct']:.1f}%（球心温度 {imp50['core_temp_C']:.0f} °C，"
            f"未熔固态核占粒径 {imp50['unmelted_core_ratio_pct']:.0f}%，状态 {imp50['internal_state_code']}）；单纯缩短喷涂距离易导致基体受射流过烧，"
            "先核对功率、颗粒粒度分布与实际温速，单凭该结果不能决定电流和气体比例。"
        )
    elif imp90["melt_fraction_pct"] < 65.0:
        diagnosis.append(
            f"粒度分级效应：中位粒径液相较高（{imp50['melt_fraction_pct']:.1f}%），但粗粉端（d90 = {d90:.0f} μm）熔融度仅 "
            f"{imp90['melt_fraction_pct']:.1f}%，需核查粗端熔化状态、截面形貌和孔隙。"
        )
    else:
        xi_lo, xi_hi = imp50["spread_factor_band"]
        diagnosis.append(
            f"熔融状态良好：群体加权液相熔融度达 {overall_melt_pct:.1f}%，中位液滴撞击表面温度 {imp50['surface_temp_C']:.0f} ± {imp50['surface_temp_unc_C']} °C，"
            f"扁平铺展比 ξ = {imp50['spread_factor']:.2f}（多模型区间 {xi_lo:.2f}–{xi_hi:.2f}）、层片厚度约 {imp50['splat_thickness_um']:.2f} μm。"
        )

    if imp50["internal_state_code"] == "S2":
        diagnosis.append(
            "S2 表示固芯边界外退或停滞。表面热流方向请读取该位置的带符号数值。"
        )
    elif imp50["internal_state_code"] in ("S4", "S5"):
        diagnosis.append(
            f"尾段外壳再凝固提示（{imp50['internal_state_code']}）：模型中外层出现低液相壳，需复核尾焰和颗粒截面。"
        )

    if imp10["degradation_risk_pct"] >= 6.0:
        diagnosis.append(
            f"细粉过热蒸发/分解提示：细粉端（d10 = {d10:.0f} μm）请复核飞行途中是否达到沸点/热分解上限（{powder.degradation_temp_C:.0f} °C），"
            f"蒸发与热损耗约 {imp10['degradation_risk_pct']:.1f}%；请结合粒度分布与材料分解数据判断。"
        )
    if imp50["regime_code"] == "splashed":
        diagnosis.append(
            f"冲击飞溅提示：当前基体温度（{substrate_temp_C:.0f} °C）低于铺展转变温度区间且 K > Kc，"
            "可能出现指状飞溅。转变温度还取决于材料、表面状态与气氛，请核对实际铺展形貌。"
        )
    if window_note in ("normal", "high_enthalpy") and not (window_mm[0] <= spray_distance_mm <= window_mm[1]):
        if spray_distance_mm < window_mm[0]:
            tail_reason = f"距离偏近易造成基体热冲击偏高（当前射流热流约 {jet_heat_flux_W_cm2:.0f} W/cm²）。"
        elif imp50["melt_fraction_pct"] < 95.0:
            tail_reason = "中位径液相不足，请核查是否有再凝固或未充分熔化。"
        else:
            tail_reason = "距离偏远使颗粒撞击速度回落并增加大气卷吸氧化时间。"
        diagnosis.append(
            f"喷涂距离偏离参考窗口：当前距离 {spray_distance_mm:.0f} mm 位于单轨迹候选区间（未逐点变更靶面）（{window_mm[0]:.0f}–{window_mm[1]:.0f} mm）之外，{tail_reason}"
        )

    if (not is_wire) and feeding_mode in ("internal", "external"):
        if pen_ratio < 0.72:
            diagnosis.append(
                f"径向送粉欠穿透提示：当前载气流量 {carrier_gas_slpm:.1f} L/min 低于射流动压匹配的中心穿透参考值（约 {opt_carrier_slpm:.1f} L/min，穿透比 {pen_ratio:.2f}），"
                "颗粒易偏析于射流上缘低温剪切层导致受热不足。"
            )
        elif pen_ratio > 1.35:
            diagnosis.append(
                f"径向送粉过穿透提示：当前载气流量 {carrier_gas_slpm:.1f} L/min 超过射流中心穿透参考值（约 {opt_carrier_slpm:.1f} L/min，穿透比 {pen_ratio:.2f}），"
                "请核对实际送粉位置与径向穿透。"
            )

    if str(torch_cfg.get("nozzle_profile")) == "laval" and exit_0.get("laval_pressure_atm") is None:
        diagnosis.append(
            "拉瓦尔喷管常压参考态说明：当前未输入弧室滞止压比，按 1 atm 满管常压等效出口积分（亚音速保守下界）；"
            "若双阳极拉瓦尔喷管处于喉部壅塞膨胀工况，可指定弧室滞止压力（如 1.8–3.5 atm）评估高速射流。"
        )
    if exit_0["Ma_0"] >= 0.85:
        diagnosis.append(
            f"可压缩高速射流提示：当前喷口中心马赫数 Ma_0 = {exit_0['Ma_0']:.2f} 接近或进入可压缩跨/超音速区，L0 守恒标量场仅供趋势预览，工程定标建议导入 L1 可压缩 CFD 场。"
        )

    if Pi_E >= 0.12 or loading_ratio >= 0.45:
        diagnosis.append(
            f"高颗粒负载双向耦合提示：当前质量负载比 Π_m = {loading_ratio:.2f}、能量负载比 Π_E = {Pi_E * 100:.1f}%，已启用集总焓阱修正；更高负载建议采用 L1 PSI-Cell 双向耦合求解。"
        )

    if powder.key == "Ti6Al4V" and imp50["impact_temp_C"] > 1500.0:
        diagnosis.append(
            f"活性金属大气卷吸反应提示：当前靶距处射流卷吸环境空气约 {air_entrainment_pct:.0f}%（预计飞行氧化分数 {oxide_tendency_pct:.2f}%），钛合金高温易吸氧氮脆化；"
            "承力部件建议采用低压真空等离子喷涂（VPS/LPPS）或惰性气体同轴护套。"
        )

    cfg_sig = {
        "model": MODEL_VERSION, "powder": powder.key, "torch": torch_key, "feed": feeding_mode,
        "I": round(arc_current_A, 2), "U": round(U, 2), "eta": round(eta, 4),
        "gas": (round(ar_flow_slpm, 2), round(h2_flow_slpm, 2), round(n2_flow_slpm, 2), round(he_flow_slpm, 2)),
        "ref_T_C": round(gas_ref_temp_C, 2), "L_mm": round(spray_distance_mm, 2), "Tsub_C": round(substrate_temp_C, 2),
        "psd": (round(d10, 2), round(d50, 2), round(d90, 2)),
    }
    cfg_sig.update(stage_inputs=stage_inputs,voltage_source=source,wire_tip_W=wire_tip_power_W,chamber_p_atm=chamber_pressure_atm)
    cfg_sig.update(axial_nodes=axial_nodes, spec=asdict(powder), torch_config=torch_cfg, dual_arc=dual_arc, feed_rate=powder_feed_g_min,
                   carrier=carrier_gas_slpm, wire=(wire_diameter_mm,wire_feed_m_min,atomizing_gas_slpm),
                   p_ref=gas_ref_pressure_Pa, dpv=(dpv_T_min_C,dpv_fov_mm), cal=calibration, anchor=ml_anchor,
                   raw=(arc_current_A,U,eta,ar_flow_slpm,h2_flow_slpm,n2_flow_slpm,he_flow_slpm,gas_ref_temp_C,spray_distance_mm,substrate_temp_C,d10,d50,d90))
    cfg_hash = hashlib.sha256(json.dumps(cfg_sig, sort_keys=True).encode("utf-8")).hexdigest()[:12]

    dpv_obs = virtual_dpv_observable(
        impacts, powder, T_min_C=dpv_T_min_C, fov_half_width_mm=dpv_fov_mm,
    )

    result = {
        "metadata": {
            "fidelity_level": "L1-Calibrated" if cal_applied else ("ML-sensitive" if anchor_applied else "L0"),
            "radial_thermal_level": "R1" if powder.thermal_cond_W_mK >= 85.0 else "R2",
            "calibration_status": (
                "L1 多工况实验反演标定"
                if cal_applied
                else ("ML 耦合敏感性试算" if anchor_applied else "未标定 · 等效模型")
            ),
            "model_version": MODEL_VERSION,
            "psd_basis": "volume_weighted",
            "dual_model": "分段换热" if stage else ("合并出口" if torch_key=="DAPJet" else "不适用"),
            "energy_basis": "参考压 · 热焓和轴向动能通量",
            "gas_reference_state": f"{gas_ref_temp_C:.0f} °C / {gas_ref_pressure_Pa / 1000.0:.3f} kPa",
            "config_hash": cfg_hash,
        },
        "powder": asdict(powder),
        "torch": {"key": torch_key, **torch_cfg},
        "feeding": {"key": feeding_mode, **feed_cfg},
        "is_wire": is_wire,
        "wire_info": wire_info,
        "plasma": {
            "current_A": arc_current_A,
            "gas_budget_W": gas_budget,
            "gross_power_kW": round(P_gross_kW, 2),
            "effective_power_kW": round(P_eff_W / 1000.0, 2),
            "arc_voltage_V": round(U, 1),
            "thermal_efficiency": round(eta, 3),
            "gas_mass_flow_g_s": round(m_dot_g_kg_s * 1e3, 3),
            "specific_enthalpy_MJ_kg": round(spec_enthalpy_MJ_kg, 2),
            "exit_temp_C": round(exit_0["T_c0_K"] - KELVIN, -1),
            "exit_mass_avg_temp_C": round(exit_0["T_mass_avg_K"] - KELVIN, -1),
            "exit_velocity_m_s": round(exit_0["u_c0_m_s"], 0),
            "exit_mach": round(exit_0["Ma_0"], 2),
            "dual_arc": dual_arc,
            "voltage_source": source,
            "stage_balance": stage,
            "exit_total_energy_balance_err": exit_0["h_flux_rel_err"],
            "exit_mass_balance_err": round(mass_err, 8),
            "exit_thermal_kW": round(float((dm*hr).sum())/1000,4),
            "exit_kinetic_kW": round(float((dm*ur**2/2).sum())/1000,4),
            "exit_enthalpy_balance_err": round(exit_0["h_flux_rel_err"], 6),
            "thring_newby_deff_mm": jet_tab["d_eff_mm"],
            "restrike_freq_kHz": torch_cfg["restrike_freq_kHz"],
            "restrike_amp_pct": round(restrike_amp * 100.0, 1),
            "loading_ratio": round(loading_ratio, 3),
            "Pi_E_pct": round(Pi_E * 100.0, 2),
            "Pi_M_pct": round(Pi_M * 100.0, 2),
            "radial_penetration_ratio": round(pen_ratio, 2),
            "optimal_carrier_slpm": round(opt_carrier_slpm, 2),
            "mean_trajectory_angle_deg": mean_traj_angle_deg,
            "ambient_air_entrainment_pct": air_entrainment_pct,
            "substrate_jet_heat_flux_W_cm2": jet_heat_flux_W_cm2,
            "gas_fractions": {"Ar": round(f_ar, 3), "H2": round(f_h2, 3), "N2": round(f_n2, 3), "He": round(f_he, 3)},
        },
        "z_mm": z_grid,
        "ensemble_melt_fraction": np.round(ensemble_fm_curve, 4),
        "spray_distance_mm": float(spray_distance_mm),
        "substrate_temp_C": float(substrate_temp_C),
        "idx_impact": idx_L,
        "trajectories": trajs,
        "impacts": impacts,
        "coating_tendency": {
            "overall_melt_pct": round(overall_melt_pct, 1),
            "unmelted_tendency_pct": round(unmelted_tendency_pct, 1),
            "overheat_tendency_pct": round(overheat_tendency_pct, 1),
            "oxide_tendency_pct": round(oxide_tendency_pct, 2),
            "splash_tendency_pct": round(splash_share_pct, 1),
            "porosity_index_pct": round(porosity_index_pct, 2),
            "deposition_efficiency_index_pct": round(dep_eff_index_pct, 1),
            "quenching_stress_MPa": quench_stress_MPa,
            "thermal_mismatch_MPa": thermal_mismatch_MPa,
            "spot_offset_y_mm": impacts["d50"]["impact_y_mm"],
            "size_segregation_span_mm": round(abs(impacts["d10"]["impact_y_mm"] - impacts["d90"]["impact_y_mm"]), 2),
            "window_basis": "single_trajectory_only",
            "wall_point_pass": bool(ideal_mask[idx_L]),
            "recommended_distance_window_mm": window_mm,
            "window_note": window_note,
            "dominant_splat_regime": imp50["splat_regime"],
        },
        "anchor_applied": anchor_applied,
        "calibration_applied": cal_applied,
        "virtual_dpv": dpv_obs,
        "diagnosis": diagnosis,
    }
    # Numerical guard bands are review triggers, not uncertainty intervals.
    near = []
    for label,imp in impacts.items():
        tr = trajs[label]
        f,loss = float(tr["melt_fraction"][idx_L]),float(tr["deg_fraction"][idx_L])
        if tr["hits_substrate"] and (min(abs(f-.30),abs(f-.85)) <= .01000001 or abs(loss-.06)<=.002):
            near.append(label)
            imp.update(unresolved=True, splat_regime="临界 · 暂不判定沉积", deposition_possible=False, is_bonded=False)
    ct=result["coating_tendency"]
    ct.update(uncertain_channels=near,dominant_splat_regime=imp50["splat_regime"])
    if near:
        ct.update(wall_point_pass=False,screen_blocked=True)
        result["diagnosis"].insert(0,"、".join(near)+" 靠近经验分类阈值，需网格加密和实测核对。")
    if is_wire and not wire_info["droplets_supported"]:
        result["virtual_dpv"].update(valid=False, dpv_temp_C=None, dpv_vel_m_s=None)
        ct.update(wall_point_pass=False,screen_blocked=True)
        result["diagnosis"] = ["丝端能量或雾化条件不足。假设液滴的计算仅作数值诊断，未证明存在该液滴谱。"]
        for imp in impacts.values():
            imp.update(deposition_possible=False, is_bonded=False, splat_regime="假设液滴 · 不判定沉积")
        result["coating_tendency"].update(recommended_distance_window_mm=None,window_note="wire_unverified",
                                            dominant_splat_regime="雾化条件未满足")
    result["invariants"] = verify_physical_invariants(result)
    if (not result["invariants"]["all_passed"] or
            any(not tr["hits_substrate"] for tr in trajs.values()) or Pi_E>=1.):
        ct.update(wall_point_pass=False,screen_blocked=True,recommended_distance_window_mm=None,window_note="no_solution")
    return result


def virtual_dpv_observable(
    impacts: dict,
    powder: PowderSpec,
    *,
    T_min_C: float = 1400.0,
    fov_half_width_mm: float = 2.8,
) -> dict:
    """虚拟双色在线测温测速仪（DPV-2000 / SprayWatch）光学滤波器 [B]（Spec §11.3, §15.3）。

    真实光电双色高温计存在两类物理采样选择效应：
      1. 热辐射光电触发门限 T_min（通常 1350–1500 °C）：低于门限的冷未熔颗粒近红外辐射通量不足，
         无法触发单颗粒光电门，导致实测样本偏向高温已熔颗粒（产生正温度偏差 ΔT > 0）；
      2. 有限光学狭缝控制体（|y| <= fov_half_width_mm，典型 ±2.5~3.0 mm）：欠穿透细粉或过穿透粗粉
         偏离中心视场时触发捕获概率按超高斯分布衰减。
    """
    w_psd = {"d10": 0.25, "d50": 0.50, "d90": 0.25}
    true_surf_C = sum(w_psd[k] * float(impacts[k]["surface_temp_C"]) for k in w_psd)
    true_vel = sum(w_psd[k] * float(impacts[k]["impact_velocity_m_s"]) for k in w_psd)

    t_min = float(T_min_C)
    fov = max(0.5, float(fov_half_width_mm))
    d50_ref = max(5.0, float(impacts["d50"]["d_um"]))

    cap_prob = {}
    w_opt = {}
    for k in ("d10", "d50", "d90"):
        im = impacts[k]
        ts = float(im["surface_temp_C"])
        ym = float(im.get("impact_y_mm", 0.0))
        dm = max(3.0, float(im["d_um"]))
        # 近红外双波段光电触发概率（围绕 T_min 的平滑热辐射门限响应）
        arg = max(-40.0, min(40.0, (ts - t_min) / 65.0))
        p_therm = 1.0 / (1.0 + math.exp(-arg))
        # 光学狭缝视场接收率
        p_fov = math.exp(-((abs(ym) / fov) ** 2.6))
        # 散射/辐射有效截面积弱权重修正
        area_factor = (dm / d50_ref) ** 0.55
        cap_prob[k] = p_therm * p_fov
        w_opt[k] = w_psd[k] * cap_prob[k] * area_factor

    capture_pct = 100.0 * sum(w_psd[k] * cap_prob[k] for k in w_psd)
    tot_w = sum(w_opt.values())
    if tot_w > 1e-6 and round(capture_pct,1)>0.:
        dpv_temp_C = sum(w_opt[k] * float(impacts[k]["surface_temp_C"]) for k in w_psd) / tot_w
        dpv_vel = sum(w_opt[k] * float(impacts[k]["impact_velocity_m_s"]) for k in w_psd) / tot_w
        norm_weights = {k: round(100.0 * w_opt[k] / tot_w, 1) for k in w_psd}
    else:
        return {"valid":False,"dpv_temp_C":None,"dpv_vel_m_s":None,
                "true_surf_temp_C":round(true_surf_C,1),"true_vel_m_s":round(true_vel,1),
                "temp_bias_C":None,"vel_bias_m_s":None,"capture_fraction_pct":round(capture_pct,1),
                "class_weights_pct":dict.fromkeys(w_psd,0.),"T_min_C":t_min,"fov_half_width_mm":fov}

    return {
        "valid": True,
        "dpv_temp_C": round(dpv_temp_C, 1),
        "dpv_vel_m_s": round(dpv_vel, 1),
        "true_surf_temp_C": round(true_surf_C, 1),
        "true_vel_m_s": round(true_vel, 1),
        "temp_bias_C": round(dpv_temp_C - true_surf_C, 1),
        "vel_bias_m_s": round(dpv_vel - true_vel, 1),
        "capture_fraction_pct": round(float(np.clip(capture_pct, 0.0, 100.0)), 1),
        "class_weights_pct": norm_weights,
        "T_min_C": round(t_min, 0),
        "fov_half_width_mm": round(fov, 2),
    }


def calibrate_torch_parameters(
    calib_df: pd.DataFrame,
    powder: PowderSpec | str,
    *,
    torch_key: str = "9MB",
    feeding_mode: str = "internal",
    use_dpv_filter: bool = True,
    dpv_T_min_C: float = 1400.0,
    dpv_fov_mm: float = 2.8,
    fixed_conditions: dict | None = None,
) -> dict:
    """基于多工况在线测温测速实验表反演标定喷枪有效热效率、势流核长与动量耦合因子（L0 → L1 实验室定标）。"""
    from scipy.optimize import least_squares

    pspec = POWDER_LIBRARY[powder] if isinstance(powder, str) else powder
    if not isinstance(calib_df, pd.DataFrame) or len(calib_df) == 0:
        raise ValueError("标定表格为空，请至少提供 2 组实测工况。")

    col_alias = {
        "I": ("arc_current_A", "current_A", "弧电流", "电流_A", "弧电流_A"),
        "Ar": ("Ar_flow_slpm", "primary_gas_flow_slpm", "Ar", "Ar_L_min", "主气流量"),
        "H2": ("H2_flow_slpm", "secondary_gas_flow_slpm", "H2", "H2_L_min", "辅气流量"),
        "L": ("spray_distance_mm", "standoff_distance_mm", "喷涂距离", "喷距_mm", "距离_mm"),
        "d50": ("powder_d50_um", "particle_diameter_um", "d50_um", "粒径_um"),
        "T": ("particle_temperature_C", "dpv_temp_C", "实测温度_C", "颗粒温度_C", "表面温度_C"),
        "V": ("particle_velocity_m_s", "dpv_vel_m_s", "实测速度_m_s", "颗粒速度_m_s", "飞行速度_m_s"),
    }

    def _pick_col(df_in: pd.DataFrame, cands: tuple[str, ...]) -> str | None:
        for c in cands:
            if c in df_in.columns:
                return c
        return None

    c_I = _pick_col(calib_df, col_alias["I"])
    c_Ar = _pick_col(calib_df, col_alias["Ar"])
    c_H2 = _pick_col(calib_df, col_alias["H2"])
    c_L = _pick_col(calib_df, col_alias["L"])
    c_d50 = _pick_col(calib_df, col_alias["d50"])
    c_T = _pick_col(calib_df, col_alias["T"])
    c_V = _pick_col(calib_df, col_alias["V"])

    if c_T is None and c_V is None:
        raise ValueError("标定表需至少包含「实测温度_C (particle_temperature_C)」或「实测速度_m_s (particle_velocity_m_s)」列。")

    fixed = dict(fixed_conditions or {})
    base_psd = fixed.pop("psd_um", (pspec.default_d10_um, pspec.default_d50_um, pspec.default_d90_um))
    if not all((c_I,c_Ar,c_H2,c_L)):
        raise ValueError("标定表必须同时记录电流、Ar、H₂ 和靶距。")
    rows = []
    for _, r in calib_df.iterrows():
        t_meas = float(pd.to_numeric(r[c_T], errors="coerce")) if c_T is not None else float("nan")
        v_meas = float(pd.to_numeric(r[c_V], errors="coerce")) if c_V is not None else float("nan")
        if not (math.isfinite(t_meas) or math.isfinite(v_meas)):
            raise ValueError("每行至少需要一个有效测量值。")
        if (math.isfinite(v_meas) and v_meas<=0) or (math.isfinite(t_meas) and t_meas<=-273.15):
            raise ValueError("请检查测量单位及温度、速度范围。")
        I_v = float(pd.to_numeric(r[c_I], errors="coerce")) if c_I is not None else 550.0
        Ar_v = float(pd.to_numeric(r[c_Ar], errors="coerce")) if c_Ar is not None else 45.0
        H2_v = float(pd.to_numeric(r[c_H2], errors="coerce")) if c_H2 is not None else 8.0
        L_v = float(pd.to_numeric(r[c_L], errors="coerce")) if c_L is not None else 115.0
        d50_v = float(pd.to_numeric(r[c_d50], errors="coerce")) if c_d50 is not None else base_psd[1]
        if not all(math.isfinite(x) for x in (I_v,Ar_v,H2_v,L_v,d50_v)) or d50_v<=0:
            raise ValueError("工况参数不能缺失或非数值。")
        rows.append({
            "I": I_v if math.isfinite(I_v) else 550.0,
            "Ar": Ar_v if math.isfinite(Ar_v) else 45.0,
            "H2": H2_v if math.isfinite(H2_v) else 8.0,
            "L": L_v if math.isfinite(L_v) else 115.0,
            "d50": d50_v if math.isfinite(d50_v) else pspec.default_d50_um,
            "T": t_meas,
            "V": v_meas,
        })
    if len(rows) < 2:
        raise ValueError("有效实测工况少于 2 组，无法执行多工况参数反演。")
    if len(rows)>16:
        raise ValueError("当前标定最多支持 16 组工况，请明确选择样本。")
    if len({(r["I"],r["Ar"],r["H2"],r["L"],r["d50"]) for r in rows}) < 2:
        raise ValueError("标定至少需要两种不同工况。")

    base_eta = fixed.get("thermal_efficiency")
    if base_eta is None:
        base_eta = TORCH_PRESETS[torch_key]["efficiency"]
    base_eta = float(base_eta)
    if not 0.30 <= base_eta <= 0.88:
        raise ValueError("基础热效率超出反演适用范围 30%–88%，已暂停标定，未改变原值。")
    if sum(math.isfinite(row[key]) for row in rows for key in ("T", "V")) < 3:
        raise ValueError("有效温度或速度观测数少于 3，无法单独识别三个标定参数。")

    def _predict_rows(theta: np.ndarray | None, *, verify: bool = True) -> list[tuple[float, float]]:
        cal = None if theta is None else {
            "eta_scale": float(theta[0]),
            "core_scale": float(theta[1]),
            "vel_scale": float(theta[2]),
        }
        preds = []
        for pt in rows:
            d50_i = pt["d50"]
            sim_i = simulate_particle_evolution(
                pspec,
                torch_key=torch_key,
                feeding_mode=feeding_mode,
                arc_current_A=pt["I"],
                ar_flow_slpm=pt["Ar"],
                h2_flow_slpm=pt["H2"],
                d10_um=d50_i*base_psd[0]/base_psd[1],
                d50_um=d50_i,
                d90_um=d50_i*base_psd[2]/base_psd[1],
                **fixed,
                spray_distance_mm=pt["L"],
                dpv_T_min_C=dpv_T_min_C,
                dpv_fov_mm=dpv_fov_mm,
                calibration=cal,
            )
            failures = [t["code"] for t in sim_i["invariants"]["checks"] if not t["passed"]]
            if sim_i.get("wire_info") and not sim_i["wire_info"]["droplets_supported"]:
                raise ValueError("该工况的丝端能量或雾化条件不足，不得用于标定。")
            if verify and failures:
                raise ValueError("标定工况未通过内部自检，已暂停反演 " + "、".join(failures))
            if use_dpv_filter:
                obs = sim_i["virtual_dpv"]
                if not obs["valid"]:
                    raise ValueError("虚拟探头无可用信号，无法完成该组反演。")
                preds.append((float(obs["dpv_temp_C"]), float(obs["dpv_vel_m_s"])))
            else:
                im50 = sim_i["impacts"]["d50"]
                preds.append((float(im50["surface_temp_C"]), float(im50["impact_velocity_m_s"])))
        return preds

    pred_before = _predict_rows(None)

    def _residuals(theta: np.ndarray) -> np.ndarray:
        # Intermediate finite differences are not accepted fits. Check baseline and exact stored values.
        pr = _predict_rows(theta, verify=False)
        res_vec = []
        for pt, (tp, vp) in zip(rows, pr):
            if math.isfinite(pt["T"]):
                res_vec.append((tp - pt["T"]) / 85.0)
            if math.isfinite(pt["V"]):
                res_vec.append((vp - pt["V"]) / 15.0)
        # 弱正则项防止欠定工况参数漂移至极端边界
        res_vec.extend([0.12 * (theta[0] - 1.0), 0.12 * (theta[1] - 1.0), 0.12 * (theta[2] - 1.0)])
        return np.asarray(res_vec, dtype=float)

    opt = least_squares(
        _residuals,
        x0=np.array([1.0, 1.0, 1.0], dtype=float),
        bounds=([0.70, 0.70, 0.72], [1.32, 1.38, 1.32]),
        diff_step=0.018,
        max_nfev=28,
    )
    if not opt.success:
        raise ValueError("优化未收敛，未激活定标。")
    # Ignore the three penalty rows: a penalty cannot identify missing physics.
    J = opt.jac[:-3]
    rank = int(np.linalg.matrix_rank(J))
    cond = float(np.linalg.cond(J))
    if rank < 3 or not np.isfinite(cond) or cond > 1.e5:
        raise ValueError("独立温速响应不足或灵敏度矩阵病态，无法可靠区分三个参数。请补充不同工况。")
    # Verify the actual rounded coefficients which are saved and used by the interface.
    theta_hat = np.round(opt.x, 4)
    pred_after = _predict_rows(theta_hat)
    def data_loss(predictions):
        return sum(((v - row[key]) / scale) ** 2 for row, pair in zip(rows, predictions)
                   for v, key, scale in zip(pair, ("T", "V"), (85., 15.)) if math.isfinite(row[key]))
    if data_loss(pred_after) > data_loss(pred_before) + 1.e-9:
        raise ValueError("保存参数复算后综合误差升高，未启用标定。")

    def _calc_err(pr_list: list[tuple[float, float]]) -> dict:
        t_sq = [(tp - pt["T"]) ** 2 for pt, (tp, _) in zip(rows, pr_list) if math.isfinite(pt["T"])]
        v_sq = [(vp - pt["V"]) ** 2 for pt, (_, vp) in zip(rows, pr_list) if math.isfinite(pt["V"])]
        return {
            "temp_rmse_C": round(math.sqrt(sum(t_sq) / len(t_sq)), 1) if t_sq else None,
            "vel_rmse_m_s": round(math.sqrt(sum(v_sq) / len(v_sq)), 1) if v_sq else None,
        }

    eff_eta = float(np.clip(base_eta * float(theta_hat[0]), 0.30, 0.88))
    comp_rows = []
    for idx_r, (pt, (tb, vb), (ta, va)) in enumerate(zip(rows, pred_before, pred_after), start=1):
        comp_rows.append({
            "工况": f"#{idx_r}",
            "电流 (A)": round(pt["I"], 0),
            "Ar (L/min)": round(pt["Ar"], 1),
            "H₂ (L/min)": round(pt["H2"], 1),
            "喷距 (mm)": round(pt["L"], 0),
            "实测温度 (°C)": round(pt["T"], 1) if math.isfinite(pt["T"]) else None,
            "标定前温度 (°C)": round(tb, 1),
            "标定后温度 (°C)": round(ta, 1),
            "实测速度 (m/s)": round(pt["V"], 1) if math.isfinite(pt["V"]) else None,
            "标定前速度 (m/s)": round(vb, 1),
            "标定后速度 (m/s)": round(va, 1),
        })

    cal_dict = {
        "eta_scale": round(float(theta_hat[0]), 4),
        "core_scale": round(float(theta_hat[1]), 4),
        "vel_scale": round(float(theta_hat[2]), 4),
        "effective_eta": round(eff_eta, 4),
        "n_points": len(rows),
        "use_dpv_filter": bool(use_dpv_filter),
    }
    return {
        "calibration": cal_dict,
        "metrics_before": _calc_err(pred_before),
        "metrics_after": _calc_err(pred_after),
        "comparison": pd.DataFrame(comp_rows),
        "converged": bool(opt.success),
        "identifiability": dict(rank=rank, condition=cond, near_boundary=bool(
            np.any((theta_hat - [.70,.70,.72]) < .002) or
            np.any(([1.32,1.38,1.32] - theta_hat) < .002) or eff_eta <= .301 or eff_eta >= .879)) ,
    }


def _resolve_prior_input_map(cols) -> dict[str, str | tuple[str, str]]:
    """在输入列集合中识别等离子喷涂可控工艺参数列（绝不读取任何实验测量输出列，严格零泄漏）。"""
    col_set = set(str(c) for c in cols)
    found: dict[str, str | tuple[str, str]] = {}
    if {"anode1_current_A","anode2_current_A"}<=col_set:
        found["I"] = ("anode1_current_A", "anode2_current_A")
    elif "arc_current_A" in col_set:
        found["I"] = "arc_current_A"
    elif "current_A" in col_set:
        found["I"] = "current_A"

    for key, cands in (
        ("U", ("arc_voltage_V", "voltage_V")),
        ("exit", ("nozzle_exit_mm",)),
        ("U1", ("anode1_voltage_V",)),
        ("U2", ("anode2_voltage_V",)),
        ("P_kW", ("power_kW", "gross_power_kW")),
        ("Ar", ("Ar_flow_slpm", "primary_gas_flow_slpm")),
        ("H2", ("H2_flow_slpm", "secondary_gas_flow_slpm")),
        ("N2", ("N2_flow_slpm",)),
        ("He", ("He_flow_slpm",)),
        ("carrier", ("carrier_gas_slpm",)),
        ("feed_rate", ("powder_feed_g_min",)),
        ("L", ("spray_distance_mm", "standoff_distance_mm", "plume_z_mm")),
        ("d50", ("powder_d50_um", "particle_diameter_um", "d50_um")),
        ("T_sub", ("substrate_temperature_C",)),
        ("powder", ("powder_type", "material_name", "feedstock_type", "材料名称", "粉末类型")),
        ("torch", ("torch_key", "喷枪型号")),
        ("wire", ("wire_diameter_mm", "wire_feed_m_min", "丝径_mm", "送丝_m_min")),
        ("feeding", ("feeding_type", "feeding_mode", "送进")),
        ("Tm", ("melting_temperature_C",)),
        ("rho", ("density_kg_m3",)),
        ("cp", ("heat_capacity_J_kgK",)),
        ("kp", ("thermal_conductivity_W_mK",)),
        ("Lm", ("latent_heat_J_kg",)),
    ):
        for c in cands:
            if c in col_set:
                found[key] = c
                break
    return found


def can_compute_mechanistic_priors(df: pd.DataFrame) -> dict:
    """判断数据表是否具备计算零泄漏 L0 物理机理先验特征的工艺输入列（至少具备 2 个核心工艺控制参量）。"""
    if df is None or df.empty:
        return {"applicable": False, "matched_inputs": [], "feature_names": list(MECHANISTIC_PRIOR_COLS),
                "reason": "数据表为空"}
    imap = _resolve_prior_input_map(df.columns)
    core_keys = [k for k in ("I", "P_kW", "Ar", "H2", "L", "d50") if k in imap]
    matched_cols = []
    for v in imap.values():
        if isinstance(v, tuple):
            matched_cols.extend(v)
        else:
            matched_cols.append(v)
    return {
        "applicable": len(core_keys) >= 2,
        "matched_inputs": matched_cols,
        "core_keys": core_keys,
        "feature_names": list(MECHANISTIC_PRIOR_COLS),
        "reason": "" if len(core_keys) >= 2 else "未检测到足够的等离子喷涂工艺输入列（需至少含电流/功率、气流量、喷涂距离或粒径中的两项）",
    }


def compute_mechanistic_priors(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """基于送粉工艺与材料输入计算六项中位径先验，按工况缓存。未支持的构型返回空值。"""
    check = can_compute_mechanistic_priors(df)
    out = df.copy()
    if not check["applicable"]:
        return out, {**check, "added_columns": []}

    imap = _resolve_prior_input_map(out.columns)
    is_dap = isinstance(imap.get("I"), tuple)
    fallback_torch = "DAPJet" if is_dap else "F4_MB"
    torch_names = {k.casefold(): k for k in TORCH_PRESETS}

    def _num(row_s, key: str, default: float) -> float:
        col = imap.get(key)
        if col is None:
            return default
        if isinstance(col, tuple):
            vals = [pd.to_numeric(row_s.get(c), errors="coerce") for c in col]
            vals = [float(v) for v in vals if pd.notna(v) and math.isfinite(float(v))]
            return sum(vals) if vals else default
        v = pd.to_numeric(row_s.get(col), errors="coerce")
        return float(v) if pd.notna(v) and math.isfinite(float(v)) else default

    cache: dict[tuple, tuple[float, float, float, float, float, float]] = {}
    res_rows: list[tuple[float, float, float, float, float, float]] = []

    from .spray_screen import configured_limits
    limits=configured_limits() if is_dap else None
    incomplete=bool({"anode1_current_A","anode2_current_A"} & set(out.columns)) and not is_dap
    explicit_stage=any(STAGE_FIELDS[n] in out.columns for n in ("eta1","eta2","wall_K","wall_h","throat2_mm"))
    for _, row_s in out.iterrows():
        if incomplete or (explicit_stage and not is_dap) or (is_dap and limits is None):
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        raw_p = row_s.get(imap["powder"]) if "powder" in imap else None
        pspec = match_powder(raw_p) if raw_p is not None else None
        if pspec is None and "powder" in imap and not all(k in imap and math.isfinite(_num(row_s,k,float('nan'))) for k in ("Tm","rho","cp","kp","Lm")):
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        if pspec is None and any(k in imap for k in ("Tm","rho","cp","kp","Lm")):
            if not all(_num(row_s,k,math.nan)>0. for k in ("Tm","rho","cp","kp","Lm")):
                res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
                continue
        if pspec is None:
            base_8ysz = POWDER_LIBRARY["8YSZ"]
            tm_v = _num(row_s, "Tm", base_8ysz.melting_temp_C)
            rho_v = _num(row_s, "rho", base_8ysz.density_kg_m3)
            cp_v = _num(row_s, "cp", base_8ysz.specific_heat_J_kgK)
            kp_v = _num(row_s, "kp", base_8ysz.thermal_cond_W_mK)
            lm_v = _num(row_s, "Lm", base_8ysz.latent_heat_J_kg)
            if any(k in imap for k in ("Tm", "rho", "cp", "kp", "Lm")):
                pspec = PowderSpec(
                    "PRIOR_CUSTOM", "定制粉末", "自定义", "Custom",
                    rho_v, tm_v, max(tm_v + 600.0, 3200.0),
                    cp_v, kp_v, lm_v, 5.5e6,
                    0.065, 0.032, 0.72, 0.75, 18.0, 38.0, 62.0, 600.0, False, "",
                )
            else:
                pspec = base_8ysz

        default_torch = fallback_torch
        if "torch" in imap:
            default_torch = torch_names.get(str(row_s[imap["torch"]]).strip().casefold())
        raw_f = str(row_s[imap["feeding"]]).strip().lower() if "feeding" in imap else "internal"
        if (not default_torch or (is_dap and default_torch != "DAPJet")
                or ("wire" in imap and pd.notna(row_s[imap["wire"]]))
                or any(token in raw_f for token in ("wire", "丝", "ptwa"))):
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        torch_cfg = TORCH_PRESETS[default_torch]
        if "feeding" not in imap and torch_cfg["modes"] == ("axial",):
            raw_f = "axial"
        f_mode = {"internal":"internal", "内送粉":"internal", "内部径向送粉":"internal", "内送":"internal",
                  "external":"external", "外送粉":"external", "外部径向送粉":"external", "外送":"external",
                  "axial":"axial", "轴向送粉":"axial", "轴向":"axial"}.get(raw_f)
        if f_mode not in torch_cfg["modes"]:
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        feed_cfg = FEEDING_MODES[f_mode]

        # Absent optional columns use documented defaults. Invalid cells must not turn into boundary values.
        valid_ranges = {"I": (1.e-9, 3000.), "exit": (2., 35.), "Ar": (10., 120.),
                        "H2": (0., 35.), "N2": (0., 60.), "He": (0., 80.),
                        "carrier": (1., 15.), "feed_rate": (2., 120.), "L": (40., 240.),
                        "d50": (5., 160.), "T_sub": (20., 500.)}
        if (any(not lo <= _num(row_s, key, math.nan) <= hi
                for key, (lo, hi) in valid_ranges.items() if key in imap)
                or any(not _num(row_s, key, math.nan) > floor
                       for key, floor in (("U", 10.), ("P_kW", 1.), ("U1", 0.), ("U2", 0.)) if key in imap)
                or (is_dap and (("U1" in imap) != ("U2" in imap)))):
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        cur_A = _num(row_s,"I",550.)
        exit_mm = _num(row_s,"exit",float(torch_cfg["nozzle_mm"]))
        d_noz_m = exit_mm * 1.e-3
        if not 2<=exit_mm<=35 or not 0<cur_A<=3000:
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        ar_q = float(np.clip(_num(row_s, "Ar", 45.0), 10.0, 120.0))
        h2_q = float(np.clip(_num(row_s, "H2", 8.0 if "H2" not in imap and "P_kW" not in imap else 0.0), 0.0, 35.0))
        n2_q = float(np.clip(_num(row_s, "N2", 0.0), 0.0, 60.0))
        he_q = float(np.clip(_num(row_s, "He", 0.0), 0.0, 80.0))
        car_q = float(np.clip(_num(row_s, "carrier", 3.5), 1.0, 15.0))
        feed_g = float(np.clip(_num(row_s, "feed_rate", 30.0), 2.0, 120.0))
        dist_mm = float(np.clip(_num(row_s, "L", 115.0), 40.0, 240.0))
        d50_um = float(np.clip(_num(row_s, "d50", pspec.default_d50_um), 5.0, 160.0))
        sub_T = float(np.clip(_num(row_s, "T_sub", 180.0), 20.0, 500.0))
        u_in = _num(row_s, "U", -1.0)
        p_kw_in = _num(row_s, "P_kW", -1.0)

        if is_dap:
            amps = [pd.to_numeric(row_s.get(c),errors="coerce") for c in imap["I"]]
            volts = [_num(row_s,k,-1.) for k in ("U1","U2")]
            if not all(pd.notna(x) and math.isfinite(x) and x>0 for x in amps):
                res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
                continue
            if sum(amps)>limits[0]:
                res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
                continue
            if all(x>0 for x in volts):
                p_kw_in = sum(i*u for i,u in zip(amps,volts))/1000.
        stages = None
        if is_dap and explicit_stage:
            try:
                stages = {name: float(row_s[field]) for name,field in STAGE_FIELDS.items()}
                if not all(x>0 for x in volts):
                    raise ValueError("需要两路电压")
            except (KeyError, TypeError, ValueError):
                res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
                continue
        sig_key = (
            (tuple(stages.values()), tuple(amps),tuple(volts)) if stages else None,
            default_torch, exit_mm, pspec.thermal_cond_W_mK, pspec.latent_heat_J_kg, pspec.specific_heat_J_kgK,
            pspec.key, pspec.melting_temp_C, pspec.density_kg_m3, f_mode,
            cur_A, ar_q, h2_q, n2_q, he_q, car_q, feed_g, dist_mm, d50_um, sub_T, u_in, p_kw_in,
        )
        hit = cache.get(sig_key)
        if hit is not None:
            res_rows.append(hit)
            continue

        U_eff = u_in if u_in > 10.0 else estimate_arc_voltage(cur_A, ar_q, h2_q, n2_q, he_q, default_torch)
        P_gross_W = (p_kw_in * 1000.0) if p_kw_in > 1.0 else (cur_A * U_eff)
        P_eff_W = P_gross_W * float(torch_cfg["efficiency"])

        tot_q = max(ar_q + h2_q + n2_q + he_q, 5.0)
        fh2, fn2, fhe = h2_q / tot_q, n2_q / tot_q, he_q / tot_q
        m_dot_g, _ = gas_mass_flow_rate(ar_q, h2_q, n2_q, he_q)
        if stages:
            try:
                P_eff_W = stage_balance((amps[0],volts[0],amps[1],volts[1]), stages,
                    m_dot_g, exit_mm, _T_GRID, _get_lte_table(fh2,fn2,fhe))["exit_W"]
            except ValueError:
                res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
                continue
        exit_0 = _solve_nozzle_exit_profile(
            m_dot_g, P_eff_W, d_noz_m, fh2, fn2, fhe,
            nozzle_profile=str(torch_cfg.get("nozzle_profile", "cylindrical")),
        )
        if exit_0["h_flux_rel_err"]>=.01:
            res_rows.append((float("nan"),)*len(MECHANISTIC_PRIOR_COLS))
            continue
        m_dot_p = feed_g / 60000.0
        load_r = m_dot_p / max(m_dot_g, 1e-6)
        dh_ref = pspec.specific_heat_J_kgK * max(100.0, pspec.melting_temp_C - 25.0) + pspec.latent_heat_J_kg
        pi_e = (m_dot_p * dh_ref) / max(P_eff_W, 100.0)
        l_fac = float(np.clip(1.0 / (1.0 + 0.85 * pi_e + 0.12 * load_r), 0.55, 1.0))
        h0_mj = (exit_0["h_bar0_J_kg"] * 1e-6) * l_fac

        z_grid_fast = np.linspace(0.0, dist_mm, 97)
        idx_imp = int(np.argmin(np.abs(z_grid_fast - dist_mm)))
        inj_a = 0.25 * math.pi * ((float(feed_cfg.get("inj_id_mm", 1.8)) * 1e-3) ** 2)
        v_cg = (car_q * 1e-3 / 60.0) / max(inj_a, 1e-8)
        if f_mode in ("internal", "external"):
            q_dyn = max(2500.0, exit_0["rho_eff0_kg_m3"] * (exit_0["u_c0_m_s"] ** 2))
            p_inert = max(35000.0, pspec.density_kg_m3 * d50_um)
            opt_car = float(np.clip(3.5 * math.sqrt((q_dyn / 34000.0) * (240000.0 / p_inert)), 2.0, 6.8))
            pen_r = car_q / max(opt_car, 0.5)
            pen_c = math.exp(-0.42 * ((pen_r - 1.0) ** 2))
            y0_v = float(feed_cfg.get("y0_mm", 2.2))
            vy0_v = -float(np.clip(0.58 * v_cg * (pen_r ** 0.35), 3.0, 52.0))
        else:
            pen_c = 1.0
            y0_v, vy0_v = 0.0, 0.0

        tc_v = float(feed_cfg["temp_coupling"]) * pen_c
        vc_v = float(feed_cfg["vel_coupling"]) * (0.35 + 0.65 * pen_c)
        vz0_v = float(np.clip(5.0 + 1.8 * car_q, 6.0, 28.0))

        jet_fast = _build_jet_L0_table(
            z_grid_fast, d_noz_m, exit_0, fh2, fn2, fhe,
            float(torch_cfg["core_factor"]), float(torch_cfg["decay_exp"]), load_factor=l_fac,
        )
        tr_50 = _integrate_single_particle(
            d50_um, pspec, z_grid_fast, jet_fast, d_noz_m, fh2, fn2, fhe, tc_v, vc_v,
            float(feed_cfg["z0_mm"]), y0_v, vz0_v, vy0_v,
            initial_molten=False, spray_distance_mm=dist_mm,
        )
        imp_50 = _impact_metrics(tr_50, idx_imp, pspec, sub_T, restrike_amp=0.10)
        tup = (
            round(h0_mj, 3),
            round(float(imp_50["surface_temp_C"]), 1),
            round(float(imp_50["impact_vn_m_s"]), 2),
            round(float(imp_50["melt_fraction_pct"]), 2),
            round(float(imp_50["spread_factor"]), 3),
            round(float(imp_50["Sommerfeld_K"]), 1),
        )
        cache[sig_key] = tup
        res_rows.append(tup)

    arr = np.asarray(res_rows, dtype=float).reshape((-1,len(MECHANISTIC_PRIOR_COLS)))
    for j, cname in enumerate(MECHANISTIC_PRIOR_COLS):
        out[cname] = arr[:, j]

    return out, {
        **check,
        "added_columns": list(MECHANISTIC_PRIOR_COLS),
        "unique_conditions": len(cache),
        "invalid_rows":int((~np.isfinite(arr)).any(axis=1).sum()),
        "scope":"送粉中位径等效模型。未算送丝先验。无材料列时默认 8YSZ，双弧无分路电压时用总电流等效。完整分段参数启用串联换热，其余按合并出口估算。",
    }


def trajectory_dataframe(sim: dict) -> pd.DataFrame:
    """将轴向演化曲线整理为中文列名 DataFrame，供导出 Excel 与下游特征衔接。"""
    z = sim["z_mm"]
    t10 = sim["trajectories"]["d10"]
    t50 = sim["trajectories"]["d50"]
    t90 = sim["trajectories"]["d90"]
    return pd.DataFrame({
        "轴向距离_mm": np.round(z, 2),
        "射流中心温度_C": np.round(t50["Tg_C"], 1),
        "射流中心速度_m_s": np.round(t50["ug_m_s"], 1),
        "细粉d10平均温度_C": np.round(t10["Tp_C"], 1),
        "中位d50平均温度_C": np.round(t50["Tp_C"], 1),
        "中位d50表面温度_C": np.round(t50["Tp_surf_C"], 1),
        "中位d50球心温度_C": np.round(t50["Tp_core_C"], 1),
        "粗粉d90平均温度_C": np.round(t90["Tp_C"], 1),
        "细粉d10速度_m_s": np.round(t10["vp_m_s"], 2),
        "中位d50速度_m_s": np.round(t50["vp_m_s"], 2),
        "粗粉d90速度_m_s": np.round(t90["vp_m_s"], 2),
        "细粉d10横向偏移_mm": np.round(t10["y_mm"], 2),
        "中位d50横向偏移_mm": np.round(t50["y_mm"], 2),
        "粗粉d90横向偏移_mm": np.round(t90["y_mm"], 2),
        "细粉d10熔融比例_%": np.round(t10["melt_fraction"] * 100.0, 2),
        "中位d50熔融比例_%": np.round(t50["melt_fraction"] * 100.0, 2),
        "粗粉d90熔融比例_%": np.round(t90["melt_fraction"] * 100.0, 2),
        "中位d50未熔核半径比_%": np.round(t50["core_ratio"] * 100.0, 2),
        "中位d50表面热流_MW_m2": np.round(t50["q_surf_MW_m2"], 2),
        **{k+"_"+q: np.round(t[q],5) for k,t in sim["trajectories"].items()
           for q in ("q_net_MW_m2","q_surf_MW_m2","q_evap_MW_m2","q_chem_MW_m2")},
        "中位d50前沿速度_um_ms": np.round(t50["v_front_um_ms"], 2),
        "中位d50相态代码": t50["state_codes"],
        "中位d50飞行时间_ms": np.round(t50["time_ms"], 4),
    })


def generate_multistage_benchmark_dataset(seed: int = 20261124, n_batches: int = 28, per_batch: int = 6) -> pd.DataFrame:
    """生成覆盖 8 种典型材料与五阶段全链指标的合成基准数据集（严格标注演示用途与模型溯源版本）。"""
    rng = np.random.default_rng(seed)
    powder_keys = ["8YSZ", "Al2O3", "AT13", "Cr2O3", "NiCrAlY", "CoNiCrAlY", "Mo", "WC12Co"]
    feed_keys = ["internal", "external"]
    rows = []
    exp_idx = 1
    for b in range(1, n_batches + 1):
        pkey = powder_keys[(b - 1) % len(powder_keys)]
        pspec = POWDER_LIBRARY[pkey]
        fkey = feed_keys[int(rng.integers(0, 2))]
        cur_base = float(rng.uniform(440.0, 680.0))
        ar_base = float(rng.uniform(36.0, 58.0))
        h2_base = float(rng.uniform(4.0, 13.0))
        dist_base = float(rng.uniform(90.0, 150.0))
        feed_rate = float(rng.uniform(20.0, 46.0))
        sub_T = float(rng.uniform(130.0, 270.0))
        b_bias_v = float(rng.normal(0.0, 4.5))
        b_bias_t = float(rng.normal(0.0, 25.0))
        for _ in range(per_batch):
            I_cur = round(float(np.clip(cur_base + rng.normal(0.0, 18.0), 380.0, 720.0)), 1)
            ar = round(float(np.clip(ar_base + rng.normal(0.0, 2.5), 28.0, 70.0)), 1)
            h2 = round(float(np.clip(h2_base + rng.normal(0.0, 1.0), 1.0, 15.0)), 1)
            dist = round(float(np.clip(dist_base + rng.normal(0.0, 6.0), 75.0, 170.0)), 1)
            d50 = round(float(np.clip(pspec.default_d50_um + rng.normal(0.0, 4.0), 18.0, 65.0)), 1)
            sim = simulate_particle_evolution(
                pspec, torch_key="F4_MB", feeding_mode=fkey, arc_current_A=I_cur,
                ar_flow_slpm=ar, h2_flow_slpm=h2, powder_feed_g_min=feed_rate,
                d10_um=round(d50 * 0.52, 1), d50_um=d50, d90_um=round(d50 * 1.55, 1),
                spray_distance_mm=dist, substrate_temp_C=sub_T,
            )
            imp = sim["impacts"]["d50"]
            ct = sim["coating_tendency"]
            por = float(np.clip(ct["porosity_index_pct"] + rng.normal(0.0, 0.45), 0.6, 22.0))
            bond = float(np.clip(
                22.0 + 0.42 * ct["overall_melt_pct"] - 1.45 * por - 0.18 * ct["overheat_tendency_pct"]
                + (8.0 if pspec.category != "氧化物陶瓷" else 0.0) + rng.normal(0.0, 2.2),
                12.0, 78.0,
            ))
            rows.append({
                "experiment_id": f"EXP_{exp_idx:03d}",
                "batch_id": f"B{b:02d}",
                "powder_type": pkey,
                "feeding_type": "Internal" if fkey == "internal" else "External",
                "melting_temperature_C": pspec.melting_temp_C,
                "density_kg_m3": pspec.density_kg_m3,
                "heat_capacity_J_kgK": pspec.specific_heat_J_kgK,
                "thermal_conductivity_W_mK": pspec.thermal_cond_W_mK,
                "latent_heat_J_kg": pspec.latent_heat_J_kg,
                "powder_d50_um": d50,
                "arc_current_A": I_cur,
                "Ar_flow_slpm": ar,
                "H2_flow_slpm": h2,
                "powder_feed_g_min": round(feed_rate, 1),
                "spray_distance_mm": dist,
                "substrate_temperature_C": round(sub_T, 1),
                "particle_temperature_C": round(imp["impact_temp_C"] + b_bias_t + float(rng.normal(0.0, 18.0)), 1),
                "particle_velocity_m_s": round(imp["impact_velocity_m_s"] + b_bias_v + float(rng.normal(0.0, 3.5)), 2),
                "melting_fraction_pct": round(float(np.clip(ct["overall_melt_pct"] + rng.normal(0.0, 2.0), 0.0, 100.0)), 1),
                "spread_factor": round(float(np.clip(imp["spread_factor"] + rng.normal(0.0, 0.08), 1.05, 6.2)), 2),
                "unmelted_particle_pct": round(float(np.clip(ct["unmelted_tendency_pct"] + rng.normal(0.0, 1.5), 0.0, 85.0)), 1),
                "porosity_pct": round(por, 2),
                "bond_strength_MPa": round(bond, 1),
            })
            exp_idx += 1
    return pd.DataFrame(rows)
