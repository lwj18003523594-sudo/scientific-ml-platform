import numpy as np
import pandas as pd
from pathlib import Path

def add_physics_features(df):
    x = df.copy()
    eps = 1e-9
    required = set(x.columns)

    if {"anode1_current_A","anode2_current_A"}.issubset(required):
        x["total_current_A"] = x["anode1_current_A"] + x["anode2_current_A"]
        x["current_difference_A"] = (x["anode1_current_A"] - x["anode2_current_A"]).abs()
        x["current_imbalance_ratio"] = x["current_difference_A"] / (x["total_current_A"] + eps)

    # V1.4：APS / 级联模式的电功率派生（单阴极弧电流体系，不与双阳极互映射）
    if {"arc_current_A","arc_voltage_V"}.issubset(required) and "electrical_power_W" not in x.columns:
        x["electrical_power_W"] = x["arc_voltage_V"] * x["arc_current_A"]

    if {"Ar_flow_slpm","H2_flow_slpm"}.issubset(required):
        x["total_gas_flow_slpm"] = x["Ar_flow_slpm"] + x["H2_flow_slpm"]
        x["H2_Ar_ratio"] = x["H2_flow_slpm"] / (x["Ar_flow_slpm"] + eps)

    if {"arc_voltage_V","total_current_A"}.issubset(set(x.columns)):
        x["electrical_power_W"] = x["arc_voltage_V"] * x["total_current_A"]

    if {"electrical_power_W","powder_feed_g_min"}.issubset(set(x.columns)):
        x["specific_power_W_per_g_min"] = x["electrical_power_W"] / (x["powder_feed_g_min"] + eps)

    if {"spray_distance_mm","particle_velocity_m_s"}.issubset(set(x.columns)):
        x["particle_flight_time_ms_proxy"] = x["spray_distance_mm"] / (x["particle_velocity_m_s"] + eps)

    # V1.10（T6）：派生物理特征注册钩子（默认关闭；启用时追加派生列）
    return apply_derived(x)


# ================= V1.10（T6）派生物理特征：注册钩子（默认关闭） =================
# 关键前提（任务书 T6.2）：训练与预测共用本函数 → 派生特征在同一条特征构造路径生效。
# 安全设计：
#   - 默认关闭（_DERIVED_STATE 为空）→ add_physics_features 输出与 V1.9.1 逐字节一致；
#   - 训练侧显式 enable_derived(...) → 派生列进入 stage*_features（bundle 记录）；
#   - 预测侧所有 predict_chain 调用点先调 ensure_from_bundle(bundle)：
#     bundle 记录了派生列 → 恢复启用 → 列真实计算（绝不靠中位数插补静默掩盖）；
#     bundle 未记录 → 强制关闭 → 与 V1.9.1 一致。

import yaml as _yaml

DERIVED_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "derived_features.yaml"

# 标准状态气体密度（g/L @ 0 °C, 101.325 kPa）—— 换算常数来源条件写入 config
STD_GAS_DENSITY_GL = {"Ar": 1.784, "H2": 0.0899}

_DERIVED_STATE = {"enabled": [], "config": {}}


def enable_derived(names, config=None):
    """启用派生特征（训练前由调用方显式调用）。names 为派生特征 id 列表。"""
    _DERIVED_STATE["enabled"] = list(names)
    _DERIVED_STATE["config"] = dict(config or load_derived_config())


def disable_derived():
    """关闭派生特征（恢复 V1.9.1 默认行为）。"""
    _DERIVED_STATE["enabled"] = []
    _DERIVED_STATE["config"] = {}


def derived_enabled():
    return list(_DERIVED_STATE["enabled"])


def load_derived_config():
    if DERIVED_CONFIG_PATH.exists():
        return _yaml.safe_load(DERIVED_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def load_derived_library():
    """派生特征定义库：id → {formula, unit, assumption, evidence, fn(x, config) -> pd.Series}"""
    cfg = load_derived_config()
    dens = (cfg.get("std_gas_density_gL") or STD_GAS_DENSITY_GL)
    eps = 1e-9

    def _area_ratio(x):
        if {"nozzle_exit_mm", "nozzle_throat_mm"}.issubset(x.columns):
            return (x["nozzle_exit_mm"] / (x["nozzle_throat_mm"] + eps)) ** 2
        return None

    def _h2_volume_fraction(x):
        if {"Ar_flow_slpm", "H2_flow_slpm"}.issubset(x.columns):
            return x["H2_flow_slpm"] / (x["Ar_flow_slpm"] + x["H2_flow_slpm"] + eps)
        return None

    def _gas_mass_flow(x):
        if {"Ar_flow_slpm", "H2_flow_slpm"}.issubset(x.columns):
            # slpm = 标准状态 L/min → g/s = slpm × 密度(g/L) / 60
            ar_gs = x["Ar_flow_slpm"] * dens.get("Ar") / 60.0
            h2_gs = x["H2_flow_slpm"] * dens.get("H2") / 60.0
            return ar_gs + h2_gs
        return None

    def _power_per_gas_mass(x):
        g = _gas_mass_flow(x)
        if g is not None and "electrical_power_W" in x.columns:
            return x["electrical_power_W"] / (g + eps)
        return None

    def _thermal_efficiency(x):
        if {"cooling_loss_kW", "spray_power_kW"}.issubset(x.columns):
            return 1.0 - x["cooling_loss_kW"] / (x["spray_power_kW"] + eps)
        return None

    def _plasma_specific_enthalpy(x):
        g = _gas_mass_flow(x)
        if g is not None and {"cooling_loss_kW", "spray_power_kW"}.issubset(x.columns):
            # 等离子体比焓 ≈ 有效功率 / 气体质量流量（J/g = W·(1/1) / (g/s)）
            return (x["spray_power_kW"] - x["cooling_loss_kW"]) * 1000.0 / (g + eps)
        return None

    return {
        "nozzle_area_ratio_sq": {
            "fn": _area_ratio, "formula": "(d_exit / d_throat)²",
            "unit": "1（无量纲）",
            "assumption": "喷嘴出口/喉部直径的几何比",
            "evidence": "first_principles（几何定义）"},
        "H2_volume_fraction": {
            "fn": _h2_volume_fraction, "formula": "H2 / (Ar + H2)",
            "unit": "1（体积分数）",
            "assumption": "气体近似理想、流量计同基准（slpm）",
            "evidence": "engineering_rule"},
        "electrical_power_per_gas_mass_flow": {
            "fn": _power_per_gas_mass,
            "formula": "electrical_power_W / (Ar_slpm×ρ_Ar + H2_slpm×ρ_H2) / 60",
            "unit": "W/(g/s)",
            "assumption": f"标准状态气体密度（0 °C, 101.325 kPa）：{dens}",
            "evidence": "engineering_rule（换算常数）"},
        "thermal_efficiency": {
            "fn": _thermal_efficiency,
            "formula": "1 − cooling_loss_kW / spray_power_kW",
            "unit": "1（热效率）",
            "assumption": "需要冷却水热损失与电弧功率实测数据",
            "evidence": "first_principles（能量守恒，依赖实测数据）"},
        "plasma_specific_enthalpy": {
            "fn": _plasma_specific_enthalpy,
            "formula": "(spray_power_kW − cooling_loss_kW)×1000 / gas_mass_flow_g_s",
            "unit": "J/g（等离子体比焓）",
            "assumption": "需要冷却水实测数据与标准状态气体密度",
            "evidence": "first_principles（能量守恒，依赖实测数据）"},
    }


def apply_derived(x):
    """按当前启用状态追加派生特征列（输入列缺失时该列输出 NaN，不报错）。"""
    enabled = _DERIVED_STATE["enabled"]
    if not enabled:
        return x
    lib = load_derived_library()
    cfg = _DERIVED_STATE["config"]
    for name in enabled:
        spec = lib.get(name)
        if spec is None or name in x.columns:
            continue
        try:
            s = spec["fn"](x)
            if s is not None:
                x[name] = s
        except Exception:  # noqa: BLE001
            x[name] = np.nan
    return x


def ensure_from_bundle(bundle):
    """预测路径安全网：按 bundle 记录恢复派生特征启用状态（幂等，防插补静默掩盖）。

    - bundle 记录了派生特征 → 恢复启用（列在 predict 前真实计算）；
    - bundle 未记录 → 强制关闭（与 V1.9.1 默认一致）。
    """
    info = (bundle or {}).get("derived_features")
    if info and info.get("enabled"):
        enable_derived(info["enabled"], info.get("config"))
    else:
        disable_derived()
