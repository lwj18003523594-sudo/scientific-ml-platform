# -*- coding: utf-8 -*-
"""Generate the synthetic acceptance data pack for the V2.1 / V3.0 platform.

All data are synthetic, generated from documented formulas with a fixed seed.
Nothing here is experimental or literature data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261116

SPRAY_COLS = ['experiment_id', 'batch_id', 'sample_id', 'replicate_id',
              'nozzle_throat_mm', 'nozzle_exit_mm', 'secondary_laval_length_mm', 'anode_spacing_mm',
              'powder_injection_angle_deg', 'anode1_current_A', 'anode2_current_A', 'Ar_flow_slpm',
              'H2_flow_slpm', 'powder_feed_g_min', 'spray_distance_mm', 'traverse_speed_mm_s',
              'arc_voltage_V', 'jet_temperature_K', 'jet_velocity_m_s', 'particle_temperature_C',
              'particle_velocity_m_s', 'porosity_pct', 'lamellar_gap_pct', 'unmelted_particle_pct',
              'crack_density_mm_mm2', 'defect_connectivity_index', 'bond_strength_MPa', 'hardness_HV',
              'wear_rate_mg_m', 'corrosion_current_uA_cm2', 'cavitation_mass_loss_mg',
              'coupled_damage_rate', 'deposition_efficiency_pct']
INPUTS = SPRAY_COLS[4:16]
OUTPUTS = SPRAY_COLS[16:]

# measurement noise sd (per replicate) and batch effect sd (shared within a batch)
NOISE = {'arc_voltage_V': 0.8, 'jet_temperature_K': 120, 'jet_velocity_m_s': 12,
         'particle_temperature_C': 30, 'particle_velocity_m_s': 7, 'porosity_pct': 0.25,
         'lamellar_gap_pct': 0.2, 'unmelted_particle_pct': 0.3, 'crack_density_mm_mm2': 0.02,
         'defect_connectivity_index': 0.015, 'bond_strength_MPa': 1.5, 'hardness_HV': 12,
         'wear_rate_mg_m': 0.015, 'corrosion_current_uA_cm2': 0.6, 'cavitation_mass_loss_mg': 1.2,
         'coupled_damage_rate': 0.02, 'deposition_efficiency_pct': 1.2}
BATCH = {'arc_voltage_V': 0.6, 'jet_temperature_K': 80, 'particle_temperature_C': 20,
         'particle_velocity_m_s': 5, 'porosity_pct': 0.15}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def truth(d, b=None):
    """Noise-free cascade. d: DataFrame of inputs. b: dict of batch offsets (or None)."""
    b = b or {}
    g = lambda k: b.get(k, 0.0)  # noqa: E731
    I = d.anode1_current_A + d.anode2_current_A
    out = pd.DataFrame(index=d.index)
    V = (45 + 1.6 * d.H2_flow_slpm + 0.12 * d.Ar_flow_slpm - 0.004 * (I - 900)
         + 0.8 * (d.anode_spacing_mm - 6) + g('arc_voltage_V'))
    P = V * I / 1000.0  # kW
    Tj = 6000 + 110 * P - 25 * (d.Ar_flow_slpm - 50) + 60 * d.H2_flow_slpm + g('jet_temperature_K')
    vj = 450 + 4.5 * d.Ar_flow_slpm + 2.5 * P - 15 * (d.nozzle_throat_mm - 7)
    Tp = (2180 + 0.12 * (Tj - 12500) - 3.0 * (d.spray_distance_mm - 115)
          - 7.0 * (d.powder_feed_g_min - 30) + g('particle_temperature_C'))
    Vp = (120 + 0.25 * vj - 0.6 * (d.spray_distance_mm - 115) - 0.8 * (d.powder_feed_g_min - 30)
          + g('particle_velocity_m_s'))
    unm = 15 * sig(-(Tp - 2150) / 70)
    por = np.clip(1.5 + 0.45 * unm + 0.012 * (d.spray_distance_mm - 115) - 0.006 * (Vp - 310)
                  + g('porosity_pct'), 0.3, None)
    lam = 1.0 + 0.5 * por
    crk = 0.12 + 0.04 * unm
    con = np.clip(0.08 + 0.06 * por + 0.015 * unm, 0, 1)
    bond = 62 - 2.5 * por - 0.8 * unm + 0.03 * (Vp - 310)
    hv = 820 - 30 * por - 8 * unm
    wear = 0.3 + 0.04 * por + 0.02 * unm
    corr = 8 + 25 * con
    cav = 15 + 40 * con + 8 * crk
    cdr = 0.3 + 0.025 * cav + 0.01 * corr
    de = np.clip(50 + 0.06 * (Tp - 2100) - 1.0 * unm, None, 95)
    for k, v in zip(OUTPUTS, [V, Tj, vj, Tp, Vp, por, lam, unm, crk, con, bond, hv, wear, corr, cav, cdr, de]):
        out[k] = v
    return out


def spray_set(rng, n_batches, n_samples, n_reps, prefix):
    rows, true_rows = [], []
    for bi in range(1, n_batches + 1):
        bid = f"{prefix}B{bi:02d}"
        struct = dict(nozzle_throat_mm=float(rng.choice([6, 7, 8])),
                      nozzle_exit_mm=float(rng.choice([12, 14])),
                      secondary_laval_length_mm=float(rng.choice([20, 30, 40])),
                      anode_spacing_mm=float(rng.choice([6, 8])),
                      powder_injection_angle_deg=float(rng.choice([45, 60, 75])))
        boff = {k: rng.normal(0, s) for k, s in BATCH.items()}
        for si in range(1, n_samples + 1):
            sid = f"{bid}-S{si}"
            p = dict(struct)
            p.update(anode1_current_A=round(rng.uniform(320, 600), 0),
                     anode2_current_A=round(rng.uniform(320, 600), 0),
                     Ar_flow_slpm=round(rng.uniform(35, 65), 1),
                     H2_flow_slpm=round(rng.uniform(0, 14), 1),
                     powder_feed_g_min=round(rng.uniform(18, 42), 1),
                     spray_distance_mm=round(rng.uniform(85, 145), 0),
                     traverse_speed_mm_s=round(rng.uniform(120, 380), 0))
            p['H2_flow_slpm'] = min(p['H2_flow_slpm'], round(0.45 * p['Ar_flow_slpm'], 1))
            d = pd.DataFrame([p])
            t_nob = truth(d).iloc[0]
            t_b = truth(d, boff).iloc[0]
            true_rows.append({'sample_id': sid, 'batch_id': bid, **p,
                              **{f"true_{k}": t_nob[k] for k in OUTPUTS}})
            for ri in range(1, n_reps + 1):
                r = {'experiment_id': f"SYN-{sid}-R{ri}", 'batch_id': bid,
                     'sample_id': sid, 'replicate_id': ri, **p}
                for k in OUTPUTS:
                    r[k] = t_b[k] + rng.normal(0, NOISE[k])
                r['defect_connectivity_index'] = float(np.clip(r['defect_connectivity_index'], 0, 1))
                for k in ('porosity_pct', 'lamellar_gap_pct', 'unmelted_particle_pct',
                          'crack_density_mm_mm2', 'wear_rate_mg_m'):
                    r[k] = max(r[k], 0.01)
                rows.append(r)
    df = pd.DataFrame(rows)[SPRAY_COLS]
    num = df.columns[4:]
    df[num] = df[num].astype(float).round(4)
    return df, pd.DataFrame(true_rows)


def formula_sheet():
    f = [
        ("arc_voltage_V", "45 + 1.6·H2 + 0.12·Ar − 0.004·(I1+I2−900) + 0.8·(anode_spacing−6) + 批次偏移"),
        ("（中间量）P_kW", "arc_voltage_V·(I1+I2)/1000，不作为列输出"),
        ("jet_temperature_K", "6000 + 110·P − 25·(Ar−50) + 60·H2 + 批次偏移"),
        ("jet_velocity_m_s", "450 + 4.5·Ar + 2.5·P − 15·(nozzle_throat−7)"),
        ("particle_temperature_C", "2180 + 0.12·(T_jet−12500) − 3·(喷距−115) − 7·(送粉−30) + 批次偏移"),
        ("particle_velocity_m_s", "120 + 0.25·v_jet − 0.6·(喷距−115) − 0.8·(送粉−30) + 批次偏移"),
        ("unmelted_particle_pct", "15·sigmoid(−(Tp−2150)/70)"),
        ("porosity_pct", "max(0.3, 1.5 + 0.45·未熔 + 0.012·(喷距−115) − 0.006·(Vp−310) + 批次偏移)"),
        ("lamellar_gap_pct", "1.0 + 0.5·孔隙率"),
        ("crack_density_mm_mm2", "0.12 + 0.04·未熔"),
        ("defect_connectivity_index", "clip(0.08 + 0.06·孔隙率 + 0.015·未熔, 0, 1)"),
        ("bond_strength_MPa", "62 − 2.5·孔隙率 − 0.8·未熔 + 0.03·(Vp−310)"),
        ("hardness_HV", "820 − 30·孔隙率 − 8·未熔"),
        ("wear_rate_mg_m", "0.3 + 0.04·孔隙率 + 0.02·未熔"),
        ("corrosion_current_uA_cm2", "8 + 25·连通度"),
        ("cavitation_mass_loss_mg", "15 + 40·连通度 + 8·裂纹密度"),
        ("coupled_damage_rate", "0.3 + 0.025·空蚀失重 + 0.01·腐蚀电流"),
        ("deposition_efficiency_pct", "min(95, 50 + 0.06·(Tp−2100) − 1·未熔)"),
        ("与之无关的输入", "secondary_laval_length_mm、powder_injection_angle_deg、traverse_speed_mm_s 不进入任何公式："
                     "重要性排在末位才是对的"),
    ]
    rows = [{"输出列": k, "无噪声真值公式（下游用上游的真值，不含噪声）": v,
             "单次测量噪声 SD": NOISE.get(k, ""), "批次偏移 SD": BATCH.get(k, "")} for k, v in f]
    return pd.DataFrame(rows)


# ---------------- C: 32-row general workspace ----------------
def aps32(rng):
    n = 32
    I = np.round(np.linspace(300, 622, n) + rng.normal(0, 6, n))
    rng.shuffle(I)
    sd = np.round(rng.choice([50, 75, 100, 125, 150], n) + 0.0)
    ar = np.round(rng.uniform(35, 60, n), 1)
    h2 = np.round(rng.uniform(0, 12, n), 1)
    tp_true = 2650 + 0.9 * (I - 460) - 2.2 * (sd - 100) + 9.0 * h2 - 2.5 * (ar - 47) - 0.0008 * (I - 460) ** 2
    vp_true = 185 + 0.18 * (I - 460) - 0.35 * (sd - 100) + 1.6 * (ar - 47) + 0.8 * h2
    tp = tp_true + rng.normal(0, 40, n)
    vp = vp_true + rng.normal(0, 8, n)
    df = pd.DataFrame({'experiment_id': [f"SYN-APS-{i + 1:02d}" for i in range(n)],
                       'arc_current_A': I, 'spray_distance_mm': sd, 'Ar_flow_slpm': ar, 'H2_flow_slpm': h2,
                       'particle_temperature_C': tp.round(1), 'particle_velocity_m_s': vp.round(2)})
    tr = df[['experiment_id']].copy()
    tr['true_particle_temperature_C'] = tp_true
    tr['true_particle_velocity_m_s'] = vp_true
    return df, tr


# ---------------- D: dirty copy ----------------
def dirty(a, rng):
    d = a.iloc[:48].copy().reset_index(drop=True)
    d = d.astype({c: object for c in d.columns})
    log = []

    def put(i, col, val, why, v21, v3):
        old = d.at[i, col]
        d.at[i, col] = val
        log.append({"行号(Excel，含表头)": i + 2, "experiment_id": d.at[i, 'experiment_id'], "列": col,
                    "原值": old, "注入值": val, "错误类型": why,
                    "V2.1 实测反应（2026-11-16 用 V2.1 代码核对）": v21, "V3 应有反应": v3})

    put(3, 'particle_temperature_C', round(float(d.at[3, 'particle_temperature_C']) + 273.15, 1),
        "单位混用：°C 列填成了 K", "未识别（该列没有上下界，且仍低于射流温度）",
        "数据医生按离群值 / 单位换算特征提示「疑似填成了 K」")
    put(7, 'spray_distance_mm', round(float(d.at[7, 'spray_distance_mm']) / 1000, 3),
        "单位混用：mm 列填成了 m", "导入校验提示「低于配置下限 60」", "同左，并提示疑似单位错误（÷1000）")
    put(11, 'porosity_pct', -1.2, "物理上不可能：负孔隙率", "硬约束 DEF-01 隔离该行", "同左")
    put(15, 'anode1_current_A', 5200.0, "录入错位：多打一位数字（520 → 5200）",
        "导入校验提示超上限；硬约束 ELE-03 隔离该行", "同左，并提示疑似多打一位")
    put(19, 'H2_flow_slpm', 40.0, "H2/Ar 比远超工程上限",
        "导入校验提示超上限；软约束 GAS-03 标记", "同左")
    put(23, 'batch_id', None, "缺批次号", "未识别", "硬提示：该行不能参与按批次分组，需补填")
    put(27, 'bond_strength_MPa', "约 50", "数值列里混入文字", "未识别（文字被静默当作缺失）",
        "数据医生列出该格，建议改为 50")
    put(31, 'particle_velocity_m_s', round(float(d.at[31, 'jet_velocity_m_s']) * 1.5, 1),
        "粒子速度大于射流速度", "软约束 JET-06 标记（V2.1 中该约束为软约束）", "同左")
    put(35, 'nozzle_exit_mm', 5.0, "几何不可能：出口直径小于喉部",
        "导入校验提示低于下限；硬约束 GEO-01 隔离该行", "同左")
    dup = d.iloc[[40]].copy()
    d = pd.concat([d, dup], ignore_index=True)
    log.append({"行号(Excel，含表头)": len(d) + 1, "experiment_id": dup.iloc[0]['experiment_id'], "列": "（整行）",
                "原值": "", "注入值": "与第 42 行完全相同", "错误类型": "重复录入",
                "V2.1 实测反应（2026-11-16 用 V2.1 代码核对）": "导入校验提示「experiment_id 存在重复」",
                "V3 应有反应": "同左，并指出是哪两行"})
    return d, pd.DataFrame(log)


def main():
    global OUT
    OUT = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    a, a_true = spray_set(rng, 12, 4, 3, "SYN-")
    b, b_true = spray_set(rng, 3, 6, 2, "SYN3-")
    c, c_true = aps32(rng)
    d, d_log = dirty(a, rng)

    readme_a = pd.DataFrame({"项目": ["性质", "结构", "用途", "列名", "标准答案"],
                             "说明": ["合成数据：按「生成公式」表的已知公式加噪声生成，固定种子 20261116。不是任何实验或文献数据，不得用于论文结论。",
                                    "12 个批次 × 每批 4 个样品 × 每个样品 3 次重复测量 = 144 行。同一批次共用喷枪结构参数和一组批次偏移（模拟同一天喷涂的系统差）。",
                                    "喷涂模板（双阳极）全流程：导入 → 训练三级链 → 预测 → 解释 → 逆向设计 → 输出。检验分组交叉验证、重复测量、单调规律与重要性排序是否和已知公式一致。",
                                    "与 V2.1 的 data/template/真实数据录入模板.xlsx 相同，另含 sample_id、replicate_id。",
                                    "「标准答案」表给出每个样品不含噪声与批次偏移的真值，可直接算出模型预测相对真值的误差。"]})
    with pd.ExcelWriter(OUT / "A_双阳极_标准答案_12批次_合成.xlsx") as w:
        readme_a.to_excel(w, "使用说明", index=False)
        a.to_excel(w, "Experiments", index=False)
        formula_sheet().to_excel(w, "生成公式", index=False)
        a_true.to_excel(w, "标准答案", index=False)
    readme_b = pd.DataFrame({"项目": ["性质", "结构", "用途"],
                             "说明": ["合成数据，公式与 A 完全相同，只是批次很少。",
                                    "3 个批次 × 每批 6 个样品 × 2 次重复 = 36 行。",
                                    "检验 ML-CORE-01 修复后的少批次行为与小样本提示：平台应提示批次太少、结论只能作参考；V3 中应落在最低档并禁止放行。"]})
    with pd.ExcelWriter(OUT / "B_双阳极_少批次_3批次_合成.xlsx") as w:
        readme_b.to_excel(w, "使用说明", index=False)
        b.to_excel(w, "Experiments", index=False)
        b_true.to_excel(w, "标准答案", index=False)
    c.to_csv(OUT / "C_通用_32行_APS结构_合成.csv", index=False, encoding="utf-8-sig")
    c_true.to_csv(OUT / "C_通用_32行_标准答案.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT / "D_脏数据_体检用_合成.xlsx") as w:
        d.to_excel(w, "Experiments", index=False)
        d_log.to_excel(w, "注入错误清单", index=False)
    print("written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
