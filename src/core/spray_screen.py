"""Explainable, fail-closed screening of APS/PTWA assumptions, not machine permissions."""
from __future__ import annotations
from .spray_catalog import ELEMENTS,provenance

def configured_limits():
    """Use the local engineering settings for both screens. No fallback to a machine rating."""
    import math
    from pathlib import Path
    import yaml
    try:
        root = Path(__file__).resolve().parents[2]
        document = yaml.safe_load((root / "config" / "physics_constraints.yaml").read_text(encoding="utf-8-sig"))
        c = document["constants"]
        values = (float(c["I_SUPPLY_MAX_A"]), float(c["H2_AR_RATIO_MAX"]))
        if all(math.isfinite(v) and v > 0 for v in values):
            return values
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return None
    return None


def screen(sim, inputs):
    g=sim["torch"]
    p=sim["plasma"]
    mat=sim["powder"]["key"]
    imp=sim["impacts"]
    wi=sim["is_wire"]
    rows=[]
    def add(level,key,why,action):
        rows.append(dict(级别=level,检查项=key,依据=why,复核方法=action))
    kW=inputs["输入电功率_kW"]
    lo,hi=g.get("power_min"),g.get("power_max")
    if (lo and kW<lo) or (hi and kW>hi):
        add("拦截","设备功率",f"本次 {kW:.2f} kW，参考{str(lo)+'–' if lo else '上限或表列 '}{hi} kW。","对照具体版本、电源及喷嘴组合的设备手册。")
    if wi and g["key"]=="FSI_PTWA" and inputs["丝径_mm"]>1.6:
        add("拦截","单丝直径","超过 FSI 引用页的 1.6 mm。","复核实际送丝机构和枪头规格。")
    if inputs["电功率依据"]=="经验估算":
        add("复核","未录入电压","功率来自经验电压，无法核实设备负荷。","用同步电压、电流记录核算平均电功率。")
    if g.get("proxy"):
        add("复核","等效枪型",f"以 {g['proxy']} 作参考。{g['reference_note']}。","复核喷口、热效率、气路和实际输运。")
    if g["key"]=="DAPJet":
        if not p["dual_arc"]:
            add("复核","双弧未分开","当前为单一等效输入。","录入两路电流与电压，核对总电功率。")
        if p.get("stage_balance"):
            add("复核","双级换热","串联温焓与散热按参考压估算，未求解电弧电磁相互作用、激波和压力场。","核实两路效率未重复计入通道壁损、壁温和换热系数。")
        else:
            add("复核","双阳极近似","只描述合并出口，未解喉道、间距、压力与两弧相互作用。","与对应喷嘴的实测功率、流量、粒子温速对照。")
    if not hi:
        add("复核","设备范围未知","缺少该构型的已核验额定功率。","按本机铭牌和说明书复核。")
    limits = configured_limits()
    if limits is None:
        add("拦截","约束配置","无法核对本地电源或混气配置。","检查 physics_constraints.yaml 并按本机规程核实。")
    if limits and g["key"] == "DAPJet" :
        current = p["current_A"]
        if current > limits[0]:
            add("拦截","双弧总电流",f"合计 {current:g} A 超过本地配置 {limits[0]:g} A。","核对电源铭牌、接线与配置，模型输出仅作诊断。")
    if limits and inputs["H2_L_min"] > limits[1] * inputs["Ar_L_min"]:
        add("复核","混气比例","超出本地 GAS-03 经验筛选区间。","依据设备手册与气路校验证书核对，经验规则不代表通用安全限值。")
    if wi:
        if (sim.get("wire_info") or {}).get("below_breakup_estimate"):
            add("拦截","雾化判据","气动韦伯数低于经验临界值，当前粒径谱仅作假设。","核对丝头形貌与粒径实测。该阈值不等同于设备工作极限。")
        if sim["wire_info"]["tip_energy_shortfall"]:
            add("拦截","丝端能量","可用功率不足以达到设定的全液态初态。","核对吸收功率和送丝质量流率。")
        if sim["wire_info"]["conditional"]:
            add("复核","丝端热量未测","暂按熔化并过热 85 °C 的焓需求分配，其余功率分给气体。","测量丝端吸收功率，确认初始过热度。")
        add("复核","丝端初态","模型假设液滴离开丝端时已完全熔化。","核对导电性、送进稳定性、实测雾化谱与未熔丝头。")
    if p["Pi_E_pct"]>=100:
        add("拦截","能量不足","估计完全熔化需热量不低于全部有效热功率。","检查进料单位、功率口径和相变数据。")
    if not 180<=p["exit_velocity_m_s"]<=2350 or sim["invariants"]["out_of_range_flags"]:
        add("复核","关联式范围","出口速度或颗粒参数超出原关联式参考范围。","检查物性插值范围与压力假设。")
    if not sim["invariants"]["all_passed"]:
        add("拦截","内部自检","、".join(t["code"]+" "+t["desc"] for t in sim["invariants"]["checks"] if not t["passed"]),"先核对边界条件和模型适用性。")
    if not sim["virtual_dpv"]["valid"]:
        add("复核","无可用光学信号","估计捕获量接近零，隐藏虚拟温速。","复核视场、触发门限和测量截面。")
    near = sim["coating_tendency"].get("uncertain_channels")
    if near:
        add("拦截","临界撞击","、".join(near)+" 距液相阈值 ≤ 1 个百分点或热损失阈值 ≤ 0.2 个百分点。","筛查保护带并非置信区间。加密网格并核对截面。")
    if not sim["coating_tendency"]["recommended_distance_window_mm"]:
        add("拦截","没有连续候选靶距","没有区间同时满足筛查条件。","核对粒度、入射速度和热损失。不自动放宽阈值。")
    missed=[k for k,t in sim["trajectories"].items() if not t["hits_substrate"]]
    if missed:
        add("拦截","偏转过喷","、".join(missed)+" 未命中基体。","不要把这些轨迹的假设接触量当作沉积层片。")
    if imp["d10"]["degradation_risk_pct"]>=6:
        add("复核","细端热损失",f"d10 损失指标 {imp['d10']['degradation_risk_pct']:.1f}% ≥ 6%。","检查粒度细尾、分解或氧化物证据。")
    if imp["d90"]["melt_fraction_pct"]<65:
        add("复核","粗端液相低",f"d90 体积液相仅 {imp['d90']['melt_fraction_pct']:.1f}%。","对照分级粒度、飞行颗粒截面及单颗粒铺展形貌。")
    if sim["powder"]["category"]=="金属陶瓷":
        add("复核","复合材料","以黏结相熔化为代理，无法分辨硬质相溶解及脱碳。","不可将 100% 解释成整颗碳化物液化。")
    if mat=="HAp":
        add("复核","分解与相组成","单熔点模型未解析羟基磷灰石失羟和分解路径。","结合相分析核查分解产物。")
    if mat in ELEMENTS or mat in ("Y2O3","YAG","AISI1010","CUSTOM"):
        add("复核","材料参数","采用常物性，未对实际粒度、熔体黏度、表面张力、辐射、相变路径与铺展参数联合标定。","核对原料批次、气氛和高温物性，先做独立实测对照。")
    add("说明","用途","筛查条件含经验阈值，不能确认设备安全、涂层性能或实验可行性。","核对本机操作规程、仪表标定和已批准的工艺边界。")
    rows.sort(key=lambda a:("拦截","复核","说明").index(a["级别"]))
    return rows

def reference_rows(sim):
    p=sim["powder"]
    g=sim["torch"]
    return [{"资料":k,"链接":v} for k,v in provenance(p["key"],g,sim["is_wire"])]+[
        {"资料":"单颗粒换热关联式","链接":"https://arxiv.org/pdf/1002.2370#page=7"}]


def verify_wall_points(powder, sim_args, inputs, distances, nodes=(241,1921,3841)):
    """Evaluate discrete wall positions. Never interpolate a process window from these points."""
    from .spray_evolution import simulate_particle_evolution
    from math import isfinite
    rows=[]
    for distance in sorted(set(map(float,distances))):
        if not isfinite(distance) or distance<=0:
            raise ValueError("核查距离必须为正。")
        row={"靶距_mm":distance}
        flags=set()
        original=None
        delta=0.
        for n in nodes:
            r=simulate_particle_evolution(powder,**{**sim_args,"spray_distance_mm":distance,"axial_nodes":n})
            ct=r["coating_tendency"]
            flags.update(a["检查项"] for a in screen(r,{**inputs,"距离_mm":distance}) if a["级别"]=="拦截")
            if not ct["wall_point_pass"]:
                flags.add("靶面条件不满足")
            j=r["idx_impact"]
            melt=[100*float(r["trajectories"][k]["melt_fraction"][j]) for k in ("d10","d50","d90")]
            codes=[(a["regime_code"],a["internal_state_code"],a["deposition_possible"],a["is_bonded"]) for a in r["impacts"].values()]
            if original is None:
                original=melt,codes
            delta=max(delta,max(abs(a-b) for a,b in zip(melt,original[0])))
            if original[1]!=codes:
                flags.add("网格改变分类")
            if delta>1.:
                flags.add("液相差超过 1 个百分点")
            row[f"d50液相_{n}_pct"]=round(melt[1],3)
            row[f"加权液相_{n}_pct"]=round((melt[0]+2*melt[1]+melt[2])/4,3)
            row[f"配置_{n}"]=r["metadata"]["config_hash"]
        row.update(最大差_百分点=round(delta,4),结论="、".join(sorted(flags)) if flags else "仅该点通过数值初筛，待实测")
        rows.append(row)
    return rows
