"""Reference records for screening. A process example is not a calibration dataset."""
from __future__ import annotations
from dataclasses import replace

OER = "https://www.oerlikon.com/ecoma/files/BRO-0006_Atmospheric_Plasma_Solutions_EN.pdf?download=true#page=13"
GTV = "https://www.gtv-mbh.de/_Resources/Persistent/b/3/1/4/b314c22ad03f8b8328cb4455a7d27082f8985e5e/GTV_Multi-Anodes-Plasma.pdf#page=2"
AX = "https://www.mettech.com/assets/pdf/brochure_axail_III.pdf#page=2"
HE = "https://www.progressivesurface.com/thermal-spraying/100he-high-enthalpy-plasma-torch/"
FSI = "https://flame-spray.com/ptwa-applications/"
RSW = "https://assets.plottcdn.co.uk/autocraft/wp-content/uploads/2021/03/22145859/AutocraftDS_Brochure_v4_2019_web.pdf#page=5"
GIKEN = "https://plasma.co.jp/en/service/powders/"
VPS = "https://www.hoganas.com/en/powder-technologies/surface-coating/products/vps-lpps/pure-metals/"
# Series, reference profile for dimensional/empirical defaults, published lower/upper kW, injection,
# document, scope. The limits belong only to the cited edition, not all guns of the same family.
RAD = ("external", "internal")
WIRE = ("wire_arc",)
GUNS = {
 "3MB": ("3MB 紧凑型", "F4_MB", None, 40, RAD, OER, "3MB 系列，厂商功率上限"),
 "F4MB_XL": ("F4MB-XL 单阴极", "F4_MB", None, 55, RAD, OER, "XL 版本，厂商功率上限"),
 "SinplexPro": ("SinplexPro 单阴极级联", "TriplexPro", None, 60, RAD, OER, "限所引手册版本，不能套用 90 型"),
 "AxialIII": ("Axial III 三弧轴向", "TriplexPro", 50, 150, ("axial",), AX, "手册电功率范围，三弧合流。这里只处理干粉"),
 "DELTA": ("GTV DELTA 多阳极", "TriplexPro", None, 75, RAD, GTV, "表列功率，多点径向送粉简化为一束"),
 "SIX_XT": ("GTV SIX-XT 多阳极", "TriplexPro", None, 100, RAD, GTV, "表列功率，多点径向送粉简化为一束"),
 "PENTA": ("GTV PENTA 多阳极", "TriplexPro", None, 150, RAD, GTV, "表列功率，多点径向送粉简化为一束"),
 "100HE": ("100HE 高焓喷枪", "9MB", None, None, RAD, HE, "文献列出三元气体，未录入功率上限。勿由型号推断"),
 "FSI_PTWA": ("FSI PTWA 单丝", "PTWA_Gun", None, None, WIRE, FSI, "导电单丝，所引说明适用直径不超过 1.6 mm"),
 "RSW": ("RSW 旋转单丝内孔", "PTWA_Gun", None, None, WIRE, RSW, "旋转单丝内孔工艺。仅局部射流，未模拟曲率、旋转与搭接"),
}
# Since only gross arc power and a 1-D jet are resolved, distinguish profiles from measured guns.
def extend_guns(presets):
    for key,(label,base,lo,hi,feeds,url,note) in GUNS.items():
        arch = {"SinplexPro":"cascaded_1cathode", "AxialIII":"axial_three_arc",
                "100HE":"high_enthalpy"}.get(key, "multi_anode" if url==GTV else presets[base]["arch"])
        presets[key] = dict(presets[base], label=label+" · 等效", arch=arch, proxy=base, source=url,
                            power_min=lo, power_max=hi, modes=feeds, reference_note=note)
    for k,t in presets.items():
        t.setdefault("modes", WIRE if k=="PTWA_Gun" else ("internal","external","axial"))
        if k=="PTWA_Gun":
            t.update(source=FSI, reference_note="通用转移弧，须复核丝材导电性、送丝机构与设备规格")
        if k=="DAPJet":
            t.update(reference_note="课题图 1-9、1-10。双弧功率合并到等效出口，未求解两级喉道、弧间作用和压比")

# Element data, solid cp and k, liquid density and expansion from PeriodicTable.com, elemental
# phase change data cross-checked with WebElements thermochemistry, using the former if different.
# Z, name, rho, Tm, Tb, cp, k, M [g/mol], Hfus/Hvap [kJ/mol], rhoL, alpha, wire candidate,
# dynamic viscosity and surface tension are estimated model inputs, NOT tabulated measurements.
ELEMENTS = {
 "Al":(13,"铝",2700,660.32,2519,904,235,26.98154,10.7,293,2375,23.1,True,.0013,.87),
 "Cu":(29,"铜",8960,1084.62,2562,384.4,400,63.546,13.1,300,8020,16.5,True,.004,1.30),
 "Ni":(28,"镍",8908,1455,2913,445,91,58.6934,17.2,378,7810,13.4,True,.0048,1.78),
 "Fe":(26,"铁",7874,1538,2861,449,79,55.845,13.8,347,6980,11.8,True,.006,1.85),
 "Ti":(22,"钛",4507,1668,3287,520,22,47.867,18.7,425,4110,8.6,True,.0045,1.5),
 "W":(74,"钨",19250,3422,5555,132,170,183.84,35,800,17600,4.5,True,.007,2.4),
 "Ta":(73,"钽",16650,3017,5458,140,57,180.94788,36,736,15000,6.3,True,.006,2.0),
 "Nb":(41,"铌",8570,2477,4744,265,54,92.90637,26.8,690,None,7.3,True,.006,1.9),
 "Co":(27,"钴",8900,1495,2927,421,100,58.93319,16.2,375,7750,13.0,False,.005,1.9),
 "Ag":(47,"银",10490,961.78,2162,235,430,107.8682,11.3,255,9320,18.9,True,.004,.92),
 "Cr":(24,"铬",7190,1907,2671,448,94,51.9961,20.5,339,6300,4.9,False,.005,1.7),
 "Zr":(40,"锆",6511,1855,4409,278,23,91.224,21,580,5800,5.7,True,.005,1.5),
}
SOURCES = {
 "Y2O3":[("氧化钇喷涂研究","https://www.sciencedirect.com/science/article/pii/S0272884221037147"),
         ("高温量热与两次相变","https://ceramics.onlinelibrary.wiley.com/doi/10.1111/j.1551-2916.2005.00506.x"),
         ("京瓷 YO100A 致密体","https://www.kyocera-fineceramics.de/fileadmin/user_upload/Download/werkstoffdatenblaetter/Yttriumoxid/Kyocera_Fineceramics_Europe_YO100A.pdf")],
 "YAG":[("YAG 粉末 APS","https://link.springer.com/article/10.1007/s11666-020-01029-2"),
        ("熔化焓估算","https://www.sciencedirect.com/science/article/abs/pii/S002230939800814X"),
        ("Crystran 晶体数据","https://www.crystran.com/optical-materials/yttrium-aluminium-garnet-yag/")],
 "AISI1010":[("1010 单丝缸孔研究","https://www.sciencedirect.com/science/article/abs/pii/S0043164817303411"),
             ("1010 材料手册","https://www.makeitfrom.com/material-properties/SAE-AISI-1010-S10C-G10100-Carbon-Steel")],
 "8YSZ":[("YSZ 颗粒温速测量","https://spraysensors.tecnar.com/wp-content/uploads/2024/04/JACS_844_2001_685-692.pdf#page=2")],
 "Fe08C_PTWA":[("相近钢号的成分对照，不能混用","https://www.tjgoldenbridge.com/products/product/uview/306")],
 "WC12Co":[("纯 Co 参考物性","https://periodictable.com/Elements/027/data.html"),("WC-Co 相变研究","https://www.sciencedirect.com/science/article/pii/S0254058413005233")],
}
# Effective coating-scaled Young's modulus [GPa], splash threshold Kc, and high-T solid k [W/(m·K)] override
ELEMENT_MECH = {
 "Al": (62.0, 640.0, None),
 "Cu": (105.0, 680.0, None),
 "Ni": (165.0, 760.0, 72.0),
 "Fe": (170.0, 760.0, None),
 "Ti": (95.0, 720.0, None),
 "W":  (280.0, 800.0, None),
 "Ta": (155.0, 760.0, None),
 "Nb": (92.0, 740.0, None),
 "Co": (170.0, 760.0, 68.0),
 "Ag": (72.0, 650.0, None),
 "Cr": (195.0, 770.0, 65.0),
 "Zr": (78.0, 710.0, None),
}
def extend_materials(lib,aliases):
    for key,(z,zh,rho,tm,tb,cp,k,m,hf,hv,rl,alpha,wire,mu,sigma) in ELEMENTS.items():
        note = "纯元素固态常物性近似。高温比热、氧化与液滴润湿性需实测。"
        if key in ("Ta","Nb","Ti","W","Zr","Cr","Al"):
            note += "需另核对气氛及氧化敏感性，不可将低压工艺直接移至大气。"
        e_gpa, kc_val, k_ht = ELEMENT_MECH.get(key, (160.0, 750.0, None))
        k_eff = k_ht if k_ht is not None else k
        if k_ht is not None:
            note += f"导热系数取高温固相有效值 {k_ht:.0f} W/(m·K)（室温 {k} W/(m·K)）。"
        lib[key] = replace(lib["Mo"], key=key, name_zh=f"{key} · 纯{zh}", formula=key,
                density_kg_m3=rho, melting_temp_C=tm, degradation_temp_C=tb, specific_heat_J_kgK=cp,
                thermal_cond_W_mK=k_eff, molar_mass_kg_mol=m/1000, latent_heat_J_kg=hf*1e6/m,
                vapor_latent_J_kg=hv*1e6/m, liquid_density_ratio=rl/rho if rl else .9,
                cte_1e6_K=alpha, wire_capable=wire, melt_viscosity_Pas=mu, surface_tension_N_m=sigma,
                youngs_modulus_GPa=e_gpa, splash_Kc=kc_val,
                note_zh=note)
        # Exact keys only. Do not match Cu-Ni or Ni-20Cr by a short elemental prefix.
        SOURCES[key]=[("元素物性与焓",f"https://periodictable.com/Elements/{z:03d}/data.html")]
        if key in ("Al","Cu","Ti","Ag"):
            SOURCES[key].append(("热喷涂粉末目录",GIKEN))
        if key in ("Ta","Nb","W","Ti"):
            SOURCES[key].append(("VPS/LPPS 参考，非 APS 标定",VPS))
    SOURCES["Ni"].append(("纯镍 APS 实验","https://link.springer.com/article/10.1007/s11666-008-9198-9"))
    SOURCES["Fe"].append(("铁颗粒 APS 氧化","https://www.ispc-conference.org/ispcdocs/ispc14/content/14/14-2025.pdf"))
    lib["Y2O3"]=replace(lib["Al2O3"],key="Y2O3",name_zh="Y₂O₃ · 氧化钇",formula="Y₂O₃",
        density_kg_m3=4900,melting_temp_C=2382,degradation_temp_C=4300.0,specific_heat_J_kgK=450,thermal_cond_W_mK=14,
        molar_mass_kg_mol=.22581,latent_heat_J_kg=(47.7+35.6)*1000/.22581,vapor_latent_J_kg=5.8e6,
        youngs_modulus_GPa=95.0,
        note_zh="量热研究的固态转变与熔化焓合并到单一相变点，不能分辨两次转变。沸点约 4300 °C；密度、比热及热导取致密体参照。")
    lib["YAG"]=replace(lib["Al2O3"],key="YAG",name_zh="YAG · 钇铝石榴石",formula="Y₃Al₅O₁₂",
        density_kg_m3=4560,melting_temp_C=2240-273.15,degradation_temp_C=3600.0,specific_heat_J_kgK=590,thermal_cond_W_mK=12.9,
        molar_mass_kg_mol=.59362,latent_heat_J_kg=516000/.59362,vapor_latent_J_kg=5.2e6,
        youngs_modulus_GPa=105.0,
        note_zh="采用 2240 K 和文献估算熔化焓 516 kJ/mol（热分解/气化上限约 3600 °C），晶体手册另列 1940 °C。未描述非晶化或亚稳相。")
    lib["AISI1010"]=replace(lib["Fe08C_PTWA"],key="AISI1010",name_zh="AISI 1010 · 低碳钢丝",formula="SAE 1010",
        density_kg_m3=7900,melting_temp_C=1470,specific_heat_J_kgK=470,thermal_cond_W_mK=47,
        latent_heat_J_kg=250000,cte_1e6_K=12,wire_capable=True,
        note_zh="固液区间 1430–1470 °C，以液相线近似。需核对丝材实际成分和氧化，非纯铁。")
    aliases.update({"氧化钇":"Y2O3","y2o3":"Y2O3","yag":"YAG","y3al5o12":"YAG","钇铝石榴石":"YAG",
                    "aisi1010":"AISI1010","sae1010":"AISI1010"})

def provenance(mat,gun,wire):
    refs=list(SOURCES.get(mat,[]))
    if wire:
        refs.append(("PTWA 导电单丝范围",FSI))
    if gun.get("source"):
        refs.append(("设备或工艺说明",gun["source"]))
    return list(dict.fromkeys(refs))
