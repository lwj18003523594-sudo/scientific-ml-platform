# -*- coding: utf-8 -*-
"""预测（UI 规范 5.4）与逆向设计 / 优化推荐（SPEC 第 10.3 节）。"""
from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

from .. import components as C
from . import common as K

DOMAIN_STATE = {"域内": ("ok", "域内：在训练数据覆盖范围内"), "边缘": ("warn", "边缘：处于数据边缘，谨慎使用"),
                "外推": ("stop", "域外：这是外推，仅供参考")}


def _packages():
    try:
        return K.ledger().q("SELECT id, run_id, target, path, state, created_at FROM packages ORDER BY created_at DESC LIMIT 100")
    except Exception:  # noqa: BLE001
        return []


@st.cache_resource(show_spinner=False, max_entries=128)
def _model_cached(path: str, ws: str, sig):
    # V3.0 上限是 16：一次分析有 17 个目标时，逆向设计页每次刷新都把全部模型挤出缓存、重新验签加载（约 2 秒）
    from src.core.predict import LoadedModel
    return LoadedModel(path, ws)


def _model(path: str, ws: str):
    """模型包按文件签名与账本放行签名缓存：包重导出或研究者签字放行后自动换新。"""
    from pathlib import Path
    led_sig = K.file_sig(Path(ws) / "ledger" / "ledger.sqlite") if ws else None
    return _model_cached(path, ws, (K.file_sig(path), led_sig))


def render(expert: bool = False):
    cur_view = st.session_state.get("pred_view", "predict")
    view_labels = {
        "predict": "数据模型预测",
        "evolution": "喷涂物理演化",
        "optimize": "逆向参数寻优",
    }
    opts = ["predict", "evolution"] + ([] if expert else ["optimize"])
    if cur_view not in opts:
        cur_view = "predict"
        st.session_state["pred_view"] = cur_view
    if st.session_state.get("_pred_view_sync") or st.session_state.get("pred_mode_seg") not in opts:
        st.session_state["pred_mode_seg"] = cur_view
        st.session_state.pop("_pred_view_sync", None)
    with st.container(horizontal=True, horizontal_alignment="center"):
        picked_view = st.segmented_control(
            "功能视图", opts, format_func=view_labels.get,
            key="pred_mode_seg", label_visibility="collapsed", required=True,
        ) or cur_view
    if picked_view != cur_view:
        K.ml_set(pred_view=picked_view)
        st.rerun()

    if picked_view == "evolution":
        from . import evolution
        evolution.render(expert=expert)
        return
    if picked_view == "optimize":
        render_optimize(expert=False)
        return
    pk = _packages()
    C.page_header(
        "预测",
        "拖动工艺参数滑块实时查看数据模型预测值与 90% 预测区间；也可切换至上方「喷涂物理演化」查看加热、熔化、飞行与铺展全过程。",
    )
    if not pk:
        if C.empty_state("还没有可用的数据模型。可先上传数据完成一次训练，或直接点击上方「喷涂物理演化」推演多种粉末的受热熔化与铺展过程。", "开始分析", "pred_empty_go"):
            K.ml_set(flow={"step": 0})
            K.go("start")
        return
    runs = list(dict.fromkeys(p["run_id"] for p in pk))
    rid = runs[0]
    if expert and len(runs) > 1:
        rid = st.selectbox("模型来自哪次分析", runs, format_func=K.run_label,
                           placeholder="请选择一次历史分析", key="pred_run") or runs[0]
    mine = [p for p in pk if p["run_id"] == rid]
    labels = [p["target"] for p in mine]
    tgt = st.segmented_control("预测哪一项", labels, default=labels[0],
                               format_func=K.col_label, key="pred_tgt", required=True)
    if tgt not in labels:   # 专家模式换了一次分析，上次选的目标不在新列表里（V3.0 这里会 StopIteration）
        tgt = labels[0]
    p = next(x for x in mine if x["target"] == tgt)
    path = _pkg_path(p)
    if path is None:
        C.notice("这个模型包的文件找不到了。", "账本里有登记，但磁盘上的文件已被移动或删除。",
                 "到「结果」重新导出结果包，或选择另一次分析。", "warn")
        return
    _panel(path, tgt, rid)


def _pkg_path(rec) -> str | None:
    """账本里的模型包路径；平台文件夹搬过家时自动改到当前工作区（V3.1）。"""
    from src.core.packages import resolve_path
    p = resolve_path(str(rec["path"]), str(K.workspace().root))
    return str(p) if p.exists() else None


@st.fragment
def _panel(path: str, tgt: str, rid: str):
    """滑块 + 预测值：拖动滑块只重跑这一块（V3.1；V3.0 每拖一下整页都要重跑一遍）。"""
    try:
        lm = _model(path, str(K.workspace().root))
    except Exception as e:  # noqa: BLE001 —— 签名不符、库版本不符等（内核给出带错误码的原因）
        C.notice("这个模型包没有加载。", str(e)[:300], "到「结果」重新导出结果包后再试。", "stop")
        return
    grade=str(lm.manifest.get("grade") or "未评级")
    if grade.startswith("D"):
        st.warning("D 级模型尚未通过验证。请先检查结果报告，暂停预测与实验推荐。")
        return
    st.caption("模型等级 "+grade+" · "+("演示数据，请勿用于实验。" if lm.manifest.get("is_demo") else
              ("只作趋势探索。" if grade.startswith("C") else "独立实测后再用于定量分析。")))
    rng = lm.training_ranges()
    row = {}
    tag = hashlib.sha1(f"{rid}|{tgt}".encode()).hexdigest()[:8]     # 换一次分析，滑块范围不同，键也要不同
    left, right = st.columns([3, 2], gap="large")
    with left:
        with C.sheet("pred_ctrl"):
            ch_l, ch_r = st.columns([2.6, 1.4], vertical_alignment="center")
            with ch_l:
                C.heading("工艺与结构输入参数")
            with ch_r:
                if C.secondary("重置到范围中点", f"pred_reset_{tag}", icon=":material/restart_alt:", width="stretch"):
                    for rc, (rlo, rhi) in rng.items():
                        _, _, _, rdef = _slider_spec(float(rlo), float(rhi))
                        rk = f"sl_{tag}_{rc}"
                        st.session_state[rk] = rdef
                        st.session_state[f"{rk}__sl"] = rdef
                        st.session_state[f"{rk}__num"] = rdef
                    st.rerun()
            for c, (lo, hi) in rng.items():
                lo, hi = float(lo), float(hi)
                vmin, vmax, step, default = _slider_spec(lo, hi)
                v = C.param_slider_input(
                    K.col_label_with_unit(c),
                    _r(vmin, step),
                    _r(vmax, step),
                    default,
                    step,
                    key=f"sl_{tag}_{c}",
                    fmt=_fmt(step),
                )
                C.range_bar(vmin, vmax, lo, hi, v)
                row[c] = v
            for c in lm.manifest["feature_contract"]["categorical"]:
                levels = lm.manifest["feature_contract"]["categories"].get(c, [])
                if levels:
                    picked_lv = st.segmented_control(K.col_label(c), levels, default=levels[0],
                                                     format_func=K.cat_value_label, key=f"cat_{tag}_{c}", required=True)
                    row[c] = picked_lv if picked_lv in levels else levels[0]
                else:
                    row[c] = None
    with right:
        out = _predict_cached(lm, path, row)
        tab = out["table"].iloc[0]
        with C.sheet("pred"):
            if out.get("demo"):
                C.notice("演示模型。", "仅用于软件功能验证。", "不得用于科研结论。", "warn")
            if not tab["shown"]:
                C.notice("这组参数落在数据覆盖范围之外。", "模型在这里没有数据支撑，平台不显示数值。",
                         "把滑块收回到浅色条范围内，或先补测。", "stop")
            else:
                val = f"{tab['prediction']:.4g}" if isinstance(tab["prediction"], float) else str(tab["prediction"])
                cmp = ""
                if "lower" in tab and pd.notna(tab.get("lower")):
                    # 区间端点与预测值用相同的小数位，数字上下对齐（UI 规范第 7 节）
                    if "e" in val.lower():
                        cmp = f"90% 区间 {tab['lower']:.4g} – {tab['upper']:.4g}"
                    else:
                        d = len(val.split(".")[1]) if "." in val else 0
                        cmp = f"90% 区间 {tab['lower']:.{d}f} – {tab['upper']:.{d}f}"
                if "probability" in tab:
                    cmp = f"{tab['probability_label']} {tab['probability']:.2f}"
                unit = K.normalize_unit_str(lm.manifest.get("unit")) or K.col_unit(tgt) or ""
                C.metric(val, unit, f"预测的「{K.col_label(tgt)}」", cmp)
            state, label = DOMAIN_STATE.get(str(tab["domain"]), ("warn", str(tab["domain"])))
            C.domain_dot(state, label)
            note = str(tab.get("note") or "").strip()
            if note and note not in label:
                C.caption(note)
    with st.expander("批量表格预测（上传 CSV / Excel，输出预测值、区间与适用域核验）", expanded=False):
        b_up = st.file_uploader("上传待预测工况表", type=["csv", "xlsx", "xls"], key=f"batch_pred_up_{tag}")
        if b_up is not None:
            try:
                bdf = pd.read_excel(b_up) if b_up.name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(b_up)
                bres = lm.predict(bdf)
                tab0=bres["table"].reset_index(drop=True)
                if set(tab0.columns)&set(bdf.columns):
                    raise ValueError("输入中有与预测结果重名的列，请先移除或更名。")
                btab = pd.concat([bdf.reset_index(drop=True), tab0], axis=1)
                btab["模型等级"]=grade
                btab["演示数据"]=bool(lm.manifest.get("is_demo"))
                C.table(K.rename_df_for_display(btab.head(100)), key=f"batch_pred_tbl_{tag}")
                bbuf = io.BytesIO()
                btab.to_excel(bbuf, index=False)
                st.download_button(
                    f"下载批量预测结果（共 {len(btab)} 行）",
                    bbuf.getvalue(),
                    file_name=f"批量预测_{tgt}_{rid}.xlsx",
                    key=f"batch_pred_dl_{tag}", on_click="ignore",
                    icon=":material/download:",
                )
            except Exception as exc:  # noqa: BLE001
                C.notice("批量预测未能完成。", f"原因：{K.error_zh(exc)}（{str(exc)[:180]}）。",
                         f"请确认表格包含所需输入列：{', '.join(rng.keys())}。", "warn")


def _slider_spec(lo: float, hi: float):
    """滑块范围：已测范围两侧各留 25%；默认值取已测范围中点（与预热用同一套算法）。"""
    pad = (hi - lo) * 0.25 or max(abs(lo) * 0.1, 1.0)
    vmin, vmax = lo - pad, hi + pad
    step = _step(vmax - vmin)
    return vmin, vmax, step, _r((lo + hi) / 2, step)


def _predict_cached(lm, path: str, row: dict):
    """同一组参数的预测结果按模型包签名缓存：来回拖动滑块时，回到算过的位置立即出数（V3.1）。"""
    key = ("pred", path, K.file_sig(path), tuple(sorted((k, str(v)) for k, v in row.items())))
    return K.memo(key, lambda: lm.predict(pd.DataFrame([row])))


def prewarm(ws_root: str) -> None:
    """界面预热线程调用：加载最近一次分析的第一个模型包，并算好默认滑块位置的预测（预测页第一次打开立即出数）。"""
    pk = _packages()
    if not pk:
        return
    path = _pkg_path(pk[0])
    if not path:
        return
    lm = _model(path, ws_root)
    row = {c: _slider_spec(float(lo), float(hi))[3] for c, (lo, hi) in lm.training_ranges().items()}
    for c in lm.manifest["feature_contract"]["categorical"]:
        levels = lm.manifest["feature_contract"]["categories"].get(c, [])
        row[c] = levels[0] if levels else None
    _predict_cached(lm, path, row)


def _step(span: float) -> float:
    import math
    if span <= 0:
        return 0.01
    e = math.floor(math.log10(span)) - 2
    return float(10 ** e)


def _fmt(step: float) -> str:
    """滑块数字的小数位跟步长一致（步长 1 显示整数，0.1 显示一位小数）。"""
    import math
    return f"%.{max(0, -math.floor(math.log10(step) + 1e-9))}f"


def _r(x: float, step: float) -> float:
    return round(round(x / step) * step, 10)


# ---------------------------------------------------------------- 逆向设计
def render_optimize(expert: bool = True):
    C.page_header(
        "逆向设计",
        "说出每个结果想要多高或多低，平台只在数据覆盖范围内给出候选方案。",
        eyebrow="INVERSE DESIGN · IN-DOMAIN PARETO",
    )
    pk = _packages()
    runs = list(dict.fromkeys(p["run_id"] for p in pk))
    if not runs:
        C.empty_state("还没有模型包。先完成一次分析。")
        return
    rid = st.selectbox("选择一次分析", runs, format_func=K.run_label,
                       placeholder="请选择一次历史分析", key="opt_run") or runs[0]
    mine = [(p, _pkg_path(p)) for p in pk if p["run_id"] == rid]
    mine = [(p, path) for p, path in mine if path]
    if not mine:
        C.notice("这次分析的模型包文件找不到了。", "账本里有登记，但磁盘上的文件已被移动或删除。",
                 "到「结果」重新导出结果包，或选择另一次分析。", "warn")
        return
    models = {p["target"]: _model(path, str(K.workspace().root)) for p, path in mine}
    rejected=[k for k,m in models.items() if str(m.manifest.get("grade","")).startswith("D")]
    if rejected:
        st.warning("以下 D 级目标不参与逆向推荐　"+"、".join(rejected))
        models={k:v for k,v in models.items() if k not in rejected}
        if not models:
            return
    forb_opt: set[str] = set()
    for m_chk in models.values():
        dom_id = (m_chk.manifest or {}).get("domain")
        if dom_id:
            try:
                from src.core.domain_config import load_domain
                forb_opt.update(load_domain(str(dom_id)).forbidden_targets)
            except Exception:  # noqa: BLE001
                pass
    reg_models = {
        t: m for t, m in models.items()
        if m.manifest.get("task") == "regression" and t not in forb_opt
    }
    if not reg_models:
        C.notice("这次分析没有回归模型可用于连续寻优。", "逆向参数寻优仅支持连续数值目标的回归模型。", "请选择包含回归目标的历史分析。", "info")
        return
    with C.sheet("opt_cfg"):
        objs = {}
        reg_keys = list(reg_models)
        if len(reg_keys) >= 2:
            opt_cols = st.columns(2, gap="medium")
        else:
            opt_cols = [st.container()]
        for idx_t, t in enumerate(reg_keys):
            with opt_cols[idx_t % len(opt_cols)]:
                def_dir = "不关心"
                choice = st.segmented_control(f"「{K.col_label(t)}」", ["尽量高", "尽量低", "接近某个值", "不关心"],
                                              default=def_dir, key=f"obj_{t}", required=True) or def_dir
                if choice == "尽量高":
                    objs[t] = "max"
                elif choice == "尽量低":
                    objs[t] = "min"
                elif choice == "接近某个值":
                    # 用训练域中心点模型预测值作为目标初值，避免温度(2600°C)或强度(45MPa)误设 0
                    tr_y_mid = 0.0
                    try:
                        m_cur = reg_models[t]
                        mid_row = {c: (float(lo) + float(hi)) / 2.0 for c, (lo, hi) in m_cur.training_ranges().items()}
                        fc_cur = m_cur.manifest.get("feature_contract") or {}
                        for c in fc_cur.get("categorical") or []:
                            lvs = (fc_cur.get("categories") or {}).get(c) or []
                            mid_row[c] = lvs[0] if lvs else None
                        tr_y_mid = float(m_cur.predict(pd.DataFrame([mid_row]))["table"]["prediction"].iloc[0])
                    except Exception:  # noqa: BLE001
                        tr_y_mid = 0.0
                    objs[t] = ("target", st.number_input(f"「{K.col_label(t)}」的目标值", value=round(tr_y_mid, 2), key=f"tv_{t}"))
        if not objs:
            C.caption("至少为一个结果选择目标。")
            return
        # 若模型包含类别特征，提供固定取值选择器以免寻优时类别列全为 NaN 导致全部判为域外
        cat_fixed = {}
        cat_levels: dict[str, list] = {}
        for t in objs:
            fc = reg_models[t].manifest.get("feature_contract") or {}
            for c in fc.get("categorical") or []:
                lv = (fc.get("categories") or {}).get(c) or []
                if lv and c not in cat_levels:
                    cat_levels[c] = lv
        if cat_levels:
            for c, lv in cat_levels.items():
                picked_c = st.segmented_control(f"固定「{K.col_label(c)}」", lv, default=lv[0],
                                                format_func=K.cat_value_label, key=f"opt_cat_{rid}_{c}", required=True)
                cat_fixed[c] = picked_c if picked_c in lv else lv[0]
        preview=any(reg_models[t].manifest.get("is_demo") or
                    not str(reg_models[t].manifest.get("grade","")).startswith(("A","B")) for t in objs)
        if preview:
            st.warning("演示、未评级或 C 级模型。以下仅作流程预览，不得作为实验任务单。")
        fixed_geometry={"nozzle_throat_mm","nozzle_exit_mm","secondary_laval_length_mm","anode_spacing_mm","powder_injection_angle_deg"}
        bounds={}
        for t in objs:
            for c,(a,b) in reg_models[t].training_ranges().items():
                lower,upper=bounds.get(c,(float(a),float(b)))
                bounds[c]=(max(float(a),lower),min(float(b),upper))
                if bounds[c][0]>bounds[c][1]:
                    st.warning("目标间没有共同输入范围　"+c)
                    return
        if fixed_geometry.intersection(bounds):
            st.caption("以下结构量固定。初值取训练范围中点，请对照本机实际尺寸。")
            cols=st.columns(3)
            for i,c in enumerate(sorted(fixed_geometry.intersection(bounds))):
                low,high=bounds.pop(c)
                cat_fixed[c]=cols[i%3].number_input(K.col_label(c),min_value=low,max_value=high,value=(low+high)/2,
                                                     format="%.3f",key=f"opt_geo_{rid}_{c}_{low}_{high}")
    sig=(repr(objs),repr(cat_fixed),repr(bounds),tuple(str(K.file_sig(p)) for _,p in mine))
    state_key=f"opt_res_{rid}"
    if st.session_state.get(state_key+"_sig") != sig:
        st.session_state.pop(state_key,None)
    res = st.session_state.get(state_key)
    with C.action_bar("推荐只从适用域「域内」的候选中产生。"):
        go_ = C.primary("给出推荐方案", "opt_go", width="stretch")
    if go_:
        from src.core.optimize import optimize
        opt_existing = pd.DataFrame()
        run_meta = K.ledger().run(rid) or {}
        ds_for_opt = run_meta.get("dataset_id")
        if ds_for_opt and K.workspace().datasets.exists(ds_for_opt):
            try:
                opt_existing = K.workspace().datasets.load(ds_for_opt)
            except Exception:  # noqa: BLE001
                opt_existing = pd.DataFrame()
        with C.busy("正在搜索方案…"):
            res = optimize({t: reg_models[t] for t in objs}, objs, bounds, opt_existing, seed=20261119,
                           n_candidates=1500, fixed=cat_fixed or None)
        st.session_state[state_key] = res
        st.session_state[state_key+"_sig"]=sig
    if not res:
        return
    rec = res["recommend"]
    if rec.empty:
        C.notice("在数据覆盖范围内没有找到满足目标的方案。", "推荐只从适用域「域内」候选中产生。", "放宽目标或补测扩大覆盖范围。", "info")
        return
    C.section("模拟候选 · 仅供预览" if preview else "候选方案 · 需实测复核")
    C.table(K.rename_df_for_display(rec))
    buf = io.BytesIO()
    sheet = rec.copy()
    sheet.insert(0, "编号", [f"R{j + 1:02d}" for j in range(len(sheet))])
    sheet["运行编号"] = rid
    sheet.insert(0,"用途","仅演示或趋势预览，禁止作为实验任务单" if preview else "待独立实测复核")
    sheet["目标设置"]=repr(objs)
    sheet["模型等级"]=" / ".join(f"{k} {reg_models[k].manifest.get('grade','?')}" for k in objs)
    sheet["实测（回填）"] = None
    sheet.to_excel(buf, index=False)

    first_dom_id = next((m.manifest.get("domain") for m in reg_models.values() if m.manifest.get("domain")), None)
    supports_spray = True
    if first_dom_id:
        try:
            from src.core.domain_config import load_domain
            supports_spray = bool(load_domain(str(first_dom_id)).supports_spray_evolution)
        except Exception:  # noqa: BLE001
            supports_spray = True
    elif {"r_out_mm", "P0_MPa"} <= set(rec.columns):
        supports_spray = False

    if supports_spray:
        b_dl, b_evo = st.columns(2)
        with b_dl:
            st.download_button("导出模拟候选（Excel）" if preview else "导出实验任务单（Excel）", buf.getvalue(), file_name=f"候选_{rid}.xlsx", key="opt_dl", on_click="ignore",
                               icon=":material/download:", width="stretch")
        with b_evo:
            if C.secondary("带入首选方案至三维物理演化校核", "opt_to_evo", icon=":material/view_in_ar:", width="stretch"):
                from src.core.spray_evolution import match_powder
                r0=rec.iloc[0]
                data={k:v for k,v in r0.items() if k in bounds or k in cat_fixed}
                taken=set()
                values={}
                mapping={
                    "Ar_flow_slpm":("evo_Ar_p",20,85),"H2_flow_slpm":("evo_H2_p",0,20),
                    "N2_flow_slpm":("evo_N2",0,40),"He_flow_slpm":("evo_He",0,60),
                    "powder_feed_g_min":("evo_feedrate",5,90),"carrier_gas_slpm":("evo_carrier",1.5,10),
                    "spray_distance_mm":("evo_L_p",55,190),"substrate_temperature_C":("evo_Tsub",25,400)}
                dual={"anode1_current_A","anode2_current_A"}.issubset(data)
                if dual:
                    values.update(evo_torch="DAPJet",evo_dual=True,evo_U1=None,evo_U2=None)
                    from src.core.dual_stage import FIELDS
                    values["evo_stages"]=all(name in data for name in FIELDS.values())
                    for k,name in FIELDS.items():
                        values["evo_stage_"+k]=None
                        mapping[name]=("evo_stage_"+k,0,1 if k.startswith("eta") else float("inf"))
                    mapping.update(anode1_current_A=("evo_I1",0,1500),anode2_current_A=("evo_I2",0,1500),
                                   anode1_voltage_V=("evo_U1",0,500),anode2_voltage_V=("evo_U2",0,500),
                                   nozzle_exit_mm=("evo_nozzle_DAPJet",2,35))
                elif any(c in data for c in ("anode1_current_A","anode2_current_A")):
                    st.error("缺少另一路电流，不能作为双阳极方案带入。")
                    return
                else:
                    mapping["arc_current_A"]=("evo_I_p",220,800)
                    values["evo_dual"]=False
                if "powder_type" in data:
                    mp=match_powder(data["powder_type"])
                    if mp is None or mp.key=="AISI1010":
                        st.error("当前材料没有匹配的粉末条目，请先核对物性。")
                        return
                    values["evo_powder"]=mp.key
                    taken.add("powder_type")
                    for q,lo,hi in ((10,3,120),(50,5,150),(90,8,200)):
                        mapping[f"powder_d{q}_um"]=(f"evo_d{q}_{mp.key}",lo,hi)
                for field,(key,lo,hi) in mapping.items():
                    if field in data:
                        val=float(data[field])
                        if not lo<=val<=hi:
                            st.error("超出演化页面可表达范围，未带入　"+field)
                            return
                        values[key]=int(round(val)) if key in ("evo_I_p","evo_Tsub") else val
                        taken.add(field)
                skipped=sorted(set(data)-taken)
                msg=("演示或趋势预览，禁止作为实验任务单。" if preview else "仅作初筛。")
                msg+="已带入 "+"、".join(sorted(taken))+"。未指定的材料、设备和工况请逐项确认。"
                if skipped: msg+=" 未映射 "+"、".join(skipped)+"。"
                if dual:
                    msg+=" 请核对两路实际电压。"
                    if not values["evo_stages"]:msg+=" 分段条件不完整，按合并出口预览。"
                values.update(evo_feedstock_mode="powder",_evo_transfer=msg)
                st.session_state.update(values)
                K.ml_set(pred_view="evolution")
                st.session_state["_pred_view_sync"] = True
                K.go("predict")
    else:
        st.download_button("导出模拟候选（Excel）" if preview else "导出优化推荐任务单（Excel）", buf.getvalue(), file_name=f"候选_{rid}.xlsx", key="opt_dl", on_click="ignore",
                           icon=":material/download:", width="stretch")
    if len(res["explore"]):
        with st.expander("探索候选（适用域边缘）"):
            C.table(K.rename_df_for_display(res["explore"]))
