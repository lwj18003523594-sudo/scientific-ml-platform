# -*- coding: utf-8 -*-
"""开始：首页（UI 规范 5.1）与一键分析（5.2；SPEC 第 8.6 节六步）。"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.core.domain_config import load_domain
from src.worker.worker import submit

from .. import components as C
from ..copy import text
from . import common as K

ROLE_ZH = {"feature": "输入", "target": "要预测的结果", "batch": "独立批次", "sample": "样品编号",
           "replicate": "重复测量编号", "experiment": "行编号", "source": "文献来源", "origin": "数据来源类型",
           "sigma": "测量标准差", "covariate": "协变量（只用于诊断）", "order": "时间顺序", "id": "编号（不建模）",
           "ignore": "忽略"}
ZH_ROLE = {v: k for k, v in ROLE_ZH.items()}
NO_GROUP = "没有，按相同输入条件自动分组"


def _flow() -> dict:
    cur = st.session_state.get("ml.flow")
    if not isinstance(cur, dict):
        cur = st.session_state.get("flow")
    if not isinstance(cur, dict):
        cur = {"step": -1}
    st.session_state["flow"] = cur
    st.session_state["ml.flow"] = cur
    return cur


def _set(**kw):
    f = _flow()
    f.update(kw)
    st.session_state["flow"] = f
    st.session_state["ml.flow"] = f


# ---------------------------------------------------------------- 首页
def render(expert: bool = False):
    f = _flow()
    if f.get("job") and f.get("step", -1) >= 3:
        return _analysis(f, expert)
    step = f.get("step", -1)
    if step < 0:
        return _home()
    top_l, top_r = st.columns([4.5, 1.3], vertical_alignment="center")
    with top_l:
        C.stepper(text("steps"), min(step, 4))
    with top_r:
        if C.link("返回首页 / 重选数据", "wizard_reset_home", icon=":material/restart_alt:"):
            st.session_state["flow"] = {"step": -1}
            st.session_state["ml.flow"] = st.session_state["flow"]
            st.rerun()
    if step == 0:
        return _upload(f)
    if step == 1:
        return _checkup(f, expert)
    if step == 2:
        return _questions(f, expert)
    return _analysis(f, expert)


def _home():
    anim = C.first_time("home")          # 主视觉动画每次会话只播一次（V3.1）
    C.hero(animate=anim)
    c = st.columns([0.6, 2.2, 0.6])[1]
    with c:
        b1, b2 = st.columns(2, gap="medium")
        with b1:
            if C.secondary("先看颗粒喷涂三维演化与视频", "hero_evo", icon=":material/view_in_ar:", width="stretch"):
                st.session_state["pred_view"] = "evolution"
                st.session_state["_pred_view_sync"] = True
                K.go("predict")
        with b2:
            if C.primary("上传数据进行机器学习建模", "hero_start", icon=":material/model_training:", width="stretch"):
                _set(step=0)
                st.rerun()
        with st.container(horizontal=True, horizontal_alignment="center", gap="medium"):
            if C.link(text("hero_demo"), "hero_demo", icon=":material/science:"):
                demo = K.demo_file()
                if demo is None:
                    C.notice("找不到示例数据。", "data/acceptance 里的合成示例文件不在了。",
                             "用「上传数据进行机器学习建模」上传自己的表；或从备份恢复 data/acceptance 文件夹。", "warn")
                else:
                    _set(step=1, path=str(demo), sheet=None, demo=True)
                    st.rerun()
    C.features(animate=anim)
    C.section(text("recent"), center=True)
    rs = K.finished_runs(6)
    if not rs:
        C.empty_state(text("recent_empty"))
        return
    for r in rs:
        res, man = K.read_run(r["id"])
        g = K.first_result(res).get("grade") or {}
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        with c1:
            C.run_row(g, K.run_title(r["id"]), str(r["created_at"])[:16].replace("T", " "))
        with c2:
            if C.link("打开", f"open_{r['id']}", icon=":material/chevron_right:", width="stretch"):
                K.go("results", res_run=r["id"])


# ---------------------------------------------------------------- 1 上传
def _upload(f):
    C.page_header("上传数据", "支持 Excel 和 CSV。平台只读取，不改动原文件。", eyebrow="STEP 01 · DATA UPLOAD")
    # 「把 Excel 或 CSV 拖到这里」由上传区内部显示（components.css 上传区样式），标签只留给读屏软件
    up = st.file_uploader("把 Excel 或 CSV 拖到这里", type=["csv", "xlsx", "xls"], key="upload",
                          label_visibility="collapsed")
    with st.expander("其他方式：粘贴表格，或使用示例数据（合成）"):
        pasted = st.text_area("直接粘贴表格（含表头）", height=100, placeholder="从 Excel 复制整块数据后粘贴到这里…", key="paste")
        acc = st.selectbox("示例数据（合成，仅用于检验平台）", ["（不使用）"] + K.acceptance_files(),
                           placeholder="请选择示例数据", key="acc_pick") or "（不使用）"
    path = None
    if up is not None:
        path = K.store_uploaded_file(up)
    elif pasted.strip():
        path = K.store_upload("pasted.csv", pasted.replace("\t", ",").encode("utf-8"))
    elif acc != "（不使用）":
        path = K.ACC_DIR / acc
    if path is None:
        return
    try:
        imp = K.load_import(path)
    except Exception as e:  # noqa: BLE001
        C.notice("这个文件读不出来。", f"原因：{K.error_zh(e)}。", "请另存为 Excel（.xlsx）或 UTF-8 编码的 CSV 后重试。", "stop")
        return
    sheet = imp.chosen
    if len(imp.sheets) > 1:
        sheet = st.selectbox("工作簿里有多个数据表，选一个（平台不会自动合并）", list(imp.sheets),
                             index=list(imp.sheets).index(imp.chosen), placeholder="请选择工作表", key="sheet_pick") or imp.chosen
    df = imp.sheets[sheet]
    C.notice(f"已读入 {Pathname(path)}：{len(df)} 行 × {df.shape[1]} 列。",
             "下一步做数据体检。" if len(df) else "", "", "ok")
    C.table(df.head(1))
    with C.action_bar("下一步：数据体检，大约几秒。"):
        if C.primary("下一步", "to_check", width="stretch"):
            _set(step=1, path=str(path), sheet=sheet, demo=False, dataset_id=None, parent_dataset_id=None, domain=None, roles=None)
            st.rerun()


def Pathname(p) -> str:
    return K.clean_upload_filename(str(p))


def _load(f):
    """读表、推断角色（V3.1：按文件签名缓存，体检和提问两步每次点击不再重读 Excel）。"""
    _, sheet, df = K.load_sheet(f["path"], f.get("sheet"))
    domain_name = f.get("domain") or K.guess_domain([str(c) for c in df.columns])
    dom = load_domain(domain_name)
    roles = f.get("roles") or K.infer_roles_cached(f["path"], sheet, df, domain_name)
    return df, sheet, domain_name, dom, roles


# ---------------------------------------------------------------- 2 体检
def _checkup(f, expert):
    try:
        df, sheet, domain_name, dom, roles = _load(f)
    except Exception as e:  # noqa: BLE001
        C.notice("这个文件读不出来了。", f"原因：{K.error_zh(e)}（文件可能被移动、删除或正被其他程序占用）。",
                 "返回上一步重新选择文件。", "stop")
        if C.link("返回上一步", "back_upload"):
            _set(step=0)
            st.rerun()
        return
    C.page_header(
        "数据体检",
        f"{Pathname(f['path'])} · {len(df)} 行 × {df.shape[1]} 列" + (" · 示例数据（合成）" if f.get("demo") else ""),
        eyebrow="STEP 02 · DATA CHECKUP",
    )
    rep = K.doctor_report(f["path"], sheet, df, roles, domain_name)
    must = len(rep.must)
    should_n = sum(1 for x in rep.issues if x.level == "should")
    n_feat = len([r for r in roles.values() if r == "feature"])
    n_tgt = len([r for r in roles.values() if r == "target"])
    batch_col = next((c for c, r in roles.items() if r in ("batch", "source")), None)
    C.kpi_bar([
        ("数据规模", f"{len(df)} × {df.shape[1]}", "行 × 列（原表只读）"),
        ("特征 / 目标列", f"{n_feat} / {n_tgt}", f"领域模板：{K.domain_label(domain_name)}"),
        ("独立批次列", K.col_label(batch_col) if batch_col else "自动分组", "防止同批泄漏"),
        ("体检待处理", f"{must} 必 / {should_n} 建", "无阻断项即可进入参数确认" if must == 0 else "开启自动修复将隔离问题行"),
    ])
    C.doctor_list(rep.issues, K.excel_row)
    unfixable = [i for i in rep.must if i.fix is None]
    confirm_codes = []
    if unfixable:
        seen = {}
        for i in unfixable:
            seen.setdefault(i.code, []).append(i)
        with st.expander("逐条确认「必须处理」项（核对原始记录确认数值真实时勾选，不再隔离）", expanded=False):
            for code, items in seen.items():
                cols = "、".join(dict.fromkeys(K.col_label(str(x.column), show_raw=True) for x in items if x.column))
                nrows = sum(len(x.rows) for x in items)
                code_zh = K.doctor_code_label(code)
                lbl = f"确认保留「{code_zh}」" + (f"（{cols}，{nrows} 行）" if nrows else (f"（{cols}）" if cols else ""))
                if st.checkbox(lbl, value=code in (f.get("confirm_codes") or []), key=f"confirm_{code}"):
                    confirm_codes.append(code)
    auto_fix = st.toggle("自动修复能修的问题，其余问题行隔离留档（生成新版本，原文件不改）", value=True, key="autofix")
    from src.core.spray_evolution import can_compute_mechanistic_priors, enrich_powder_properties
    enrich_powder = False
    mechanistic_priors = False
    if dom.supports_mechanistic_priors:
        _, p_info = enrich_powder_properties(df)
        if p_info.get("matched_rows", 0) > 0:
            matched_str = "、".join(p_info["matched_powders"][:4])
            enrich_powder = st.toggle(
                f"手动关联标准热喷涂物性手册参考值（已识别 {matched_str}；开启后仅在新数据版本补入致密相参考熔点/密度/比热/导热/潜热，默认关闭以遵循原始实测优先原则）",
                value=bool(f.get("enrich_powder", False)),
                key="enrich_powder_tog",
            )
        m_info = can_compute_mechanistic_priors(df)
        if m_info.get("applicable"):
            m_cols_zh = "、".join(K.col_label(c) for c in m_info["matched_inputs"][:5])
            mechanistic_priors = st.toggle(
                f"派生零泄漏 L0 物理机理先验特征（已识别 {m_cols_zh}；仅由可控输入列解算有效比焓、表面温度、法向速度、体积熔融度、铺展比与冲击数 K 先验，预测与寻优时自动物理耦合）",
                value=bool(f.get("mechanistic_priors", False)),
                key="mech_prior_tog",
            )
    batch = next((c for c, r in roles.items() if r in ("batch", "source")), None)
    C.caption(f"平台的推断：{len([r for r in roles.values() if r == 'feature'])} 个输入列，"
              f"{len([r for r in roles.values() if r == 'target'])} 个结果列，独立批次列 = "
              f"{K.col_label(batch, show_raw=True) if batch else '未找到'}。")
    with st.expander("查看或修改平台的理解"):
        from src.core.data.units import unit_of
        und = pd.DataFrame({
            "原列名": list(roles),
            "中文说明": [K.col_zh_name(c) for c in roles],
            "角色": [ROLE_ZH.get(r, r) for r in roles.values()],
            "单位": [dom.units.get(c) or unit_of(c) or "单位不明" for c in roles],
        })
        und = st.data_editor(und, hide_index=True, width="stretch", key="und", row_height=44,
                             column_config={"角色": st.column_config.SelectboxColumn(options=list(ROLE_ZH.values())),
                                            "原列名": st.column_config.TextColumn(disabled=True),
                                            "中文说明": st.column_config.TextColumn(disabled=True)})
        roles = {r["原列名"]: ZH_ROLE.get(r["角色"], "ignore") for _, r in und.iterrows()}
    rem_must = sum(1 for i in rep.must if i.code not in confirm_codes)
    why = ("下一步：回答三个问题。" + (f"有 {rem_must} 项必须处理的问题，开启自动修复后会隔离这些行。" if rem_must else ""))
    with C.action_bar(why):
        if C.primary("继续", "to_questions", width="stretch"):
            _set(step=2, q=0, roles=roles, domain=domain_name, sheet=sheet, auto_fix=auto_fix,
                 confirm_codes=confirm_codes, enrich_powder=enrich_powder,
                 mechanistic_priors=mechanistic_priors)
            st.rerun()


# ---------------------------------------------------------------- 3 三个问题（每次只问一个）
def _advance():
    f = _flow()
    f["q"] = f.get("q", 0) + 1


def _questions(f, expert):
    df, sheet, domain_name, dom, roles = _load(f)
    cols = [str(c) for c in roles]
    q = f.get("q", 0)
    step_lbl = f"参数确认 {min(q, 2) + 1} / 3"

    def _pill_lbl(c):
        if c == NO_GROUP:
            return c
        zh = K.col_label(c)
        # 仅当多个列同名时才附带原列名消歧，其余直接显示纯中文
        dup = sum(1 for x in cols if K.col_label(x) == zh) > 1
        return K.col_label(c, show_raw=dup)

    if q == 0:
        forb = set(dom.forbidden_targets or [])
        cand_cols = [c for c in cols if c not in forb]
        prev = K.prefs().get("last_targets") or []
        default = [c for c in prev if c in cand_cols] or [c for c, r in roles.items() if r == "target" and c in cand_cols]
        with C.sheet("qcard_0"):
            _ask("要预测哪一列？", "可同时勾选任意多个阶段的目标指标（飞行温速、熔融铺展、涂层缺陷、结合强度与硬度等）。", step_lbl)
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.pills("要预测的列", cand_cols, selection_mode="multi", default=default,
                         format_func=_pill_lbl, key="q1", label_visibility="collapsed")
            if forb:
                C.caption(f"物理变量保护：对激波胞格高度敏感的单点指标（{', '.join(sorted(forb))}）已自动从目标候选中屏蔽。")
            else:
                C.caption("提示：此处展示的是当前表格包含的实测列；若需推演 19 种粉末从加热、熔化、飞行到撞击铺展的完整物理过程，也可随时打开顶部「预测 → 颗粒喷涂全过程演化」。")
            _unsure("q1", "平台按列名和数值类型推断出最可能是「结果」的列，已经替你选好。不确定就保持默认。")
        with C.action_bar("选好后进入下一个问题。"):
            if C.primary("下一步", "q1_next", width="stretch", disabled=not st.session_state.get("q1")):
                f["targets"] = list(st.session_state["q1"])
                K.save_prefs(last_targets=f["targets"])
                _advance()
                st.rerun()
        return
    if q == 1:
        g_def = next((c for c, r in roles.items() if r in ("batch", "source")), None)
        opts = [NO_GROUP] + [c for c in cols if c not in f.get("targets", [])]
        with C.sheet("qcard_1"):
            _ask("哪一列表示独立的实验批次或文献来源？", "同一批次的数据在交叉验证时会整批留出，防止虚高评估。", step_lbl)
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.pills("批次列", opts, default=g_def if g_def in opts else NO_GROUP,
                         format_func=_pill_lbl,
                         key="q2", label_visibility="collapsed", on_change=_advance)
            _unsure("q2", "同一天、同一炉或同一篇文献得到的数据算一个批次。表格里没有这样的列时选第一项，"
                          "平台会把输入条件完全相同的行当作一组。")
        with C.action_bar("选好会自动进入下一个问题。"):
            if C.primary("下一步", "q2_next", width="stretch"):
                _advance()
                st.rerun()
        return
    s_def = next((c for c, r in roles.items() if r == "sample"), None)
    with C.sheet("qcard_2"):
        _ask("同一个样品是否测了多次？", "例如同一试样在不同位置重复测量了 3 个点。", step_lbl)
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.segmented_control("重复测量", ["否", "是"], default="是" if s_def else "否", key="q3",
                                 label_visibility="collapsed", required=True)
        _unsure("q3", "如果是，平台会先把同一样品的多次测量合并，避免把重复测量当成独立数据。看不出来就保持默认。")
    if expert:
        with st.expander("专家设置"):
            cur_mode = st.segmented_control("运行模式", ["L2", "L1", "L3"], default="L2",
                                            format_func=K.mode_short_label, key="mode", required=True) or "L2"
            C.caption(K.mode_label(cur_mode))
            dom_opts = ["generic", "dapjet", "aps", "cascade", "literature"]
            dom_idx = dom_opts.index(domain_name) if domain_name in dom_opts else 0
            picked_dom_key = st.selectbox("领域模板", dom_opts, index=dom_idx,
                                          format_func=K.domain_label, placeholder="请选择领域模板", key="dom_pick") or domain_name
            picked_dom = load_domain(picked_dom_key)
            st.number_input("随机种子（填 0 表示按数据内容自动固定，保证结果可复现）", value=0, step=1, key="seed")
            from src.model_zoo.admin import catalog
            avail_models = [m for m in catalog() if m.get("status") == "可用"]
            m_labels = {m["key"]: str(m["label"]) for m in avail_models}
            st.multiselect("人工指定模型（仅专家手动模式生效）", list(m_labels),
                           format_func=lambda k: m_labels.get(k, k),
                           placeholder="请选择要参与对比的模型（留空则由平台自动筛选）",
                           disabled=(cur_mode != "L3"), key="manual")
            if picked_dom.supports_pinn_spray:
                from src.core import pinn_physics as PPH
                cand_feats = [str(c) for c, r in roles.items() if r == "feature"]
                if f.get("mechanistic_priors") and picked_dom.supports_mechanistic_priors:
                    from src.core.spray_evolution import MECHANISTIC_PRIOR_COLS
                    cand_feats = list(dict.fromkeys(cand_feats + list(MECHANISTIC_PRIOR_COLS)))
                pinn_cands = PPH.list_candidate_rules(targets=f.get("targets") or [], features=cand_feats)
                app_pinn = [r for r in pinn_cands if r["applicable"]]
                if app_pinn:
                    p_labels = {
                        r["id"]: f"{r['id']} · {K.col_label(r['target'])}：{K.localize_text(r['summary'], cand_feats)}"
                        for r in app_pinn
                    }
                    picked_pinn = st.multiselect(
                        "确认启用 PINN 物理软约束规则（勾选后自动激活 PINN 物理信息神经网络参赛并记入账本）",
                        list(p_labels),
                        default=[rid for rid in (f.get("pinn_enabled_rules") or []) if rid in p_labels],
                        format_func=lambda rid: p_labels.get(rid, rid),
                        placeholder="默认未启用（遵循确认后生效原则，可多选适用物理规律）",
                        key="pinn_rules_pick",
                    )
                    f["pinn_enabled_rules"] = list(picked_pinn)
                    for rid in picked_pinn:
                        r_obj = next((x for x in app_pinn if x["id"] == rid), None)
                        if r_obj and r_obj.get("basis"):
                            C.caption(f"{rid} 物理依据：{r_obj['basis']}")
                else:
                    C.caption("PINN 物理约束：当前所选目标列暂无匹配的预设单调或微分方程项（可在专家模式「③ 训练 → PINN 物理规则」查看全部条目）。")
            else:
                f["pinn_enabled_rules"] = []
                C.caption(f"领域「{K.domain_label(picked_dom_key)}」已自动关闭热喷涂专属 PINN 与颗粒先验规则，仅应用本领域一等公民物理硬边界。")
    targets = f.get("targets") or []
    lo = max(1, len(targets) * max(1, len(df) // 120))
    with C.action_bar(f"预计 {lo}–{max(lo + 2, lo * 2)} 分钟。分析在后台进行，可以关掉浏览器，回来接着看。"):
        if C.primary(text("hero_cta"), "start", width="stretch"):
            _submit(f, df, sheet, domain_name, roles, targets)
            st.rerun()


def _ask(q: str, hint: str, step_text: str | None = None):
    C.question(q, hint, step_text=step_text)


def _unsure(key: str, explain: str):
    with st.container(horizontal=True, horizontal_alignment="center"):
        with st.popover("不确定怎么选？查看说明", type="tertiary", key=f"unsure_{key}"):
            st.write(explain)


def _submit(f, df, sheet, domain_name, roles, targets):
    grp = st.session_state.get("q2") or NO_GROUP
    s_def = next((c for c, r in roles.items() if r == "sample"), None)
    rep_q = st.session_state.get("q3") or ("是" if s_def else "否")
    roles = dict(roles)
    data_path = str(f["path"])
    use_sheet = sheet
    enriched_applied = False
    if f.get("enrich_powder"):
        from pathlib import Path
        from src.core.spray_evolution import enrich_powder_properties
        edf, p_info = enrich_powder_properties(df)
        if p_info.get("matched_rows", 0) > 0:
            for pcol in ("melting_temperature_C", "density_kg_m3", "heat_capacity_J_kgK",
                         "thermal_conductivity_W_mK", "latent_heat_J_kg"):
                if pcol in edf.columns and pcol not in roles:
                    roles[pcol] = "feature"
            saved = K.store_upload("enriched_" + Path(data_path).stem + ".csv", edf.to_csv(index=False).encode("utf-8-sig"))
            data_path = str(saved)
            use_sheet = None
            enriched_applied = True
    if grp and grp != NO_GROUP:
        roles[grp] = "source" if roles.get(grp) == "source" else "batch"
    if rep_q == "否":
        roles = {c: ("ignore" if r == "sample" else r) for c, r in roles.items()}
    for c, r in list(roles.items()):
        if r == "target" and c not in targets:
            roles[c] = "ignore"
    for t in targets:
        roles[t] = "target"
    mode = str(st.session_state.get("mode") or "L2").split()[0]
    spec = {"data": data_path, "sheet": use_sheet, "targets": targets, "roles": roles,
            "domain": st.session_state.get("dom_pick") or domain_name, "mode": mode,
            "auto_fix": bool(f.get("auto_fix", True))}
    if f.get("dataset_id") and not enriched_applied:
        spec["dataset_id"] = str(f["dataset_id"])
    if f.get("parent_dataset_id"):
        spec["parent_dataset_id"] = str(f["parent_dataset_id"])
    if f.get("confirm_codes"):
        spec["confirm_codes"] = list(f["confirm_codes"])
    if f.get("mechanistic_priors"):
        spec["mechanistic_priors"] = True
    pinn_picked = st.session_state.get("pinn_rules_pick") or f.get("pinn_enabled_rules")
    if pinn_picked:
        spec["pinn_enabled_rules"] = [str(x).strip() for x in pinn_picked if str(x).strip()]
    if f.get("demo"):
        spec["is_demo"] = True
    if st.session_state.get("seed"):
        spec["master_seed"] = int(st.session_state["seed"])
    manual = st.session_state.get("manual")
    if manual and mode == "L3":
        if isinstance(manual, (list, tuple)):
            spec["manual_models"] = [str(m).strip() for m in manual if str(m).strip()]
        elif isinstance(manual, str) and manual.strip():
            spec["manual_models"] = [m.strip() for m in manual.split(",") if m.strip()]
    job = submit(K.ledger(), spec)
    st.session_state["last_job"] = job
    _set(step=3, job=job)


# ---------------------------------------------------------------- 4 分析（竖向时间线）
def stage_index(p: float) -> int:
    for i, th in enumerate((0.03, 0.06, 0.08, 0.10, 0.90, 0.95, 0.97)):
        if p < th:
            return i
    return 7


def eta_text(j) -> str:
    try:
        t0 = datetime.fromisoformat(str(j["created_at"]))
        el = (datetime.now() - t0).total_seconds()
    except Exception:  # noqa: BLE001
        return ""
    p = float(j.get("progress") or 0)
    el_m = int(el // 60)
    s = (f"已用 {el_m // 60} 小时 {el_m % 60} 分" if el_m >= 60 else f"已用 {el_m} 分 {int(el % 60)} 秒")
    if 0.12 <= p < 0.99:
        rem = el * (1 - p) / p
        rm = max(1, int(rem // 60) + 1)
        s += (f"，进度 {int(p * 100)}%，预计还需约 {rm // 60} 小时 {rm % 60} 分" if rm >= 60
              else f"，进度 {int(p * 100)}%，预计还需约 {rm} 分钟")
    elif p > 0:
        s += f"，进度 {int(p * 100)}%"
    return s


def _analysis(f, expert):
    job_id = f.get("job")

    @st.fragment(run_every=2)
    def _poll():
        j = K.ledger().job(job_id) if job_id else None
        if not j:
            C.skeleton()
            return
        if j["status"] == "done":
            K.ml_set(res_run=j["run_id"])
            _set(step=4)
            st.rerun()
            return
        stages = text("stages")
        p = float(j.get("progress") or 0)
        C.page_header("正在分析", "可以离开这个页面，也可以关掉浏览器；回来后进度照常显示。")
        if j["status"] in ("failed", "cancelled"):
            title_txt = "分析已取消。" if j["status"] == "cancelled" else "分析没有完成。"
            C.notice(title_txt, f"原因：{j.get('message', '')}", "你的数据没有丢。到「帮助」生成诊断包，或返回上一步重试。",
                     "info" if j["status"] == "cancelled" else "stop")
            if C.link("返回上一步", "back_q"):
                _set(step=2, job=None)
                st.rerun()
            return
        if j["status"] == "paused":
            C.notice("分析已暂停。", "已完成的阶段和模型均保存在断点检查点里。", "可在专家模式「运行监视」点击继续恢复运行。", "info")
        if j["status"] == "queued":
            if K.worker_running() is False:
                C.notice("后台工作进程没有运行。", "任务已经排好队，但没有进程来处理它，进度不会前进。",
                         "关闭这个浏览器页面，双击桌面图标重新启动平台；任务会自动接着做，不用重新提交。", "warn")
            else:
                C.notice("任务在排队。", "后台工作进程还没有开始处理。", "稍候片刻；长时间不动时，请用桌面图标重新启动平台。", "info")
        elif j["status"] in ("running", "interrupted") and K.worker_running() is False:
            C.notice("后台工作进程已经停止。", "已完成的阶段都保存在检查点里，没有丢。",
                     "双击桌面图标重新启动平台，分析会从断点接着做。", "warn")
        C.timeline(stages, stage_index(p), None)
        C.caption(f"{eta_text(j)}。{j.get('message') or ''}")

    if f.get("step") == 4 and st.session_state.get("res_run"):
        from . import results
        C.stepper(text("steps"), 4)
        results.render_run(st.session_state["res_run"], expert, compact=True)
        with C.action_bar("下一步：在「结果」里查看全部目标、导出结果包。"):
            if C.primary("查看全部结果", "to_results", width="stretch"):
                _set(step=-1, job=None)
                K.go("results")
        return
    C.stepper(text("steps"), 3)
    _poll()
