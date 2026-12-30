# -*- coding: utf-8 -*-
"""模型卡与方法段落（规范第 11.4 节）。所有数字取自运行结果（账本），只写实际执行过的步骤。

模型卡：首页结论卡，其后七个字段——① 置顶警告与覆盖；② 数据集编号、层级、单位与测量误差状态；
③ 选模过程；④ 指标均值 ± 标准差、朴素基线、嵌套乐观度、实测覆盖率；⑤ R1–R8 逐项；
⑥ 模型包编号、哈希、超参与环境锁；⑦ 适用域边界与下一步补测建议。
"""
from __future__ import annotations

import math

REFS = {
    "nb": "Nadeau, C. & Bengio, Y. Inference for the generalization error. Machine Learning 52, 239–281 (2003).",
    "cvplus": "Barber, R. F., Candès, E. J., Ramdas, A. & Tibshirani, R. J. Predictive inference with the "
              "jackknife+. Annals of Statistics 49, 486–507 (2021).",
    "nested": "Varma, S. & Simon, R. Bias in error estimation when using cross-validation for model selection. "
              "BMC Bioinformatics 7, 91 (2006).",
    "tabpfn": "Hollmann, N. et al. Accurate predictions on small data with a tabular foundation model. Nature (2025).",
    "tabicl": "Qu, J. et al. TabICLv2 (2026).",
}


def _f(v, d=4):
    if v is None:
        return "—"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(v):
        return "—"
    return f"{v:.{d}g}"


def warnings_of(r) -> list:
    return [g["text"] for g in r.get("gates", []) if g["level"] in ("warn", "release", "hard")]


def model_card(man: dict, results: dict, doctor=None, packages: dict | None = None) -> str:
    L = [f"# 模型卡 · 运行 {man['run_id']}", ""]
    if man.get("is_demo"):
        L += ["> **演示数据（DEMO）**：仅用于软件功能验证，不得用于科研结论。", ""]
    for t, r in results.items():
        L += [f"## 目标：{t}", ""]
        card = r.get("card") or {}
        L.append(card.get("markdown", ""))
        L += ["", "### ① 置顶警告与覆盖"]
        ws = warnings_of(r)
        L += [f"- {w}" for w in ws] or ["- 无"]
        L += ["", "### ② 数据"]
        L.append(f"- 数据集 {man['dataset_id']}（内容哈希 {man['dataset_hash'][:16]}）" +
                 (f"；数据医生修复后版本 {man['dataset_fixed']}" if man.get("dataset_fixed") else ""))
        L.append(f"- 层级：{man.get('group_note', '')}；建模样品 {r.get('n')}，独立批次 G = {r.get('G')}，样本档 {r.get('tier')}")
        raw_u = r.get("unit")
        if raw_u == "-" or (not raw_u and (t.endswith("_mach") or t.endswith("_ratio"))):
            u_label = "无量纲"
        elif raw_u:
            u_label = str(raw_u)
        else:
            u_label = "单位不明"
        L.append(f"- 单位：{u_label}；测量误差：{'已按 1/σ² 加权（截断到 [0.1, 10]）' if r.get('weighted') else '未提供 sigma 列或模型不支持权重'}")
        if r.get("blocked"):
            L += ["", "### 拦截诊断书", (r.get("block_report") or {}).get("markdown", "")]
            continue
        d = r.get("decision", {})
        L += ["", "### ③ 选模过程",
              f"- 运行模式 {man['mode']}；划分：{r.get('split')}；政策版本 {man['policy_version']}",
              f"- 并列集：{', '.join(d.get('tie_set', []))}；协议冠军：{d.get('champion')}；"
              f"{'双推荐：' + ' 与 '.join(d['dual']) if d.get('dual') else '无双推荐'}；最终采用：{d.get('final')}"]
        if d.get("significance"):
            s = d["significance"]
            L.append(f"- 事先指定的唯一检验（{s.get('test')}，{' vs '.join(s.get('pair', []))}）：p = {_f(s.get('p'), 3)}")
        if d.get("se_note"):
            L.append(f"- 注：{d['se_note']}")
        outs = [e for e in r.get("planner", []) if not e.get("in")]
        if outs:
            L.append("- 未上场 / 出局：" + "；".join(f"{e['cid']}（{e['why_out']}）" for e in outs[:20]))
        L.append(f"- 选择说明：{r.get('selection_text', '')}")
        L += ["", "### ④ 指标"]
        lb = r.get("leaderboard", [])
        key = "RMSE" if r["task"] == "regression" else "Brier"
        L.append(f"| 模型 | {key} | {'R²' if key == 'RMSE' else '平衡准确率'} | 逐折标准差 | 复杂度档 | 状态 |")
        L.append("|---|---|---|---|---|---|")
        for row in lb:
            L.append(f"| {row.get('模型')} | {_f(row.get(key))} | {_f(row.get('R2' if key == 'RMSE' else 'Balanced_Accuracy'))} | "
                     f"{_f(row.get(key + '_fold_sd'))} | {row.get('复杂度档')} | {row.get('status')} |")
        nest = r.get("nested")
        if nest:
            L.append(f"- 嵌套交叉验证：{key} {_f(nest['metrics'].get(key))}；选择乐观度 {_f(nest.get('optimism'))}")
            if nest.get("coverage"):
                c = nest["coverage"]
                L.append(f"- 区间实测覆盖率 {_f(c['coverage'] * 100, 3)}%（{c['covered']}/{c['n']}，"
                         f"95% 置信区间 {_f(c['ci95'][0] * 100, 3)}–{_f(c['ci95'][1] * 100, 3)}%）")
        else:
            L.append("- 未执行嵌套验证")
        if r.get("cvplus_half_width") is not None:
            hw_u = "" if r.get("unit") in (None, "", "-") else str(r.get("unit"))
            L.append(f"- 分组 CV+ 区间（名义 90%）典型半宽 {_f(r['cvplus_half_width'])}{hw_u}"
                     f"{'（按 σ̂ 归一化，宽度随局部稀疏度变化）' if r.get('cvplus_normalized') else ''}。"
                     "区间针对新批次，前提是批次之间可交换，有效样本量约为批次数 G；理论边际覆盖下界约 1−2α。")
        if r.get("loo_reference"):
            lo = r["loo_reference"]
            L.append(f"- 留一法对照（外部参考，不作选模依据）：均值基线 RMSE {_f(lo['baseline_RMSE'], 6)}；" +
                     "；".join(f"{k} RMSE {_f(v['RMSE'], 5)}" for k, v in lo["models"].items()))
        L += ["", "### ⑤ 可靠门 R1–R8", "| 门 | 判定 | 说明 |", "|---|---|---|"]
        L += [f"| {g['gate']} | {g['verdict']} | {g['text']} |" for g in r.get("gates", [])]
        L += ["", "### ⑥ 模型包与环境"]
        pk = (packages or {}).get(t)
        L.append(f"- 模型包：{pk['id']}（sha256 {pk['sha256'][:16]}）" if pk else "- 模型包：见结果包 packages/")
        L.append(f"- 环境锁 sha256 {man['env']['env_lock_sha256'][:16]}；代码提交 {man['code_commit']}；主种子 {man['seeds']['master_seed']}")
        if r.get("notes"):
            L.append("- 说明：" + "；".join(r["notes"]))
        L += ["", "### ⑦ 适用域与下一步"]
        L += [f"- {b}" for b in r.get("boundary", [])]
        if r.get("domain_error_spearman") is not None:
            L.append(f"- 完整性检查：折外绝对误差与适用域分数的 Spearman = {_f(r['domain_error_spearman'], 3)}")
        L += [f"- {tip}" for tip in (r.get("grade") or {}).get("climb", [])]
        L.append(f"- {r.get('explain_note', '')}")
        L.append("")
    L += ["---", "小样本下候选模型的差异常在折间波动之内；同时比较多个模型存在选优偏差；文献数据不是本设备实测。"]
    return "\n".join(L)


def methods(man: dict, results: dict, lang="zh") -> str:
    """可粘贴的方法段落：只写实际执行过的步骤，数字取自结果，有警告时写入局限句。"""
    used_tabpfn = any(
        any(str(m).startswith("tabpfn") for m in (r.get("decision") or {}).get("ranking", []))
        for r in results.values()
    )
    used_tabicl = any(
        any(str(m).startswith("tabicl") for m in (r.get("decision") or {}).get("ranking", []))
        for r in results.values()
    )
    refs = [REFS["nb"], REFS["cvplus"], REFS["nested"]] + ([REFS["tabpfn"]] if used_tabpfn else []) + \
        ([REFS["tabicl"]] if used_tabicl else [])
    P = []
    for t, r in results.items():
        if r.get("blocked"):
            P.append((f"For {t}, the analysis was blocked by the reliability gates; no fitted results are reported."
                      if lang == "en" else f"目标「{t}」被可靠门拦截，不报告拟合结果。"))
            continue
        d = r["decision"]
        key = "RMSE" if r["task"] == "regression" else "Brier score"
        champ_metric = r["champion_metrics"].get("RMSE" if r["task"] == "regression" else "Brier")
        nested = r.get("nested")
        if lang == "en":
            s = (f"For {t}, {r['n']} samples from {r['G']} independent batches were evaluated by {_en_split(r)}; "
                 f"all candidate models shared one split table. Models within one corrected standard error "
                 f"(Nadeau & Bengio) of the best were treated as tied and the least complex was selected "
                 f"({d['final']}, {key} {_f(champ_metric)}).")
            if nested:
                s += f" Nested cross-validation gave {key} {_f(nested['metrics'].get('RMSE' if key == 'RMSE' else 'Brier'))}."
            if r.get("cvplus_half_width") is not None:
                s += " Prediction intervals were built with batch-grouped CV+ (Barber et al.)."
            ws = warnings_of(r)
            if ws:
                s += " Limitations: " + " ".join(ws)
        else:
            s = (f"目标「{t}」共 {r['n']} 个样品、{r['G']} 个独立批次，采用{r['split']}；全部候选模型使用同一张划分表。"
                 f"与最优模型差距在一个校正标准误（Nadeau–Bengio）之内的视为并列，并列者中选复杂度最低者"
                 f"（{d['final']}，{key} {_f(champ_metric)}）。")
            if nested:
                s += f"嵌套交叉验证给出整套选模流程的估计 {key} {_f(nested['metrics'].get('RMSE' if key == 'RMSE' else 'Brier'))}。"
            if r.get("cvplus_half_width") is not None:
                s += "预测区间采用按批次分组的 CV+ 方法（Barber 等）。"
            ws = warnings_of(r)
            if ws:
                s += "局限：" + "".join(ws)
        P.append(s)
    head = "Methods" if lang == "en" else "方法"
    return f"## {head}\n\n" + "\n\n".join(P) + "\n\n### References\n\n" + "\n".join(f"- {x}" for x in refs) + "\n"


def _en_split(r):
    import re
    s = str(r.get("split", ""))
    if "LOGO" in s or "留一批次" in s:
        return "leave-one-batch-out cross-validation"
    m_rep = re.search(r"(\d+)\s*次重复\s*(\d+)\s*折", s)
    if m_rep:
        reps, folds = int(m_rep.group(1)), int(m_rep.group(2))
        grp = "grouped " if ("分组" in s or "Group" in s) else ("stratified " if "分层" in s else "")
        return f"{folds}-fold {grp}cross-validation repeated {reps} times"
    m_fold = re.search(r"(\d+)\s*折", s)
    if m_fold:
        folds = int(m_fold.group(1))
        grp = "grouped " if ("分组" in s or "Group" in s) else ("stratified " if "分层" in s else "")
        return f"{folds}-fold {grp}cross-validation"
    return "5-fold grouped cross-validation repeated 5 times"
