# -*- coding: utf-8 -*-
"""可靠门 R1–R8 与可信度等级（规范第 7 节）。

三级：hard（硬拦截，任何模式不可覆盖）/ release（需理由放行：仅专家模式 L3 写明 ≥ 20 字理由
后可导出，全自动与引导模式不提供放行入口）/ warn（照常导出，警告原文置顶）。另有 pass 与 untested。

五条底线（无任何开关）：硬拦截不可覆盖；同一运行所有模型同一划分表与种子规则；运行记录、
决策日志与覆盖理由只追加；无本机有效签名的序列化文件不加载；演示数据不进入正式项目与导出。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

HARD, RELEASE, WARN, PASS, UNTESTED = "hard", "release", "warn", "pass", "untested"
LEVEL_ZH = {HARD: "硬拦截", RELEASE: "需理由放行", WARN: "警告", PASS: "通过", UNTESTED: "未检验"}
_RANK = {PASS: 0, UNTESTED: 1, WARN: 2, RELEASE: 3, HARD: 4}


@dataclass
class GateResult:
    gate: str
    level: str
    measured: object = None
    threshold: object = None
    what: str = ""
    meaning: str = ""
    action: str = ""
    details: dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return LEVEL_ZH[self.level]

    @property
    def text(self) -> str:
        return f"{self.what}{self.meaning}{self.action}"

    def to_dict(self):
        d = asdict(self)
        d["verdict"] = self.verdict
        d["text"] = self.text
        return d


def worst(results: list) -> str:
    return max((r.level for r in results), key=lambda lv: _RANK[lv], default=PASS)


class OverrideDenied(PermissionError):
    pass


def check_override(mode: str, gate_result: GateResult, reason: str, min_chars: int = 20):
    """放行规则：只有专家模式（L3）可放行「需理由放行」；硬拦截永不可覆盖。"""
    if gate_result.level == HARD:
        raise OverrideDenied("E-GATE-001：硬拦截不可覆盖（底线 1）。唯一办法是修正或补充数据后重跑。")
    if gate_result.level != RELEASE:
        raise OverrideDenied("E-GATE-002：该门不是「需理由放行」，无需也不能覆盖。")
    if mode != "L3":
        raise OverrideDenied("E-GATE-003：全自动（L2）与引导（L1）模式不提供放行入口。"
                             "这意味着结果保持「未放行」；如确需放行，请在专家模式（L3）下写明理由。")
    if len((reason or "").strip()) < min_chars:
        raise OverrideDenied(f"E-GATE-004：放行理由至少 {min_chars} 字。理由会永久写入运行清单与图注。")
    return True


# ---------------------------------------------------------------- 各门
def r1(tier, G, N, p, policy, class_counts=None, class_groups=None, transfer=False):
    st = policy["sample_tiers"]
    det = {"tier": tier, "G": G, "N": N, "p": p}
    if tier == "T0" and not transfer:
        return GateResult("R1", HARD, {"G": G, "N": N}, {"G": 6, "N": st["min_samples"]},
                          f"独立批次 G = {G}、样品 N = {N}，处于 T0 档。",
                          "这么少的独立批次无法可靠地估计模型在新批次上的误差。",
                          "请补充独立批次后重跑（见补测建议）。", det)
    warns = []
    if tier == "T1":
        warns.append(f"处于 T1 极小样本档（G = {G}），结果只作趋势参考")
    if p and N / max(p, 1) < float(st["np_ratio_warn"]):
        warns.append(f"样品数与编码后特征数之比 N/p = {N / p:.1f} < {st['np_ratio_warn']}")
    if class_counts:
        small = [c for c, n in class_counts.items() if n < st["clf_min_class_samples"]]
        if small:
            warns.append(f"类别 {small} 的样品少于 {st['clf_min_class_samples']} 个")
    if class_groups:
        smallg = [c for c, n in class_groups.items() if n < st["clf_min_class_groups"]]
        if smallg:
            warns.append(f"类别 {smallg} 出现的批次少于 {st['clf_min_class_groups']} 个")
    if warns:
        return GateResult("R1", WARN, {"G": G, "N": N, "N/p": N / max(p, 1)}, None,
                          "；".join(warns) + "。", "指标波动会较大，结论需要谨慎。",
                          "能补充独立批次时优先补批次。", det)
    return GateResult("R1", PASS, {"G": G, "N": N}, None, f"G = {G}，处于 {tier} 档。", "", "", det)


def r2(corr_hits, ridge_r2, dropped, whitelisted, leak_assert_ok, same_input_cross_batch, policy,
       missing_batch_required=False, sample_cross_batch=False, domain_whitelisted=None):
    g = policy["gates"]
    dom_wl = list(domain_whitelisted or [])
    all_wl = list(dict.fromkeys(list(whitelisted or []) + dom_wl))
    det = {"corr_hits": corr_hits, "ridge_oof_r2": ridge_r2, "dropped": dropped,
           "whitelisted": whitelisted, "domain_whitelisted": dom_wl,
           "same_input_cross_batch": same_input_cross_batch}
    if not leak_assert_ok or missing_batch_required or sample_cross_batch:
        why = ("划分断言失败" if not leak_assert_ok else "模板要求批次列却缺列" if missing_batch_required
               else "同一样品分属多个批次")
        return GateResult("R2", HARD, why, None, f"泄漏检查硬拦截：{why}。",
                          "继续运行会得到虚高的指标。", "请修正数据层级后重跑。", det)
    unresolved = [h for h in corr_hits if h not in dropped and h not in all_wl]
    # 已签署的物理白名单（人工 L1/L3 或领域第一性原理声明）同时豁免 ② 岭回归近乎完美预测的情形
    ridge_hit = ridge_r2 is not None and ridge_r2 > float(g["r2_ridge_leak"]) and not all_wl
    if unresolved or ridge_hit:
        return GateResult("R2", RELEASE, {"hits": unresolved, "ridge_oof_r2": ridge_r2},
                          {"corr": g["r2_corr_leak"], "ridge": g["r2_ridge_leak"]},
                          ("特征 " + "、".join(unresolved) + " 与目标近乎完全相关" if unresolved else
                           f"岭回归用全部特征预测目标的分组折外 R² = {ridge_r2:.4f}") + "。",
                          "目标很可能可以由输入直接换算（泄漏），模型分数没有意义。",
                          "请剔除泄漏特征；若确由同一组基础变量按公式派生，可在引导或专家模式签署物理白名单。", det)
    non_domain_hits = [h for h in corr_hits if h not in dom_wl]
    if non_domain_hits or dropped or same_input_cross_batch or whitelisted:
        bits = []
        if dropped:
            bits.append("与目标近乎完全相关的特征已自动剔除：" + "、".join(dropped))
        if whitelisted:
            bits.append("物理白名单豁免：" + "、".join(whitelisted))
        if dom_wl:
            bits.append("领域第一性原理自变量保留：" + "、".join(dom_wl))
        if same_input_cross_batch:
            bits.append(f"{same_input_cross_batch} 组相同输入出现在不同批次")
        return GateResult("R2", WARN, det, None, "；".join(bits) + "。",
                          "剔除与豁免都已留痕。", "请确认处理是否符合你的物理认识。", det)
    if dom_wl:
        return GateResult("R2", PASS, det, None,
                          "未发现泄漏迹象（领域第一性原理控制自变量已核验保留：" + "、".join(dom_wl) + "）。", "", "", det)
    return GateResult("R2", PASS, det, None, "未发现泄漏迹象。", "", "", det)


def r3(task, champ_loss, base_loss, policy):
    g = policy["gates"]
    if task == "regression":
        delta = 1 - champ_loss / base_loss if base_loss > 0 else 0.0
        name = "RMSE"
    else:
        delta = 1 - champ_loss / base_loss if base_loss > 0 else 0.0
        name = "Brier 技巧分"
    det = {"delta": delta, "champion": champ_loss, "baseline": base_loss}
    if delta < float(g["r3_release"]):
        return GateResult("R3", RELEASE, delta, g["r3_release"],
                          f"冠军比「永远猜平均值」只好 {delta * 100:.1f}%（{name}）。",
                          "模型几乎没有学到比平均值更多的信息。",
                          "请补充数据或检查输入是否包含真正起作用的变量。", det)
    if delta < float(g["r3_warn"]):
        return GateResult("R3", WARN, delta, g["r3_warn"],
                          f"冠军比朴素基线好 {delta * 100:.1f}%，优势有限。", "结论只能看趋势。",
                          "能补数据时优先补独立批次。", det)
    return GateResult("R3", PASS, delta, g["r3_warn"], f"冠军比朴素基线好 {delta * 100:.1f}%。", "", "", det)


def r4(cov, nominal, policy):
    from ..selection.stats import binom_lower_bound
    g = policy["gates"]
    if cov is None:
        return GateResult("R4", UNTESTED, None, nominal, "区间覆盖率未检验（没有做嵌套交叉验证）。",
                          "区间的可靠性没有独立证据。", "引导模式或 T1–T2 档会自动做嵌套验证。")
    k, n = cov["covered"], cov["n"]
    rate = cov["coverage"]
    lb999 = binom_lower_bound(nominal, n, float(g["r4_release_conf"]))
    lb95 = binom_lower_bound(nominal, n, float(g["r4_warn_conf"]))
    det = {**cov, "nominal": nominal, "lb_999": lb999, "lb_95": lb95}
    if rate < lb999:
        return GateResult("R4", RELEASE, rate, lb999,
                          f"嵌套外层实测覆盖率 {rate * 100:.1f}%（{k}/{n}），显著低于名义 {nominal * 100:.0f}%。",
                          "预测区间明显偏窄，不能展示。", "请补充数据；区间暂不展示。", det)
    if rate < lb95:
        return GateResult("R4", WARN, rate, lb95,
                          f"嵌套外层实测覆盖率 {rate * 100:.1f}%（{k}/{n}），低于名义 {nominal * 100:.0f}%。",
                          "区间可能偏窄。", "使用区间时请留余量。", det)
    return GateResult("R4", PASS, rate, lb95,
                      f"嵌套外层实测覆盖率 {rate * 100:.1f}%（{k}/{n}，名义 {nominal * 100:.0f}%）。", "", "", det)


def r5(y, oof, groups, covariates: dict | None, policy):
    from scipy import stats as st
    from ..selection.stats import holm
    res = np.asarray(y, float) - np.asarray(oof, float)
    g = np.asarray(groups).astype(str)
    pv, names = [], []
    for u in sorted(set(g.tolist())):
        r = res[g == u]
        if len(r) >= 3 and np.std(r, ddof=1) > 0:
            pv.append(float(st.ttest_1samp(r, 0.0).pvalue))
            names.append(f"批次 {u} 平均残差偏离 0")
    hetero = None
    if len(res) >= 8:
        rho = st.spearmanr(np.abs(res), np.asarray(oof, float))
        if np.isfinite(rho.pvalue):
            pv.append(float(rho.pvalue))
            names.append("|残差| 随预测值变化（异方差）")
            hetero = float(rho.correlation)
    for c, v in (covariates or {}).items():
        vv = np.asarray(v, float)
        m = np.isfinite(vv) & np.isfinite(res)
        if m.sum() >= 8 and np.std(vv[m]) > 0:
            rr = st.spearmanr(res[m], vv[m])
            if np.isfinite(rr.pvalue):
                pv.append(float(rr.pvalue))
                names.append(f"残差与协变量 {c} 相关")
    if not pv:
        return GateResult("R5", UNTESTED, None, None, "残差诊断样本不足，未检验。", "", "")
    adj = holm(pv)
    alpha = float(policy["gates"]["r5_alpha"])
    hits = [n for n, p in zip(names, adj) if p < alpha]
    det = {"tests": [{"name": n, "p_holm": p} for n, p in zip(names, adj)], "heteroscedastic_rho": hetero}
    if hits:
        return GateResult("R5", WARN, hits, alpha, "残差诊断发现：" + "；".join(hits[:4]) + "（Holm 校正）。",
                          "模型在部分批次或区域有系统偏差。", "解读这些批次 / 区域的结果时请谨慎。", det)
    return GateResult("R5", PASS, None, alpha, "残差诊断未发现系统偏差（Holm 校正）。", "", "", det)


def r6(freq, cv, rival, policy):
    g = policy["gates"]
    if freq is None:
        return GateResult("R6", UNTESTED, None, None, "未做换种稳定性检验。", "", "")
    det = {"champion_freq": freq, "metric_cv": cv, "rival": rival}
    msgs = []
    if freq < float(g["r6_min_freq"]):
        msgs.append(f"换种后冠军只在 {freq * 100:.0f}% 的种子下胜出（已改为与 {rival} 的双推荐）")
    if cv is not None and cv > float(g["r6_max_cv"]):
        msgs.append(f"主指标变异系数 {cv * 100:.1f}% > {float(g['r6_max_cv']) * 100:.0f}%")
    if msgs:
        return GateResult("R6", WARN, det, g["r6_min_freq"], "；".join(msgs) + "。",
                          "冠军对随机种子敏感。", "请把并列模型一并参考。", det)
    return GateResult("R6", PASS, det, g["r6_min_freq"], f"换种后冠军出现频率 {freq * 100:.0f}%。", "", "", det)


def r7_predict(status_list, policy):
    st = list(status_list)
    if not st:
        return GateResult("R7", UNTESTED, None, None, "没有待预测样品。", "", "")
    share_out = float(np.mean([s == "外推" for s in st]))
    det = {"n": len(st), "share_extrapolated": share_out}
    if share_out >= float(policy["gates"]["r7_all_extrap_release"]):
        return GateResult("R7", RELEASE, share_out, 1.0, "这批待预测样品全部落在数据覆盖范围之外（外推）。",
                          "模型在这里没有数据支撑，预测不可信。", "请把工艺参数收回到已有实验覆盖的范围，或先补测。", det)
    if any(s != "域内" for s in st):
        return GateResult("R7", WARN, share_out, None, f"有 {sum(s != '域内' for s in st)} 个样品处于边缘或外推。",
                          "这些点的预测仅供参考。", "图表中已高亮。", det)
    return GateResult("R7", PASS, share_out, None, "全部样品处于适用域内。", "", "", det)


def r8(rule_results: list, hard_violation_share, policy):
    """rule_results：[{id, evidence_level, verdicts: {cid: verdict}}]。"""
    g = policy["gates"]
    release, warn, report = [], [], []
    for rr in rule_results:
        vs = list(rr["verdicts"].values())
        lvl = rr["evidence_level"]
        if lvl == "first_principles":
            if vs and all(v == "局部相反" for v in vs):
                release.append(rr["id"])
            elif any(v == "局部相反" for v in vs):
                warn.append(rr["id"] + "（部分模型相反）")
        elif lvl == "engineering_rule":
            if any(v == "局部相反" for v in vs):
                warn.append(rr["id"])
        else:
            report.append(rr["id"])
    det = {"rules": rule_results, "hard_violation_share": hard_violation_share, "reported_only": report}
    if release or (hard_violation_share is not None and hard_violation_share > float(g["r8_hard_violation_release"])):
        bits = []
        if release:
            bits.append("第一性原理规律 " + "、".join(release) + " 被全部候选模型判为局部相反")
        if hard_violation_share is not None and hard_violation_share > float(g["r8_hard_violation_release"]):
            bits.append(f"折外预测越过物理硬约束的比例 {hard_violation_share * 100:.1f}%")
        return GateResult("R8", RELEASE, det, g["r8_hard_violation_release"], "；".join(bits) + "。",
                          "模型与已确立的物理规律不一致。", "请检查数据与特征，或补充覆盖该规律的实验。", det)
    if warn:
        return GateResult("R8", WARN, det, None, "物理一致性提示：" + "、".join(warn) + "。",
                          "部分规律在模型中不一致。", "解读相关特征的影响方向时请谨慎。", det)
    if not rule_results and hard_violation_share is None:
        return GateResult("R8", UNTESTED, None, None, "没有可检验的物理规律。", "", "")
    return GateResult("R8", PASS, det, None, "物理一致性检查通过" +
                      ("；经验假设只报告不约束：" + "、".join(report) if report else "") + "。", "", "", det)


# ---------------------------------------------------------------- 可信度等级（第 7.2 节）
GRADE_TEXT = {"A": "内部验证表现良好，论文结论仍需独立验证", "B": "可以使用，但必须注明局限", "C": "只能看趋势，不要当作定量结论",
              "D": "数据还不够给出可靠结果"}


def grade(gates: list, tier: str, nested_done: bool, optimism_se: float | None, r3_delta: float | None,
          cross_source_ratio: float | None, overridden: list, policy) -> dict:
    lv = {g.gate: g.level for g in gates}
    unreleased = [g.gate for g in gates if g.level == RELEASE and g.gate not in overridden]
    reasons = []
    if any(v == HARD for v in lv.values()) or unreleased:
        letter = "D"
        reasons.append("存在硬拦截" if any(v == HARD for v in lv.values()) else "有未放行项：" + "、".join(unreleased))
    else:
        c_cond = []
        if tier == "T1":
            c_cond.append("处于 T1 极小样本档")
        if r3_delta is not None and r3_delta < float(policy["gates"]["r3_warn"]):
            c_cond.append(f"相对朴素基线只好 {r3_delta * 100:.0f}%")
        if cross_source_ratio is not None and cross_source_ratio > float(policy["grade"]["c_cross_source_ratio"]):
            c_cond.append("跨来源误差比来源内高 50% 以上")
        if c_cond:
            letter = "C"
            reasons += c_cond
        else:
            a_ok = ((tier in ("T3", "T4")) or (tier == "T2" and nested_done)) and \
                lv.get("R4") == PASS and (optimism_se is not None and optimism_se < 1.0) and not overridden
            if a_ok and not any(lv.get(x) == WARN for x in ("R5", "R6", "R7")):
                letter = "A"
            else:
                letter = "B"
                if lv.get("R4") != PASS:
                    reasons.append("区间覆盖率未检验或未达标")
                if optimism_se is None:
                    reasons.append("未执行嵌套验证")
                elif optimism_se >= 1.0:
                    reasons.append("嵌套选择乐观度不小于一个标准误")
                for x in ("R5", "R6", "R7"):
                    if lv.get(x) == WARN:
                        reasons.append(f"{x} 有警告")
                if tier == "T2" and not nested_done:
                    reasons.append("T2 档未做嵌套验证")
    if overridden and letter in ("A", "B"):
        letter = "B"
        label = "B（研究者覆盖）"
    else:
        label = letter
    return {"grade": letter, "label": label, "text": GRADE_TEXT[letter], "reasons": reasons}


def how_to_climb(letter, tier, G, policy, nested_done: bool = False):
    from ..policy import groups_needed_for_next
    nxt = groups_needed_for_next(tier, G, policy)
    tips = []
    if nxt:
        tips.append(f"再补 {nxt[1]} 个独立批次可进入 {nxt[0]} 档")
    if letter in ("B", "C") and not nested_done:
        tips.append("在引导模式下运行可执行嵌套验证，实测区间覆盖率")
    if letter == "D":
        tips.append("修正体检报告中「必须处理」的问题，或补测后用同一协议重跑")
    return tips


def effective_grade(r: dict, overridden_gates: list | set, policy=None) -> dict:
    """结合账本追加的研究者放行记录（overrides）动态重算目标当前生效的可信度等级。"""
    base_g = dict(r.get("grade") or {})
    ov = [str(x) for x in (overridden_gates or [])]
    if not ov or r.get("blocked"):
        return base_g
    from ..policy import load_policy
    P = policy or load_policy()
    gates_raw = r.get("gates") or []
    g_objs = [g if isinstance(g, GateResult) else GateResult(str(g.get("gate", "")), str(g.get("level", "")))
              for g in gates_raw]
    tier = str(r.get("tier") or "T1")
    nested_info = r.get("nested") or {}
    nested_done = bool(nested_info.get("metrics") or nested_info.get("coverage") or nested_info.get("done"))
    r3_g = next((g for g in gates_raw if isinstance(g, dict) and g.get("gate") == "R3"), None)
    r3_delta = (r3_g.get("details") or {}).get("delta") if r3_g else None
    cross_ratio = (r.get("cross_source") or {}).get("ratio")
    # 有研究者覆盖时 grade() 内部已限制最高为 B（研究者覆盖），optimism_se 仅影响 A 档判定
    gr = grade(g_objs, tier, nested_done, None, r3_delta, cross_ratio, ov, P)
    gr["climb"] = how_to_climb(gr["grade"], tier, int(r.get("G") or 0), P, nested_done=nested_done)
    return gr
