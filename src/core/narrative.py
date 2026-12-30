# -*- coding: utf-8 -*-
"""选择说明（规范第 5.7 节）与结论卡（第 8.7 节）的固定模板。

不使用大语言模型自由发挥：每句话来自固定模板，所有数字经 ``Facts`` 登记后写入账本
（E8：结论卡与选择说明中的每个数字都能在账本中找到）。文本生成后用 V2.1
``figure_analysis`` 的禁用词表自检（无检验支撑的「显著」、绝对化措辞一律不得出现）。
"""
from __future__ import annotations

import math
import re

from ..figure_analysis import _ABSOLUTE_WORDS, _FORBIDDEN_STAT


class Facts:
    """数字登记处：fmt() 返回的字符串与登记值一一对应。"""

    def __init__(self):
        self.items: dict[str, dict] = {}

    def fmt(self, key: str, value, digits: int = 3, unit: str = "") -> str:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            text = "—"
        elif isinstance(value, int) and not isinstance(value, bool):
            text = str(value)
        else:
            v = float(value)
            text = f"{v:.{digits}g}" if abs(v) < 1e5 else f"{v:.4e}"
        self.items[key] = {"value": value if not isinstance(value, float) else float(value),
                           "text": text, "unit": unit}
        return text

    def pct(self, key: str, value, digits: int = 1) -> str:
        text = "—" if value is None or not math.isfinite(float(value)) else f"{float(value) * 100:.{digits}f}"
        self.items[key] = {"value": None if value is None else float(value), "text": text, "unit": "%"}
        return text

    def to_dict(self):
        return dict(self.items)


_NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def numbers_in(text: str) -> list:
    return _NUM.findall(text)


def lint(text: str) -> list:
    """禁用词自检；返回命中的禁用词（应为空）。"""
    hits = [w for w in _ABSOLUTE_WORDS if w in text]
    hits += [w for w in _FORBIDDEN_STAT if w in text]
    return hits


def selection_text(dec, results: dict, labels: dict, task: str, unit: str, facts: Facts,
                   ensemble: dict | None, target: str) -> str:
    key = "RMSE" if task == "regression" else "Brier"
    champ = dec.champion
    best = dec.best
    lines = []
    lab = lambda c: labels.get(c, c)  # noqa: E731
    cl = facts.fmt(f"{target}.sel.champion_loss", results[champ].loss)
    if dec.dual:
        a, b = dec.dual
        la = facts.fmt(f"{target}.sel.dual_a_loss", results[a].loss)
        lb = facts.fmt(f"{target}.sel.dual_b_loss", results[b].loss)
        same_tier = int(results[a].tier) == int(results[b].tier) and (b in dec.tie_set)
        if same_tier:
            lines.append(f"双推荐：{lab(a)} 与 {lab(b)}。两者复杂度相同，{key} 分别为 {la} 与 {lb}{unit}，"
                         "差距在误差范围内，平台不强行二选一。")
        else:
            ta = facts.fmt(f"{target}.sel.dual_a_tier", int(results[a].tier))
            tb = facts.fmt(f"{target}.sel.dual_b_tier", int(results[b].tier))
            lines.append(f"双推荐：{lab(a)}（复杂度档 {ta}，{key} {la}{unit}）与 {lab(b)}（复杂度档 {tb}，{key} {lb}{unit}）。"
                         "换种稳定性检验显示冠军对随机种子敏感，因此将主要竞争者一并推荐，供交叉参考。")
    else:
        lines.append(f"选择了{lab(champ)}（{key} {cl}{unit}）。")
    if best != champ:
        bl = facts.fmt(f"{target}.sel.best_loss", results[best].loss)
        nse = facts.fmt(f"{target}.sel.best_gap_se", abs(dec.diffs[champ]["n_se"]), 2)
        t1 = facts.fmt(f"{target}.sel.champion_tier", int(results[champ].tier))
        t2 = facts.fmt(f"{target}.sel.best_tier", int(results[best].tier))
        lines.append(f"它与得分最高的{lab(best)}差距在误差范围内（{key} {cl} 对 {bl}{unit}，"
                     f"差距为 {nse} 个标准误，不超过 1 个），但更简单（复杂度档 {t1} 对 {t2}）。")
    elif len(dec.tie_set) > 1:
        nt = facts.fmt(f"{target}.sel.tie_size", int(len(dec.tie_set)))
        lines.append(f"它的得分最低；并列集中共有 {nt} 个模型，其中它的复杂度档最低或损失最低。")
    for c in dec.ranking:
        if c in dec.tie_set or c == champ or c in dec.dual:
            continue
        nse = facts.fmt(f"{target}.sel.{c}.gap_se", dec.diffs[c]["n_se"], 2)
        lines.append(f"未选{lab(c)}：在你的分组划分上它的误差高出 {nse} 个标准误。")
    for c in dec.tie_set:
        if c in (champ, *dec.dual):
            continue
        tc = facts.fmt(f"{target}.sel.{c}.tier", int(results[c].tier))
        lines.append(f"未选{lab(c)}：与最优者并列，但复杂度更高（档 {tc}）或损失更高。")
    for c in dec.removed_by_physics:
        lines.append(f"{lab(c)} 违反第一性原理单调规律，被移出并列集。")
    for c, r in results.items():
        if r.status != "ok":
            lines.append(f"{lab(c)} 未参与排名：{r.reason}。")
    if dec.significance:
        p = facts.fmt(f"{target}.sel.p_value", dec.significance.get("p"), 3)
        test = "校正重抽样 t 检验" if dec.significance.get("test") == "corrected_t" else "Wilcoxon 符号秩检验"
        lines.append(f"事先指定的唯一检验（损失前两名，{test}）p = {p}。")
    if ensemble:
        if ensemble.get("adopt"):
            lines.append("采用了并列集成：嵌套验证中集成的损失比单个冠军低至少一个标准误。")
        elif ensemble.get("used_in_folds"):
            lines.append("未采用并列集成：嵌套验证中集成没有比单个冠军低一个标准误以上。")
    text = "".join(lines)
    return text


def conclusion_card(ctx: dict, facts: Facts) -> dict:
    """ctx 需包含：target, label, unit, grade(dict), n_batches, n_samples, rmse, half_width, coverage,
    nominal, delta, rmax, top_features[(name, dir)], boundary[str], next_tips[str], selection(str), demo(bool)。"""
    t = ctx["target"]
    u = ctx.get("unit") or ""
    g = ctx["grade"]
    head = f"可信度 {g['label']}：{g['text']}"
    nb = facts.fmt(f"{t}.card.n_batches", int(ctx["n_batches"]))
    lines = []
    if g["grade"] == "D":
        lines.append(f"在这 {nb} 个独立批次的数据上，平台还不能给出可靠的「{ctx['label']}」预测。")
    else:
        err = facts.fmt(f"{t}.card.rmse", ctx["rmse"], 3)
        s = f"在这 {nb} 个独立批次覆盖的工艺范围内，预测「{ctx['label']}」的典型误差约 ±{err}{u}"
        if ctx.get("half_width") is not None:
            hw = facts.fmt(f"{t}.card.half_width", ctx["half_width"], 3)
            nom = facts.pct(f"{t}.card.nominal", ctx.get("nominal", 0.9), 0)
            s += f"；约 {nom}% 的新批次实验会落在预测值 ±{hw}{u} 之内"
            if ctx.get("coverage") is not None:
                cv = facts.pct(f"{t}.card.coverage", ctx["coverage"], 1)
                s += f"（嵌套验证实测 {cv}%）"
        lines.append(s + "。")
    if ctx.get("delta") is not None:
        d = facts.pct(f"{t}.card.delta", ctx["delta"], 0)
        lines.append(f"比「永远猜平均值」的误差小 {d}%。")
    if ctx.get("rmax") is not None:
        rm = facts.fmt(f"{t}.card.rmax", ctx["rmax"], 2)
        lines.append(f"按重复测量的离散程度估算，这批数据最多能做到 R² ≈ {rm}。")
    tops = ctx.get("top_features") or []
    if tops:
        def _dir_note(d):
            if d is None:
                return "类别特征，不同类别间存在差异"
            return "增大时结果上升" if d > 0 else ("增大时结果下降" if d < 0 else "方向不定")
        parts = [f"{n}（{_dir_note(d)}）" for n, d in tops[:3]]
        lines.append("最重要的输入：" + "、".join(parts) + "。这是模型学到的关联，不是因果。")
    if ctx.get("boundary"):
        lines.append("什么时候不可信：" + "；".join(ctx["boundary"][:3]) + "，这些区域的预测是外推。")
    if ctx.get("next_tips"):
        lines.append("下一步：" + "；".join(ctx["next_tips"][:3]) + "。")
    if ctx.get("demo"):
        lines.insert(0, "【演示数据】仅用于软件功能验证，不得用于科研结论。")
    body = "\n".join(f"- {l}" for l in lines)
    return {"headline": head, "lines": lines, "selection": ctx.get("selection", ""),
            "markdown": f"### {head}\n\n{body}\n\n**选择说明**：{ctx.get('selection', '')}\n"}
