# -*- coding: utf-8 -*-
"""拦截诊断书（规范第 7.1 节）：硬拦截或未放行时不输出拟合图和预测图，改为四段式诊断书。

1. 卡在哪道门：实测值与阈值；2. S2 体检已确认的事实；3. 补测建议（还差几个独立批次；
在工艺边界内用最大最小距离设计给出距已有实验点最远的补测坐标；必须同步记录的协变量）；
4. 补齐后用同一协议重跑的说明。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .policy import groups_needed_for_next


def maximin_points(existing: pd.DataFrame, bounds: dict, n: int, seed: int, n_pool: int = 4000) -> pd.DataFrame:
    cols = [c for c in bounds if bounds[c].get("min") is not None and bounds[c].get("max") is not None]
    if not cols or n <= 0:
        return pd.DataFrame()
    from scipy.stats import qmc
    lo = np.array([float(bounds[c]["min"]) for c in cols])
    hi = np.array([float(bounds[c]["max"]) for c in cols])
    span = np.where(hi > lo, hi - lo, 1.0)
    k = max(int(n_pool), 1)
    m = (k - 1).bit_length()
    pool = qmc.Sobol(d=len(cols), scramble=True, seed=seed).random_base2(m)[:k]
    E = existing.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
    E = (E - lo) / span if len(E) else np.zeros((0, len(cols)))
    chosen = []
    ref = E
    for _ in range(n):
        if len(ref):
            d = np.sqrt(((pool[:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)
        else:
            d = np.ones(len(pool))
        i = int(np.argmax(d))
        chosen.append(pool[i])
        ref = np.vstack([ref, pool[i]]) if len(ref) else pool[i:i + 1]
    P = lo + np.asarray(chosen) * span
    out = pd.DataFrame(P, columns=cols)
    out.insert(0, "补测编号", [f"S{j + 1:02d}" for j in range(len(out))])
    return out


def _fmt_fact(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.4g}" if np.isfinite(v) else "—"
    return str(v)


def _col_zh_header(col: str) -> str:
    if col == "补测编号":
        return col
    try:
        from ..paper_v3 import Names
        nm = Names("zh")
        u = nm.unit(col)
        zh = nm.name(col)
        return f"{zh} ({u})" if (u and u not in zh) else zh
    except Exception:  # noqa: BLE001
        return col


def build(target, gate_results, facts: dict, tier, G, policy, *, existing=None, bounds=None,
          must_record=None, seed=0, n_points=6) -> dict:
    blocking = [g for g in gate_results if g.level in ("hard", "release")]
    sec1 = [{"门": g.gate, "判定": g.verdict, "实测": g.measured, "阈值": g.threshold, "说明": g.text}
            for g in blocking]
    nxt = groups_needed_for_next(tier, G, policy)
    sec3 = {"next_tier": nxt[0] if nxt else None, "groups_needed": nxt[1] if nxt else 0,
            "must_record": list(must_record or [])}
    if existing is not None and bounds:
        pts = maximin_points(existing, bounds, n_points, seed)
        sec3["points"] = pts.to_dict(orient="records")
    sec4 = (f"补齐后用同一协议重跑：将进入 {nxt[0]} 档，"
            f"{'只能使用复杂度档 ≤ 2 的模型与基础模型，且必做嵌套验证' if nxt and nxt[0] == 'T1' else '可使用对应档位允许的全部模型'}。"
            if nxt else "补齐数据后用同一协议重跑。")
    tgt_zh = _col_zh_header(target)
    md = [f"# 拦截诊断书 · {tgt_zh}", "", "## 1. 卡在哪道门"]
    md += [f"- **{r['门']}（{r['判定']}）**：{r['说明']}" for r in sec1] or ["- 无"]
    md += ["", "## 2. 体检已确认的事实"]
    md += [f"- {k}：{_fmt_fact(v)}" for k, v in facts.items()]
    md += ["", "## 3. 补测建议"]
    if nxt:
        md.append(f"- 达到 {nxt[0]} 档还差 **{nxt[1]}** 个独立批次。")
    if sec3.get("points"):
        cols = list(sec3["points"][0].keys())
        hdrs = [_col_zh_header(c) for c in cols]
        md.append("- 距已有实验点最远的补测坐标（最大最小距离设计，工艺边界内）：")
        md.append("")
        md.append("| " + " | ".join(hdrs) + " |")
        md.append("|" + "---|" * len(cols))
        for p in sec3["points"]:
            md.append("| " + " | ".join(f"{p[c]:.4g}" if isinstance(p[c], float) else str(p[c]) for c in cols) + " |")
    if sec3["must_record"]:
        md.append("- 必须同步记录的协变量：" + "、".join(_col_zh_header(c) for c in sec3["must_record"]))
    md += ["", "## 4. 补齐后怎么重跑", f"- {sec4}"]
    return {"target": target, "gates": sec1, "facts": facts, "supplement": sec3, "rerun": sec4,
            "markdown": "\n".join(md)}
