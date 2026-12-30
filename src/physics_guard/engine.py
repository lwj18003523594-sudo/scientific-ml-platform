# -*- coding: utf-8 -*-
"""PhysicsGuard —— 物理边界约束核心逻辑控制器。

一个 PhysicsGuard 实例 = 某研究模式下一套已编译、已版本化的物理规则。
它对平台所有「数据进出口」提供统一的物理判定：

  evaluate()        任意表格（实验/文献/CFD/模型预测）逐行逐约束判定 → GuardReport
  screen()          训练前数据筛查：硬约束违反行隔离（不删除，留档复核）
  guard_frame()     模型预测出口：小幅越界投影回边界 / 大幅越界或关系违反拦截 / 软约束标记
  audit_monotonic() 模型规律层审计：对训练好的三级链做有限差分敏感性检验

判定语义（三值逻辑）：满足 / 违反 / 不可检验（缺列、缺值、前提不成立、来源不适用）。
「不可检验」绝不当作「满足」计入通过率，也不当作「违反」触发拦截。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .spec import PASS, VIOLATE, UNTESTABLE, STATUS_ZH, EVIDENCE_ZH

# 行状态（严重度递增）
ROW_OK, ROW_FLAGGED, ROW_PROJECTED, ROW_REJECTED = "OK", "FLAGGED", "PROJECTED", "REJECTED"
_ROW_RANK = {ROW_OK: 0, ROW_FLAGGED: 1, ROW_PROJECTED: 2, ROW_REJECTED: 3}
ROW_STATUS_ZH = {ROW_OK: "物理边界内", ROW_FLAGGED: "软约束异常（需复核）",
                 ROW_PROJECTED: "已投影回物理边界", ROW_REJECTED: "已拦截：违反物理硬约束"}

_ORIGIN_MAP = {"experimental": "experimental", "experiment": "experimental", "exp": "experimental",
               "literature": "literature", "literature_reported": "literature",
               "cfd": "cfd", "simulation": "cfd", "sim": "cfd", "cae_simulation": "cfd",
               "model_prediction": "model", "optimization_candidate": "model", "model": "model",
               "derived_proxy": "model"}


def normalize_source(v, default="experimental"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    s = str(v).strip().lower()
    if s in ("", "nan", "none"):
        return default
    return _ORIGIN_MAP.get(s, default)


@dataclass
class GuardReport:
    """一次判定的完整结果（矩阵 + 汇总 + 规则版本）。"""
    status: pd.DataFrame              # 行 × 约束：1/0/-1
    margin: pd.DataFrame              # 行 × 约束：越界量
    constraints: list
    version: str
    mode_id: str
    sources: pd.Series = field(default=None)

    @property
    def summary(self):
        rows = []
        for c in self.constraints:
            st = self.status[c.id]
            mg = self.margin[c.id]
            viol_idx = list(st.index[st == VIOLATE])
            rows.append({
                "约束编号": c.id, "名称": c.name, "类型": c.kind, "层级": c.layer,
                "强度": "硬" if c.severity == "hard" else "软",
                "证据等级": EVIDENCE_ZH.get(c.evidence_level, c.evidence_level),
                "约束表达": c.describe(),
                "满足": int((st == PASS).sum()), "违反": int((st == VIOLATE).sum()),
                "不可检验": int((st == UNTESTABLE).sum()),
                "最大越界量": float(np.nanmax(mg.to_numpy())) if (st == VIOLATE).any() else 0.0,
                "违反行(前10)": ", ".join(str(i) for i in viol_idx[:10]),
                "物理依据": c.basis,
            })
        return pd.DataFrame(rows)

    def row_flags(self):
        """每行：hard_violation / soft_violation / ok / untestable。"""
        hard = [c.id for c in self.constraints if c.severity == "hard"]
        soft = [c.id for c in self.constraints if c.severity == "soft"]
        out = pd.Series("untestable", index=self.status.index, dtype=object)
        any_tested = (self.status != UNTESTABLE).any(axis=1)
        out[any_tested] = "ok"
        if soft:
            out[(self.status[soft] == VIOLATE).any(axis=1)] = "soft_violation"
        if hard:
            out[(self.status[hard] == VIOLATE).any(axis=1)] = "hard_violation"
        return out

    def violations_long(self):
        """长表：每条违反一行（行号、约束、越界量、依据），供导出与界面展示。"""
        recs = []
        cmap = {c.id: c for c in self.constraints}
        for cid in self.status.columns:
            st = self.status[cid]
            for idx in st.index[st == VIOLATE]:
                c = cmap[cid]
                recs.append({"行": idx, "约束编号": cid, "名称": c.name,
                             "强度": "硬" if c.severity == "hard" else "软",
                             "约束表达": c.describe(),
                             "越界量": float(self.margin.at[idx, cid]),
                             "来源": None if self.sources is None else self.sources.get(idx),
                             "物理依据": c.basis})
        return pd.DataFrame(recs)

    def counts(self):
        st = self.status.to_numpy()
        hard = np.array([c.severity == "hard" for c in self.constraints], dtype=bool)
        return {"n_rows": int(st.shape[0]), "n_constraints": int(st.shape[1]),
                "n_checks": int((st != UNTESTABLE).sum()),
                "n_violations": int((st == VIOLATE).sum()),
                "n_hard_violations": int((st[:, hard] == VIOLATE).sum()) if hard.any() else 0,
                "n_rows_hard_violation": int((self.row_flags() == "hard_violation").sum()),
                "rule_version": self.version}


class PhysicsGuard:
    def __init__(self, rows, monotonic, constants, mode_id, version, issues=(), untestable=()):
        self.constraints = list(rows)
        self.monotonic = list(monotonic)
        self.constants = dict(constants)
        self.mode_id = mode_id
        self.version = version
        self.config_issues = list(issues)
        self.untestable_by_schema = list(untestable)
        self.scales = {}

    def __repr__(self):
        return (f"PhysicsGuard(mode={self.mode_id}, version={self.version}, "
                f"row_constraints={len(self.constraints)}, monotonic={len(self.monotonic)})")

    # ------------------------------------------------------------ 尺度（投影容差）
    def fit_scales(self, df=None, bundle=None):
        """估计各变量的尺度 σ（投影只允许 ≤ max_projection_sigma·σ 的小幅越界）。

        优先使用训练数据真实值；无数据时退回 bundle 内全链 CV 的 OOF 预测。
        """
        scales = {}
        frames = []
        if df is not None:
            frames.append(df)
        if bundle is not None:
            pg = bundle.get("physics_guard") or {}
            scales.update(pg.get("scales") or {})
            oof = ((bundle.get("chain_cv") or {}).get("oof_predictions") or {})
            frames += [v for v in oof.values() if isinstance(v, pd.DataFrame)]
        for f in frames:
            for c in f.columns:
                if c in scales:
                    continue
                s = pd.to_numeric(f[c], errors="coerce").dropna()
                if len(s) >= 3 and s.std(ddof=1) > 0:
                    scales[c] = float(s.std(ddof=1))
        self.scales = scales
        return self

    # ------------------------------------------------------------ 判定
    def _row_sources(self, df, source):
        if source is not None:
            return pd.Series(normalize_source(source), index=df.index, dtype=object)
        if "data_origin" in df.columns:
            return df["data_origin"].map(normalize_source).astype(object)
        return pd.Series("experimental", index=df.index, dtype=object)

    def evaluate(self, df, *, source=None, layers=None, constraints=None):
        """逐行逐约束判定。source 为 None 时按 data_origin 列逐行识别证据来源。"""
        cons = constraints if constraints is not None else self.constraints
        if layers:
            cons = [c for c in cons if c.layer in layers]
        src = self._row_sources(df, source)
        st = pd.DataFrame(index=df.index)
        mg = pd.DataFrame(index=df.index)
        for c in cons:
            res = c.evaluate(df)
            s = res["status"].copy()
            applicable = src.isin(c.applies_to).to_numpy()
            s[~applicable] = UNTESTABLE
            st[c.id] = s
            m = res["margin"].copy()
            m[~applicable] = np.nan
            mg[c.id] = m
        return GuardReport(st, mg, list(cons), self.version, self.mode_id, src)

    # ------------------------------------------------------------ 训练前筛查
    def screen(self, df, *, source=None):
        """硬约束违反行 → 隔离区（附原因）；其余行进入训练。返回 (clean, quarantine, report)。

        科研铁律：隔离 ≠ 删除。隔离行完整保留并导出，供人工复核（常见原因：单位混用、
        录入错位、传感器故障）；复核修正后可重新纳入。
        """
        rep = self.evaluate(df, source=source)
        flags = rep.row_flags()
        bad = flags == "hard_violation"
        q = df.loc[bad].copy()
        if len(q):
            vl = rep.violations_long()
            vl = vl[vl["强度"] == "硬"]
            reasons = vl.groupby("行")["约束编号"].apply(lambda s: "、".join(s))
            q.insert(0, "隔离原因(约束编号)", reasons.reindex(q.index).to_numpy())
        return df.loc[~bad].copy(), q, rep

    # ------------------------------------------------------------ 预测出口
    def guard_frame(self, frame, *, source="model"):
        """对模型预测表（输入 + 各层预测，列名不带 pred_ 前缀）施加物理边界。

        处置顺序：
          ① 输入层硬约束违反 → 拦截（输入工况本身物理不可行，预测无意义）；
          ② bound + project：越界量 ≤ max_projection_sigma·σ → 投影回边界并记录；
             越界更大 → 拦截（模型已在此区域失效，投影只会掩盖问题）；
          ③ 在投影后的数值上判定 relation / identity：硬约束违反 → 按 on_prediction 拦截或标记；
          ④ 软约束违反 → 标记，需复核。
        返回 (guarded_frame, row_status, notes, adjustments, report)。
        """
        out = frame.copy()
        status = pd.Series(ROW_OK, index=frame.index, dtype=object)
        notes = {i: [] for i in frame.index}
        adj = []

        def _bump(idx, new, note):
            for i in idx:
                if _ROW_RANK[new] > _ROW_RANK[status.at[i]]:
                    status.at[i] = new
                notes[i].append(note)

        bounds = [c for c in self.constraints if c.kind == "bound" and "model" in c.applies_to]
        others = [c for c in self.constraints if c.kind != "bound" and "model" in c.applies_to]
        rep1 = self.evaluate(out, source=source, constraints=bounds)
        for c in bounds:
            st = rep1.status[c.id].to_numpy()
            viol = st == VIOLATE
            if not viol.any():
                continue
            idx = frame.index[viol]
            margin = rep1.margin[c.id].to_numpy()[viol]
            if c.severity == "soft" or c.on_prediction == "flag":
                _bump(idx, ROW_FLAGGED, f"{c.id} {c.name}：越界 {np.nanmax(margin):.4g}")
                continue
            if c.layer == "input" or c.on_prediction == "reject":
                _bump(idx, ROW_REJECTED, f"{c.id} {c.name}（{c.describe()}）")
                continue
            sigma = self.scales.get(c.var)
            allowed = (c.max_projection_sigma * sigma) if sigma else 0.0
            for i, m in zip(idx, margin):
                orig = float(pd.to_numeric(pd.Series([out.at[i, c.var]]), errors="coerce").iloc[0])
                if sigma and m <= allowed:
                    newv = orig
                    if c.min is not None and orig < c.min:
                        newv = c.min
                    if c.max is not None and orig > c.max:
                        newv = c.max
                    out.at[i, c.var] = newv
                    adj.append({"行": i, "变量": c.var, "原预测值": orig, "投影后": newv,
                                "约束编号": c.id, "越界量": float(m),
                                "允许投影上限": float(allowed)})
                    _bump([i], ROW_PROJECTED,
                          f"{c.id}：{c.var} 预测 {orig:.4g} 越界 {m:.3g}（≤{c.max_projection_sigma}σ），"
                          f"已投影至 {newv:g}")
                else:
                    why = (f"超过 {c.max_projection_sigma}σ={allowed:.3g}" if sigma
                           else "无训练尺度，无法判断是否小幅越界")
                    _bump([i], ROW_REJECTED,
                          f"{c.id}：{c.var} 预测 {orig:.4g} 越界 {m:.3g}（{why}），模型在此工况已失效")
        rep2 = self.evaluate(out, source=source, constraints=others)
        for c in others:
            st = rep2.status[c.id].to_numpy()
            viol = st == VIOLATE
            if not viol.any():
                continue
            idx = frame.index[viol]
            if c.severity == "soft" or c.on_prediction == "flag":
                _bump(idx, ROW_FLAGGED, f"{c.id} {c.name}（{c.describe()}）")
            else:
                _bump(idx, ROW_REJECTED, f"{c.id} {c.name}（{c.describe()}）")
        st_all = pd.concat([rep1.status, rep2.status], axis=1)
        mg_all = pd.concat([rep1.margin, rep2.margin], axis=1)
        report = GuardReport(st_all, mg_all, bounds + others, self.version, self.mode_id,
                             rep1.sources)
        notes_s = pd.Series({i: "；".join(v) for i, v in notes.items()}, dtype=object)
        return out, status, notes_s, pd.DataFrame(adj), report

    # ------------------------------------------------------------ 规律层审计
    def audit_monotonic(self, bundle, df, schema, *, n_points=60, rel_step=0.10, seed=42):
        """对三级链做有限差分敏感性检验：x 增加一个小步长时 y 的变化方向是否符合物理方向。

        - x 是模型输入（结构/工艺/材料）→ 端到端：两次 predict_chain，检验整条链；
        - x 是上游状态（如 jet_temperature_K → porosity_pct）→ 层级：扰动该层设计矩阵中的 pred_x；
        - 采样点取自事实行（model_prediction / optimization_candidate 行不参与）。
        与 L4（Spearman + PDP）的区别：L4 看「平均斜率符号」，这里看「逐点方向一致率」，
        能发现局部反向（例如高电流区射流温度预测下降）。
        """
        from ..model_chain import predict_chain
        from ..physics_check import _layer_design_matrix, _locate_target_model, _fact_rows

        facts = _fact_rows(df)
        rng = np.random.default_rng(seed)
        if len(facts) > n_points:
            facts = facts.iloc[np.sort(rng.choice(len(facts), n_points, replace=False))]
        inputs = list(bundle.get("x_cols") or []) + list(bundle.get("material_cols") or [])
        dom = bundle.get("training_domain") or {}
        out = []
        for r in self.monotonic:
            rec = {"规律编号": r.id, "规律": r.describe(), "证据等级": EVIDENCE_ZH.get(r.evidence_level),
                   "训练强制": bool(r.enforce_in_training), "检验方式": "—", "n": 0,
                   "同向": 0, "反向": 0, "不敏感": 0, "反向率": None, "判定": "不可检验",
                   "说明": "", "物理依据": r.basis}
            y = r.y
            layer, model, _ = _locate_target_model(bundle, y)
            in15 = y in (bundle.get("stage15_models") or {}) and \
                (bundle.get("stage15_kind") or {}).get(y) == "regression"
            try:
                if r.x in inputs and (layer or in15) and r.x in dom and len(facts):
                    base = facts.reindex(columns=inputs).apply(pd.to_numeric, errors="coerce")
                    base = base.fillna({c: dom[c]["median"] for c in dom if c in base.columns})
                    lo, hi = dom[r.x]["min"], dom[r.x]["max"]
                    step = rel_step * (hi - lo)
                    if step <= 0:
                        rec["说明"] = f"{r.x} 在训练数据中无变化，无法检验"
                        out.append(rec)
                        continue
                    x0 = base[r.x].to_numpy(float)
                    delta = np.where(x0 + step <= hi, step, -step)
                    pert = base.copy()
                    pert[r.x] = x0 + delta
                    y0 = _pick(predict_chain(base, bundle, return_uncertainty=False,
                                             return_melting=True), y)
                    y1 = _pick(predict_chain(pert, bundle, return_uncertainty=False,
                                             return_melting=True), y)
                    slope = (y1 - y0) / delta
                    rec["检验方式"] = "端到端（整条三级链）"
                elif layer and f"pred_{r.x}" in (bundle.get(f"{layer}_features") or []):
                    X = _layer_design_matrix(facts, schema, bundle, layer)
                    X = X.reindex(columns=bundle[f"{layer}_features"])
                    f = f"pred_{r.x}"
                    col = pd.to_numeric(X[f], errors="coerce")
                    if col.notna().sum() < 5 or col.max() <= col.min():
                        rec["说明"] = f"{f} 的折外预测不足或无变化"
                        out.append(rec)
                        continue
                    step = rel_step * float(col.max() - col.min())
                    Xv = X.loc[col.notna()]
                    x0 = Xv[f].to_numpy(float)
                    delta = np.where(x0 + step <= float(col.max()), step, -step)
                    Xp = Xv.copy()
                    Xp[f] = x0 + delta
                    slope = (np.asarray(model.predict(Xp), float) -
                             np.asarray(model.predict(Xv), float)) / delta
                    rec["检验方式"] = f"层级（{layer}，扰动 {f}）"
                else:
                    rec["说明"] = (f"{y} 无对应模型" if not (layer or in15)
                                 else f"{r.x} 不是 {y} 所在层的模型输入")
                    out.append(rec)
                    continue
            except Exception as e:  # noqa: BLE001
                rec["说明"] = f"检验失败：{type(e).__name__}: {e}"
                out.append(rec)
                continue
            slope = np.asarray(slope, float)
            slope = slope[np.isfinite(slope)]
            scale = self.scales.get(y) or 1.0
            tol = 1e-6 * scale
            same = int((slope * r.dir > tol).sum())
            opp = int((slope * r.dir < -tol).sum())
            flat = int(len(slope) - same - opp)
            n = len(slope)
            rec.update({"n": n, "同向": same, "反向": opp, "不敏感": flat,
                        "反向率": round(opp / n, 4) if n else None})
            if n == 0:
                rec["判定"] = "不可检验"
            elif same == 0 and opp == 0:
                rec["判定"] = "不敏感"
                rec["说明"] = "模型输出对该输入不敏感（证据不足，不能判为符合）"
            elif opp / n <= r.max_violation_rate:
                rec["判定"] = "符合"
            else:
                rec["判定"] = "违反"
                rec["说明"] = (f"反向率 {opp / n:.0%} 超过允许上限 {r.max_violation_rate:.0%}："
                             "模型在部分工况学到了与物理方向相反的局部规律")
            out.append(rec)
        return pd.DataFrame(out)


def _pick(pred_tuple, y):
    states, defects, perf, unc, melt = pred_tuple
    for t in (states, defects, perf, melt.get("continuous") if melt else None):
        if t is not None and y in getattr(t, "columns", []):
            return t[y].to_numpy(float)
    raise KeyError(y)
