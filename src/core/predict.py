# -*- coding: utf-8 -*-
"""预测（规范第 8.8 节、第 6 节、R7）：只经签名 .mlpkg 加载；输出「预测值 ± 区间」、适用域状态与物理硬边界核验。"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import pandas as pd
import yaml

from . import gates as GT
from . import models as M
from .packages import load_package
from .policy import ROOT, load_policy
from .uncertainty import CVPlus


@lru_cache(maxsize=1)
def _hard_target_bounds() -> dict[str, tuple[float | None, float | None]]:
    """从 config/physics_constraints.yaml 与 config/domains/*.yaml 读取各物理量的硬定义域上下界。"""
    out: dict[str, tuple[float | None, float | None]] = {}

    def _collect(raw_list: list, consts: dict[str, float], default_sev: str = "hard") -> None:
        for raw in raw_list or []:
            if not isinstance(raw, dict) or raw.get("kind") != "bound":
                continue
            sev = raw.get("severity", default_sev)
            if sev != "hard":
                continue
            var = raw.get("var")
            if not var:
                continue
            lo = raw.get("min")
            hi = raw.get("max")
            lo_f = float(consts[lo]) if isinstance(lo, str) and lo in consts else (float(lo) if lo is not None else None)
            hi_f = float(consts[hi]) if isinstance(hi, str) and hi in consts else (float(hi) if hi is not None else None)
            cur_lo, cur_hi = out.get(var, (None, None))
            if lo_f is not None:
                cur_lo = lo_f if cur_lo is None else max(cur_lo, lo_f)
            if hi_f is not None:
                cur_hi = hi_f if cur_hi is None else min(cur_hi, hi_f)
            out[var] = (cur_lo, cur_hi)

    p = ROOT / "config" / "physics_constraints.yaml"
    if p.exists():
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        consts = {k: float(v) for k, v in (cfg.get("constants") or {}).items()}
        defaults = cfg.get("defaults") or {}
        _collect(cfg.get("constraints") or [], consts, defaults.get("severity", "hard"))

    dom_dir = ROOT / "config" / "domains"
    if dom_dir.is_dir():
        for dp in sorted(dom_dir.glob("*.yaml")):
            try:
                dcfg = yaml.safe_load(dp.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                continue
            _collect(dcfg.get("physics_constraints") or [], {}, "hard")
            for col, bnd in (dcfg.get("bounds") or {}).items():
                if isinstance(bnd, dict) and col not in out:
                    # 仅对非负绝对物理量（min >= 0 的目标输出如质量流量、绝对压力、绝对温度、马赫数）补充下界兜底
                    roles = dcfg.get("column_roles") or {}
                    if roles.get(col) == "target":
                        lo_v = float(bnd["min"]) if bnd.get("min") is not None else None
                        hi_v = float(bnd["max"]) if bnd.get("max") is not None else None
                        out[col] = (lo_v, hi_v)
    return out


class LoadedModel:
    def __init__(self, path, workspace=None):
        self.manifest, self.objs = load_package(path, workspace)
        self.path = path
        self.workspace = workspace
        if workspace and str(self.manifest.get("grade") or "").strip().upper().startswith("D") and self.manifest.get("run_id"):
            try:
                import json
                from pathlib import Path
                from .ledger import Ledger
                ws_p = Path(workspace)
                run_id = str(self.manifest["run_id"])
                led_p = ws_p / "ledger" / "ledger.sqlite"
                res_p = ws_p / "runs" / run_id / "results.json"
                if led_p.is_file() and res_p.is_file():
                    led = Ledger(led_p)
                    try:
                        ov = [o["gate"] for o in led.overrides(run_id) if o.get("target") == self.manifest.get("target")]
                    finally:
                        led.close()
                    if ov:
                        r_target = (json.loads(res_p.read_text(encoding="utf-8")) or {}).get(self.manifest.get("target"))
                        if isinstance(r_target, dict):
                            eff_g = GT.effective_grade(r_target, ov)
                            if eff_g.get("label"):
                                self.manifest = {**self.manifest, "grade": eff_g["label"]}
            except Exception:  # noqa: BLE001
                pass
        meta = self.objs.get("cvplus_meta")
        self.cvplus = None
        if meta is not None and self.objs.get("cvplus_fold_models"):
            fms = self.objs["cvplus_fold_models"]
            std_fns = None
            if meta["normalized"]:
                from .. import model_zoo as zoo
                spec = zoo.get(meta["spec_key"])
                std_fns = [(lambda X, _e=m: M.predict_std(spec, _e, X)) for m in fms]
            self.cvplus = CVPlus(np.asarray(meta["fold_of"]), np.asarray(meta["residuals"]), fms, meta["alpha"],
                                 meta["normalized"], std_fns)

    @property
    def target(self):
        return self.manifest["target"]

    def _target_bounds(self) -> tuple[float | None, float | None]:
        lo_b, hi_b = (None, None)
        if self.manifest.get("domain_guard_id") or self.manifest.get("domain","").removesuffix("-thermal-spray") in (
                "dapjet","aps","cascade","dual_anode","conventional_aps","literature"):
            lo_b, hi_b = _hard_target_bounds().get(self.target, (None, None))
        mb = self.manifest.get("target_hard_bounds")
        if isinstance(mb,(list,tuple)) and len(mb)==2:
            mb = dict(zip(("min","max"),mb))
        if isinstance(mb, dict):
            mlo = float(mb["min"]) if mb.get("min") is not None else None
            mhi = float(mb["max"]) if mb.get("max") is not None else None
            if mlo is not None:
                lo_b = mlo if lo_b is None else max(lo_b, mlo)
            if mhi is not None:
                hi_b = mhi if hi_b is None else min(hi_b, mhi)
        if (lo_b is not None and hi_b is not None and lo_b>hi_b) or any(
                x is not None and not np.isfinite(x) for x in (lo_b,hi_b)):
            raise ValueError("预测上下界冲突或非有限值，请核对模型包和本地配置。")
        return lo_b, hi_b

    def _prediction_guard(self):
        if not hasattr(self,"_cached_guard"):
            from .domain_config import load_domain
            key=self.manifest.get("domain","").removesuffix("-thermal-spray")
            self._cached_guard=None
            if key in ("generic","dapjet","dual_anode","conventional_aps","cascade","aps","literature"):
                self._cached_guard=load_domain(key).guard()
            elif self.manifest.get("domain_guard_id"):
                from ..physics_guard import load_guard
                self._cached_guard=load_guard(self.manifest["domain_guard_id"])
        return self._cached_guard

    def _X(self, frame: pd.DataFrame):
        fc = self.manifest["feature_contract"]
        mech_cols = list(fc.get("mechanistic_cols") or [])
        work = frame
        if len(frame) and fc.get("mechanistic_priors") and mech_cols:
            from .spray_evolution import compute_mechanistic_priors
            work, _ = compute_mechanistic_priors(frame.drop(columns=mech_cols,errors="ignore"))
        return M.prepare_X(work.reindex(columns=fc["features"]), fc["numeric"], fc["categorical"])

    def predict(self, frame: pd.DataFrame, policy=None) -> dict:
        policy = policy or load_policy()
        out = pd.DataFrame(index=frame.index)
        if len(frame) == 0:
            out["prediction"] = pd.Series(dtype=float if self.manifest["task"] == "regression" else object)
            if self.manifest["task"] == "regression" and self.cvplus is not None:
                out["lower"] = pd.Series(dtype=float)
                out["upper"] = pd.Series(dtype=float)
            out["domain"] = pd.Series(dtype=object)
            out["out_of_range_cols"] = pd.Series(dtype=object)
            out["physics_status"] = pd.Series(dtype=object)
            out["note"] = pd.Series(dtype=object)
            out["shown"] = pd.Series(dtype=bool)
            r7 = GT.r7_predict([], policy)
            return {"table": out, "r7": r7.to_dict(), "demo": bool(self.manifest.get("is_demo")),
                    "stores_training_data": bool(self.manifest.get("stores_training_data"))}
        if not frame.columns.is_unique:
            raise ValueError("预测表包含重名列。")
        frame = frame.replace([np.inf,-np.inf], np.nan)
        X = self._X(frame)
        # Fail closed per row. Do not treat a column of median fills as a measured condition.
        miss = X.isna() | X.astype("string").apply(lambda c:c.str.strip().eq("")).fillna(True)
        for c in self.manifest["feature_contract"]["numeric"]:
            miss[c] |= ~np.isfinite(pd.to_numeric(X[c], errors="coerce"))
        invalid = miss.any(axis=1).to_numpy(bool)
        final = self.objs.get("final") if "final" in self.objs else self.objs["estimator"]
        phys_notes = np.full(len(frame), "", dtype=object)
        phys_status = np.full(len(frame), "物理边界内", dtype=object)

        if self.manifest["task"] == "regression":
            raw_pred = np.asarray(final.predict(X), float)
            pred = raw_pred.copy()
            lo_b, hi_b = self._target_bounds()
            # Apply the same configured hard bounds, identities and relationships as the data doctor.
            guard=self._prediction_guard()
            if guard is not None:
                from ..physics_guard.engine import ROW_STATUS_ZH
                sigma=self.manifest.get("target_train_std")
                guard.scales={self.target:float(sigma)} if sigma and np.isfinite(sigma) and sigma>0 else {}
                context=frame.reset_index(drop=True).copy()
                # Ignore any other measured outcomes in a prediction upload.
                known=set(X.columns) | {c.var for c in guard.constraints if c.layer=="input" and c.kind=="bound"}
                context=context[[c for c in context if c in known]]
                context[self.target]=raw_pred
                guarded,status,notes,_,_=guard.guard_frame(context,source="model")
                pred=guarded[self.target].to_numpy(float,copy=True)
                phys_status=status.map(ROW_STATUS_ZH).to_numpy(object)
                phys_status[status.eq("REJECTED").to_numpy()]="越出物理硬边界"
                phys_notes=notes.reindex(context.index).fillna("").to_numpy(object)
            reject=~np.isfinite(pred)
            if lo_b is not None:
                reject |= pred<lo_b
            if hi_b is not None:
                reject |= pred>hi_b
            phys_status[reject]="越出物理硬边界"
            phys_notes[reject & (phys_notes=="")]="预测值无效或越出模型物理范围，已暂停展示。"
            out["prediction"] = pred
            if self.cvplus is not None:
                lo, hi, _ = self.cvplus.interval(X)
                lo = np.asarray(lo, float)
                hi = np.asarray(hi, float)
                # 预测不确定度区间同样不得突破第一性原理物理定义域（如负孔隙率或 >100% 熔融率）
                if lo_b is not None:
                    lo = np.maximum(lo, lo_b)
                    hi = np.maximum(hi, lo_b)
                if hi_b is not None:
                    lo = np.minimum(lo, hi_b)
                    hi = np.minimum(hi, hi_b)
                bad_interval=~np.isfinite(lo) | ~np.isfinite(hi) | (lo>hi)
                lo[bad_interval]=np.nan
                hi[bad_interval]=np.nan
                out["lower"], out["upper"] = lo, hi
        else:
            guard=self._prediction_guard()
            if guard is not None:
                from ..physics_guard.engine import ROW_STATUS_ZH
                context=frame.reset_index(drop=True)
                names=set(X.columns) | {c.var for c in guard.constraints if c.layer=="input" and c.kind=="bound"}
                _,status,notes,_,_=guard.guard_frame(context[[c for c in frame if c in names]],source="model")
                phys_status=status.map(ROW_STATUS_ZH).to_numpy(object)
                phys_status[status.eq("REJECTED").to_numpy()]="越出物理硬边界"
                phys_notes=notes.reindex(context.index).fillna("").to_numpy(object)
            P = M.predict_proba_full(final, X, len(self.manifest["classes"]))
            out["prediction"] = [self.manifest["classes"][i] for i in P.argmax(1)]
            out["probability"] = P.max(1)
            invalid |= ~np.isfinite(P).all(axis=1) | (P<0).any(axis=1) | (P>1).any(axis=1)
            invalid |= ~np.isclose(P.sum(axis=1),1.,atol=1.e-5)
            out["probability_label"] = "模型概率（未校准）"

        dom = self.objs["domain"].assess(X)
        out["domain"] = dom["status"].to_numpy()
        out["out_of_range_cols"] = dom["range_cols"].to_numpy()
        out["physics_status"] = phys_status
        base_note = np.where(out["domain"] == "外推", "这是外推，仅供参考",
                             np.where(out["domain"] == "边缘", "处于数据边缘，谨慎使用", ""))
        out["note"] = [
            f"{b}；{p}" if (b and p) else (b or p)
            for b, p in zip(base_note, phys_notes)
        ]
        out.loc[invalid,"domain"] = "缺失输入"
        out.loc[invalid,"physics_status"] = "无法校验"
        out.loc[invalid,"note"] = ["缺失或无效 " + "、".join(miss.columns[bad].tolist())
                                   for bad in miss.to_numpy(bool)[invalid]]
        r7 = GT.r7_predict(out["domain"].tolist(), policy)
        if r7.level == GT.RELEASE:
            # 一批待预测样品 100% 外推：需理由放行 —— 新手 / 全自动模式下不展示数值
            out["shown"] = False
        else:
            out["shown"] = True
        out.loc[invalid | out["domain"].eq("外推").to_numpy() | (phys_status=="越出物理硬边界"),"shown"] = False
        if self.manifest["task"]=="regression":
            out.loc[~np.isfinite(out.prediction),"shown"] = False
        if str(self.manifest.get("grade") or "").strip().upper().startswith("D"):
            out["shown"] = False
            out["note"] = out["note"].map(lambda msg: "D 级模型暂停预测" + ("，" + msg if msg else ""))
        out.loc[~out["shown"],[c for c in ("prediction","probability","lower","upper") if c in out]] = np.nan
        return {"table": out, "r7": r7.to_dict(), "demo": bool(self.manifest.get("is_demo")),
                "stores_training_data": bool(self.manifest.get("stores_training_data"))}

    def training_ranges(self, include_derived: bool = False):
        tr = self.manifest["feature_contract"]["train_range"]
        if include_derived:
            return tr
        mech_set = set(self.manifest["feature_contract"].get("mechanistic_cols") or [])
        if not mech_set:
            return tr
        return {c: v for c, v in tr.items() if c not in mech_set}
