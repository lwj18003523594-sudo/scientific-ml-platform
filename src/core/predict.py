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
        lo_b, hi_b = _hard_target_bounds().get(self.target, (None, None))
        mb = self.manifest.get("target_hard_bounds")
        if isinstance(mb, dict):
            mlo = float(mb["min"]) if mb.get("min") is not None else None
            mhi = float(mb["max"]) if mb.get("max") is not None else None
            if mlo is not None:
                lo_b = mlo if lo_b is None else max(lo_b, mlo)
            if mhi is not None:
                hi_b = mhi if hi_b is None else min(hi_b, mhi)
        return lo_b, hi_b

    def _X(self, frame: pd.DataFrame):
        fc = self.manifest["feature_contract"]
        mech_cols = list(fc.get("mechanistic_cols") or [])
        work = frame
        if len(frame) and fc.get("mechanistic_priors") and mech_cols and any(
            c not in frame.columns or frame[c].isna().any() for c in mech_cols
        ):
            from .spray_evolution import compute_mechanistic_priors
            work, _ = compute_mechanistic_priors(frame)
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
        X = self._X(frame)
        final = self.objs.get("final") if "final" in self.objs else self.objs["estimator"]
        phys_notes = np.full(len(frame), "", dtype=object)
        phys_status = np.full(len(frame), "物理边界内", dtype=object)

        if self.manifest["task"] == "regression":
            raw_pred = np.asarray(final.predict(X), float)
            pred = raw_pred.copy()
            lo_b, hi_b = self._target_bounds()
            # 用 CV+ 残差标准差估计目标自然量级，区分边界微幅数值越界（投影）与严重模型失效（标记告警）
            scale = 1.0
            if self.cvplus is not None and len(self.cvplus.residuals) >= 3:
                s = float(np.nanstd(self.cvplus.residuals))
                if np.isfinite(s) and s > 0:
                    scale = s
            elif lo_b is not None and hi_b is not None:
                scale = max(1e-6, (hi_b - lo_b) * 0.15)

            if lo_b is not None or hi_b is not None:
                for idx_i in range(len(pred)):
                    v = pred[idx_i]
                    if not np.isfinite(v):
                        continue
                    over = 0.0
                    clamped = v
                    if lo_b is not None and v < lo_b:
                        over = lo_b - v
                        clamped = lo_b
                    elif hi_b is not None and v > hi_b:
                        over = v - hi_b
                        clamped = hi_b
                    if over > 0.0:
                        pred[idx_i] = clamped
                        if over <= 0.5 * scale + 1e-6:
                            phys_status[idx_i] = "已投影回物理边界"
                            phys_notes[idx_i] = f"原预测 {v:.4g} 微幅越出物理定义域，已投影至 {clamped:g}"
                        else:
                            phys_status[idx_i] = "越出物理硬边界"
                            phys_notes[idx_i] = f"原预测 {v:.4g} 明显越出物理定义域（已截断至 {clamped:g}，该工况模型已失效）"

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
                out["lower"], out["upper"] = lo, hi
        else:
            P = M.predict_proba_full(final, X, len(self.manifest["classes"]))
            out["prediction"] = [self.manifest["classes"][i] for i in P.argmax(1)]
            out["probability"] = P.max(1)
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
        r7 = GT.r7_predict(out["domain"].tolist(), policy)
        if r7.level == GT.RELEASE:
            # 一批待预测样品 100% 外推：需理由放行 —— 新手 / 全自动模式下不展示数值
            out["shown"] = False
        else:
            out["shown"] = True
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
