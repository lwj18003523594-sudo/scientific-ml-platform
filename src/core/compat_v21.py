# -*- coding: utf-8 -*-
"""兼容协议 compat_v21（规范第 13.2 节）。

只用于两件事：等价性测试（黄金输出逐值一致，相对差 < 1e-9），以及把旧项目按旧口径重跑做对照。
结果在图与模型卡上标「V2.1 协议」。逐条对应 V2.1 源码：
- 通用工作区 ``general_ml``：make_cv 自动划分（≥ 3 组分组、回归 ≤ 30 行留一组、否则 5 折）；
  无分组但有重复测量时按相同输入条件分组；按 PRIMARY_METRIC 取最大值、不处理并列；
  折外绝对残差 90% 分位数的等宽区间；种子 42。
- 喷涂链 ``model_chain``：见 ``core.dag``（protocol=compat_v21，LearnerSpec C0–C5 显式传入）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, LeaveOneOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from .. import model_zoo as zoo
from . import dag
from . import models as M
from .data.roles import is_classification

PROTOCOL_LABEL = "V2.1 协议"
SEED = 42
REG, CLF = "regression", "classification"
PRIMARY = {REG: "R2", CLF: "Balanced_Accuracy"}
DEFAULT_MODELS = {REG: ["xgb", "rf", "et", "ridge", "gp"], CLF: ["xgb", "rf", "logit", "svc"]}


def _make_cv(task, y, groups, n_splits=5, seed=SEED):
    n = len(y)
    has_groups = groups is not None and groups.nunique() >= 3
    if has_groups:
        g = int(groups.nunique())
        if task == REG and n <= 30:
            return GroupKFold(n_splits=g), "group"
        k = int(min(n_splits, g))
        if task == CLF and int(pd.Series(y).value_counts().min()) >= k:
            return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed), "group"
        return GroupKFold(n_splits=k), "group"
    if n <= 30 and task == REG:
        return LeaveOneOut(), "loo"
    if task == CLF:
        k = int(max(2, min(n_splits, int(pd.Series(y).value_counts().min()))))
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed), "stratified"
    k = int(max(2, min(n_splits, n // 3)))
    return KFold(n_splits=k, shuffle=True, random_state=seed), "kfold"


def _reg(y, p):
    return {"R2": float(r2_score(y, p)), "RMSE": float(mean_squared_error(y, p) ** 0.5),
            "MAE": float(mean_absolute_error(y, p))}


def _clf(y, p, proba=None, k=2):
    out = {"Accuracy": float(accuracy_score(y, p)), "Balanced_Accuracy": float(balanced_accuracy_score(y, p)),
           "F1_macro": float(f1_score(y, p, average="macro"))}
    if proba is not None and not np.isnan(proba).any():
        try:
            out["ROC_AUC"] = float(roc_auc_score(y, proba[:, 1]) if k == 2 else
                                   roc_auc_score(y, proba, multi_class="ovr"))
        except ValueError:
            pass
    return out


def _task(y):
    v = y.dropna()
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().mean() < 0.95:
        return CLF
    return CLF if num.dropna().nunique() <= 2 else REG


def run_generic(df: pd.DataFrame, features: list, targets: list, group: str | None = None,
                models: dict | None = None) -> dict:
    """V2.1 通用工作区 train_project 的逐值复现（不含界面与模型持久化）。"""
    num, cat = M.split_types(df, features)
    X_all = M.prepare_X(df, num, cat)
    out = {"protocol": PROTOCOL_LABEL, "targets": {}}
    for t in targets:
        task = _task(df[t])
        mask = df[t].notna()
        if task == REG:
            mask &= pd.to_numeric(df[t], errors="coerce").notna()
        Xv = X_all.loc[mask].reset_index(drop=True)
        if task == REG:
            yv = pd.to_numeric(df.loc[mask, t], errors="coerce").to_numpy(float)
            classes = None
        else:
            enc = LabelEncoder().fit(df.loc[mask, t].astype(str))
            yv = enc.transform(df.loc[mask, t].astype(str))
            classes = [str(c) for c in enc.classes_]
        gv = df.loc[mask, group].reset_index(drop=True) if group and group in df else None
        if gv is None:
            cond = Xv.astype("string").fillna("<NA>").agg("\x1f".join, axis=1)
            if int(cond.duplicated(keep=False).sum()):
                gv = pd.Series(pd.factorize(cond)[0])
        splitter, kind = _make_cv(task, pd.Series(yv), gv)
        splits = list(splitter.split(Xv, yv, gv if kind == "group" else None))
        keys = list((models or {}).get(task) or [k for k in DEFAULT_MODELS[task] if zoo.available(k)])
        k_cls = len(classes) if classes else 2
        board, oofs = [], {}
        for key in keys:
            spec = zoo.get(key)
            ok, _ = zoo.fits_data(spec, len(yv), len(features), len(classes) if classes else None)
            if not ok:
                continue
            oof = np.full(len(yv), np.nan) if task == REG else np.full(len(yv), -1)
            proba = np.full((len(yv), k_cls), np.nan) if task == CLF else None
            for tr, va in splits:
                pipe, _ = M.build(spec, task, num, cat, SEED)
                pipe.fit(Xv.iloc[tr], yv[tr])
                oof[va] = pipe.predict(Xv.iloc[va])
                if task == CLF and hasattr(pipe, "predict_proba"):
                    try:
                        pr = pipe.predict_proba(Xv.iloc[va])
                        for j, c in enumerate(list(pipe.named_steps["model"].classes_)):
                            proba[va, int(c)] = pr[:, j]
                    except Exception:  # noqa: BLE001
                        pass
            m = _reg(yv, oof) if task == REG else _clf(yv, oof.astype(int), proba, k_cls)
            board.append({"model": key, **m})
            oofs[key] = oof
        lb = pd.DataFrame(board)
        best = lb.sort_values(PRIMARY[task], ascending=False).iloc[0]["model"]   # 取最大值、不处理并列
        info = {"task": task, "best": best, "leaderboard": lb.sort_values(PRIMARY[task], ascending=False)
                .reset_index(drop=True), "oof": oofs, "cv_kind": kind}
        if task == REG:
            info["interval90"] = float(np.nanquantile(np.abs(yv - oofs[best]), 0.9))
        out["targets"][t] = info
    return out


def run_chain(df: pd.DataFrame, schema: dict, *, learner: str = "C0", n_splits: int | None = 3,
              pre_ml_core_01: bool = False) -> dict:
    """V2.1 三级链 train_chain_full 的逐值复现（部署模型 + 全链分组交叉验证）。"""
    spec = dag.preset(learner)
    bundle = dag.train_chain(df, schema, seed=SEED, learner=spec, pre_ml_core_01=pre_ml_core_01)
    cv = dag.cross_validate_chain(df, schema, seed=SEED, n_splits=n_splits, learner=spec,
                                  pre_ml_core_01=pre_ml_core_01)
    bundle["chain_cv"] = cv
    bundle["protocol"] = PROTOCOL_LABEL
    return bundle


def demo8(df_demo: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Demo 8 工况（与 V2.1 v191_invariants_check._demo8_frame 相同的构造）。"""
    row_mid = {}
    for sec in ("structure_inputs", "process_inputs"):
        for col, s in schema[sec].items():
            row_mid[col] = (float(s["min"]) + float(s["max"])) / 2
    row_alt = dict(row_mid)
    row_alt.update({"anode_spacing_mm": 6.0, "nozzle_throat_mm": 8.0, "nozzle_exit_mm": 10.0,
                    "secondary_laval_length_mm": 30.0, "powder_injection_angle_deg": 60.0,
                    "anode1_current_A": 400.0, "anode2_current_A": 380.0, "Ar_flow_slpm": 50.0,
                    "H2_flow_slpm": 8.0, "powder_feed_g_min": 25.0, "spray_distance_mm": 100.0,
                    "traverse_speed_mm_s": 200.0})
    return pd.concat([df_demo, pd.DataFrame([row_mid, row_alt])], ignore_index=True).head(8).copy()


def predict136(bundle, frame) -> dict:
    x_cols = [c for c in (bundle.get("x_cols") or []) if c in frame.columns]
    st, de, pe, _ = dag.predict_chain(frame[x_cols], bundle)
    m = pd.concat([st, de, pe], axis=1)
    m = m.loc[:, ~m.columns.duplicated(keep="last")]
    return {c: [float(v) for v in m[c]] for c in m.columns}
