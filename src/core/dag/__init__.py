# -*- coding: utf-8 -*-
"""级联 DAG（规范第 10.1 节；缺陷 D3、D11）与喷涂部分的兼容协议。

- 学习器预设 C0–C5 是显式的 ``LearnerSpec`` 常量，作为参数传入；不再在运行期替换
  ``model_chain`` 的模块函数（V2.1 在运行期注入学习器与单调约束的做法，缺陷 D3）。
- ``protocol="compat_v21"``：逐条复现 V2.1（已合入 ML-CORE-01）model_chain 的行为——层内折外预测
  与全链评估都是「≥ 2 个批次按批次分组」，「≤ 450 行且 ≤ 45 特征用高斯过程」的性能层规则，
  种子固定 42；开关 ``pre_ml_core_01=True`` 恢复修复前「层内 ≥ 4 组才分组」的旧行为。
- ``protocol="v3"``：各阶段共用同一批次键与同一张划分表（core.split），类别输入经折内独热进入各阶段
  （D11），每阶段各目标都有折外预测供下游使用。
链版本号 = 各阶段模型签名的哈希。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GroupKFold, KFold, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ...features import add_physics_features


# ---------------------------------------------------------------- 学习器规格（显式）
def xgb_c0(seed=42, monotone=None):
    from xgboost import XGBRegressor
    kw = dict(n_estimators=350, max_depth=4, learning_rate=0.035, subsample=0.85, colsample_bytree=0.85,
              reg_lambda=1.0, objective="reg:squarederror", random_state=seed, n_jobs=-1)
    if monotone is not None:
        kw["monotone_constraints"] = tuple(int(v) for v in monotone)
    return XGBRegressor(**kw)


def xgb_clf_c0(seed=42):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.85,
                         colsample_bytree=0.85, reg_lambda=1.0, random_state=seed, n_jobs=-1,
                         eval_metric="mlogloss")


def perf_auto_gp_rf(X, seed=42):
    """V2.1 性能层规则：≤ 450 行且 ≤ 45 特征用高斯过程，否则随机森林。"""
    if len(X) <= 450 and X.shape[1] <= 45:
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-3)
        core = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=0)
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("model", core)]), "GaussianProcess"
    core = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", core)]), "RandomForest"


def _registry_reg(name):
    def f(seed=42, monotone=None):
        from ...learners import registry
        return registry.make_regressor(name, seed)
    return f


def _registry_clf(name):
    def f(seed=42):
        from ...learners import registry
        return registry.make_classifier(name, seed)
    return f


def _registry_perf(name):
    def f(X, seed=42):
        from ...learners import registry
        return registry.make_stage3(name, seed=seed)
    return f


@dataclass(frozen=True)
class LearnerSpec:
    name: str
    stage_reg: object = xgb_c0           # stage1 / stage15 / stage2 回归学习器工厂 f(seed, monotone)
    stage_clf: object = xgb_clf_c0
    perf: object = perf_auto_gp_rf       # f(X, seed) -> (Pipeline, kind)
    config: dict = field(default_factory=dict)


C0 = LearnerSpec("C0", config={"stage1": "xgb", "stage1_clf": "xgb_clf", "stage15": "xgb", "stage15_clf": "xgb_clf",
                               "stage2": "xgb", "stage3": "auto_gp_rf"})


def preset(name: str) -> LearnerSpec:
    """C0–C5 → LearnerSpec（C1–C5 的学习器取自 V2.1 learners.registry，仍是显式传参）。"""
    from ...learners import PRESETS, resolve_config
    if name == "C0":
        return C0
    cfg = resolve_config(name)
    perf = perf_auto_gp_rf if cfg["stage3"] == "auto_gp_rf" else _registry_perf(cfg["stage3"])
    return LearnerSpec(name, _registry_reg(cfg["stage1"]), _registry_clf(cfg["stage1_clf"]), perf, dict(cfg))


# ---------------------------------------------------------------- V2.1 算法（显式学习器）
def _metrics(y, pred):
    return {"R2": float(r2_score(y, pred)), "RMSE": float(mean_squared_error(y, pred) ** 0.5),
            "MAE": float(mean_absolute_error(y, pred))}


def _classif_metrics(y, p):
    return {"Accuracy": float(accuracy_score(y, p)), "Balanced_Accuracy": float(balanced_accuracy_score(y, p)),
            "F1_macro": float(f1_score(y, p, average="macro"))}


def _group_threshold(pre_ml_core_01):
    return 4 if pre_ml_core_01 else 2


def _fit_one_oof(X, y, groups, seed, learner: LearnerSpec, monotone=None, pre_ml_core_01=False, splits=None):
    mask = pd.notna(y)
    Xv = X.loc[mask].copy()
    yv = pd.Series(y).loc[mask].astype(float).copy()
    gv = pd.Series(groups).loc[mask] if groups is not None else None
    if splits is None:
        if gv is not None and not pre_ml_core_01:
            gv = gv.astype(str)
        if gv is not None and gv.nunique() >= _group_threshold(pre_ml_core_01):
            sp = GroupKFold(n_splits=min(5, int(gv.nunique()))).split(Xv, yv, gv)
        else:
            sp = KFold(n_splits=min(5, max(3, len(Xv) // 25)), shuffle=True, random_state=seed).split(Xv, yv)
    else:
        sp = splits(mask)
    oof = pd.Series(index=Xv.index, dtype=float)
    for tr, va in sp:
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", learner.stage_reg(seed, monotone))])
        pipe.fit(Xv.iloc[tr], yv.iloc[tr])
        oof.iloc[va] = pipe.predict(Xv.iloc[va])
    final = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", learner.stage_reg(seed, monotone))])
    final.fit(Xv, yv)
    return final, oof, _metrics(yv.loc[oof.dropna().index], oof.dropna())


def _fit_one_classif_oof(X, y, groups, seed, learner, pre_ml_core_01=False, splits=None):
    mask = pd.notna(y)
    Xv = X.loc[mask].copy()
    yv_raw = pd.Series(y).loc[mask].astype(str).copy()
    gv = pd.Series(groups).loc[mask] if groups is not None else None
    classes = sorted(yv_raw.unique())
    if len(classes) < 2:
        return None
    yv = yv_raw.map({c: i for i, c in enumerate(classes)}).astype(float)
    if splits is None:
        if gv is not None and not pre_ml_core_01:
            gv = gv.astype(str)
        if gv is not None and gv.nunique() >= _group_threshold(pre_ml_core_01):
            sp = GroupKFold(n_splits=min(5, int(gv.nunique()))).split(Xv, yv, gv)
        else:
            sp = KFold(n_splits=min(5, max(3, len(Xv) // 25)), shuffle=True, random_state=seed).split(Xv, yv)
    else:
        sp = splits(mask)
    oof = pd.Series(index=Xv.index, dtype=float)
    for tr, va in sp:
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", learner.stage_clf(seed))])
        pipe.fit(Xv.iloc[tr], yv.iloc[tr])
        oof.iloc[va] = pipe.predict(Xv.iloc[va])
    final = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", learner.stage_clf(seed))])
    final.fit(Xv, yv)
    ov = oof.dropna()
    return final, oof, _classif_metrics(yv.loc[ov.index], ov), classes


def _fit_perf(X, y, seed, learner):
    mask = pd.notna(y)
    Xv = X.loc[mask].copy()
    yv = pd.Series(y).loc[mask].astype(float).copy()
    model, kind = learner.perf(Xv, seed=seed) if learner.perf is perf_auto_gp_rf else learner.perf(Xv, seed=seed)
    model.fit(Xv, yv)
    return model, kind


def _material_cols(df, schema, allow_categorical=False):
    out, cat = [], []
    for col, spec in (schema.get("material_inputs") or {}).items():
        if col not in df.columns:
            continue
        if spec.get("categorical"):
            if allow_categorical and df[col].notna().any():
                cat.append(col)
            continue
        if pd.to_numeric(df[col], errors="coerce").notna().sum() > 0:
            out.append(col)
    return out, cat


def _melting_split(df, schema):
    cont, cat = [], []
    for col, spec in (schema.get("melting_states") or {}).items():
        if col not in df.columns or spec.get("role") == "metadata" or col == "melting_data_source":
            continue
        s = df[col]
        if s.notna().sum() < 20:
            continue
        (cat if spec.get("categorical") or not pd.api.types.is_numeric_dtype(s) else cont).append(col)
    return {"cont": cont, "cat": cat}


def train_chain(df, schema, *, seed=42, learner: LearnerSpec = C0, monotone: dict | None = None,
                pre_ml_core_01=False, categorical=False, splits=None, min_targets=20):
    """与 V2.1 ``model_chain.train_chain`` 同算法；learner / monotone 显式传入。

    categorical=True（V3，D11）：类别材料列独热编码后进入各阶段（编码类别取自训练数据，折内拟合）。
    splits：可选的共享划分函数 f(mask) -> [(tr, va)]（V3 协议：各阶段共用同一张划分表）。
    """
    g = {k: list(v.keys()) for k, v in schema.items()}
    state_cols, defect_cols, perf_cols = g["process_states"], g["defect_network"], g["performance_outputs"]
    work = df.copy()
    x_cols = [c for c in g["structure_inputs"] + g["process_inputs"] if c in work.columns]
    baseX = add_physics_features(work[x_cols])
    mat_num, mat_cat = _material_cols(work, schema, allow_categorical=categorical)
    mat_num = [c for c in mat_num if c not in x_cols]
    if mat_num:
        baseX = pd.concat([baseX, work[mat_num].apply(pd.to_numeric, errors="coerce")], axis=1)
    cat_levels = {}
    for c in mat_cat:
        levels = sorted(work[c].dropna().astype(str).unique().tolist())
        cat_levels[c] = levels
        for lv in levels:
            baseX[f"{c}=={lv}"] = (work[c].astype(str) == lv).astype(float)
    group_ids = work["batch_id"] if "batch_id" in work.columns else None
    b = {"x_cols": x_cols, "material_cols": mat_num, "material_cat_levels": cat_levels, "seed": seed,
         "learner": learner.name, "stage1_features": list(baseX.columns), "stage1_models": {}, "stage2_models": {},
         "stage3_models": {}, "stage15_models": {}, "state_cols": state_cols, "defect_cols": defect_cols,
         "perf_cols": perf_cols, "metrics": {"stage1": {}, "stage2": {}, "stage3": {}, "stage15": {}},
         "monotone": monotone or {}}
    s1 = pd.DataFrame(index=work.index)
    for t in state_cols:
        if t not in work.columns or work[t].notna().sum() < min_targets:
            continue
        mono = None
        if monotone and t in monotone:
            mono = [int(monotone[t].get(c, 0)) for c in baseX.columns]
        m, oof, met = _fit_one_oof(baseX, work[t], group_ids, seed, learner, mono, pre_ml_core_01, splits)
        b["stage1_models"][t], b["metrics"]["stage1"][t] = m, met
        s1[f"pred_{t}"] = oof
    ms = _melting_split(work, schema)
    en = bool(ms["cont"] or ms["cat"])
    b.update({"stage15_enabled": en, "stage15_targets": ms, "stage15_kind": {}, "stage15_classes": {},
              "stage15_features": []})
    s15 = pd.DataFrame(index=work.index)
    if en:
        X15 = pd.concat([baseX, s1], axis=1)
        b["stage15_features"] = list(X15.columns)
        for t in ms["cont"]:
            m, oof, met = _fit_one_oof(X15, work[t], group_ids, seed, learner, None, pre_ml_core_01, splits)
            b["stage15_models"][t], b["stage15_kind"][t], b["metrics"]["stage15"][t] = m, "regression", met
            s15[f"pred_{t}"] = oof
        for t in ms["cat"]:
            r = _fit_one_classif_oof(X15, work[t], group_ids, seed, learner, pre_ml_core_01, splits)
            if r is None:
                continue
            m, oof, met, classes = r
            b["stage15_models"][t], b["stage15_kind"][t] = m, "classification"
            b["stage15_classes"][t], b["metrics"]["stage15"][t] = classes, met
            s15[f"pred_{t}"] = oof
        if not b["stage15_models"]:
            en = False
            b["stage15_enabled"] = False
            b["metrics"].pop("stage15", None)
            s15 = pd.DataFrame(index=work.index)
    X2 = pd.concat([baseX, s1, s15], axis=1) if en else pd.concat([baseX, s1], axis=1)
    b["stage2_features"] = list(X2.columns)
    s2 = pd.DataFrame(index=work.index)
    for t in defect_cols:
        if t not in work.columns or work[t].notna().sum() < min_targets:
            continue
        m, oof, met = _fit_one_oof(X2, work[t], group_ids, seed, learner, None, pre_ml_core_01, splits)
        b["stage2_models"][t], b["metrics"]["stage2"][t] = m, met
        s2[f"pred_{t}"] = oof
    X3 = pd.concat([baseX, s1, s15, s2], axis=1) if en else pd.concat([baseX, s1, s2], axis=1)
    b["stage3_features"] = list(X3.columns)
    for t in perf_cols:
        if t not in work.columns or work[t].notna().sum() < min_targets:
            continue
        m, kind = _fit_perf(X3, work[t], seed, learner)
        b["stage3_models"][t] = {"model": m, "kind": kind}
    b["chain_version"] = chain_version(b)
    return b


def _align(X, names):
    X = X.copy()
    for c in names:
        if c not in X.columns:
            X[c] = np.nan
    return X[names]


def predict_chain(df_inputs, b, return_uncertainty=True, return_melting=False):
    base = add_physics_features(df_inputs.reindex(columns=b["x_cols"]))
    if b.get("material_cols"):
        base = pd.concat([base, df_inputs.reindex(columns=b["material_cols"]).apply(pd.to_numeric, errors="coerce")],
                         axis=1)
    for c, levels in (b.get("material_cat_levels") or {}).items():
        col = df_inputs[c].astype(str) if c in df_inputs else pd.Series("", index=df_inputs.index)
        for lv in levels:
            base[f"{c}=={lv}"] = (col == lv).astype(float)
    X1 = _align(base, b["stage1_features"])
    states = pd.DataFrame(index=df_inputs.index)
    for t, m in b["stage1_models"].items():
        states[t] = m.predict(X1)
    melt_cont = pd.DataFrame(index=df_inputs.index)
    melt_class = pd.DataFrame(index=df_inputs.index)
    melt_pred = pd.DataFrame(index=df_inputs.index)
    if b.get("stage15_enabled"):
        X15 = _align(pd.concat([base, states.add_prefix("pred_")], axis=1), b["stage15_features"])
        for t, m in b["stage15_models"].items():
            vals = np.asarray(m.predict(X15), dtype=float)
            melt_pred[f"pred_{t}"] = vals
            if b["stage15_kind"].get(t) == "classification":
                cl = b.get("stage15_classes", {}).get(t) or []
                melt_class[t] = [cl[int(c)] if 0 <= int(c) < len(cl) else str(c) for c in vals]
            else:
                melt_cont[t] = vals
    parts = [base, states.add_prefix("pred_")] + ([melt_pred] if b.get("stage15_enabled") else [])
    X2 = _align(pd.concat(parts, axis=1), b["stage2_features"])
    defects = pd.DataFrame(index=df_inputs.index)
    for t, m in b["stage2_models"].items():
        defects[t] = m.predict(X2)
    parts3 = [base, states.add_prefix("pred_"), defects.add_prefix("pred_")] + \
        ([melt_pred] if b.get("stage15_enabled") else [])
    X3 = _align(pd.concat(parts3, axis=1), b["stage3_features"])
    perf = pd.DataFrame(index=df_inputs.index)
    unc = pd.DataFrame(index=df_inputs.index)
    for t, info in b["stage3_models"].items():
        m = info["model"]
        perf[t] = m.predict(X3)
        if return_uncertainty and info["kind"] == "GaussianProcess":
            Xi = m.named_steps["imputer"].transform(X3)
            Xs = m.named_steps["scale"].transform(Xi)
            mean, std = m.named_steps["model"].predict(Xs, return_std=True)
            perf[t] = mean
            unc[t + "_std"] = std
        elif return_uncertainty and info["kind"] == "RandomForest":
            Xi = m.named_steps["imputer"].transform(X3)
            rf = m.named_steps["model"]
            unc[t + "_std"] = np.column_stack([tr.predict(Xi) for tr in rf.estimators_]).std(axis=1)
    if return_melting:
        return states, defects, perf, unc, {"continuous": melt_cont, "class": melt_class}
    return states, defects, perf, unc


def chain_version(b) -> str:
    h = hashlib.sha256()
    for st in ("stage1_models", "stage15_models", "stage2_models", "stage3_models"):
        for t in sorted(b.get(st, {})):
            m = b[st][t]
            m = m["model"] if isinstance(m, dict) else m
            h.update(f"{st}/{t}/{type(m[-1]).__name__}/{sorted(m[-1].get_params().items())!r}".encode())
    h.update(repr(b.get("stage1_features")).encode())
    return "chain_" + h.hexdigest()[:12]


def cross_validate_chain(df, schema, *, seed=42, n_splits=None, learner: LearnerSpec = C0, monotone=None,
                         pre_ml_core_01=False, categorical=False, split_table=None, min_targets=20):
    """全链分组交叉验证。split_table（V3）给定时各阶段共用该划分（第一次重复），否则按 V2.1 规则。

    min_targets：每个目标训练所需的最少非缺失行数。默认 20 为 V2.1 链式口径（compat_v21）；
    V3 协议按规范第 4.1 节以政策文件 sample_tiers.min_samples 代替（「每目标 ≥ 20 条」改为按 G 分档）。"""
    g = {k: list(v.keys()) for k, v in schema.items()}
    state_cols, defect_cols, perf_cols = g["process_states"], g["defect_network"], g["performance_outputs"]
    empty = {"method": "none", "metrics": {"stage1": {}, "stage2": {}, "stage3": {}}, "fold_info": [],
             "oof_predictions": {}}
    if len(df) == 0:
        return empty
    if split_table is not None:
        splits = split_table.splits(0)
        use_grouped = True
        method = f"V3 统一划分：{split_table.plan.describe()}，全链逐折重训"
    else:
        has_batch = "batch_id" in df.columns
        gg = df["batch_id"].astype(str) if has_batch else None
        ng = int(gg.nunique()) if has_batch else 0
        use_grouped = has_batch and ng >= 2
        if use_grouped:
            n_splits = n_splits or min(5, ng)
            if n_splits < 2:
                return empty
            splits = list(GroupKFold(n_splits=n_splits).split(df, groups=gg))
            method = f"GroupKFold(n_splits={n_splits}) by batch_id, full-chain (Stage1→2→3 retrained per fold)"
        else:
            if len(df) < 6:
                return empty
            if len(df) <= 25:
                splits = list(LeaveOneOut().split(df))
                method = f"LOOCV (n={len(df)}), full-chain"
            else:
                splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(df))
                method = "KFold(n_splits=5, shuffle), full-chain"
    preds = {s: {t: pd.Series(np.nan, index=df.index) for t in cols}
             for s, cols in (("stage1", state_cols), ("stage2", defect_cols), ("stage3", perf_cols))}
    info = []
    for k, (tr, va) in enumerate(splits):
        tr_df, va_df = df.iloc[tr], df.iloc[va]
        if use_grouped and "batch_id" in df:
            ov = set(tr_df["batch_id"].astype(str)) & set(va_df["batch_id"].astype(str))
            if ov:
                from ..split import LeakageError
                raise LeakageError(f"fold {k} 批次泄漏 {sorted(ov)}")
        fb = train_chain(tr_df, schema, seed=seed, learner=learner, monotone=monotone,
                         pre_ml_core_01=pre_ml_core_01, categorical=categorical, min_targets=min_targets)
        st, de, pe, _ = predict_chain(va_df, fb)
        for t in fb["stage1_models"]:
            preds["stage1"][t].iloc[va] = st[t].to_numpy()
        for t in fb["stage2_models"]:
            preds["stage2"][t].iloc[va] = de[t].to_numpy()
        for t in fb["stage3_models"]:
            preds["stage3"][t].iloc[va] = pe[t].to_numpy()
        info.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
                     "val_row_index": [int(i) for i in va]})
    metrics = {"stage1": {}, "stage2": {}, "stage3": {}}
    for s, cols in (("stage1", state_cols), ("stage2", defect_cols), ("stage3", perf_cols)):
        for t in cols:
            p = preds[s][t].dropna()
            if len(p) < 2:
                continue
            y = df.loc[p.index, t]
            m = y.notna()
            if int(m.sum()) < 2:
                continue
            metrics[s][t] = _metrics(y[m], p[m])
    return {"method": method, "metrics": metrics, "fold_info": info,
            "oof_predictions": {s: pd.DataFrame(v) for s, v in preds.items()}}
