# -*- coding: utf-8 -*-
"""V2.0 通用机器学习引擎（任意表格数据，与领域无关）

和三级代理模型链（model_chain.py）并列、互不调用：等离子喷涂各模式继续走原链路，
本模块服务「通用机器学习」工作区——任何学科的表格数据都能完成：

  数据画像 → 角色分配（特征 / 目标 / ID / 分组）→ 任务识别（回归 / 分类）
  → 多模型交叉验证排行榜 → 最优模型重训 → 评估（折外预测）→ 解释（置换重要性 / 部分依赖）
  → 预测（单条 / 批量，含区间与适用域提示）→ 多目标优化（Pareto）→ 导出（Excel / 模型包 / 模型卡）

防泄漏原则与平台一致：所有评估指标都来自折外（out-of-fold）预测；
有真实分组列时按组划分（GroupKFold），不人为制造分组；预处理全部放在 Pipeline 内随折拟合。
"""
from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import (GroupKFold, KFold, LeaveOneOut, StratifiedGroupKFold,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

REG, CLF = "regression", "classification"
TASK_ZH = {REG: "回归", CLF: "分类"}
ENGINE_VERSION = "2.0"

# ---------------- 1. 数据画像与角色建议 ----------------
_ID_HINT = re.compile(r"(^id$|_id$|^id_|编号|序号|^no\.?$|^index$|sample|样品|name$|名称)", re.I)
_GROUP_HINT = re.compile(r"(batch|group|批次|分组|lot|run_?id|heat|炉次|source)", re.I)
_TIME_HINT = re.compile(r"(date|time|日期|时间)", re.I)


def _as_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def column_kind(s: pd.Series) -> str:
    """numeric / categorical / datetime / text / constant / empty"""
    nonnull = s.dropna()
    if nonnull.empty:
        return "empty"
    if nonnull.nunique() == 1:
        return "constant"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    num = _as_numeric(nonnull)
    if num.notna().mean() >= 0.95:
        return "numeric"
    if nonnull.astype(str).str.len().mean() > 40:
        return "text"
    return "categorical"


KIND_ZH = {"numeric": "数值", "categorical": "类别", "datetime": "日期时间", "text": "长文本",
           "constant": "常数列", "empty": "全空"}
ROLE_ZH = {"feature": "特征 X", "target": "目标 Y", "id": "ID（不参与建模）",
           "group": "分组（用于交叉验证）", "ignore": "忽略"}


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """逐列画像：类型、缺失、唯一值、范围、建议角色与原因。"""
    rows = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        nun = int(s.nunique(dropna=True))
        miss = float(s.isna().mean() * 100) if n else 0.0
        name = str(c)
        role, why = "feature", ""
        if kind in ("empty", "constant"):
            role, why = "ignore", "没有信息量"
        elif kind in ("datetime", "text"):
            role, why = "ignore", "日期 / 长文本不直接建模"
        elif _GROUP_HINT.search(name) and 2 <= nun < max(3, n * 0.8):
            role, why = "group", "列名像批次 / 分组"
        elif _ID_HINT.search(name) and nun >= 0.9 * n:
            role, why = "id", "几乎每行不同，像编号"
        elif kind == "categorical" and nun > max(30, 0.5 * n):
            role, why = "ignore", "类别过多（高基数）"
        rng = ""
        if kind == "numeric":
            v = _as_numeric(s).dropna()
            rng = f"{v.min():.4g} – {v.max():.4g}"
        rows.append({"列名": name, "类型": KIND_ZH[kind], "kind": kind, "缺失率%": round(miss, 1),
                     "唯一值": nun, "范围": rng, "建议角色": role, "原因": why})
    return pd.DataFrame(rows)


def suggest_roles(df: pd.DataFrame, prof: pd.DataFrame | None = None) -> dict:
    """默认角色：最后一个可建模列作目标（表格常见习惯），其余可建模列作特征。"""
    prof = profile(df) if prof is None else prof
    usable = prof[prof["建议角色"] == "feature"]["列名"].tolist()
    target = usable[-1:] if usable else []
    return {
        "targets": target,
        "features": [c for c in usable if c not in target],
        "id": prof[prof["建议角色"] == "id"]["列名"].tolist(),
        "group": next(iter(prof[prof["建议角色"] == "group"]["列名"].tolist()), None),
    }


def infer_task(y: pd.Series) -> str:
    """非数值或只有两个取值 → 分类；其余数值 → 回归。

    V2.1 起对「少量整数取值」不再自动判为分类：计数（如裂纹数 0–8）、等级评分等常常应按回归处理，
    静默判成分类会改变科学含义。这类目标在 data_checks 中给出提示，由研究者确认后手动改为分类。
    """
    v = y.dropna()
    num = _as_numeric(v)
    if num.notna().mean() < 0.95:
        return CLF
    num = num.dropna()
    if num.nunique() <= 2:
        return CLF
    return REG


def few_integer_levels(y: pd.Series) -> int:
    """数值目标若只有 3–10 个整数取值，返回取值个数（可能是类别编码，需研究者确认）；否则 0。"""
    num = _as_numeric(y.dropna()).dropna()
    nun = num.nunique()
    if 3 <= nun <= 10 and len(num) and np.allclose(num, np.round(num)):
        return int(nun)
    return 0


def duplicate_conditions(df: pd.DataFrame, features: list) -> tuple[int, int]:
    """输入条件完全相同的行（重复测量）：返回 (涉及的行数, 重复条件组数)。"""
    if not features:
        return 0, 0
    X = df[features].astype("string").fillna("<NA>")
    dup = X.duplicated(keep=False)
    if not dup.any():
        return 0, 0
    return int(dup.sum()), int(X[dup].drop_duplicates().shape[0])


def data_checks(df: pd.DataFrame, features: list, targets: list, group: str | None) -> list[tuple[str, str]]:
    """建模前检查：返回 [(级别, 说明)]，级别 error 阻止训练，warn 提示。"""
    out = []
    n = len(df)
    if not features:
        out.append(("error", "至少选择 1 个特征列。"))
    if not targets:
        out.append(("error", "至少选择 1 个目标列。"))
    overlap = set(features) & set(targets)
    if overlap:
        out.append(("error", f"同一列不能既是特征又是目标：{', '.join(map(str, overlap))}"))
    for t in targets:
        if t not in df.columns:
            continue
        k = int(df[t].notna().sum())
        if k < 10:
            out.append(("error", f"目标「{t}」有效样本只有 {k} 个，至少需要 10 个。"))
        elif k < 30:
            out.append(("warn", f"目标「{t}」有效样本 {k} 个，属于小样本：指标波动大，建议留一交叉验证。"))
        yt = _as_numeric(df[t])
        for f in features:
            if f not in df.columns or f in targets:
                continue
            xf = _as_numeric(df[f])
            both = xf.notna() & yt.notna()
            if both.sum() >= 10 and xf[both].std() > 0 and yt[both].std() > 0:
                r = float(np.corrcoef(xf[both], yt[both])[0, 1])
                if abs(r) > 0.98:
                    out.append(("warn", f"特征「{f}」与目标「{t}」相关系数 {r:.3f}，可能是目标泄漏"
                                        "（由目标换算而来或事后测量）。"))
        lv = few_integer_levels(df[t])
        if lv:
            out.append(("warn", f"目标「{t}」只有 {lv} 个整数取值，平台按回归处理（适合计数、评分等有大小顺序的量）。"
                                "若它是类别编码（如材料类型 1/2/3），请在右侧任务类型中改为「分类」。"))
        if infer_task(df[t]) == CLF:
            vc = df[t].dropna().astype(str).value_counts()
            if len(vc) >= 2 and vc.min() < 3:
                out.append(("warn", f"目标「{t}」中类别「{vc.idxmin()}」只有 {vc.min()} 个样本，"
                                    "分层交叉验证可能不稳定。"))
    if group and group in df.columns:
        g = df[group].nunique()
        if g < 3:
            out.append(("warn", f"分组列「{group}」只有 {g} 组，无法按组交叉验证，将改用普通 K 折。"))
    elif features:
        rows, groups_ = duplicate_conditions(df, [f for f in features if f in df.columns])
        if rows:
            out.append(("warn", f"有 {rows} 行的输入条件与其他行完全相同（{groups_} 组重复测量）。"
                                "交叉验证会自动按「相同输入条件」分组，避免同一条件同时出现在训练与验证中导致指标虚高。"))
    if n > 0 and features:
        miss = df[features].isna().mean()
        hi = miss[miss > 0.5]
        if len(hi):
            out.append(("warn", "以下特征缺失超过 50%（会用中位数 / 众数填补）：" + ", ".join(map(str, hi.index[:8]))))
    return out


# ---------------- 2. 模型库（V2.1：来自全平台统一模型库 src/model_zoo） ----------------
from . import model_zoo as zoo  # noqa: E402


class _ZooView(dict):
    """兼容 V2.0 的 MODEL_ZOO[task][key] 访问方式；内容实时取自统一模型库（只含已安装可用的模型）。"""

    def __init__(self, task):
        super().__init__()
        self.task = task

    def _refresh(self):
        self.clear()
        for s in zoo.for_task(self.task):
            self[s.key] = {"label": s.label, "scale": s.scale, "max_n": s.max_n, "spec": s,
                           "make": s.factory(self.task)}

    def __getitem__(self, k):
        self._refresh()
        return super().__getitem__(k)

    def __iter__(self):
        self._refresh()
        return super().__iter__()

    def __len__(self):
        self._refresh()
        return super().__len__()

    def __contains__(self, k):
        self._refresh()
        return super().__contains__(k)

    def keys(self):
        self._refresh()
        return super().keys()

    def items(self):
        self._refresh()
        return super().items()


MODEL_ZOO = {REG: _ZooView(REG), CLF: _ZooView(CLF)}
DEFAULT_MODELS = {REG: ["xgb", "rf", "et", "ridge", "gp"], CLF: ["xgb", "rf", "logit", "svc"]}


def default_models(task: str) -> list:
    """默认候选：内置默认集 + 已安装的「小样本专长」模型（如 TabPFN）。"""
    keys = list(DEFAULT_MODELS[task])
    for s in zoo.for_task(task):
        if s.key not in keys and task in s.default_for:
            keys.append(s.key)
    return [k for k in keys if k in MODEL_ZOO[task]]

PRIMARY_METRIC = {REG: "R2", CLF: "Balanced_Accuracy"}
METRIC_ZH = {"R2": "R²", "RMSE": "RMSE", "MAE": "MAE", "Accuracy": "准确率",
             "Balanced_Accuracy": "平衡准确率", "F1_macro": "宏平均 F1", "ROC_AUC": "ROC AUC"}


def model_label(task: str, key: str) -> str:
    return MODEL_ZOO[task][key]["label"]


def build_pipeline(task: str, key: str, num_cols: list, cat_cols: list, seed: int = 42) -> Pipeline:
    spec = MODEL_ZOO[task][key]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if spec["scale"]:
        num_steps.append(("scale", StandardScaler()))
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), list(num_cols)))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(cat_cols)))
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("model", spec["make"](seed))])


# ---------------- 3. 交叉验证 ----------------
CV_ZH = {"auto": "自动选择", "kfold": "K 折", "group": "按组 K 折（GroupKFold）",
         "loo": "留一（LOOCV）", "stratified": "分层 K 折"}


def make_cv(task: str, y: pd.Series, groups: pd.Series | None, strategy: str = "auto",
            n_splits: int = 5, seed: int = 42, group_label: str = "按组"):
    """返回 (splitter, 说明, 实际策略)。

    groups 可以是用户指定的分组列，也可以是平台按「相同输入条件」自动生成的分组（重复测量）。
    小样本回归（≤ 30 行）有分组时用留一组交叉验证；分类有分组时用分层分组 K 折。
    """
    n = len(y)
    has_groups = groups is not None and groups.nunique() >= 3
    if strategy == "auto":
        if has_groups:
            strategy = "group"
        elif n <= 30 and task == REG:
            strategy = "loo"
        else:
            strategy = "stratified" if task == CLF else "kfold"
    if strategy == "group" and not has_groups:
        strategy = "stratified" if task == CLF else "kfold"
    if strategy == "group":
        g = int(groups.nunique())
        if task == REG and n <= 30:
            return GroupKFold(n_splits=g), f"{group_label}留一组交叉验证（{g} 组）", "group"
        k = int(min(n_splits, g))
        if task == CLF:
            min_class = int(pd.Series(y).value_counts().min())
            if min_class >= k:
                return (StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed),
                        f"{group_label}分层 {k} 折（{g} 组）", "group")
        return GroupKFold(n_splits=k), f"{group_label} {k} 折（{g} 组）", "group"
    if strategy == "loo":
        return LeaveOneOut(), f"留一交叉验证（{n} 折）", "loo"
    if task == CLF:
        min_class = int(y.value_counts().min())
        k = int(max(2, min(n_splits, min_class)))
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed), f"分层 {k} 折", "stratified"
    k = int(max(2, min(n_splits, n // 3)))
    return KFold(n_splits=k, shuffle=True, random_state=seed), f"{k} 折", "kfold"


def _reg_metrics(y, p) -> dict:
    return {"R2": float(r2_score(y, p)), "RMSE": float(mean_squared_error(y, p) ** 0.5),
            "MAE": float(mean_absolute_error(y, p))}


def _clf_metrics(y, p, proba=None, n_classes=2) -> dict:
    out = {"Accuracy": float(accuracy_score(y, p)),
           "Balanced_Accuracy": float(balanced_accuracy_score(y, p)),
           "F1_macro": float(f1_score(y, p, average="macro"))}
    if proba is not None and not np.isnan(proba).any():
        try:
            out["ROC_AUC"] = float(roc_auc_score(y, proba[:, 1]) if n_classes == 2
                                   else roc_auc_score(y, proba, multi_class="ovr"))
        except ValueError:
            pass
    return out


def _split_types(df: pd.DataFrame, features: list) -> tuple[list, list]:
    num, cat = [], []
    for f in features:
        (num if column_kind(df[f]) == "numeric" else cat).append(f)
    return num, cat


def _prepare_X(df: pd.DataFrame, num: list, cat: list) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in num:
        X[c] = _as_numeric(df[c])
    for c in cat:
        X[c] = df[c].astype("string").astype(object).where(df[c].notna(), np.nan)
    return X


def cv_one_model(task, key, X, y, splits, num, cat, seed=42, n_classes=2):
    """单个模型的折外预测与逐折指标。"""
    oof = np.full(len(y), np.nan) if task == REG else np.full(len(y), -1)
    proba = np.full((len(y), n_classes), np.nan) if task == CLF else None
    fold_rows = []
    for i, (tr, va) in enumerate(splits):
        pipe = build_pipeline(task, key, num, cat, seed)
        pipe.fit(X.iloc[tr], y[tr])
        pv = pipe.predict(X.iloc[va])
        oof[va] = pv
        if task == CLF and hasattr(pipe, "predict_proba"):
            try:
                pr = pipe.predict_proba(X.iloc[va])
                cls = list(pipe.named_steps["model"].classes_)
                for j, c in enumerate(cls):
                    proba[va, int(c)] = pr[:, j]
            except Exception:  # noqa: BLE001
                pass
        if len(va) >= 3:
            m = _reg_metrics(y[va], pv) if task == REG else _clf_metrics(y[va], pv)
            fold_rows.append({"fold": i + 1, "n_val": int(len(va)), **m})
    if task == REG:
        metrics = _reg_metrics(y, oof)
    else:
        metrics = _clf_metrics(y, oof.astype(int), proba, n_classes)
    return oof, proba, metrics, pd.DataFrame(fold_rows)


def train_project(df: pd.DataFrame, cfg: dict, progress=None) -> dict:
    """按配置训练全部目标，返回 bundle（可 joblib 保存）。

    cfg: {features, targets, group, id, models: {task: [...]}, cv: {strategy, n_splits},
          tasks: {target: task}（可选，覆盖自动识别）, seed}
    """
    t0 = time.time()
    seed = int(cfg.get("seed", 42))
    features = list(cfg["features"])
    num, cat = _split_types(df, features)
    X_all = _prepare_X(df, num, cat)
    out = {"engine": "general", "engine_version": ENGINE_VERSION,
           "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "features": features, "num_features": num, "cat_features": cat,
           "group": cfg.get("group"), "id": list(cfg.get("id") or []),
           "cfg": {k: v for k, v in cfg.items() if k != "progress"}, "targets": {}, "n_rows": int(len(df))}
    out["domain"] = feature_domain(df, num, cat)
    targets = list(cfg["targets"])
    total = sum(len(cfg.get("models", {}).get(cfg.get("tasks", {}).get(t) or infer_task(df[t]), [])
                    or default_models(cfg.get("tasks", {}).get(t) or infer_task(df[t]))) for t in targets)
    done = 0
    for t in targets:
        task = (cfg.get("tasks") or {}).get(t) or infer_task(df[t])
        mask = df[t].notna()
        if task == REG:
            mask &= _as_numeric(df[t]).notna()
        Xv = X_all.loc[mask].reset_index(drop=True)
        if task == REG:
            yv = _as_numeric(df.loc[mask, t]).to_numpy(dtype=float)
            enc, classes = None, None
        else:
            enc = LabelEncoder().fit(df.loc[mask, t].astype(str))
            yv = enc.transform(df.loc[mask, t].astype(str))
            classes = [str(c) for c in enc.classes_]
        gv = (df.loc[mask, cfg["group"]].reset_index(drop=True)
              if cfg.get("group") and cfg["group"] in df.columns else None)
        cv_cfg = cfg.get("cv") or {}
        strategy = cv_cfg.get("strategy", "auto")
        group_label, dup_note = "按组", ""
        # 防泄漏：没有分组列但存在「输入条件完全相同」的行（重复测量）时，按相同条件自动分组，
        # 否则同一条件的重复样本会同时落在训练与验证中，指标虚高。
        if gv is None:
            cond = Xv.astype("string").fillna("<NA>").agg("\x1f".join, axis=1)
            n_dup = int(cond.duplicated(keep=False).sum())
            if n_dup:
                if strategy == "auto":
                    gv = pd.Series(pd.factorize(cond)[0])
                    group_label = "按相同输入条件分组"
                    dup_note = f"{n_dup} 行为重复测量，已按相同输入条件分组"
                else:
                    dup_note = f"注意：{n_dup} 行为重复测量但未分组，指标可能偏乐观"
        splitter, cv_desc, cv_kind = make_cv(task, pd.Series(yv), gv, strategy,
                                             int(cv_cfg.get("n_splits", 5)), seed, group_label)
        splits = list(splitter.split(Xv, yv, gv if cv_kind == "group" else None))
        keys = list((cfg.get("models") or {}).get(task) or default_models(task))
        board, oofs, folds = [], {}, {}
        for key in keys:
            if key not in MODEL_ZOO[task]:
                board.append({"model": key, "模型": key, "status": "跳过：模型未安装或不可用"})
                done += 1
                continue
            fits, why = zoo.fits_data(MODEL_ZOO[task][key]["spec"], len(yv), len(features),
                                      len(classes) if classes else None)
            if not fits:
                board.append({"model": key, "模型": model_label(task, key), "status": f"跳过：{why}"})
                done += 1
                continue
            if progress:
                progress(done / max(total, 1), f"{t} · {model_label(task, key)}")
            t1 = time.time()
            try:
                oof, proba, m, fr = cv_one_model(task, key, Xv, yv, splits, num, cat, seed,
                                                 len(classes) if classes else 2)
                oofs[key] = (oof, proba)
                folds[key] = fr
                std_key = PRIMARY_METRIC[task]
                board.append({"model": key, "模型": model_label(task, key), **m,
                              f"{std_key}_std": float(fr[std_key].std()) if len(fr) > 1 else np.nan,
                              "耗时s": round(time.time() - t1, 1), "status": "ok"})
            except Exception as e:  # noqa: BLE001
                board.append({"model": key, "模型": model_label(task, key), "status": f"失败：{e}"[:120]})
            done += 1
        lb = pd.DataFrame(board)
        ok = lb[lb["status"] == "ok"] if "status" in lb else lb.iloc[0:0]
        if ok.empty:
            out["targets"][t] = {"task": task, "error": "所有候选模型都训练失败", "leaderboard": lb}
            continue
        pm = PRIMARY_METRIC[task]
        best = ok.sort_values(pm, ascending=False).iloc[0]["model"]
        lb = lb.sort_values(pm, ascending=False, na_position="last").reset_index(drop=True)
        final = build_pipeline(task, best, num, cat, seed).fit(Xv, yv)
        oof, proba = oofs[best]
        info = {"task": task, "best": best, "best_label": model_label(task, best),
                "leaderboard": lb, "folds": folds[best], "cv_desc": cv_desc, "cv_kind": cv_kind,
                "dup_note": dup_note, "n_candidates": int(len(ok)),
                "n": int(len(yv)), "model": final, "classes": classes,
                "metrics": {k: float(v) for k, v in ok.set_index("model").loc[best].items()
                            if k in METRIC_ZH},
                "oof": pd.DataFrame({"row": df.index[mask].to_numpy(), "actual": yv, "oof": oof})}
        if task == CLF and proba is not None:
            for j, c in enumerate(classes):
                info["oof"][f"p_{c}"] = proba[:, j]
        if task == REG:
            res = np.abs(yv - oof)
            info["interval90"] = float(np.nanquantile(res, 0.9))
        if cfg.get("nested") and len(ok) > 1:
            if progress:
                progress(done / max(total, 1), f"{t} · 嵌套交叉验证（无偏估计）")
            info["nested"] = nested_estimate(task, list(ok["model"]), Xv, yv, splits,
                                             gv if cv_kind == "group" else None, num, cat, seed,
                                             len(classes) if classes else 2)
        if progress:
            progress(done / max(total, 1), f"{t} · 计算特征重要性")
        info["importance"] = cv_importance(task, best, Xv, yv, splits, num, cat, seed)
        out["targets"][t] = info
    out["seconds"] = round(time.time() - t0, 1)
    if progress:
        progress(1.0, "完成")
    return out


def nested_estimate(task, keys, X, y, outer_splits, groups, num, cat, seed=42, n_classes=2) -> dict:
    """嵌套交叉验证：对「在候选模型中选最优」这一整个流程做外层评估，得到不含模型选择偏差的指标。

    外层沿用主交叉验证的划分；每个外层训练集内部再做一次交叉验证选出最优模型，
    用它预测外层验证集。普通排行榜的最优分数是在同一批折上「先比较、后报告」，会略偏乐观；
    嵌套结果才是对新数据表现的无偏估计（Varma & Simon, BMC Bioinformatics 2006）。
    """
    pm = PRIMARY_METRIC[task]
    oof = np.full(len(y), np.nan) if task == REG else np.full(len(y), -1)
    chosen = []
    for tr, va in outer_splits:
        Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
        gtr = pd.Series(np.asarray(groups)[tr]) if groups is not None else None
        try:
            inner, _, kind = make_cv(task, pd.Series(ytr), gtr, "auto", 5, seed)
            isplits = list(inner.split(Xtr, ytr, gtr if kind == "group" else None))
        except ValueError:
            isplits = list(KFold(n_splits=min(5, max(2, len(ytr) // 3)), shuffle=True,
                                 random_state=seed).split(Xtr))
        scores = {}
        for key in keys:
            try:
                scores[key] = cv_one_model(task, key, Xtr, ytr, isplits, num, cat, seed, n_classes)[2][pm]
            except Exception:  # noqa: BLE001
                continue
        if not scores:
            continue
        best = max(scores, key=scores.get)
        chosen.append(best)
        oof[va] = build_pipeline(task, best, num, cat, seed).fit(Xtr, ytr).predict(X.iloc[va])
    ok = ~pd.isna(oof) if task == REG else oof >= 0
    m = _reg_metrics(y[ok], oof[ok]) if task == REG else _clf_metrics(y[ok], oof[ok].astype(int))
    return {"metrics": m, "chosen": chosen,
            "chosen_summary": pd.Series(chosen).value_counts().to_dict() if chosen else {}}


def cv_importance(task, key, X, y, splits, num, cat, seed=42, n_repeats=5) -> pd.DataFrame:
    """折外置换重要性：每折在验证集上打乱单个特征，看指标下降多少（与模型无关）。"""
    scoring = "r2" if task == REG else "balanced_accuracy"
    spec = MODEL_ZOO[task][key]["spec"] if key in MODEL_ZOO[task] else None
    if spec is not None and spec.slow:      # 预测较慢的模型（如 TabPFN）：少折、少重复，控制总耗时
        splits, n_repeats = splits[:3], min(n_repeats, 2)
    acc = []
    for tr, va in splits[:10]:
        if len(va) < 5:
            continue
        pipe = build_pipeline(task, key, num, cat, seed).fit(X.iloc[tr], y[tr])
        if spec is not None and spec.slow:
            acc.append(_batched_permutation(pipe, X.iloc[va], y[va], task, n_repeats, seed))
            continue
        r = permutation_importance(pipe, X.iloc[va], y[va], n_repeats=n_repeats, random_state=seed,
                                   scoring=scoring, n_jobs=1)
        acc.append(r.importances_mean)
    if not acc:  # 留一等小验证集：退回全量数据（会偏乐观，在表里注明）
        pipe = build_pipeline(task, key, num, cat, seed).fit(X, y)
        if spec is not None and spec.slow:
            acc = [_batched_permutation(pipe, X, y, task, n_repeats, seed)]
        else:
            r = permutation_importance(pipe, X, y, n_repeats=n_repeats, random_state=seed, scoring=scoring)
            acc = [r.importances_mean]
        basis = "训练集"
    else:
        basis = "折外验证集"
    a = np.vstack(acc)
    return (pd.DataFrame({"feature": list(X.columns), "importance": a.mean(0),
                          "std": a.std(0) if len(a) > 1 else 0.0, "basis": basis})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def _batched_permutation(pipe, Xv: pd.DataFrame, yv, task: str, n_repeats: int, seed: int) -> np.ndarray:
    """置换重要性的批量版：把所有「打乱某一特征」的副本拼成一张表，一次预测完成。

    与 sklearn.permutation_importance 定义相同（基线得分 − 打乱后得分，按重复取平均），
    只是把 特征数 × 重复数 次预测合并为 1 次——对 TabPFN 这类每次预测都要重读训练上下文的
    模型，耗时从数分钟降到数秒。
    """
    from sklearn.metrics import balanced_accuracy_score, r2_score
    score = r2_score if task == REG else balanced_accuracy_score
    rng = np.random.default_rng(seed)
    base = score(yv, pipe.predict(Xv))
    blocks = []
    for col in Xv.columns:
        for _ in range(n_repeats):
            Xp = Xv.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            blocks.append(Xp)
    pred = np.asarray(pipe.predict(pd.concat(blocks, ignore_index=True)))
    n = len(Xv)
    drops = [base - score(yv, pred[i * n:(i + 1) * n]) for i in range(len(blocks))]
    return np.asarray(drops).reshape(len(Xv.columns), n_repeats).mean(1)

# ---------------- 4. 适用域、预测与不确定度 ----------------
def feature_domain(df, num, cat) -> dict:
    d = {"num": {}, "cat": {}}
    for c in num:
        v = _as_numeric(df[c]).dropna()
        if len(v):
            d["num"][c] = {"min": float(v.min()), "max": float(v.max()), "median": float(v.median()),
                           "q05": float(v.quantile(0.05)), "q95": float(v.quantile(0.95))}
            if v.nunique() <= 10:   # 编码 / 档位类数值（如 0/1、1–5 级）：优化时只取实际出现过的值
                d["num"][c]["levels"] = sorted(float(u) for u in v.unique())
    for c in cat:
        vals = df[c].dropna().astype(str)
        d["cat"][c] = {"levels": sorted(vals.unique().tolist()),
                       "mode": vals.mode().iloc[0] if len(vals) else ""}
    d["ad"] = _ad_fit(df, list(d["num"]))
    return d


# ---- 适用域（applicability domain）：新样本离已有实验数据有多远 ----
# 单个特征都在训练范围内，并不代表「这个组合」有数据支持（例如训练数据里温度高时时间总是短）。
# 做法：数值特征按中位数 / 四分位距稳健标准化后，计算新样本到最近训练样本的欧氏距离；
# 阈值取训练样本彼此最近邻距离的 95% 分位数。距离 ≤ 阈值视为有数据支持，否则属于外推。
AD_MAX_ROWS = 5000


def _ad_fit(df, num) -> dict | None:
    from sklearn.neighbors import NearestNeighbors
    if not num:
        return None
    X = pd.DataFrame({c: _as_numeric(df[c]) for c in num})
    center = X.median()
    X = X.fillna(center)
    iqr = (X.quantile(0.75) - X.quantile(0.25)) / 1.349
    scale = iqr.where(iqr > 0, X.std()).replace(0, 1.0).fillna(1.0)
    Z = ((X - center) / scale).to_numpy(dtype=np.float32)
    Zu = np.unique(Z, axis=0)                     # 重复测量不参与阈值估计（否则距离 0 会把阈值压得过小）
    if len(Zu) > AD_MAX_ROWS:
        Zu = Zu[np.random.default_rng(0).choice(len(Zu), AD_MAX_ROWS, replace=False)]
    if len(Zu) < 3:
        return None
    dist = NearestNeighbors(n_neighbors=2).fit(Zu).kneighbors(Zu)[0][:, 1]
    thr = float(np.quantile(dist, 0.95))
    return {"cols": list(num), "center": center.to_numpy(dtype=float).tolist(),
            "scale": scale.to_numpy(dtype=float).tolist(), "Z": Zu, "thr": max(thr, 1e-9)}


def domain_distance(bundle, frame: pd.DataFrame) -> np.ndarray | None:
    """返回每个样本到最近训练样本的距离 / 阈值（≤ 1 = 有数据支持）；旧模型没有适用域信息时返回 None。"""
    ad = (bundle.get("domain") or {}).get("ad")
    if not ad:
        return None
    from sklearn.neighbors import NearestNeighbors
    X = pd.DataFrame({c: _as_numeric(frame[c]) if c in frame else np.nan for c in ad["cols"]})
    center = pd.Series(ad["center"], index=ad["cols"])
    Z = ((X.fillna(center) - center) / np.asarray(ad["scale"])).to_numpy(dtype=np.float32)
    d = NearestNeighbors(n_neighbors=1).fit(ad["Z"]).kneighbors(Z)[0][:, 0]
    return d / ad["thr"]


def support_label(ratio: float) -> str:
    return "有数据支持" if ratio <= 1 else f"外推：距最近实验点为常规间距的 {ratio:.1f} 倍"


def defaults_row(bundle) -> dict:
    dom = bundle["domain"]
    row = {c: v["median"] for c, v in dom["num"].items()}
    row.update({c: v["mode"] for c, v in dom["cat"].items()})
    return row


def predict(bundle: dict, new: pd.DataFrame) -> pd.DataFrame:
    """对新样本预测全部目标；回归给出 90% 经验区间，分类给出概率；标出超出训练范围的特征。"""
    num, cat = bundle["num_features"], bundle["cat_features"]
    missing = [c for c in num + cat if c not in new.columns]
    if missing:
        raise ValueError("新数据缺少特征列：" + ", ".join(map(str, missing[:10])))
    X = _prepare_X(new, num, cat)
    out = pd.DataFrame(index=new.index)
    for t, info in bundle["targets"].items():
        if "model" not in info:
            continue
        p = info["model"].predict(X)
        if info["task"] == REG:
            out[f"{t}（预测）"] = p
            q = info.get("interval90")
            if q is not None:
                out[f"{t} 90%区间下限"] = p - q
                out[f"{t} 90%区间上限"] = p + q
        else:
            cls = info["classes"]
            out[f"{t}（预测）"] = [cls[int(i)] for i in p]
            if hasattr(info["model"], "predict_proba"):
                try:
                    out[f"{t} 置信度"] = info["model"].predict_proba(X).max(axis=1)
                except Exception:  # noqa: BLE001
                    pass
    out["超出训练范围的特征"] = [", ".join(domain_flags(bundle, X.loc[i])) for i in X.index]
    ratio = domain_distance(bundle, X)
    if ratio is not None:
        out["数据支持度"] = [support_label(r) for r in ratio]
    return out


def domain_flags(bundle, row) -> list:
    flags = []
    for c, r in bundle["domain"]["num"].items():
        v = row.get(c)
        if v is not None and pd.notna(v) and (v < r["min"] or v > r["max"]):
            flags.append(str(c))
    for c, r in bundle["domain"]["cat"].items():
        v = row.get(c)
        if v is not None and pd.notna(v) and str(v) not in r["levels"]:
            flags.append(str(c))
    return flags


def partial_dependence(bundle, target, feature, n_grid=30, base=None) -> pd.DataFrame:
    """单特征部分依赖：其他特征取训练数据典型值（或 base），扫描该特征。"""
    info = bundle["targets"][target]
    dom = bundle["domain"]
    base = dict(base or defaults_row(bundle))
    if feature in dom["num"]:
        r = dom["num"][feature]
        grid = np.linspace(r["min"], r["max"], n_grid)
    else:
        grid = dom["cat"][feature]["levels"]
    rows = pd.DataFrame([{**base, feature: g} for g in grid])
    X = _prepare_X(rows, bundle["num_features"], bundle["cat_features"])
    if info["task"] == REG:
        y = info["model"].predict(X)
        return pd.DataFrame({feature: grid, "prediction": y})
    proba = info["model"].predict_proba(X)
    df = pd.DataFrame(proba, columns=[f"P({c})" for c in info["classes"]])
    df.insert(0, feature, grid)
    return df


# ---------------- 5. 多目标优化 ----------------
def optimize(bundle: dict, objectives: dict, bounds: dict | None = None, fixed: dict | None = None,
             n_samples: int = 5000, seed: int = 42, top: int = 30) -> pd.DataFrame:
    """随机搜索 + 非支配排序。

    objectives: {target: ("max"|"min"|"target", value|None)}；分类目标用 ("class", 类别名) 最大化该类概率。
    bounds: {数值特征: (lo, hi)}，默认训练范围；fixed: {特征: 值}。
    """
    rng = np.random.default_rng(seed)
    dom = bundle["domain"]
    ad = dom.get("ad")
    bounds, fixed = dict(bounds or {}), dict(fixed or {})
    # 候选点一半在搜索范围内均匀采样（探索），一半在已有实验点附近小幅扰动（有数据支持的区域）
    n_box = n_samples if not ad else n_samples // 2
    n_near = n_samples - n_box
    near = None
    if n_near:
        idx = rng.integers(0, len(ad["Z"]), n_near)
        Zs = ad["Z"][idx] + rng.normal(0, 0.15, (n_near, len(ad["cols"])))
        near = pd.DataFrame(Zs * np.asarray(ad["scale"]) + np.asarray(ad["center"]), columns=ad["cols"])
    cand = {}
    for c, r in dom["num"].items():
        if c in fixed:
            cand[c] = np.full(n_samples, float(fixed[c]))
            continue
        lo, hi = bounds.get(c, (r["min"], r["max"]))
        lv = np.asarray([u for u in r.get("levels") or [] if lo <= u <= hi])
        box = rng.choice(lv, n_box) if len(lv) else rng.uniform(lo, hi, n_box)
        if near is not None:
            v = np.clip(near[c].to_numpy(), lo, hi)
            if len(lv):          # 档位类特征：吸附到最近的已出现取值
                v = lv[np.abs(v[:, None] - lv[None, :]).argmin(1)]
            box = np.concatenate([box, v])
        cand[c] = box
    for c, r in dom["cat"].items():
        cand[c] = (np.full(n_samples, fixed[c], dtype=object) if c in fixed
                   else rng.choice(r["levels"], n_samples))
    C = pd.DataFrame(cand)[bundle["features"]]
    X = _prepare_X(C, bundle["num_features"], bundle["cat_features"])
    scores, shown = [], {}
    for t, (mode, val) in objectives.items():
        info = bundle["targets"][t]
        if info["task"] == REG:
            p = info["model"].predict(X)
            shown[f"{t}（预测）"] = p
            if mode == "max":
                scores.append(p)
            elif mode == "min":
                scores.append(-p)
            else:
                scores.append(-np.abs(p - float(val)))
        else:
            pr = info["model"].predict_proba(X)
            j = info["classes"].index(str(val)) if val is not None and str(val) in info["classes"] else len(info["classes"]) - 1
            shown[f"P({t}={info['classes'][j]})"] = pr[:, j]
            scores.append(pr[:, j])
    S = np.column_stack(scores)
    ratio = domain_distance(bundle, X)
    supported = np.ones(len(S), dtype=bool) if ratio is None else ratio <= 1
    # Pareto 前沿只在有数据支持的候选中计算：外推点的预测不可靠，不能作为推荐依据
    front = np.zeros(len(S), dtype=bool)
    pool = supported if supported.any() else np.ones(len(S), dtype=bool)
    front[np.where(pool)[0][pareto_mask(S[pool])]] = True
    res = C.copy()
    for k, v in shown.items():
        res[k] = v
    res["Pareto 最优"] = front
    if ratio is not None:
        res["数据支持"] = supported
        res["距已有数据（常规间距倍数）"] = np.round(ratio, 2)
    # 排序：有数据支持 → Pareto 前沿 → 各目标标准化得分之和
    z = (S - S.mean(0)) / (S.std(0) + 1e-12)
    res["综合得分"] = z.sum(1)
    keys = (["数据支持"] if ratio is not None else []) + ["Pareto 最优", "综合得分"]
    res = res.sort_values(keys, ascending=[False] * len(keys))
    return res.head(top).reset_index(drop=True)


def pareto_mask(S: np.ndarray) -> np.ndarray:
    """S 越大越好；返回非支配解布尔掩码。"""
    n = len(S)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = np.all(S >= S[i], axis=1) & np.any(S > S[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


# ---------------- 6. 项目保存 / 读取 / 导出 ----------------
def project_dir(root: Path, name: str) -> Path:
    safe = re.sub(r"[\\/:*?\"<>|]+", "_", str(name)).strip() or "未命名项目"
    return Path(root) / "data" / "general" / safe


def list_projects(root: Path) -> list[str]:
    base = Path(root) / "data" / "general"
    if not base.exists():
        return []
    items = [p for p in base.iterdir() if p.is_dir() and (p / "project.json").exists()]
    items.sort(key=lambda p: (p / "project.json").stat().st_mtime, reverse=True)
    return [p.name for p in items]


def save_project(root: Path, name: str, df: pd.DataFrame, roles: dict, bundle: dict | None = None,
                 source: str = "") -> Path:
    d = project_dir(root, name)
    d.mkdir(parents=True, exist_ok=True)
    df.to_pickle(d / "data.pkl")
    meta = {"name": d.name, "source": source, "rows": int(len(df)), "cols": int(df.shape[1]),
            "roles": roles, "saved": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "engine_version": ENGINE_VERSION, "has_model": bundle is not None}
    if bundle is not None:
        joblib.dump(bundle, d / "model.joblib")
        meta["model_created"] = bundle.get("created")
    (d / "project.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def load_project(root: Path, name: str):
    d = project_dir(root, name)
    meta = json.loads((d / "project.json").read_text(encoding="utf-8"))
    df = pd.read_pickle(d / "data.pkl")
    bundle = joblib.load(d / "model.joblib") if (d / "model.joblib").exists() else None
    return df, meta, bundle


def leaderboard_display(info: dict) -> pd.DataFrame:
    """排行榜的界面 / 导出版本：中文列名，状态写成人话。"""
    lb = info["leaderboard"].drop(columns=["model"], errors="ignore").copy()
    pm = PRIMARY_METRIC[info["task"]]
    lb = lb.rename(columns={**METRIC_ZH, f"{pm}_std": f"{METRIC_ZH[pm]} 逐折标准差", "耗时s": "耗时（秒）",
                            "status": "状态"})
    if "状态" in lb:
        lb["状态"] = lb["状态"].replace({"ok": "完成"})
    return lb.round(4)


def bundle_summary(bundle: dict) -> pd.DataFrame:
    rows = []
    for t, info in bundle["targets"].items():
        if "model" not in info:
            rows.append({"目标": t, "任务": TASK_ZH.get(info.get("task"), ""), "最优模型": "—",
                         "主指标": info.get("error", "")})
            continue
        pm = PRIMARY_METRIC[info["task"]]
        row = {"目标": t, "任务": TASK_ZH[info["task"]], "样本数": info["n"],
               "最优模型": info["best_label"], "验证方式": info["cv_desc"],
               METRIC_ZH[pm]: round(info["metrics"].get(pm, np.nan), 3),
               **({"RMSE": round(info["metrics"]["RMSE"], 4)} if info["task"] == REG else
                  {"宏平均 F1": round(info["metrics"]["F1_macro"], 3)})}
        if info.get("nested"):
            row[f"嵌套 CV {METRIC_ZH[pm]}（无偏）"] = round(info["nested"]["metrics"].get(pm, np.nan), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def model_card(bundle: dict, project: str = "") -> str:
    """Markdown 模型卡：数据、方法、验证、结果、局限——随模型一起交付。"""
    L = [f"# 模型卡｜{project or '通用机器学习项目'}", "",
         f"- 生成时间：{bundle['created']}　引擎版本：{bundle['engine_version']}",
         f"- 样本数：{bundle['n_rows']}　特征数：{len(bundle['features'])}"
         f"（数值 {len(bundle['num_features'])}，类别 {len(bundle['cat_features'])}）",
         f"- 分组列：{bundle.get('group') or '无'}", "", "## 方法", "",
         "- 预处理（随每一折单独拟合，防止信息泄漏）：数值列中位数填补，需要时标准化；类别列众数填补 + 独热编码。",
         "- 交叉验证：有分组列时按组划分；没有分组列但存在输入条件完全相同的重复测量时，自动按相同条件分组，"
         "避免同一条件同时出现在训练与验证中。",
         "- 模型选择：每个目标在候选模型中按折外主指标选最优，再用全部数据重训用于预测。"
         "最优模型的折外指标是在同一批折上先比较后报告的，含轻微的模型选择乐观偏差；"
         "开启嵌套交叉验证时另行报告无偏估计。",
         "- 指标：R² / RMSE / MAE 由全部折外预测合并计算；排行榜中的标准差为逐折指标的标准差。",
         "- 90% 预测区间：折外绝对残差的 90% 分位数 q，区间为 预测值 ± q（经验区间，假设误差大小在数据范围内大致均匀；"
         "外推样本不适用）。",
         "- 适用域：数值特征稳健标准化后，新样本到最近训练样本的距离超过训练样本间最近邻距离的 95% 分位数时，标记为外推。",
         "", "## 结果", ""]
    summ = bundle_summary(bundle)
    if len(summ):
        L.append("| " + " | ".join(summ.columns) + " |")
        L.append("|" + "---|" * len(summ.columns))
        for _, r in summ.iterrows():
            L.append("| " + " | ".join(str(v) for v in r.values) + " |")
    L += ["", "## 特征", "", ", ".join(map(str, bundle["features"])), "",
          "## 使用限制", "",
          "- 只在训练数据覆盖的范围内可靠；预测表的「超出训练范围的特征」列非空时需谨慎。",
          "- 指标衡量的是对同分布新样本的泛化能力，不代表因果关系。",
          "- 小样本（< 30）时指标波动大，建议补充数据后重训。", ""]
    return "\n".join(L)


def export_workbook(bundle: dict, df: pd.DataFrame, project: str = "") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"项目": [project], "生成时间": [bundle["created"]], "样本数": [bundle["n_rows"]],
                      "说明": ["全部指标来自折外预测；本工作簿可直接导入 Origin / Prism / Excel 作图"]}
                     ).to_excel(w, sheet_name="说明", index=False)
        bundle_summary(bundle).to_excel(w, sheet_name="结果汇总", index=False)
        df.to_excel(w, sheet_name="数据集", index=False)
        for i, (t, info) in enumerate(bundle["targets"].items(), 1):
            tag = f"T{i}"
            leaderboard_display(info).to_excel(
                w, sheet_name=f"{tag}_模型排行", index=False)
            if "oof" in info:
                info["oof"].to_excel(w, sheet_name=f"{tag}_折外预测", index=False)
                info["importance"].to_excel(w, sheet_name=f"{tag}_特征重要性", index=False)
                info["folds"].to_excel(w, sheet_name=f"{tag}_逐折指标", index=False)
        dom = bundle["domain"]
        pd.DataFrame([{"特征": c, **v} for c, v in dom["num"].items()]).to_excel(
            w, sheet_name="训练范围", index=False)
        pd.DataFrame({"工作表": [f"T{i}" for i in range(1, len(bundle["targets"]) + 1)],
                      "目标": list(bundle["targets"])}).to_excel(w, sheet_name="目标编号", index=False)
    return buf.getvalue()


# ---------------- 7. 示例数据（全部来自 scikit-learn 自带数据，离线可用） ----------------
def example_datasets() -> dict:
    return {
        "糖尿病病情进展（回归，442 行）": "diabetes",
        "葡萄酒品种识别（三分类，178 行）": "wine",
        "乳腺肿瘤良恶性（二分类，569 行）": "cancer",
    }


def load_example(key: str) -> pd.DataFrame:
    from sklearn import datasets as ds
    if key == "diabetes":
        b = ds.load_diabetes(as_frame=True, scaled=False)
        df = b.frame.rename(columns={"target": "disease_progression"})
    elif key == "wine":
        b = ds.load_wine(as_frame=True)
        df = b.frame.copy()
        df["target"] = df["target"].map(dict(enumerate(b.target_names)))
        df = df.rename(columns={"target": "cultivar"})
    else:
        b = ds.load_breast_cancer(as_frame=True)
        df = b.frame.copy()
        df["target"] = df["target"].map({0: "malignant", 1: "benign"})
        df = df.rename(columns={"target": "diagnosis"})
    return df
