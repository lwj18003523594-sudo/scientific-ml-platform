# -*- coding: utf-8 -*-
"""物理约束注入训练流程（不修改 model_chain.py 一个字节）。

两种策略：
  audit（默认）  训练路径与 V1.8 逐位一致（同一 train_chain_full），只在前后加两道物理关：
                 训练前数据筛查（硬约束违反行隔离）+ 训练后物理审计（OOF 预测越界率、
                 单调规律敏感性检验）。
  monotone       在 audit 基础上，对 enforce_in_training=true 的单调规律，向 Stage1/2 的
                 XGBoost 注入 monotone_constraints（运行期注入，见 inject_monotone）。
                 结果作为「物理约束变体模型」单独保存，必须通过 compare_strategies 的全链
                 分组 CV 对照后由用户决定是否设为正式模型。

为什么不直接改 model_chain：用户红线规定 GroupKFold / OOF / 三级代理模型核心不得修改。
注入通过上下文管理器在运行期替换 model_chain 模块内的 _fit_one_oof / _base_xgb 查找，
退出上下文即完全恢复；默认路径不经过任何注入代码。
Stage 3（GP / RF）不支持单调约束，只做审计。
"""
import contextvars
import json
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import model_chain as mc
from ..config import ROOT
from .engine import PhysicsGuard

OUT_DIR = ROOT / "outputs" / "physics_guard"
_CURRENT = contextvars.ContextVar("pg_monotone_current", default=(None, None))
_MISMATCH_LOG = []

try:  # 真实 xgboost 存在时定义可 pickle 的模块级子类
    from xgboost import XGBRegressor as _XGBR

    class MonotoneXGBRegressor(_XGBR):
        """拟合时按「当前特征顺序」生成 monotone_constraints 的 XGBRegressor。

        Pipeline 中 SimpleImputer 会丢弃训练折内全缺失的列，导致特征数变化；
        此时无法安全对齐约束向量 → 本次拟合不施加约束并记录（宁可不约束，不可错约束）。
        """

        def fit(self, X, y, **kw):
            names = getattr(self, "_pg_feature_names", None) or []
            spec = getattr(self, "_pg_spec", None) or {}
            n = np.asarray(X).shape[1]
            if names and len(names) == n and spec:
                vec = tuple(int(spec.get(c, 0)) for c in names)
                self.set_params(monotone_constraints=vec if any(vec) else None)
            else:
                self.set_params(monotone_constraints=None)
                if spec:
                    _MISMATCH_LOG.append({"target": getattr(self, "_pg_target", None),
                                          "expected": len(names), "got": int(n)})
            return super().fit(X, y, **kw)
except Exception:  # noqa: BLE001
    MonotoneXGBRegressor = None


def monotone_spec(guard: PhysicsGuard, bundle_features=None):
    """{target: {feature: ±1}}：仅 enforce_in_training=true 的单调规律。

    features 未配置时默认约束 x 本身和上游预测列 pred_x。
    """
    spec = {}
    for r in guard.monotonic:
        if not r.enforce_in_training:
            continue
        feats = list(r.features) or [r.x, f"pred_{r.x}"]
        d = spec.setdefault(r.y, {})
        for f in feats:
            if d.get(f, r.dir) != r.dir:
                raise ValueError(f"单调约束冲突：{r.y} 对 {f} 同时要求 +1 与 -1")
            d[f] = r.dir
    return spec


@contextmanager
def inject_monotone(spec):
    """运行期向 model_chain 的 XGBoost 注入单调约束；退出即恢复原函数。"""
    if MonotoneXGBRegressor is None:
        raise RuntimeError("当前环境无 xgboost，无法使用单调约束训练策略")
    # V1.10（T3）双向守卫：学习器注入已启用且回归级非 xgb 时，monotone 拒绝组合
    if getattr(mc._base_xgb, "_is_learner_injection", False):
        raise ValueError(
            "单调约束训练策略（monotone）仅支持 XGBoost 学习器：检测到学习器注入"
            "（非默认配置）已启用，二者不能组合。请关闭 monotone 策略或改用 C0/C2 配置。")
    orig_fit, orig_base = mc._fit_one_oof, mc._base_xgb

    def fit_wrapper(X, y, groups=None, seed=42):
        target = getattr(y, "name", None)
        token = _CURRENT.set((list(X.columns), (spec.get(target) or {}), target))
        try:
            return orig_fit(X, y, groups, seed=seed)
        finally:
            _CURRENT.reset(token)

    def base_wrapper(seed=42):
        m = orig_base(seed)
        cur = _CURRENT.get()
        if not cur or cur[0] is None or not cur[1]:
            return m
        cols, s, target = cur
        mm = MonotoneXGBRegressor(**m.get_params())
        mm._pg_feature_names, mm._pg_spec, mm._pg_target = cols, s, target
        return mm

    base_wrapper._is_monotone_wrapper = True
    fit_wrapper._is_monotone_wrapper = True
    mc._fit_one_oof, mc._base_xgb = fit_wrapper, base_wrapper
    try:
        yield
    finally:
        mc._fit_one_oof, mc._base_xgb = orig_fit, orig_base


def _oof_frame(bundle, df):
    """全链 CV 折外预测拼成「输入 + 各层预测」宽表（列名去 pred_ 前缀），供物理审计。"""
    oof = (bundle.get("chain_cv") or {}).get("oof_predictions") or {}
    parts = [df.reindex(columns=list(bundle.get("x_cols") or []) +
                        list(bundle.get("material_cols") or []))]
    for stage in ("stage1", "stage15", "stage2", "stage3"):
        f = oof.get(stage)
        if isinstance(f, pd.DataFrame) and len(f.columns):
            num = f.apply(pd.to_numeric, errors="coerce")
            parts.append(num.loc[:, num.notna().any()])
    return pd.concat(parts, axis=1)


def audit_bundle(bundle, df, schema, guard: PhysicsGuard):
    """训练后物理审计：① 折外预测的物理越界率 ② 单调规律链式敏感性检验 ③ 真实数据违约统计。"""
    guard.fit_scales(df, bundle)
    oof_frame = _oof_frame(bundle, df)
    rep_oof = guard.evaluate(oof_frame, source="model")
    rep_data = guard.evaluate(df)
    mono = guard.audit_monotonic(bundle, df, schema)
    n_mono_viol = int((mono["判定"] == "违反").sum()) if len(mono) else 0
    return {
        "rule_version": guard.version,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "oof_counts": rep_oof.counts(),
        "oof_summary": rep_oof.summary,
        "data_counts": rep_data.counts(),
        "data_summary": rep_data.summary,
        "monotonic": mono,
        "n_monotonic_violations": n_mono_viol,
        "scales": dict(guard.scales),
        "monotone_alignment_skips": list(_MISMATCH_LOG),
    }


def _jsonable(audit):
    out = {}
    for k, v in audit.items():
        out[k] = v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v
    return out


def train_with_guard(df, schema, model_path, guard: PhysicsGuard, *, strategy="audit",
                     screen=True, seed=42, n_splits=None, out_dir=None,
                     learner_config=None, learner_reason=None,
                     derived_features=None):
    """物理边界约束训练入口（平台训练按钮应调用本函数而非直接调用 train_chain_full）。

    V1.10（T3，R-AMEND-1）：learner_config 为学习器配置（预设名 C0–C4 / 逐级 dict /
    None=默认 C0）。非默认配置必须由界面二次确认后传入，learner_reason 记录选择原因。
    V1.10（T6）：derived_features 为派生物理特征 id 列表（默认 None=关闭）；启用时
    训练全程生效，bundle["derived_features"] 记录，训练结束自动关闭。
    返回 (bundle, audit)。bundle["physics_guard"] 记录规则版本、策略、隔离行数、尺度与审计摘要；
    同时写出 outputs/physics_guard/ 下的 json / csv 审计留档。
    """
    if strategy not in ("audit", "monotone"):
        raise ValueError("strategy 只能是 audit 或 monotone")
    out_dir = Path(out_dir or OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    quarantine = pd.DataFrame()
    train_df = df
    if screen:
        train_df, quarantine, _ = guard.screen(df)
        if len(quarantine):
            quarantine.to_csv(out_dir / f"quarantine_{ts}.csv", encoding="utf-8-sig")
    _MISMATCH_LOG.clear()
    # V1.10（T6）：派生物理特征（默认关闭；显式启用 → 训练全程生效，finally 恢复关闭）
    from ..features import enable_derived, disable_derived
    if derived_features:
        enable_derived(derived_features)
    try:
        # V1.10（T3）：学习器注入包裹整个训练（含全链 CV 每折重训）；C0 不替换任何构造点。
        # 顺序关键（monotone 分支）：学习器注入在外层（标记 _is_learner_injection），
        # monotone 进入时才能检测组合并拒绝「非 xgb + monotone」。
        from ..learners import inject_learners, record_learner_config
        _lc = inject_learners(learner_config)
        if strategy == "monotone":
            spec = monotone_spec(guard)
            with _lc, inject_monotone(spec):
                bundle = mc.train_chain_full(train_df, schema, model_path,
                                             seed=seed, n_splits=n_splits)
        else:
            spec = {}
            with _lc:
                bundle = mc.train_chain_full(train_df, schema, model_path,
                                             seed=seed, n_splits=n_splits)
        record_learner_config(bundle)  # 在注入上下文内记录实际使用的学习器
        if learner_config is not None and \
                bundle["learner_config"].get("preset") not in (None, "C0"):
            bundle["learner_config"]["reason"] = learner_reason or "（未填写选择理由）"
        audit = audit_bundle(bundle, train_df, schema, guard)
    finally:
        disable_derived()
    # 数据指纹口径：bundle["dataset_hash"] 用于判断「模型是否对应当前数据」（model_staleness），
    # 因此记录**筛查前完整数据**的指纹；实际参与训练的子集指纹另存（manifest 中仍为子集指纹）。
    import hashlib as _hl
    trained_subset_hash = bundle.get("dataset_hash")
    if len(quarantine):
        bundle["dataset_hash"] = _hl.sha256(df.to_csv(index=True).encode("utf-8")).hexdigest()
    bundle["physics_guard"] = {
        "trained_subset_hash": trained_subset_hash,
        "rule_version": guard.version, "strategy": strategy, "mode_id": guard.mode_id,
        "monotone_spec": spec, "n_quarantined": int(len(quarantine)),
        "quarantined_index": [str(i) for i in quarantine.index],
        "scales": audit["scales"],
        "oof_counts": audit["oof_counts"], "data_counts": audit["data_counts"],
        "n_monotonic_violations": audit["n_monotonic_violations"],
        "audited_at": audit["generated_at"],
    }
    if derived_features:
        bundle["derived_features"] = {"enabled": list(derived_features), "config": {}}
        # 修正（T6）：inner 的 dump 发生在 disable 之前（无派生记录）——此处补写后
        # 重新落盘，保证 latest_chain 与 history 副本都带 derived_features 记录
        if model_path is not None:
            joblib.dump(bundle, model_path)
            hist = Path(model_path).parent / "history" / bundle["model_version"]
            if hist.is_dir():
                joblib.dump(bundle, hist / "model.joblib")
    if model_path is not None:
        joblib.dump(bundle, model_path)
        hist = Path(model_path).parent / "history" / bundle["model_version"]
        if hist.is_dir():
            joblib.dump(bundle, hist / "model.joblib")
            (hist / "physics_audit.json").write_text(
                json.dumps(_jsonable(audit), ensure_ascii=False, indent=1, default=str),
                encoding="utf-8")
    (out_dir / f"physics_audit_{strategy}_{ts}.json").write_text(
        json.dumps(_jsonable(audit), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return bundle, audit


def compare_strategies(df, schema, guard: PhysicsGuard, *, seed=42, n_splits=None,
                       work_dir=None):
    """同一数据、同一折划分下对照 audit 与 monotone 两种策略（交叉反证：数据 vs 物理先验）。

    判读：
      - 约束后 CV 指标基本不降（ΔR² ≥ -0.02）且物理违反减少 → 物理先验与数据相容，推荐约束版；
      - 约束后 CV 指标明显下降 → 数据与物理先验冲突：要么该规律在本工艺窗口不成立，
        要么数据存在系统误差——这本身是需要补实验澄清的科研发现，不能简单选择任一模型。
    """
    work = Path(work_dir or (OUT_DIR / "compare_tmp"))
    work.mkdir(parents=True, exist_ok=True)
    res = {}
    for strat in ("audit", "monotone"):
        b, a = train_with_guard(df, schema, work / f"{strat}.joblib", guard, strategy=strat,
                                seed=seed, n_splits=n_splits, out_dir=work)
        res[strat] = (b, a)
    rows = []
    mb, mm = res["audit"][0]["chain_cv"]["metrics"], res["monotone"][0]["chain_cv"]["metrics"]
    for stage in ("stage1", "stage2", "stage3"):
        for t in sorted(set(mb.get(stage, {})) | set(mm.get(stage, {}))):
            r0 = (mb.get(stage, {}).get(t) or {}).get("R2")
            r1 = (mm.get(stage, {}).get(t) or {}).get("R2")
            rows.append({"层级": stage, "目标": t, "R2_基线": r0, "R2_物理约束": r1,
                         "ΔR2": None if (r0 is None or r1 is None) else round(r1 - r0, 4)})
    metrics = pd.DataFrame(rows)
    mono0, mono1 = res["audit"][1]["monotonic"], res["monotone"][1]["monotonic"]
    phys = pd.DataFrame({
        "指标": ["折外预测硬约束违反次数", "单调规律违反条数"],
        "基线": [res["audit"][1]["oof_counts"]["n_hard_violations"],
                 res["audit"][1]["n_monotonic_violations"]],
        "物理约束": [res["monotone"][1]["oof_counts"]["n_hard_violations"],
                     res["monotone"][1]["n_monotonic_violations"]],
    })
    worst = metrics["ΔR2"].dropna().min() if metrics["ΔR2"].notna().any() else 0.0
    fewer = (phys["物理约束"] <= phys["基线"]).all() and (phys["物理约束"] < phys["基线"]).any()
    if worst >= -0.02 and fewer:
        decision = "推荐物理约束版：预测精度基本不变，物理违反减少（物理先验与数据相容）"
    elif worst >= -0.02:
        decision = "两者相当：物理约束未带来可测改进，可保留基线；约束版可作稳健性对照"
    else:
        decision = (f"存在冲突：施加物理先验后最差目标 ΔR²={worst:.3f}。数据与先验不相容——"
                    "需排查数据系统误差或该规律在当前工艺窗口的适用性，建议补实验后再决定")
    shutil.rmtree(work / "history", ignore_errors=True)
    return {"metrics": metrics, "physics": phys, "decision": decision,
            "monotonic_baseline": mono0, "monotonic_constrained": mono1,
            "bundles": {k: v[0] for k, v in res.items()}}
