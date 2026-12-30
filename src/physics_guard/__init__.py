# -*- coding: utf-8 -*-
"""物理边界约束模块（PhysicsGuard）—— V1.9 平台核心逻辑控制器。

核心思想：机器学习结果只有落在物理原理边界内才可被采信。本模块把物理定律、
边界条件与约束规则作为一等公民注入平台全流程：

    数据入口  ──screen()──────────►  训练（train_with_guard：audit / monotone）
                                          │
                                          ▼ audit_bundle()：折外预测越界率 + 单调规律敏感性
    预测出口  ◄─guarded_predict()──  三级代理模型（model_chain，未改动）
    优化出口  ◄─random_pareto_search(physics_guard=…)
    发布出口  ◄─OutputGate.release() / assert_clean()
    验证闭环  ──crosscheck(literature | experiment | simulation)：物理 × 观测 × 模型 三方互检

公共接口：
    load_guard(mode_id, schema=None, bundle=None) -> PhysicsGuard
    guarded_predict(df_inputs, bundle, guard)      -> dict
    train_with_guard / compare_strategies / audit_bundle
    crosscheck(kind, obs_df, bundle, guard, schema)
    OutputGate(guard)
"""
import pandas as pd

from .engine import (PhysicsGuard, GuardReport, ROW_OK, ROW_FLAGGED, ROW_PROJECTED,
                     ROW_REJECTED, ROW_STATUS_ZH, normalize_source)
from .registry import load_rules, CONSTRAINT_FILE
from .gate import OutputGate, EVIDENCE_LABEL

__all__ = ["PhysicsGuard", "GuardReport", "load_guard", "load_guard_strict",
           "PhysicsGuardUnavailable", "guarded_predict", "OutputGate",
           "crosscheck", "train_with_guard", "compare_strategies", "audit_bundle",
           "ROW_OK", "ROW_FLAGGED", "ROW_PROJECTED", "ROW_REJECTED", "ROW_STATUS_ZH",
           "EVIDENCE_LABEL", "CONSTRAINT_FILE", "normalize_source"]


class PhysicsGuardUnavailable(RuntimeError):
    """V1.9.1（B1）：物理边界约束控制器不可用（构建/加载失败）。

    「审查失败即关闭」原则：物理关不可用时，预测数值不展示、不导出，
    优化不运行，Quick Run 对应步骤记为 fail——绝不静默回退到无物理关路径。
    """


def load_guard_strict(mode_id="dual_anode", schema=None, bundle=None, df=None,
                      constraint_file=None, expect_file=None):
    """load_guard 的严格版：任何异常都包装为 PhysicsGuardUnavailable 抛出。

    调用方（预测页 / 逆向设计 / Quick Run）据此执行 fail-closed，而不是退回无物理关路径。
    """
    try:
        return load_guard(mode_id, schema=schema, bundle=bundle, df=df,
                          constraint_file=constraint_file, expect_file=expect_file)
    except PhysicsGuardUnavailable:
        raise
    except Exception as e:  # noqa: BLE001
        raise PhysicsGuardUnavailable(f"{type(e).__name__}: {e}") from e


def load_guard(mode_id="dual_anode", schema=None, bundle=None, df=None,
               constraint_file=None, expect_file=None):
    """加载某研究模式的物理规则并（可选）用训练数据 / 模型拟合投影尺度。"""
    rows, mono, consts, ver, issues, untestable = load_rules(
        mode_id, schema=schema, constraint_file=constraint_file, expect_file=expect_file)
    g = PhysicsGuard(rows, mono, consts, mode_id, ver, issues, untestable)
    if bundle is not None or df is not None:
        g.fit_scales(df, bundle)
    return g


def guarded_predict(df_inputs, bundle, guard, *, measured_states=None):
    """带物理边界的全链预测（predict_chain 的物理关包装，不改预测本身）。

    返回 dict：states / defects / perf / unc / melt（已过物理关的数值）、
    frame（输入+全部预测的宽表）、row_status、notes、adjustments、report、raw（未处理原值）。
    """
    from ..model_chain import predict_chain
    if not guard.scales:
        guard.fit_scales(None, bundle)
    states, defects, perf, unc, melt = predict_chain(df_inputs, bundle, return_uncertainty=True,
                                                     return_melting=True)
    mc = (melt or {}).get("continuous")
    mcl = (melt or {}).get("class")
    parts = [df_inputs, states, defects, perf]
    if isinstance(mc, pd.DataFrame) and len(mc.columns):
        parts.append(mc)
    if isinstance(mcl, pd.DataFrame) and len(mcl.columns):
        parts.append(mcl)
    frame = pd.concat(parts, axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
    guarded, status, notes, adj, rep = guard.guard_frame(frame, source="model")

    def _take(src):
        out = src.copy()
        for c in out.columns:
            if c in guarded.columns:
                out[c] = guarded[c].to_numpy()
        return out

    return {"states": _take(states), "defects": _take(defects), "perf": _take(perf),
            "unc": unc,
            "melt": {"continuous": _take(mc) if isinstance(mc, pd.DataFrame) else pd.DataFrame(),
                     "class": mcl if isinstance(mcl, pd.DataFrame) else pd.DataFrame()},
            "frame": guarded, "row_status": status, "notes": notes, "adjustments": adj,
            "report": rep, "raw": {"states": states, "defects": defects, "perf": perf}}


# V1.9.1（B4 集成时发现并修复）：以下门面函数原先在函数体内惰性
# `from .crosscheck import crosscheck`——首次调用会把子模块绑定到包命名空间，
# 覆盖同名门面函数，导致同会话第二次调用报 TypeError: 'module' object is not callable。
# 改为在包初始化时先取子模块别名，再由 def 覆盖公开名，此后不再发生再绑定。
from . import crosscheck as _crosscheck_mod  # noqa: E402
from . import training as _training_mod  # noqa: E402


def crosscheck(kind, obs_df, bundle, guard, schema, **kw):
    return _crosscheck_mod.crosscheck(kind, obs_df, bundle, guard, schema, **kw)


def train_with_guard(*a, **kw):
    return _training_mod.train_with_guard(*a, **kw)


def compare_strategies(*a, **kw):
    return _training_mod.compare_strategies(*a, **kw)


def audit_bundle(*a, **kw):
    return _training_mod.audit_bundle(*a, **kw)
