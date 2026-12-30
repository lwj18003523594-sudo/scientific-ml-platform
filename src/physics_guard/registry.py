# -*- coding: utf-8 -*-
"""约束注册中心：读取 YAML → 编译 → 结构校验 → 生成 PhysicsGuard。

规则来源（单一事实源）：
  config/physics_constraints.yaml   逐行约束 + 单调规律覆盖项
  config/physics_expectations.yaml  L4 物理一致性检验的期望方向（import_expectations 时并入）
规则版本 = 两个文件内容的 sha256 前 10 位；写入每一份审查结果，保证结果可追溯到规则版本。
"""
import hashlib
from pathlib import Path

import yaml

from ..config import ROOT
from .expr import ExprError
from .spec import (KINDS, SEVERITIES, EVIDENCE_LEVELS, SOURCES, ON_PREDICTION, LAYERS,
                   constraint_from_dict)

CONSTRAINT_FILE = ROOT / "config" / "physics_constraints.yaml"
EXPECT_FILE = ROOT / "config" / "physics_expectations.yaml"

_KNOWN_FIELDS = {"id", "name", "kind", "severity", "layer", "evidence_level", "basis",
                 "applies_to", "modes", "when", "var", "min", "max", "expr", "abs_tol",
                 "rel_tol", "on_prediction", "max_projection_sigma", "x", "y", "dir",
                 "features", "enforce_in_training", "max_violation_rate"}


def _read(path):
    path = Path(path)
    if not path.exists():
        return {}, b""
    raw = path.read_bytes()
    return yaml.safe_load(raw.decode("utf-8")) or {}, raw


def _resolve_const(v, constants):
    if isinstance(v, str) and v in constants:
        return float(constants[v])
    return v


def schema_variables(schema):
    out = set()
    for sec, cols in (schema or {}).items():
        if isinstance(cols, dict):
            out |= set(cols)
    # 平台派生特征（features.add_physics_features）
    out |= {"total_current_A", "current_difference_A", "current_imbalance_ratio",
            "electrical_power_W", "total_gas_flow_slpm", "H2_Ar_ratio",
            "specific_power_W_per_g_min", "particle_flight_time_ms_proxy"}
    return out


def load_rules(mode_id="dual_anode", schema=None, constraint_file=None, expect_file=None):
    """返回 (row_constraints, monotonic_rules, constants, version, issues, untestable_by_schema)。"""
    cfg, raw1 = _read(constraint_file or CONSTRAINT_FILE)
    exp_cfg, raw2 = _read(expect_file or EXPECT_FILE)
    version = "pg_" + hashlib.sha256(raw1 + b"\n--\n" + raw2).hexdigest()[:10]
    constants = {k: float(v) for k, v in (cfg.get("constants") or {}).items()}
    defaults = dict(cfg.get("defaults") or {})
    issues = []
    rows, mono, seen = [], [], set()
    svars = schema_variables(schema) if schema else None
    untestable = []

    def _validate(c, raw):
        if c.id in seen:
            issues.append(f"[ERROR] 约束编号重复：{c.id}")
        seen.add(c.id)
        unknown = set(raw) - _KNOWN_FIELDS
        if unknown:
            issues.append(f"[WARN] {c.id} 含未知字段 {sorted(unknown)}（已忽略，疑似拼写错误）")
        if c.kind not in KINDS:
            issues.append(f"[ERROR] {c.id} kind={c.kind} 不合法（{KINDS}）")
            return False
        if c.severity not in SEVERITIES:
            issues.append(f"[ERROR] {c.id} severity={c.severity} 不合法")
        if c.evidence_level not in EVIDENCE_LEVELS:
            issues.append(f"[WARN] {c.id} evidence_level={c.evidence_level} 不在 {EVIDENCE_LEVELS}")
        if c.on_prediction not in ON_PREDICTION:
            issues.append(f"[ERROR] {c.id} on_prediction={c.on_prediction} 不合法")
        if c.layer not in LAYERS:
            issues.append(f"[WARN] {c.id} layer={c.layer} 不在 {LAYERS}")
        bad_src = set(c.applies_to) - set(SOURCES)
        if bad_src:
            issues.append(f"[ERROR] {c.id} applies_to 含未知来源 {sorted(bad_src)}")
        if c.kind == "bound":
            if not c.var:
                issues.append(f"[ERROR] {c.id} bound 约束缺少 var")
                return False
            if c.min is None and c.max is None:
                issues.append(f"[ERROR] {c.id} bound 约束至少需要 min 或 max")
                return False
            if c.min is not None and c.max is not None and c.min > c.max:
                issues.append(f"[ERROR] {c.id} min > max")
                return False
            if c.on_prediction == "project" and c.severity == "soft":
                issues.append(f"[WARN] {c.id} 软约束不应投影（已按 flag 处理）")
                c.on_prediction = "flag"
        if c.kind in ("relation", "identity") and not c.expr:
            issues.append(f"[ERROR] {c.id} 缺少 expr")
            return False
        if c.kind == "monotonic" and (not c.x or not c.y or c.dir not in (1, -1)):
            issues.append(f"[ERROR] {c.id} 单调规律缺少 x / y / dir")
            return False
        try:
            vars_ = c.compile()
        except ExprError as e:
            issues.append(f"[ERROR] {c.id} 公式错误：{e}")
            return False
        if svars is not None and c.applies(mode_id) and not (vars_ <= svars):
            untestable.append((c.id, sorted(vars_ - svars)))
        return True

    for raw in cfg.get("constraints") or []:
        raw = dict(raw)
        for k in ("min", "max"):
            raw[k] = _resolve_const(raw.get(k), constants)
        try:
            c = constraint_from_dict(raw, constants, defaults)
        except Exception as e:  # noqa: BLE001
            issues.append(f"[ERROR] 约束条目无法解析：{raw.get('id', '?')}（{e}）")
            continue
        if _validate(c, raw) and c.applies(mode_id):
            (mono if c.kind == "monotonic" else rows).append(c)

    mcfg = cfg.get("monotonic") or {}
    mdefaults = {"kind": "monotonic", **(mcfg.get("defaults") or {})}
    overrides = mcfg.get("overrides") or {}
    entries = []
    if mcfg.get("import_expectations", True):
        for i, e in enumerate(exp_cfg.get("expectations") or []):
            entries.append({"id": f"MON-{i + 1:02d}", **e})
    entries += list(mcfg.get("extra") or [])
    for e in entries:
        key = f"{e.get('x')}->{e.get('y')}"
        raw = {**mdefaults, **e, **(overrides.get(key) or {}), "kind": "monotonic"}
        raw.setdefault("severity", "soft")
        raw.setdefault("name", f"{e.get('x')} → {e.get('y')}")
        try:
            c = constraint_from_dict(raw, constants)
        except Exception as ex:  # noqa: BLE001
            issues.append(f"[ERROR] 单调规律 {key} 无法解析（{ex}）")
            continue
        if _validate(c, raw) and c.applies(mode_id):
            mono.append(c)
    for key in overrides:
        if not any(f"{m.x}->{m.y}" == key for m in mono):
            issues.append(f"[WARN] monotonic.overrides 中的 {key} 没有对应规律（检查 x/y 拼写）")
    return rows, mono, constants, version, issues, untestable
