# -*- coding: utf-8 -*-
"""领域配置加载（规范第 12 节）：索引文件只引用 V2.1 已有配置并声明 V3 新增部分。

返回的 ``DomainSpec`` 供内核使用：列角色、上下界（数据医生）、单位、协变量、是否要求批次列、
物理守卫模式键、级联 DAG、派生特征（安全表达式 + 量纲校验）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config_schema import validate_domain
from .policy import ROOT

DOMAINS = ROOT / "config" / "domains"
TARGET_GROUPS = ("process_states", "defect_network", "performance_outputs", "melting_states")
FEATURE_GROUPS = ("structure_inputs", "process_inputs", "material_inputs")
ALIASES = {"generic": "generic", "dapjet": "dapjet", "dual_anode": "dapjet", "aps": "aps",
           "conventional_aps": "aps", "cascade": "cascade", "literature": "literature"}


@dataclass
class DomainSpec:
    id: str
    raw: dict
    path: Path
    sha256: str
    schema: dict = field(default_factory=dict)
    column_roles: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    covariates: list = field(default_factory=list)
    batch_key: str | None = None
    sample_key: str | None = None
    replicate_key: str | None = None
    experiment_key: str | None = None
    v21_mode: str | None = None
    derived: list = field(default_factory=list)
    physical_whitelist: list[dict] = field(default_factory=list)
    forbidden_targets: list[str] = field(default_factory=list)
    supports_mechanistic_priors: bool = True
    supports_pinn_spray: bool = True
    supports_spray_evolution: bool = True

    def whitelist_for(self, target: str) -> dict[str, str]:
        """返回领域配置中对指定 target 具有第一性原理因果依据的自变量白名单 {feature: 公式与物理依据}。"""
        out: dict[str, str] = {}
        for item in self.physical_whitelist or []:
            if str(item.get("evidence_level") or "first_principles") != "first_principles":
                continue
            feat = str(item.get("feature") or "").strip()
            if not feat:
                continue
            tgts = item.get("targets", "*")
            matched = (tgts == "*") or (isinstance(tgts, (list, tuple, set)) and ("*" in tgts or target in tgts))
            if matched:
                formula = str(item.get("formula") or "").strip()
                basis = str(item.get("basis") or "").strip()
                out[feat] = f"{formula}（{basis}）" if (formula and basis) else (formula or basis)
        return out

    @property
    def require_batch(self) -> bool:
        if "require_batch" in self.raw:
            return bool(self.raw["require_batch"]) and bool(self.batch_key)
        return bool(self.batch_key) and self.v21_mode not in (None, "literature")

    @property
    def is_generic(self) -> bool:
        return self.v21_mode is None and not bool(self.column_roles)

    def roles_hint(self) -> dict:
        return {"column_roles": dict(self.column_roles), "covariates": list(self.covariates),
                "sigma_suffix": (self.raw.get("schema_additions") or {}).get("measurement_sigma_suffix", "_std")}

    def guard(self):
        if self.v21_mode:
            from ..physics_guard import load_guard
            return load_guard(self.v21_mode, schema=self.schema)
        raw_rules = self.raw.get("physics_constraints")
        if raw_rules:
            from ..physics_guard.engine import PhysicsGuard
            from ..physics_guard.spec import constraint_from_dict
            defaults = {"severity": "hard", "on_prediction": "reject", "applies_to": ["experimental", "literature", "cfd", "model"]}
            compiled = []
            for item in raw_rules:
                c = constraint_from_dict(dict(item), {}, defaults)
                c.compile()
                compiled.append(c)
            rows = [c for c in compiled if getattr(c, "kind", None) != "monotonic"]
            mono = [c for c in compiled if getattr(c, "kind", None) == "monotonic"]
            return PhysicsGuard(rows, mono, {}, self.id, f"dom_{self.sha256[:10]}")
        return None

    def dag_stages(self) -> list:
        out = []
        for st in self.raw.get("dag") or []:
            outs = st["outputs"]
            if isinstance(outs, str) and outs.startswith("from:"):
                outs = list((self.schema.get(outs[5:]) or {}).keys())
            out.append({**st, "outputs": outs})
        return out


def load_domain(name: str = "generic", *, path: str | Path | None = None) -> DomainSpec:
    if path is not None and Path(path).is_file():
        p = Path(path)
    else:
        key = ALIASES.get(name,str(name).removesuffix("-thermal-spray"))
        p = DOMAINS / f"{key}.yaml"
        if not p.exists():
            raise FileNotFoundError(f"E-CFG-001：领域配置 {p} 不存在（可选：{sorted(x.stem for x in DOMAINS.glob('*.yaml'))}）")
    text = p.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    validate_domain(raw, str(p), ROOT)
    spec = DomainSpec(id=raw["domain_id"], raw=raw, path=p, sha256=hashlib.sha256(text.encode()).hexdigest(),
                      v21_mode=raw.get("v21_mode"))
    spec.physical_whitelist = [dict(x) for x in (raw.get("physical_whitelist") or []) if isinstance(x, dict)]
    spec.forbidden_targets = [str(x).strip() for x in (raw.get("forbidden_targets") or []) if str(x).strip()]
    caps = raw.get("capabilities") or {}
    spec.supports_mechanistic_priors = bool(caps.get("supports_mechanistic_priors", True))
    spec.supports_pinn_spray = bool(caps.get("supports_pinn_spray", True))
    spec.supports_spray_evolution = bool(caps.get("supports_spray_evolution", True))
    h = raw.get("hierarchy") or {}
    spec.batch_key, spec.sample_key = h.get("batch_key"), h.get("sample_key")
    spec.replicate_key, spec.experiment_key = h.get("replicate_key"), h.get("experiment_key")
    spec.covariates = list(((raw.get("schema_additions") or {}).get("covariates") or {}).keys())
    spec.bounds = {k: dict(v) for k, v in (raw.get("bounds") or {}).items()}
    spec.units = dict(raw.get("units") or {})
    if spec.v21_mode:
        from ..modes import load_schema_for_mode
        spec.schema = load_schema_for_mode(spec.v21_mode)
        roles = {}
        for grp, cols in spec.schema.items():
            for c, s in (cols or {}).items():
                if grp in FEATURE_GROUPS:
                    roles[c] = "feature"
                elif grp in TARGET_GROUPS:
                    roles[c] = "target" if (s or {}).get("role") != "metadata" else "ignore"
                if isinstance(s, dict):
                    if s.get("unit"):
                        spec.units.setdefault(c, s["unit"])
                    if s.get("min") is not None or s.get("max") is not None:
                        spec.bounds.setdefault(c, {"min": s.get("min"), "max": s.get("max")})
        for k, role in ((spec.batch_key, "batch"), (spec.sample_key, "sample"),
                        (spec.replicate_key, "replicate"), (spec.experiment_key, "experiment"),
                        ("source_id", "source"), ("data_origin", "origin")):
            if k:
                roles[k] = role
        for c in spec.covariates:
            roles[c] = "covariate"
        spec.column_roles = roles
    elif raw.get("column_roles"):
        roles = {str(k): str(v) for k, v in (raw.get("column_roles") or {}).items()}
        for k, role in ((spec.batch_key, "batch"), (spec.sample_key, "sample"),
                        (spec.replicate_key, "replicate"), (spec.experiment_key, "experiment"),
                        ("source_id", "source"), ("data_origin", "origin")):
            if k:
                roles.setdefault(k, role)
        for c in spec.covariates:
            roles[c] = "covariate"
        spec.column_roles = roles
    spec.derived = list(raw.get("derived_additions") or [])
    return spec


def derived_features(df, spec: DomainSpec, enabled: list | None = None):
    """按领域配置生成派生特征（安全表达式 + 量纲校验）。返回 (新 df, 记录列表)。

    逐行确定性的派生可在划分前计算；缺少输入列或物性为 null 时跳过并提示，绝不补值。
    """
    from ..physics_guard.expr import Expr, MissingVariable
    from .data.units import DimensionError, dims_of_unit, infer_dims, parse_dims
    out = df.copy()
    log = []
    consts = {"KELVIN": 273.15}
    for d in spec.derived:
        name = d["name"]
        on = d.get("default_enabled", False) if enabled is None else name in enabled
        if not on:
            continue
        miss = [r for r in d.get("requires", []) if r not in out.columns or out[r].isna().all()]
        if miss:
            log.append({"feature": name, "status": "skipped", "reason": f"缺少 {miss}（物性缺失不补值）"})
            continue
        try:
            e = Expr(d["expr"], consts)
            vd = {v: dims_of_unit(spec.units.get(v) or _unit(v)) for v in e.variables}
            vd["KELVIN"] = parse_dims("K")
            got = infer_dims(d["expr"], vd, consts)
            want = parse_dims(d.get("dims", "dimensionless"))
            if tuple(got) != tuple(want):
                raise DimensionError(f"推算量纲 {got} 与声明 {want} 不符")
            out[name] = e.evaluate(out)
            log.append({"feature": name, "status": "ok", "expr": d["expr"]})
        except MissingVariable as m:
            log.append({"feature": name, "status": "skipped", "reason": f"缺少列 {m}"})
        except Exception as ex:  # noqa: BLE001 —— 配置错误：不生成并报错
            log.append({"feature": name, "status": "config_error", "reason": str(ex)})
    return out, log


def _unit(col):
    from .data.units import unit_of
    return unit_of(col)
