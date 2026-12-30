# -*- coding: utf-8 -*-
"""配置文件的 pydantic 模式校验（规范第 12 节末段、第 1.2 节）。

错误信息指到具体文件与键路径；YAML 行号由 ``_line_of`` 尽力定位。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(ValueError):
    pass


def _line_of(source: str, key: str) -> Optional[int]:
    try:
        for i, line in enumerate(Path(source).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith(f"{key}:") or f" {key}:" in line:
                return i
    except Exception:  # noqa: BLE001
        return None
    return None


def _raise(err: ValidationError, source: str):
    msgs = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"])
        line = _line_of(source, str(e["loc"][-1])) if e["loc"] else None
        msgs.append(f"{source}{':' + str(line) if line else ''} 键 {loc}：{e['msg']}")
    raise ConfigError("配置校验失败：\n" + "\n".join(msgs))


# ---------------------------------------------------------------- policy.yaml
class _Tier(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tier: Literal["T0", "T1", "T2", "T3", "T4"]
    min_groups: int = Field(ge=0)


class _SampleTiers(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_samples: int = Field(ge=1)
    tiers: list[_Tier]
    logo_max_groups: int
    n_folds: int = Field(ge=2)
    n_repeats: int = Field(ge=1)
    np_ratio_warn: float
    clf_min_class_samples: int
    clf_min_class_groups: int
    t1_max_complexity: int
    tune_min_tier: str
    nested_required_tiers: list[str]

    @field_validator("tiers")
    @classmethod
    def _sorted(cls, v):
        g = [t.min_groups for t in v]
        if g != sorted(g, reverse=True):
            raise ValueError("tiers 必须按 min_groups 从大到小排列")
        if v[-1].tier != "T0" or v[-1].min_groups != 0:
            raise ValueError("最后一档必须是 T0（min_groups: 0）")
        return v


class _Gates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    r2_corr_leak: float
    r2_ridge_leak: float
    r3_release: float
    r3_warn: float
    r4_release_conf: float
    r4_warn_conf: float
    r5_alpha: float
    r6_min_freq: float
    r6_max_cv: float
    r7_all_extrap_release: float
    r8_hard_violation_release: float
    override_min_chars: int = Field(ge=20)    # 规范第 7 节：至少 20 字，不可调低


class PolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int
    policy_name: str
    sample_tiers: _SampleTiers
    planner: dict[str, Any]
    selection: dict[str, Any]
    uncertainty: dict[str, Any]
    domain: dict[str, Any]
    gates: _Gates
    grade: dict[str, Any]
    data: dict[str, Any]


def validate_policy(data: dict, source: str = "config/policy.yaml") -> PolicyModel:
    try:
        return PolicyModel.model_validate(data)
    except ValidationError as e:
        _raise(e, source)


# ---------------------------------------------------------------- domains/*.yaml
class _Hierarchy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch_key: Optional[str] = None
    experiment_key: Optional[str] = None
    sample_key: Optional[str] = None
    replicate_key: Optional[str] = None


class _Derived(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    expr: str
    dims: Any = "dimensionless"
    requires: list[str] = []
    default_enabled: bool = False
    unit: Optional[str] = None


class _DagStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stage: str
    inputs: list[str]
    outputs: Any
    optional: bool = False
    covariates_as_features: bool = False


class _PhysicalWhitelistEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature: str
    targets: Any = "*"
    formula: str
    basis: str
    evidence_level: Literal["first_principles"] = "first_principles"


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    domain_id: str
    version: str
    description: str = ""
    v21_mode: Optional[str] = None
    includes: dict[str, str] = {}
    hierarchy: _Hierarchy = _Hierarchy()
    schema_additions: dict[str, Any] = {}
    derived_additions: list[_Derived] = []
    materials: dict[str, dict[str, Optional[float]]] = {}
    particle_aggregation: dict[str, Any] = {}
    data_context: dict[str, Any] = {}
    dag: list[_DagStage] = []
    physical_whitelist: list[_PhysicalWhitelistEntry] = []
    forbidden_targets: list[str] = []
    search_bounds: Any = None
    must_record: list[str] = []
    bounds: dict[str, dict[str, Optional[float]]] = {}
    units: dict[str, str] = {}


def validate_domain(data: dict, source: str, root: Path | None = None) -> DomainModel:
    try:
        m = DomainModel.model_validate(data)
    except ValidationError as e:
        _raise(e, source)
    if root is not None:
        missing = [f"{k}: {v}" for k, v in m.includes.items() if not (root / v).is_file()]
        if missing:
            raise ConfigError(f"{source} 引用的配置文件不存在：" + "；".join(missing))
    return m
