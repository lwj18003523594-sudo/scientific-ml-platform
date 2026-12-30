# -*- coding: utf-8 -*-
"""政策文件读取与版本号（规范第 0 节「用词约定」、第 4.1 节）。"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = ROOT / "config" / "policy.yaml"


class Policy(dict):
    """政策字典；``version`` 是规范化内容的 sha256 前 12 位。"""

    @property
    def version(self) -> str:
        blob = json.dumps(self, sort_keys=True, ensure_ascii=False, default=str)
        return "pol_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def get_path(self, dotted: str, default=None):
        cur = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def with_overrides(self, overrides: dict | None) -> "Policy":
        """返回带覆盖值的新政策（覆盖值改变版本号）。"""
        new = Policy(copy.deepcopy(dict(self)))
        for k, v in (overrides or {}).items():
            cur = new
            parts = k.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = v
        return new


def load_policy(path: str | Path | None = None) -> Policy:
    p = Path(path) if path else POLICY_PATH
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    from .config_schema import validate_policy   # 结构校验（pydantic）
    validate_policy(data, source=str(p))
    return Policy(data)


TIER_ORDER = ["T0", "T1", "T2", "T3", "T4"]


def tier_for(n_groups: int, n_samples: int, policy: Policy) -> str:
    st = policy["sample_tiers"]
    if n_samples < int(st["min_samples"]):
        return "T0"
    for row in st["tiers"]:
        if n_groups >= int(row["min_groups"]):
            return row["tier"]
    return "T0"


def tier_at_least(tier: str, ref: str) -> bool:
    return TIER_ORDER.index(tier) >= TIER_ORDER.index(ref)


def groups_needed_for_next(tier: str, n_groups: int, policy: Policy):
    """升到下一档还差几个独立批次；已是最高档返回 None。"""
    rows = sorted(policy["sample_tiers"]["tiers"], key=lambda r: r["min_groups"])
    for r in rows:
        if r["min_groups"] > n_groups:
            return r["tier"], int(r["min_groups"] - n_groups)
    return None
