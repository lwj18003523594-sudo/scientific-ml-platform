# -*- coding: utf-8 -*-
"""PINN 物理信息的汇总与校验（V3.3）。

PINN（物理信息神经网络）在数据损失之外，再用自动微分在整个工艺参数范围内的配点上惩罚违反物理的地方。
它学到的「物理」只能来自研究者声明过的规律，本模块负责把这些规律按目标汇总成一份可序列化的清单，
交给 PINN 插件（src/model_zoo/plugins/pinn_model.py），并随模型包、运行账本一起保存，保证可追溯。

物理来源（三处，全部按目标筛选）：
1. config/physics_constraints.yaml 中的单调规律：只取第一性原理且 enforce_in_training: true 的条目
   （与 XGBoost 单调约束同一来源、同一门槛，见 Pipeline.physics_rules）→ 方程项（PDE）；
2. config/physics_constraints.yaml 中该目标的上下界（kind: bound）→ 边界项（BC）；
3. PINN 物理声明文件 config/pinn/physics.yaml（或环境变量 MLP_PINN_PHYSICS 指定的文件）中
   enabled: true 的条目：monotone（单调）、curvature（凹凸）、equation（微分方程 / 不等式残差）→ PDE；
   boundary（指定输入取值处的输出值或范围）、bound（输出范围）→ BC。

只有至少一条 PDE 项适用时 PINN 才上场：只有上下界时 PINN 实际上就是普通神经网络，
规划器会让它出局并写明原因（不让普通神经网络冒充 PINN）。
本模块只读配置、只用 ast 做语法校验，不执行任何表达式。
"""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PDE_KINDS = ("monotone", "curvature", "equation")
BC_KINDS = ("boundary", "bound")
FUNCS = {"exp", "log", "sqrt", "abs", "tanh", "sin", "cos"}
DERIV = {"D", "D2"}
_DIR = {"正": 1, "+": 1, "positive": 1, "inc": 1, "increasing": 1, 1: 1,
        "负": -1, "-": -1, "negative": -1, "dec": -1, "decreasing": -1, -1: -1}


def physics_file() -> Path:
    return Path(os.environ.get("MLP_PINN_PHYSICS") or (ROOT / "config" / "pinn" / "physics.yaml"))


def _load_file(p: Path) -> tuple[dict, str | None]:
    if not p.exists():
        return {}, None
    raw = p.read_bytes()
    return (yaml.safe_load(raw.decode("utf-8")) or {}), hashlib.sha256(raw).hexdigest()


def _dir(v) -> int:
    if isinstance(v, (int, float)) and v in (1, -1):
        return int(v)
    return _DIR.get(str(v).strip().lower(), _DIR.get(str(v).strip(), 0))


def check_expression(expr: str, target: str, features: list, constants: dict) -> list[str]:
    """语法与名称校验：只允许 + − × ÷ 乘方、数字、y / 目标列名、输入列名、常数、
    D(y, 列)、D2(y, 列) 以及 exp / log / sqrt / abs / tanh / sin / cos。返回问题列表（空 = 通过）。"""
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError as e:
        return [f"表达式语法错误：{e.msg}"]
    names_ok = {"y", target, *features, *constants}
    problems = []

    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            return walk(n.left) or walk(n.right)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return walk(n.operand)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return None
        if isinstance(n, ast.Name):
            if n.id not in names_ok:
                problems.append(f"未知名称 {n.id}（不是目标、输入列或已声明的常数）")
            return None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            f = n.func.id
            if f in DERIV:
                if len(n.args) != 2 or not all(isinstance(a, ast.Name) for a in n.args):
                    problems.append(f"{f}(…) 必须写成 {f}(y, 输入列名)")
                elif n.args[0].id not in ("y", target):
                    problems.append(f"{f} 只能对 y（目标）求导")
                elif n.args[1].id not in features:
                    problems.append(f"{f} 的自变量 {n.args[1].id} 不是本次的数值输入列")
                return None
            if f in FUNCS and len(n.args) == 1:
                return walk(n.args[0])
            problems.append(f"不允许的函数 {f}")
            return None
        if isinstance(n, ast.Call):
            problems.append("不允许的函数调用（只能用 D、D2、exp、log、sqrt、abs、tanh、sin、cos）")
        else:
            problems.append(f"不允许的写法：{type(n).__name__}")
        return None

    walk(tree)
    return problems


def _columns_of(rule: dict) -> set:
    cols = set()
    if rule.get("x"):
        cols.add(rule["x"])
    cols |= set((rule.get("at") or {}).keys())
    return cols


def list_candidate_rules(targets: list | None = None, features: list | None = None) -> list[dict]:
    """列出 PINN 物理声明文件中的候选规律，标注对当前目标列与数值输入列的适用性（供专家界面勾选确认）。"""
    path = physics_file()
    cfg, sha = _load_file(path)
    tgt_set = set(targets) if targets is not None else None
    feat_set = set(features) if features is not None else None
    out = []
    for i, raw in enumerate(cfg.get("rules") or []):
        if not isinstance(raw, dict):
            continue
        rid = str(raw.get("id") or f"PINN-{i + 1:02d}")
        r_tgts = list(raw.get("targets") or ([raw["target"]] if raw.get("target") else []))
        if tgt_set is not None and not (tgt_set & set(r_tgts)):
            continue
        req_cols = sorted(_columns_of(raw))
        miss = [c for c in req_cols if feat_set is not None and c not in feat_set]
        kind = str(raw.get("kind") or "")
        summary = kind
        if kind == "monotone":
            summary = f"单调（∂y/∂{raw.get('x', '?')} 为{raw.get('dir', '?')}）"
        elif kind == "curvature":
            summary = f"凹凸（对 {raw.get('x', '?')} 呈{raw.get('shape', '?')}）"
        elif kind == "equation":
            summary = f"微分方程：{raw.get('expr', '')} {raw.get('relation', '=')}"
        elif kind in ("boundary", "bound"):
            summary = f"边界约束（{kind}）"
        out.append({
            "id": rid,
            "targets": r_tgts,
            "target": r_tgts[0] if r_tgts else "",
            "kind": kind,
            "x": raw.get("x") or "",
            "dir": str(raw.get("dir") or ""),
            "summary": summary,
            "evidence_level": str(raw.get("evidence_level") or ""),
            "default_enabled": bool(raw.get("enabled", False)),
            "applicable": len(miss) == 0,
            "missing_cols": miss,
            "basis": str(raw.get("basis") or ""),
            "file": path.name,
            "file_sha256": sha,
        })
    return out


def resolve(target: str, features: list, guard=None, guard_rules: list | None = None,
            enabled_ids: list | set | None = None) -> dict:
    """汇总适用于 target 的物理规律。features = 本次的数值输入列；enabled_ids = 本次经研究者界面确认启用的规则 ID。"""
    features = list(features)
    user_enabled = {str(x).strip() for x in (enabled_ids or []) if str(x).strip()}
    rules, ignored = [], []
    # 1. 平台单调规律（第一性原理 + enforce_in_training）
    for r in guard_rules or []:
        if r.get("enforce") and r.get("x") in features and r.get("dir") in (1, -1):
            rules.append({"id": r["id"], "kind": "monotone", "x": r["x"], "dir": int(r["dir"]),
                          "source": "physics_constraints.yaml", "evidence_level": r.get("evidence_level", ""),
                          "basis": r.get("basis", "")})
    # 2. 平台上下界
    if guard is not None:
        for c in getattr(guard, "constraints", []):
            if getattr(c, "kind", None) == "bound" and getattr(c, "var", None) == target and \
                    (c.min is not None or c.max is not None):
                rules.append({"id": c.id, "kind": "bound", "min": c.min, "max": c.max,
                              "source": "physics_constraints.yaml", "evidence_level": c.evidence_level,
                              "basis": c.basis})
    # 3. PINN 物理声明文件
    path = physics_file()
    cfg, sha = _load_file(path)
    weights = {"pde": 5.0, "bc": 1.0, **(cfg.get("weights") or {})}
    for i, raw in enumerate(cfg.get("rules") or []):
        if not isinstance(raw, dict):
            continue
        rid = str(raw.get("id") or f"PINN-{i + 1:02d}")
        targets = raw.get("targets") or ([raw["target"]] if raw.get("target") else [])
        if target not in targets:
            continue
        is_enabled = bool(raw.get("enabled", False)) or (rid in user_enabled)
        if not is_enabled:
            ignored.append({"id": rid, "why": "未启用（enabled: false，需在专家设置勾选确认或在配置中改为 true）"})
            continue
        kind = raw.get("kind")
        if kind not in PDE_KINDS + BC_KINDS:
            ignored.append({"id": rid, "why": f"未知类型 {kind}"})
            continue
        miss = [c for c in _columns_of(raw) if c not in features]
        if miss:
            ignored.append({"id": rid, "why": "本次数据没有数值输入列 " + "、".join(miss)})
            continue
        src_lbl = f"{path.name}（研究者确认）" if (rid in user_enabled and not raw.get("enabled", False)) else path.name
        rule = {"id": rid, "kind": kind, "source": src_lbl, "evidence_level": raw.get("evidence_level", ""),
                "basis": raw.get("basis", "")}
        if kind == "monotone":
            d = _dir(raw.get("dir"))
            if not raw.get("x") or not d:
                ignored.append({"id": rid, "why": "monotone 需要输入列 x 且 dir 应为 正 / 负"})
                continue
            rule.update(x=raw["x"], dir=d)
        elif kind == "curvature":
            s = {"凸": 1, "convex": 1, "凹": -1, "concave": -1}.get(str(raw.get("shape", "")).strip().lower())
            if not raw.get("x") or not s:
                ignored.append({"id": rid, "why": "curvature 需要输入列 x 且 shape 应为 凸 / 凹"})
                continue
            rule.update(x=raw["x"], sign=s)
        elif kind == "equation":
            consts = raw.get("constants") or {}
            rel = str(raw.get("relation", "=")).strip()
            probs = check_expression(raw.get("expr", ""), target, features, consts)
            if rel not in ("=", "==", "<=", ">="):
                probs.append("relation 应为 = / <= / >=")
            try:
                scale = float(raw.get("scale"))
                if not scale > 0:
                    raise ValueError
            except (TypeError, ValueError):
                probs.append("缺少正的 scale（残差的典型量级，单位与残差相同，用于把方程残差归一化）")
                scale = None
            cdef = {}
            for k, v in consts.items():
                v = v if isinstance(v, dict) else {"value": v}
                try:
                    if "value" in v:
                        cdef[k] = {"value": float(v["value"])}
                    else:
                        lo, hi = float(v["min"]), float(v["max"])
                        init = float(v.get("init", (lo + hi) / 2))
                        if not lo < init < hi:
                            raise ValueError
                        cdef[k] = {"min": lo, "max": hi, "init": init}
                except (KeyError, TypeError, ValueError):
                    probs.append(f"常数 {k} 需写 value，或 min < init < max")
            if probs:
                ignored.append({"id": rid, "why": "；".join(probs)})
                continue
            rule.update(expr=str(raw["expr"]), relation="=" if rel == "==" else rel, scale=scale, constants=cdef,
                        x=None)
        elif kind == "boundary":
            try:
                at = {k: float(v) for k, v in (raw.get("at") or {}).items()}
                bvals = {k: float(raw[k]) for k in ("value", "min", "max") if raw.get(k) is not None}
            except (TypeError, ValueError):
                ignored.append({"id": rid, "why": "boundary 的 at / value / min / max 必须为数值"})
                continue
            if not at or not bvals:
                ignored.append({"id": rid, "why": "boundary 需要 at（输入取值）与 value 或 min / max"})
                continue
            rule.update(at=at, **bvals)
        elif kind == "bound":
            if raw.get("min") is None and raw.get("max") is None:
                ignored.append({"id": rid, "why": "bound 需要 min 或 max"})
                continue
            rule.update(min=raw.get("min"), max=raw.get("max"))
        rules.append(rule)
    n_pde = sum(r["kind"] in PDE_KINDS for r in rules)
    training = {}
    for k, v in (cfg.get("training") or {}).items():          # 可选的训练设置（白名单）
        if k in ("epochs", "lr", "weight_decay", "n_colloc", "colloc_margin"):
            training[k] = int(v) if k in ("epochs", "n_colloc") else float(v)
        elif k == "hidden":
            training[k] = [int(h) for h in v]
        elif k == "activation" and v in ("tanh", "silu", "softplus"):
            training[k] = v
    return {"target": target, "features": features, "rules": rules, "ignored": ignored, "training": training,
            "weights": {"pde": float(weights["pde"]), "bc": float(weights["bc"])},
            "n_pde_rules": int(n_pde), "n_bc_rules": int(sum(r["kind"] in BC_KINDS for r in rules)),
            "user_enabled_ids": sorted(user_enabled),
            "file": str(path), "file_sha256": sha,
            "guard_version": getattr(guard, "version", None) if guard is not None else None}


def for_log_target(phys: dict) -> dict:
    """对数目标变体：模型看到的是 log(y)。单调方向在对数变换下不变，其余（凹凸、方程、边界数值）都会变，只保留单调项。"""
    rules = [r for r in phys["rules"] if r["kind"] == "monotone"]
    return {**phys, "rules": rules, "n_pde_rules": len(rules), "n_bc_rules": 0, "log_target": True}
