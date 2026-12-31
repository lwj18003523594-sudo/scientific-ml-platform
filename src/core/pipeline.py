# -*- coding: utf-8 -*-
"""S1–S8 编排（规范第 3–8 节）。三种模式共用同一条流水线。

阶段检查点写入 ``runs/<run_id>/stages/``（JSON + NPZ，不用 pickle，因此续跑时内核不反序列化
任何可执行对象）；S5 每个模型完成即落盘，续跑时跳过已完成的阶段和模型，结果与不中断运行逐位一致。
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .. import model_zoo as zoo
from . import CORE_VERSION
from . import block_report as BR
from . import gates as GT
from . import models as M
from . import narrative as NR
from . import pinn_physics as PPH
from .data import doctor as DOC
from .data.hierarchy import HierarchyError, aggregate_replicates, check_sample_batch, condition_groups
from .data.io import dataset_hash, load_file
from .data.roles import infer_roles, is_classification
from .data.store import DatasetStore
from .data.units import unit_of
from .domain import fit_domain
from .domain_config import derived_features, load_domain
from .explain import CAUSAL_NOTE, ale_1d, direction_share, monotone_verdict, oof_permutation_importance, spearman_sign
from .ledger import Ledger
from .metrics import CLF, REG, SORT_METRIC, reg_metrics
from .policy import ROOT, load_policy, tier_at_least
from .seeds import SeedLog
from .selection import stats as ST
from .selection.nested import nested_cv, stability
from .selection.planner import data_profile, plan_candidates
from .selection.tournament import Candidate, EvalResult, TaskData, baseline, decide, evaluate, leaderboard
from .split import LeakageError, make_split_table, plan_split
from .uncertainty import build_cvplus, sigma_calibration_diagnostic

MODES = ("L1", "L2", "L3")


@dataclass
class RunConfig:
    data: object = None                  # 路径或 DataFrame
    sheet: str | None = None
    targets: list | None = None
    features: list | None = None
    roles: dict | None = None            # 人工角色覆盖
    domain: str = "generic"
    mode: str = "L2"
    master_seed: int | None = None
    project: str | None = None
    project_kind: str | None = None      # formal / demo；None = 按数据自动
    is_demo: bool | None = None
    nested: bool | None = None           # None = 按档位与模式自动
    stability: bool = True
    tune: bool = True
    ensemble: bool = True
    loo_reference: bool | None = None
    manual_models: list | None = None    # L3 人工指定
    only_models: list | None = None      # L3：只比较这些模型（仍走同一划分与可靠门）
    whitelist: dict | None = None        # 物理白名单 {特征: 公式与理由}，仅 L1 / L3
    policy_overrides: dict | None = None
    workspace: str | None = None
    dataset_id: str | None = None        # V4.1：复用已在 DatasetStore 登记的不可变版本，不断开 parent_id 血缘
    parent_dataset_id: str | None = None
    domain_config_path: str | None = None  # V4.1：回放时优先加载归档的 archive/domain.yaml
    run_id: str | None = None            # 续跑
    parent_run_id: str | None = None
    auto_fix: bool = True
    confirm_codes: list | None = None
    alpha: float | None = None
    derived: list | None = None
    mechanistic_priors: bool = False     # V3.5：仅由输入工艺列解算零泄漏 L0 物理机理先验特征
    pinn_enabled_rules: list | None = None  # V3.5：经研究者在专家界面确认启用的 PINN 物理规则 ID 列表


class RunCancelled(Exception):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def env_lock_sha() -> str:
    return _sha(ROOT / "requirements-lock.txt")


def code_commit() -> str:
    try:
        from dulwich.repo import Repo
        return Repo(str(ROOT)).head().decode()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def plugin_code_sha(spec) -> str:
    import inspect
    try:
        f = spec.make_reg or spec.make_clf
        return hashlib.sha256(inspect.getsource(inspect.getmodule(f)).encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return ""


from .workspace import Workspace  # noqa: E402,F401  V3.1：挪到轻量模块，这里继续导出以保持兼容


# ---------------------------------------------------------------- 检查点（JSON + NPZ）
class Checkpoints:
    def __init__(self, run_dir: Path):
        self.dir = run_dir / "stages"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _p(self, name):
        return self.dir / name

    def has(self, name):
        return self._p(name + ".json").exists()

    def save_eval(self, name, r: EvalResult):
        arrays = {}
        if r.oof is not None:
            arrays["oof"] = r.oof
        if r.std is not None:
            arrays["std"] = r.std
        np.savez(self._p(name + ".npz"), **arrays)
        meta = {k: getattr(r, k) for k in ("cid", "key", "status", "reason", "fold_losses", "fold_keys", "metrics",
                                            "seconds", "fold_params", "notes", "tier", "family", "manual", "sort_key")}
        meta["npz_sha256"] = _sha(self._p(name + ".npz"))
        self._p(name + ".json").write_text(json.dumps(meta, ensure_ascii=False, default=_jsonable), encoding="utf-8")

    def load_eval(self, name) -> EvalResult | None:
        meta = json.loads(self._p(name + ".json").read_text(encoding="utf-8"))
        npz = self._p(name + ".npz")
        if meta.get("npz_sha256") != _sha(npz):
            return None
        with np.load(npz, allow_pickle=False) as z:
            oof = z["oof"] if "oof" in z else None
            std = z["std"] if "std" in z else None
        r = EvalResult(cid=meta["cid"], key=meta["key"])
        for k in ("status", "reason", "metrics", "seconds", "fold_params", "notes", "tier", "family", "manual",
                  "sort_key"):
            setattr(r, k, meta[k])
        r.fold_losses = [float(x) for x in meta["fold_losses"]]
        r.fold_keys = [tuple(x) for x in meta["fold_keys"]]
        r.oof, r.std = oof, std
        return r

    def save_json(self, name, obj):
        self._p(name + ".json").write_text(json.dumps(obj, ensure_ascii=False, default=_jsonable, indent=1),
                                           encoding="utf-8")

    def load_json(self, name):
        return json.loads(self._p(name + ".json").read_text(encoding="utf-8"))


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


# ---------------------------------------------------------------- 主入口
class Run:
    def __init__(self, cfg: RunConfig, progress=None, should_stop=None, evaluator=None):
        if cfg.mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES}")
        self.cfg = cfg
        self.evaluator = evaluator
        self.ws = Workspace(cfg.workspace)
        self.policy = load_policy().with_overrides(cfg.policy_overrides)
        self.progress = progress or (lambda f, m: None)
        self.should_stop = should_stop or (lambda: False)
        self.decisions: list = []
        self.facts = NR.Facts()

    # -------------------------------------------------------- 日志
    def log(self, kind, **payload):
        rec = {"ts": datetime.now().isoformat(timespec="seconds"), "kind": kind, **payload}
        self.decisions.append(rec)
        if hasattr(self, "ledger") and hasattr(self, "run_id"):
            self.ledger.event(self.run_id, "decision", rec)
        if hasattr(self, "run_dir"):
            with open(self.run_dir / "decision_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=_jsonable) + "\n")

    def _check_stop(self):
        if self.should_stop():
            raise RunCancelled("运行在阶段边界暂停 / 取消")

    # -------------------------------------------------------- S1
    def s1_import(self):
        import re as _re
        cfg = self.cfg
        resolved_ds_id = cfg.dataset_id if (cfg.dataset_id and self.ws.datasets.exists(str(cfg.dataset_id))) else None
        if resolved_ds_id is None and isinstance(cfg.data, (str, Path)):
            s_data = str(cfg.data).strip()
            if s_data.startswith("ds_") and self.ws.datasets.exists(s_data):
                resolved_ds_id = s_data
            else:
                p_data = Path(s_data)
                if p_data.name == "data.parquet" and p_data.parent.name.startswith("ds_") and self.ws.datasets.exists(p_data.parent.name):
                    resolved_ds_id = p_data.parent.name
                else:
                    m_wb = _re.match(r"^cae_writeback_\d{8}_\d{6}_(ds_[0-9a-f]{12})$", p_data.stem)
                    if m_wb and self.ws.datasets.exists(m_wb.group(1)):
                        resolved_ds_id = m_wb.group(1)

        if resolved_ds_id is not None:
            rec = self.ws.datasets.record(resolved_ds_id)
            df = self.ws.datasets.load(resolved_ds_id).copy()
            is_demo = bool(cfg.is_demo) if cfg.is_demo is not None else bool(rec.is_demo)
            self.dataset = rec
            self.raw_df = df
            self.is_demo = is_demo
            return rec

        if isinstance(cfg.data, pd.DataFrame):
            df = cfg.data.copy()
            fsha = None
            name = "dataframe"
        else:
            imp = load_file(cfg.data, sheet=cfg.sheet)
            df = imp.frame.copy()
            fsha = imp.file_sha256
            name = Path(str(cfg.data)).name
            self.import_info = {"sheets": list(imp.sheets), "notes": list(imp.notes), "chosen": imp.chosen,
                                "encoding": imp.encoding}
        is_demo = cfg.is_demo
        if is_demo is None:
            is_demo = bool("experiment_id" in df and df["experiment_id"].astype(str).str.startswith("DEMO").any()) \
                or "demo" in name.lower() or "DEMO" in name
        if "experiment_id" in df and df["experiment_id"].astype(str).str.startswith(("SYN-","DEMO-")).any():
            is_demo = True
        rec = self.ws.datasets.put(df, file_sha256=fsha, parent_id=cfg.parent_dataset_id,
                                   is_demo=is_demo, note=f"导入 {name}")
        self.dataset = rec
        self.raw_df = df
        self.is_demo = is_demo
        return rec

    # -------------------------------------------------------- 运行登记
    def register(self):
        cfg = self.cfg
        self.ledger = self.ws.ledger()
        self.ledger.add_dataset(self.dataset)
        kind = cfg.project_kind or ("demo" if self.is_demo else "formal")
        if kind == "formal" and self.is_demo:
            raise PermissionError("E-DEMO-001：演示数据不能进入正式项目（底线 5）。"
                                  "这意味着该数据集只能在演示项目中使用；请换用你的实验数据，或把项目类型设为演示。")
        pid = cfg.project or (("demo_" if kind == "demo" else "prj_") + self.dataset.id[3:11])
        prj = self.ledger.project(pid)
        if prj and prj["kind"] == "formal" and self.is_demo:
            raise PermissionError("E-DEMO-001：演示数据不能进入正式项目（底线 5）。")
        self.domain = load_domain(cfg.domain, path=cfg.domain_config_path)
        self.ledger.add_project(pid, pid, kind, self.domain.id)
        self.project_id = pid
        seed = cfg.master_seed
        if seed is None:
            seed = int(self.dataset.content_sha256[:8], 16) & 0x7FFFFFFF
        prev = self.ledger.run(cfg.run_id) if cfg.run_id else None
        if prev:
            seed = int(prev["master_seed"])            # 续跑：沿用账本记录的主种子
        self.seeds = SeedLog(seed)
        if prev:
            self.run_id = cfg.run_id
            self.resumed = True
        else:
            self.run_id = cfg.run_id or ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_") +
                                         hashlib.sha256(f"{self.dataset.id}{seed}{time.time()}".encode()).hexdigest()[:6])
            self.resumed = False
        self.run_dir = self.ws.runs / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ck = Checkpoints(self.run_dir)
        (self.run_dir / "archive").mkdir(exist_ok=True)
        # 运行时所用的政策与领域配置复制归档（回放用）
        (self.run_dir / "archive" / "policy.json").write_text(json.dumps(self.policy, ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
        (self.run_dir / "archive" / "domain.yaml").write_text(self.domain.path.read_text(encoding="utf-8"),
                                                              encoding="utf-8")
        if not self.resumed:
            manifest = {"config": {k: v for k, v in cfg.__dict__.items() if k != "data"},
                        "data": str(cfg.data) if not isinstance(cfg.data, pd.DataFrame) else "dataframe"}
            self.ledger.add_run(id=self.run_id, project_id=pid, dataset_id=self.dataset.id, mode=cfg.mode,
                                policy_version=self.policy.version, domain_config_sha256=self.domain.sha256,
                                code_commit=code_commit(), env_lock_sha256=env_lock_sha(), master_seed=seed,
                                parent_run_id=cfg.parent_run_id, protocol="v3",
                                manifest=json.dumps(manifest, ensure_ascii=False, default=_jsonable))
        self.log("run_start", run_id=self.run_id, resumed=self.resumed, mode=cfg.mode, master_seed=seed,
                 policy_version=self.policy.version)

    # -------------------------------------------------------- S2
    def s2_doctor(self):
        cfg = self.cfg
        df = self.raw_df
        roles = infer_roles(df, self.domain.roles_hint())
        if cfg.roles:
            roles.update(cfg.roles)
        forbidden_tgts = set(self.domain.forbidden_targets or [])
        if forbidden_tgts and cfg.targets:
            bad_req = [t for t in cfg.targets if str(t) in forbidden_tgts]
            if bad_req:
                raise ValueError(
                    f"E-ML-UNSAFE-001：指标 {bad_req} 位于领域 {self.domain.id} 激波敏感单点黑名单"
                    "（do_not_use_as_objective），禁止设为建模或优化目标；请改用截面加权/远场安全标量目标。"
                )
        if cfg.targets:
            explicit_feats = set(cfg.features or []) | {c for c, r in (cfg.roles or {}).items() if r == "feature"}
            for c, r in list(roles.items()):
                if r == "target" and c not in cfg.targets:
                    roles[c] = "feature" if c in explicit_feats else "ignore"
            for t in cfg.targets:
                roles[t] = "target"
        if forbidden_tgts:
            for c in forbidden_tgts:
                if roles.get(c) == "target":
                    roles[c] = "ignore"
        if cfg.features:
            for c, r in list(roles.items()):
                if r == "feature" and c not in cfg.features:
                    roles[c] = "ignore"
        # 喷涂模板：未列入 schema 的数值列不作特征（与 V2.1 一致）；用户通过 features 或 roles 显式指定的特征保留
        explicit_user_feats = set(cfg.features or []) | {c for c, r in (cfg.roles or {}).items() if r == "feature"}
        if not self.domain.is_generic:
            for c, r in list(roles.items()):
                if r == "feature" and c not in self.domain.column_roles and c not in explicit_user_feats:
                    roles[c] = "ignore"
        guard = None
        try:
            guard = self.domain.guard()
        except Exception as e:  # noqa: BLE001
            self.log("guard_unavailable", error=str(e))
            raise ValueError("物理约束加载失败，已暂停训练。请核对领域配置。") from e
        rep = DOC.examine(df, roles, bounds=self.domain.bounds, guard=guard,
                          require_batch=self.domain.require_batch, units=self.domain.units, policy=self.policy,
                          literature=self.domain.v21_mode == "literature")
        self.doctor = rep
        self.guard = guard
        self.ck.save_json("S2_doctor", rep.to_dict())
        (self.run_dir / "doctor_report.md").write_text(_doctor_md(rep), encoding="utf-8")
        work = df
        quarantine = pd.DataFrame()
        if rep.issues and cfg.auto_fix:
            fixed, changes, q = DOC.apply_fixes(df, rep)
            quarantine = q
            # 无一键修复、但能定位到行的「必须处理」项：隔离留档（隔离 ≠ 删除）
            confirm = set(cfg.confirm_codes or [])
            rows_q = sorted({r for i in rep.must if i.fix is None and i.rows and i.code not in confirm
                             for r in i.rows if r in fixed.index})
            if rows_q:
                quarantine = pd.concat([quarantine, fixed.loc[rows_q]])
                fixed = fixed.drop(index=rows_q)
                changes.append({"op": "quarantine_unresolved", "rows": [int(r) for r in rows_q]})
            if changes:
                rec = self.ws.datasets.put(fixed, parent_id=self.dataset.id, is_demo=self.is_demo,
                                           note="数据医生一键修复", changes=changes)
                self.ledger.add_dataset(rec)
                self.log("doctor_fix", parent=self.dataset.id, child=rec.id, changes=changes)
                self.dataset_fixed = rec
                work = fixed
        if len(quarantine):
            quarantine.to_csv(self.run_dir / "quarantine.csv", encoding="utf-8-sig")
        unresolved = [i for i in rep.must if not i.rows and i.fix is None and i.code not in set(cfg.confirm_codes or [])]
        self.doctor_blocking = unresolved
        self.roles = roles
        self.work_df = work
        self.ledger.set_stage(self.run_id, "S2", "done", str(self.run_dir / "doctor_report.md"))
        return rep

    # -------------------------------------------------------- S3
    def s3_hierarchy(self):
        df = self.work_df
        roles = self.roles
        batch = next((c for c, r in roles.items() if r == "batch"), None)
        sample = next((c for c, r in roles.items() if r == "sample"), None)
        source = next((c for c, r in roles.items() if r == "source"), None)
        origin = next((c for c, r in roles.items() if r == "origin"), None)
        self.batch_key, self.sample_key, self.source_key = batch, sample, source
        self.hard = []
        if origin and origin in df:
            m = df[origin].astype(str).str.lower() == "model"
            if m.any():
                self.log("drop_model_origin", rows=int(m.sum()))
                df = df[~m]
        conflicts = check_sample_batch(df, sample, batch)
        if conflicts:
            self.hard.append(("R2", "sample_cross_batch", conflicts))
        if self.domain.require_batch and not batch:
            self.hard.append(("R2", "missing_batch", None))
        if self.doctor_blocking:
            self.hard.append(("DOC", "doctor_must", [i.code for i in self.doctor_blocking]))
        feats = [c for c, r in roles.items() if r == "feature" and c in df]
        targets = [c for c, r in roles.items() if r == "target" and c in df]
        if self.cfg.derived is not None or self.domain.derived:
            df, dlog = derived_features(df, self.domain, self.cfg.derived)
            for d in dlog:
                if d["status"] == "ok":
                    feats.append(d["feature"])
            self.log("derived_features", log=dlog)
        self.mechanistic_prior_cols = []
        if self.cfg.mechanistic_priors and not self.domain.supports_mechanistic_priors:
            self.log("mechanistic_priors", status="disabled_by_domain", domain=self.domain.id,
                     reason=f"领域 {self.domain.id} 已显式关闭热喷涂机理先验解算")
        elif self.cfg.mechanistic_priors and feats:
            from .spray_evolution import compute_mechanistic_priors
            mdf, minfo = compute_mechanistic_priors(df[feats])
            n_tot = len(df)
            n_inv = int(minfo.get("invalid_rows") or 0)
            valid_ratio = (n_tot - n_inv) / max(n_tot, 1)
            if minfo.get("applicable") and minfo.get("added_columns") and (n_inv == 0 or valid_ratio >= 0.5):
                df = df.copy()
                for mcol in minfo["added_columns"]:
                    if mcol not in df.columns:
                        df[mcol] = mdf[mcol].to_numpy()
                        feats.append(mcol)
                        self.mechanistic_prior_cols.append(mcol)
                self.log("mechanistic_priors", status="ok" if n_inv == 0 else "partial_ok",
                         added=self.mechanistic_prior_cols, invalid_rows=n_inv,
                         matched_inputs=minfo.get("matched_inputs", []), scope=minfo.get("scope", ""))
            elif n_inv > 0:
                self.log("mechanistic_priors", status="skipped",
                         reason=f"未知材料或无效工况占比过高（{n_inv}/{n_tot}），未使用机理先验")
            else:
                self.log("mechanistic_priors", status="skipped",
                         reason=minfo.get("reason", "缺少可识别的喷涂工艺输入列"))
        num, cat = M.split_types(df, feats)
        if not self.hard:
            num_targets = [t for t in targets if not is_classification(df[t])]
            cat_targets = [t for t in targets if is_classification(df[t])]
            meta_keep = [c for c in (batch, source, origin, *[c for c, r in roles.items()
                         if r in ("experiment", "covariate")]) if c]
            for t in targets:
                for suf in ("__censored", "_std"):
                    if f"{t}{suf}" in df.columns:
                        meta_keep.append(f"{t}{suf}")
            agg = aggregate_replicates(df, sample, num + num_targets, cat + cat_targets,
                                       meta_keep, num_targets)
            df = agg.frame
            self.agg = agg
            if agg.n_samples != agg.n_raw:
                self.log("aggregate", n_raw=agg.n_raw, n_samples=agg.n_samples)
        else:
            self.agg = None
        self.model_df = df.reset_index(drop=True)
        self.features, self.num, self.cat, self.targets = feats, num, cat, targets
        if batch and batch in self.model_df:
            self.groups_all = self.model_df[batch].astype(str)
            self.group_note = f"按批次列「{batch}」分组"
        else:
            self.groups_all = condition_groups(M.prepare_X(self.model_df, num, cat))
            self.group_note = "没有批次列：已回退为「相同输入条件分组」（批次结构未知）"
            self.log("group_fallback", note=self.group_note)
        self.ledger.set_stage(self.run_id, "S3", "done")

    # -------------------------------------------------------- 单目标 S4–S7
    def task_data(self, t) -> TaskData | None:
        df = self.model_df
        y_raw = df[t]
        task = CLF if is_classification(y_raw) else REG
        mask = y_raw.notna()
        cen = f"{t}__censored"
        if cen in df:
            mask &= ~df[cen].fillna(False).astype(bool)
        if task == REG:
            mask &= pd.to_numeric(y_raw, errors="coerce").notna()
        row_idx = df.index[mask].to_numpy()
        sub = df.loc[mask].reset_index(drop=True)
        X = M.prepare_X(sub, self.num, self.cat)
        classes = None
        if task == REG:
            y = pd.to_numeric(sub[t], errors="coerce").to_numpy(float)
        else:
            classes = sorted(sub[t].astype(str).unique().tolist())
            y = sub[t].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy(int)
        g = self.groups_all[mask].to_numpy().astype(str)
        sw = None
        sig_arr = None
        sig_col = (self.agg.sigma_cols.get(t) if self.agg else None) or (f"{t}_std" if f"{t}_std" in sub else None)
        if sig_col and sig_col in sub and task == REG:
            s = pd.to_numeric(sub[sig_col], errors="coerce").to_numpy(float)
            pos = np.isfinite(s) & (s > 0)
            if pos.all():
                s_eff = s
            elif pos.sum() >= max(3, int(0.5 * len(s))):
                # 部分样品无平行样（NaN）或重复读数恰好相同（0）：用已测正标准差中位数保守填补，不丢弃全列测量不确定度
                med_s = float(np.median(s[pos]))
                s_eff = np.where(pos, np.maximum(s, 0.1 * med_s), med_s)
            else:
                s_eff = None
            if s_eff is not None:
                sig_arr = s_eff
                w = 1.0 / (s_eff ** 2)
                w = w / w.mean()
                lo, hi = self.policy["data"]["sigma_weight_clip"]
                sw = np.clip(w, lo, hi)
        return TaskData(task, t, X, y, g, self.num, self.cat, classes, sw, row_idx, sig_arr)

    def leak_checks(self, td: TaskData, table, *, screening_only=False):
        """R2 ①②：单特征相关、岭回归分组折外 R²。命中的特征自动剔除（白名单豁免）。"""
        g = self.policy["gates"]
        hits = []
        if td.task == REG:
            from scipy.stats import spearmanr
            for c in td.num:
                x = td.X[c].to_numpy(float)
                m = np.isfinite(x)
                if m.sum() >= 5 and np.std(x[m]) > 0:
                    pr = abs(np.corrcoef(x[m], td.y[m])[0, 1])
                    sr = abs(spearmanr(x[m], td.y[m]).correlation)
                    if max(pr, sr) > float(g["r2_corr_leak"]):
                        hits.append(c)
        mech_set = set(getattr(self, "mechanistic_prior_cols", None) or [])
        raw_hits = [h for h in hits if h not in mech_set]
        dom_wl_map = self.domain.whitelist_for(td.target)
        user_wl_map = dict(self.cfg.whitelist or {}) if self.cfg.mode in ("L1", "L3") else {}
        if self.cfg.whitelist and self.cfg.mode == "L2":
            self.log("whitelist_ignored", reason="人工物理白名单只能在引导自主或专家模式中签署")
        eff_wl_map = {**dom_wl_map, **user_wl_map}
        wl = list(eff_wl_map.keys())
        raw_dropped = [h for h in raw_hits if h not in wl]
        if not raw_dropped:
            hits = raw_hits
            dropped = []
        else:
            dropped = list(dict.fromkeys(raw_dropped + [c for c in td.num if c in mech_set]))
        if screening_only:
            return dropped
        ridge_r2 = None
        keep_for_ridge = [c for c in td.num if c not in dropped]
        if td.task == REG and zoo.available("ridge") and (keep_for_ridge or td.cat):
            one = copy.copy(table)
            one.folds = table.folds[:1]
            td2 = TaskData(td.task, td.target, td.X[keep_for_ridge + td.cat], td.y, td.groups, keep_for_ridge, td.cat, td.classes)
            r = evaluate(Candidate("ridge", zoo.get("ridge")), td2, one, lambda *a: self.seeds("leak", td.target, *a))
            ridge_r2 = r.metrics.get("R2") if r.status == "ok" else None
        return hits, dropped, user_wl_map, dom_wl_map, ridge_r2

    def physics_rules(self, td: TaskData):
        out = []
        if self.guard is None:
            return out
        dmap = {"正": 1, "+": 1, "positive": 1, "inc": 1, "负": -1, "-": -1, "negative": -1, "dec": -1}
        for m in self.guard.monotonic:
            if m.y == td.target and m.x in td.num:
                d = dmap.get(str(m.dir).strip().lower(), dmap.get(str(m.dir).strip(), 0))
                if d:
                    out.append({"id": m.id, "x": m.x, "dir": d, "evidence_level": m.evidence_level,
                                "enforce": bool(m.enforce_in_training) and m.evidence_level == "first_principles"})
        return out

    def _prepare_fold(self, raw, train, inner):
        """Choose features and the plan only on this training partition, including source holdouts."""
        train_set = raw.subset(train)
        omitted = self.leak_checks(train_set,inner,screening_only=True)
        keep = [name for name in raw.num if name not in omitted]
        if not keep and not raw.cat:
            return raw,[]
        view = TaskData(raw.task,raw.target,raw.X[keep+raw.cat],raw.y,raw.groups,keep,raw.cat,
                        raw.classes,raw.sample_weight,raw.row_index)
        sub = view.subset(train)
        rules = self.physics_rules(sub)
        mono = {q["x"]:q["dir"] for q in rules if q["enforce"]}
        prof = data_profile(sub,n_sources=int(self.model_df.loc[sub.row_index,self.source_key].nunique())
                            if self.source_key else 0,monotone_fp=mono,
                            hardware=getattr(self,"_validation_hardware",None))
        phys = None
        if sub.task == REG:
            phys = PPH.resolve(sub.target,sub.num,self.guard,rules,
                   enabled_ids=self.cfg.pinn_enabled_rules if self.domain.supports_pinn_spray else [])
            prof["n_pinn_rules"] = phys["n_pde_rules"]
        prof["explicit_models"]=self.cfg.only_models or []
        planned = plan_candidates(sub,inner.plan.tier,self.policy,profile=prof,
                        manual=self.cfg.manual_models,expert_experimental=self.cfg.mode=="L3")
        options = []
        for c in planned.candidates:
            if self.cfg.mode=="L3" and self.cfg.only_models and c.key not in self.cfg.only_models:
                continue
            if mono and "monotone" in c.spec.capabilities:
                c.monotone=mono
            if phys and "physics" in c.spec.capabilities:
                pp = PPH.for_log_target(phys) if c.log_target else phys
                if not pp["n_pde_rules"]:
                    continue
                c.params={**(c.params or {}),**pp.get("training",{}),"physics":pp}
            options.append(c)
        return view,options

    def analyze_target(self, t, p_span: tuple[float, float] | None = None) -> dict:
        P = self.policy
        cfg = self.cfg
        p0, p1 = p_span if p_span is not None else (0.1, 0.9)

        def _prog(frac: float, msg: str):
            f = p0 + (p1 - p0) * max(0.0, min(1.0, float(frac)))
            self.progress(f, msg)

        td = self.task_data(t)
        ck_prefix = f"{_safe(t)}"
        raw_u = self.domain.units.get(t) or unit_of(t) or ""
        norm_u = "" if str(raw_u).strip() in ("", "-", "dimensionless", "1") else str(raw_u).strip()
        out = {"target": t, "task": td.task, "unit": norm_u,
               "n": int(td.n), "label": t}
        plan = plan_split(td.groups, P, td.task, lambda *a: self.seeds("split", t, *a))
        out["tier"], out["G"], out["split"] = plan.tier, plan.n_groups, plan.describe()
        p_enc = len(td.num) + sum(td.X[c].nunique() for c in td.cat)
        cc = cg = None
        if td.task == CLF:
            cc = {td.classes[i]: int((td.y == i).sum()) for i in range(td.n_classes)}
            cg = {td.classes[i]: int(len(set(td.groups[td.y == i]))) for i in range(td.n_classes)}
        gates = [GT.r1(plan.tier, plan.n_groups, td.n, p_enc, P, cc, cg)]
        hard_r2 = [h for h in self.hard if h[0] == "R2"]
        doc_hard = [h for h in self.hard if h[0] == "DOC"]
        if doc_hard:
            gates.append(GT.GateResult("R2", GT.HARD, doc_hard[0][2], None,
                                       "数据医生报告了无法定位到行的「必须处理」问题（如缺少批次列）。",
                                       "不修正就无法可靠地评估模型。", "请按体检报告修正后重新导入。"))
        if hard_r2 or plan.kind == "blocked" or doc_hard:
            if hard_r2:
                gates.append(GT.r2([], None, [], [], True, 0, P,
                                   missing_batch_required=any(h[1] == "missing_batch" for h in hard_r2),
                                   sample_cross_batch=any(h[1] == "sample_cross_batch" for h in hard_r2)))
            return self._blocked(out, td, gates)
        table = make_split_table(td.groups, plan, td.y)
        table.to_frame().to_csv(self.run_dir / f"split_{ck_prefix}.csv", index=False)
        try:
            table.assert_no_leak()
            leak_ok = True
        except LeakageError:
            leak_ok = False
        raw_validation = td
        hits, dropped, user_wl_map, dom_wl_map, ridge_r2 = self.leak_checks(td, table)
        if dropped:
            keep = [c for c in td.num if c not in dropped]
            if not keep and not td.cat:
                gates.append(GT.GateResult("R2", GT.RELEASE, {"dropped": dropped}, None,
                                           "全部可用输入特征均因与目标近乎完全相关被剔除，剩余有效特征数为 0。",
                                           "无剩余自变量可供建模。", "请核查是否存在目标列误作输入，或在引导/专家模式签署物理白名单。"))
                return self._blocked(out, td, gates)
            td = TaskData(td.task, td.target, td.X[keep + td.cat], td.y, td.groups, keep, td.cat, td.classes,
                          td.sample_weight, td.row_index)
            self.log("leak_drop", target=t, features=dropped)
        same_input = int(pd.Series(td.groups).groupby(
            td.X.astype("string").fillna("<NA>").agg("\x1f".join, axis=1).to_numpy()).nunique().gt(1).sum()) \
            if self.batch_key else 0
        ridge_hit = ridge_r2 is not None and ridge_r2 > float(P["gates"]["r2_ridge_leak"])
        eff_wl_map = {**dom_wl_map, **user_wl_map}
        # A single unrelated signed column cannot exempt the entire multi-input ridge test.
        user_wl_used = [h for h in hits if h in user_wl_map]
        user_wl_used = list(dict.fromkeys(user_wl_used))
        dom_wl_used = [h for h in hits if h in dom_wl_map and h not in user_wl_map] + (
            [w for w in dom_wl_map if w in td.num and w not in user_wl_map] if ridge_hit else []
        )
        dom_wl_used = list(dict.fromkeys(dom_wl_used))
        if ridge_hit and user_wl_map and set(td.num).issubset(eff_wl_map):
            user_wl_used = sorted(set(user_wl_used) | (set(td.num)&set(user_wl_map)))
        r2g = GT.r2(hits, ridge_r2, dropped, user_wl_used, leak_ok, same_input, P,
                    domain_whitelisted=dom_wl_used)
        all_wl_used = list(dict.fromkeys(user_wl_used + dom_wl_used))
        if all_wl_used:
            self.log("whitelist_applied", target=t, features=all_wl_used,
                     reasons={h: eff_wl_map.get(h, "") for h in all_wl_used})
        gates.append(r2g)
        if r2g.level == GT.HARD:
            return self._blocked(out, td, gates)
        # ---- S4 规划 ----
        rules = self.physics_rules(td)
        mono_fp = {r["x"]: r["dir"] for r in rules if r["enforce"]}
        from .gpu_guard import gpu_environment_report
        gpu_rep = gpu_environment_report()
        hw_info = {
            "gpu": bool(gpu_rep.get("cuda_usable")),
            "device": str(gpu_rep.get("active_torch_device") or "cpu"),
            "gpu_name": (gpu_rep.get("nvidia_hardware") or {}).get("name"),
        }
        self._validation_hardware = hw_info
        prof = data_profile(td, n_sources=int(self.model_df[self.source_key].nunique()) if self.source_key else 0,
                            monotone_fp=mono_fp,
                            replicate_sd=(self.agg.replicate_sd.get(t) if self.agg else None),
                            hardware=hw_info)
        # V3.3/V3.5/V4.0 PINN：汇总适用于该目标的物理规律（非热喷涂领域如 laval_2d_cold 自动强制关闭喷涂 PINN 规则）
        eff_pinn_ids = cfg.pinn_enabled_rules
        if not self.domain.supports_pinn_spray:
            if eff_pinn_ids:
                self.log("pinn_physics_disabled_by_domain", target=t, domain=self.domain.id, requested=list(eff_pinn_ids))
            eff_pinn_ids = []
        pinn_phys = PPH.resolve(td.target, td.num, self.guard, rules,
                                enabled_ids=eff_pinn_ids) if td.task == REG else None
        if pinn_phys is not None:
            prof["n_pinn_rules"] = pinn_phys["n_pde_rules"]
            out["pinn_physics"] = {k: pinn_phys[k] for k in ("rules", "ignored", "weights", "n_pde_rules",
                                                              "n_bc_rules", "user_enabled_ids", "file", "file_sha256")}
            self.log("pinn_physics", target=t, n_pde=pinn_phys["n_pde_rules"], n_bc=pinn_phys["n_bc_rules"],
                     rules=[r["id"] for r in pinn_phys["rules"]], user_enabled=pinn_phys["user_enabled_ids"],
                     ignored=pinn_phys["ignored"], file=pinn_phys["file"], sha256=pinn_phys["file_sha256"])
        lin = None
        exp_order = self._experience_order()
        prof["explicit_models"]=cfg.only_models or []
        pl = plan_candidates(td, plan.tier, P, profile=prof, manual=cfg.manual_models,
                             expert_experimental=cfg.mode == "L3", experience_order=exp_order)
        if cfg.only_models and cfg.mode == "L3":
            pl.candidates = [c for c in pl.candidates if c.key in cfg.only_models]
        for c in list(pl.candidates):
            if mono_fp and "monotone" in c.spec.capabilities:
                c.monotone = mono_fp
            if "physics" in c.spec.capabilities and pinn_phys is not None:
                ph = PPH.for_log_target(pinn_phys) if c.log_target else pinn_phys
                if not ph["n_pde_rules"]:            # 对数目标变体只保留单调项，没有就不上场
                    pl.candidates.remove(c)
                    for e in pl.entries:
                        if e["cid"] == c.cid:
                            e["in"], e["why_out"] = False, "对数目标下只有单调规律仍成立，该目标没有可用的单调项"
                    continue
                c.params = {**(c.params or {}), **ph.get("training", {}), "physics": ph}
        out["planner"] = pl.entries
        out["profile"] = prof
        self.log("plan", target=t, entries=pl.entries, est_seconds=pl.est_seconds)
        # ---- S5 锦标赛（每个模型完成即落盘）----
        sel = P["selection"]
        results = {}
        t_start = time.time()
        n_cands = max(len(pl.candidates), 1)
        for i, c in enumerate(pl.candidates):
            self._check_stop()
            name = f"{ck_prefix}__S5__{_safe(c.cid)}"
            r = self.ck.load_eval(name) if self.ck.has(name) else None
            if r is None:
                _prog(0.45 * i / n_cands, f"比较模型：{t} · {c.label}（{i + 1}/{n_cands}）")
                remaining = float(sel["time_budget_s"]) - (time.time() - t_start)
                if remaining <= 0:
                    r = EvalResult(cid=c.cid, key=c.key, status="timeout", reason="运行时间预算用尽，标「超时未评」",
                                   tier=c.tier, family=c.family, manual=c.manual)
                elif self.evaluator is not None:
                    # 工作进程：在常驻子进程中拟合，超时可强制终止（第 8.2 节）
                    r = self.evaluator(c, td, table, self.seeds.master_seed, (t,),
                                       min(float(sel["model_timeout_s"]), remaining))
                else:
                    r = evaluate(c, td, table, lambda *a: self.seeds(t, *a),
                                 timeout_s=min(float(sel["model_timeout_s"]), remaining))
                self.ck.save_eval(name, r)
                self.ledger.event(self.run_id, "s5_model_done", {"target": t, "cid": c.cid, "status": r.status})
                self.ledger.add_model_eval(self.run_id, t, c.key, plugin_code_sha(c.spec), c.params or {}, r.status,
                                           r.metrics, r.reason)
            results[c.cid] = r
        base = baseline(td, table)
        cmap = {c.cid: c for c in pl.candidates}
        labels = {c.cid: c.label for c in pl.candidates}
        if cfg.only_models and cfg.mode == "L3" and not any(r.status == "ok" and not r.manual for r in results.values()):
            for r in results.values():
                if r.status == "ok" and r.manual:
                    r.manual = False
        if not any(r.status == "ok" and not r.manual for r in results.values()):
            gates.append(GT.GateResult("R3", GT.RELEASE, None, None, "所有候选模型都训练失败。",
                                       "没有可用的模型结果。", "请查看模型卡中的失败原因。"))
            return self._blocked(out, td, gates)
        dec = decide(results, plan, td.n, float(sel["tie_se_multiplier"]))
        # ---- S6 有界调参（T2 及以上，只对前两名；走同一超时与内存隔离保护）----
        if cfg.tune and tier_at_least(plan.tier, P["sample_tiers"]["tune_min_tier"]):
            tune_list = dec.ranking[: int(sel["tune_top_k"])]
            for ti, cid in enumerate(tune_list):
                self._check_stop()
                base_c = cmap[cid]
                if not base_c.spec.search_space:
                    continue
                tc = copy.copy(base_c)
                tc.tune = True
                name = f"{ck_prefix}__S5__{_safe(tc.cid)}"
                r = self.ck.load_eval(name) if self.ck.has(name) else None
                if r is None:
                    _prog(0.45 + 0.13 * ti / max(len(tune_list), 1),
                          f"有界调参：{t} · {tc.label}（{ti + 1}/{len(tune_list)}）")
                    tune_cfg = {"inner_folds": int(sel["tune_inner_folds"]),
                                "max_configs": int(sel["tune_max_configs"])}
                    remaining = max(60.0, float(sel["time_budget_s"]) - (time.time() - t_start))
                    t_lim = min(float(sel["model_timeout_s"]), remaining)
                    if self.evaluator is not None:
                        r = self.evaluator(tc, td, table, self.seeds.master_seed, (t,), t_lim, tune_cfg=tune_cfg)
                    else:
                        r = evaluate(tc, td, table, lambda *a: self.seeds(t, *a),
                                     timeout_s=t_lim, tune_cfg=tune_cfg)
                    self.ck.save_eval(name, r)
                    self.ledger.add_model_eval(self.run_id, t, tc.key, plugin_code_sha(tc.spec),
                                               {"tuned": True, "fold_params": r.fold_params[:1]},
                                               r.status, r.metrics, r.reason)
                results[tc.cid] = r
                cmap[tc.cid] = tc
                labels[tc.cid] = tc.label
            dec = decide(results, plan, td.n, float(sel["tie_se_multiplier"]))
        # ---- R8：first_principles 规律可把模型移出并列集 ----
        rule_results, violators = self._physics_check(td, rules, dec, cmap, table)
        if violators:
            dec = decide(results, plan, td.n, float(sel["tie_se_multiplier"]), physics_violators=violators)
            self.log("physics_remove", target=t, removed=sorted(violators))
        self.log("decision", target=t, champion=dec.champion, dual=dec.dual, tie_set=dec.tie_set,
                 ranking=dec.ranking, significance=dec.significance)
        # ---- 嵌套交叉验证（T1–T2 与 L1 必做；按外层折落盘检查点，支持断点续跑）----
        need_nested = cfg.nested if cfg.nested is not None else (
            plan.tier in P["sample_tiers"]["nested_required_tiers"] or cfg.mode == "L1")
        nested = {"done": False}
        alpha = float(cfg.alpha if cfg.alpha is not None else P["uncertainty"]["alpha"])
        ok_cands = list(pl.candidates)
        allow_tune = bool(cfg.tune and tier_at_least(plan.tier, P["sample_tiers"]["tune_min_tier"]))
        if need_nested:
            name = f"{ck_prefix}__nested421"
            if self.ck.has(name):
                nested = self.ck.load_json(name)
            else:
                def _nest_prog(k, n_outer):
                    _prog(0.58 + 0.22 * k / max(n_outer, 1), f"核实结果：{t} · 嵌套交叉验证（第 {k + 1}/{n_outer} 折）")

                def _load_nf(k):
                    fn = f"{ck_prefix}__nested421_f{k}"
                    return self.ck.load_json(fn) if self.ck.has(fn) else None

                def _save_nf(k, rec):
                    self.ck.save_json(f"{ck_prefix}__nested421_f{k}", rec)

                nested = nested_cv(ok_cands, raw_validation, table, P, lambda *a: self.seeds(t, *a), alpha=alpha,
                                   tie_mult=float(sel["tie_se_multiplier"]),
                                   ens_cfg={"max_members": int(sel["ensemble_max_members"]),
                                            "min_families": int(sel["ensemble_min_families"])},
                                   progress=_nest_prog, timeout_s=float(sel["model_timeout_s"]),
                                   load_fold_cb=_load_nf, save_fold_cb=_save_nf, check_stop=self._check_stop,
                                   prepare_fold=self._prepare_fold, tune=allow_tune)
                nested.pop("oof", None)
                self.ck.save_json(name, nested)
        # ---- 并列集成（跨家族去重优先，提升多样性与泛化精度）----
        members = []
        if cfg.ensemble:
            from .selection.nested import _ensemble_members
            members = _ensemble_members(dec, results, int(sel["ensemble_max_members"]),
                                        int(sel["ensemble_min_families"]))
        ens_adopt = bool(members and nested.get("done") and (nested.get("ensemble") or {}).get("adopt"))
        if members:
            R = table.folds.shape[0]
            ens_oof = np.mean([results[c].oof for c in members], axis=0)
            from ..core.metrics import fold_loss as _fl, summarize as _sm
            fl = [_fl(td.task, td.y[va], ens_oof[r][va]) for r, k, tr, va in table.all_splits()]
            results["ensemble"] = EvalResult(cid="ensemble", key="ensemble", oof=ens_oof, fold_losses=fl,
                                             metrics=_sm(td.task, td.y, [ens_oof[r] for r in range(R)], fl,
                                                         td.groups, table.plan.kind == "logo"),
                                             tier=max(results[c].tier for c in members), family="集成",
                                             in_contest=False, sort_key=SORT_METRIC[td.task])
            labels["ensemble"] = "并列集成（" + " + ".join(labels[c] for c in members) + "）"
        out["ensemble"] = {"members": members, "adopted": ens_adopt,
                           "nested": nested.get("ensemble") if nested.get("done") else None}
        # ---- 换种稳定性（R6）----
        stab = {"done": False}
        if cfg.stability and int(sel["stability_seeds"]) > 0:
            name = f"{ck_prefix}__stability"
            if self.ck.has(name):
                stab = self.ck.load_json(name)
            else:
                raw_pool = list(dict.fromkeys(dec.tie_set + dec.ranking[: int(sel["stability_top_k"])]))
                pool_cids = []
                for cid in raw_pool:
                    if cid not in cmap:
                        continue
                    base_cid = cid[:-6] if cid.endswith("+tuned") else cid
                    if not cmap[cid].tune:
                        pool_cids.append(cid)
                    elif base_cid in cmap:
                        pool_cids.append(base_cid)
                pool = [cmap[c] for c in dict.fromkeys(pool_cids)]
                if len(pool) >= 2:
                    def _stab_prog(s, ns):
                        _prog(0.80 + 0.12 * s / max(ns, 1), f"核实结果：{t} · 换种稳定性（种子 {s + 1}/{ns}）")
                    stab = stability(pool, td, P, None, self.seeds.master_seed, int(sel["stability_seeds"]),
                                     float(sel["tie_se_multiplier"]), progress=_stab_prog,
                                     timeout_s=float(sel["model_timeout_s"]), check_stop=self._check_stop)
                self.ck.save_json(name, stab)
        dual = list(dec.dual)
        if stab.get("done"):
            cnt = stab["counts"]
            champ_stab_key = dec.champion if dec.champion in cnt else (
                dec.champion[:-6] if dec.champion.endswith("+tuned") else dec.champion)
            freq = cnt.get(champ_stab_key, 0) / max(sum(cnt.values()), 1)
            rival = max((c for c in cnt if c != champ_stab_key), key=lambda c: cnt[c], default=None)
            if freq < float(P["gates"]["r6_min_freq"]) and rival and not dual:
                dual = [dec.champion, rival]
                self.log("r6_dual", target=t, champion=dec.champion, rival=rival, freq=freq)
        else:
            freq, rival = None, None
        # ---- S7：最终模型、CV+、适用域、解释 ----
        _prog(0.92, f"整理结论与模型包：{t}")
        final_cid = "ensemble" if ens_adopt else dec.champion
        champ_members = members if ens_adopt else [dec.champion]
        champ_res = results[final_cid]
        K0 = len(table.splits(0))
        fparams = {c: results[c].fold_params[:K0] for c in champ_members if results[c].fold_params}
        fin = self._finalize(td, table, [cmap[c] for c in champ_members], champ_res, alpha, fparams)
        out.update(fin["out"])
        # 门
        loss_c = champ_res.loss
        loss_b = base.loss
        gates.append(GT.r3(td.task, loss_c, loss_b, P))
        gates.append(GT.r4(nested.get("coverage") if nested.get("done") else None, 1 - alpha, P))
        cov = {c: pd.to_numeric(self.model_df.loc[td.row_index, c], errors="coerce").to_numpy(float)
               for c, r in self.roles.items()
               if r == "covariate" and c in self.model_df} if td.row_index is not None else {}
        if td.task == REG:
            gates.append(GT.r5(td.y, champ_res.oof[0], td.groups, cov, P))
        gates.append(GT.r6(freq, stab.get("cv") if stab.get("done") else None, rival, P))
        gates.append(GT.GateResult("R7", GT.UNTESTED, None, None, "适用域在每次预测与优化时逐点判定。", "", ""))
        hv = self._oof_hard_violation_share(td, champ_res)
        gates.append(GT.r8(rule_results, hv, P))
        overridden = []
        tier_out = plan.tier
        opt_se = None
        if nested.get("done"):
            key = SORT_METRIC[td.task]
            tour = champ_res.metrics.get(key)
            nest = nested["metrics"].get(key)
            fl_arr = np.asarray(champ_res.fold_losses, float)
            # Nadeau–Bengio (2003) 重复交叉验证训练折重叠方差修正，避免 K×R 重复折虚缩标准误
            se_nb = ST.diff_se(fl_arr, plan, td.n)
            se = float(se_nb) if np.isfinite(se_nb) else (
                float(np.std(fl_arr, ddof=1) / max(np.sqrt(len(fl_arr)), 1)) if len(fl_arr) >= 2 else 0.0
            )
            opt = (nest - tour) if (tour is not None and nest is not None) else None
            out["nested"] = {"metrics": nested["metrics"], "optimism": opt, "chosen": nested.get("chosen_summary"),
                             "coverage": nested.get("coverage"),
                             "group_coverage":nested.get("group_coverage"),
                             "fold_audit":nested.get("fold_audit",[]),
                             "validation_scope":"外层按组留出，训练折内重建特征、选模和调参。覆盖率按样本计算。"}
            opt_se = (opt / se) if (opt is not None and se > 0) else None
        r3d = gates[[g.gate for g in gates].index("R3")].details.get("delta")
        cross = None
        if self.source_key and self.model_df[self.source_key].nunique() >= 2:
            cross = self._cross_source(raw_validation, champ_res, allow_tune)
            out["cross_source"] = cross
        gr = GT.grade(gates, tier_out, bool(nested.get("done")), opt_se, r3d,
                      cross.get("ratio") if cross else None, overridden, P)
        req_nested_tiers = set(P["sample_tiers"]["nested_required_tiers"])
        if ((tier_out in req_nested_tiers and not nested.get("done"))
                or (nested.get("done") and not nested.get("coverage"))) and gr["grade"] in ("A", "B"):
            gr.update(grade="C", label="C", text=GT.GRADE_TEXT["C"])
            gr["reasons"].append("分组外层评估或区间检验不完整，只能作探索")
        if self.source_key and gr["grade"] in ("A", "B"):
            incomplete = (not cross or cross.get("n_sources", 0) < 3
                          or len(cross.get("per_source", [])) != cross.get("n_sources")
                          or not cross.get("metrics") or cross.get("ratio") is None or self.model_df.loc[td.row_index, self.source_key].isna().any())
            if incomplete:
                gr.update(grade="C", label="C", text=GT.GRADE_TEXT["C"])
                gr["reasons"].append("独立来源不足 3 个或留源验证不完整，不能证明跨来源泛化")
        if cross and cross.get("weak_sources") and gr["grade"]!="D":
            gr.update(grade="C",label="C",text=GT.GRADE_TEXT["C"])
            gr["reasons"].append(f"留源验证有 {len(cross['weak_sources'])} 组未优于组内常数基线或无法估计组内变化，暂停定量迁移")
        if td.task==CLF and "区间覆盖率未检验或未达标" in gr["reasons"]:
            gr["reasons"].remove("区间覆盖率未检验或未达标")
            gr["reasons"].append("分类概率尚未独立校准")
        if not self.batch_key and gr["grade"]=="A":
            gr.update(grade="B",label="B",text=GT.GRADE_TEXT["B"])
            gr["reasons"].append("按输入条件分组，独立批次未知")
        gr["climb"] = GT.how_to_climb(gr["grade"], plan.tier, plan.n_groups, P, nested_done=bool(nested.get("done")))
        from .policy import groups_needed_for_next
        nxt = groups_needed_for_next(plan.tier, plan.n_groups, P)
        if nxt:
            self.facts.fmt(f"{t}.card.groups_needed", int(nxt[1]))
        out["grade"] = gr
        out["gates"] = [g.to_dict() for g in gates]
        for g in gates:
            self.ledger.add_gate(self.run_id, t, g)
        out["leaderboard"] = leaderboard(results, base, dec, labels).to_dict(orient="records")
        out["decision"] = {"best": dec.best, "champion": dec.champion, "dual": dual, "tie_set": dec.tie_set,
                           "ranking": dec.ranking, "significance": dec.significance, "final": final_cid,
                           "removed_by_physics": dec.removed_by_physics,
                           "se_note": "LOGO 的标准误是逐批次损失差的均值标准误，会偏小" if plan.kind == "logo" else ""}
        out["stability"] = stab
        out["baseline"] = base.metrics
        out["champion_metrics"] = champ_res.metrics
        out["notes"] = champ_res.notes
        out["physics"] = rule_results
        dec2 = copy.copy(dec)
        dec2.dual = dual
        out["selection_text"] = NR.selection_text(dec2, results, labels, td.task, out["unit"], self.facts,
                                                  out["ensemble"]["nested"] if members else None, t)
        out["labels"] = labels
        out["weighted"] = td.sample_weight is not None
        out["loo_reference"] = self._loo_reference(td, cmap, dec, results) if self._want_loo(td) else None
        card_ctx = {"target": t, "label": t, "unit": out["unit"], "grade": gr, "n_batches": plan.n_groups,
                    "n_samples": td.n, "rmse": champ_res.metrics.get("RMSE") if td.task == REG else None,
                    "half_width": out.get("cvplus_half_width"),
                    "coverage": (nested.get("coverage") or {}).get("coverage") if nested.get("done") and td.task == REG else None,
                    "nominal": 1 - alpha, "delta": r3d,
                    "rmax": prof.get("rmax"), "top_features": out.get("top_features"),
                    "boundary": out.get("boundary"), "next_tips": gr["climb"],
                    "selection": out["selection_text"], "demo": self.is_demo}
        if td.task == CLF:
            card_ctx["rmse"] = None
        out["card"] = NR.conclusion_card(card_ctx, self.facts)
        self.ledger.add_experience(self.run_id, prof, P.version, dec.tie_set, dec.champion)
        self._save_target_arrays(ck_prefix, td, champ_res, base)
        try:
            out["package"] = self._package(td, [cmap[c] for c in champ_members], champ_res, fin, out, alpha)
        except Exception as e:  # noqa: BLE001 —— 打包失败不影响结果，但如实记录
            out["package"] = None
            self.log("package_failed", target=t, error=f"{type(e).__name__}: {e}")
        return out

    # -------------------------------------------------------- 辅助
    def _experience_order(self):
        try:
            rows = self.ledger.q("SELECT champion FROM experience ORDER BY id DESC LIMIT 200")
        except Exception:  # noqa: BLE001
            return []
        cnt = {}
        for r in rows:
            k = str(r["champion"]).split("+")[0]
            cnt[k] = cnt.get(k, 0) + 1
        return sorted(cnt, key=lambda k: -cnt[k])

    def _blocked(self, out, td, gates):
        P = self.policy
        for g in gates:
            self.ledger.add_gate(self.run_id, out["target"], g)
        gr = GT.grade(gates, out.get("tier", "T0"), False, None, None, None, [], P)
        gr["climb"] = GT.how_to_climb("D", out.get("tier", "T0"), out.get("G", 0), P)
        y = pd.Series(td.y)
        facts = {"样品数": td.n, "独立批次数": out.get("G"), "目标均值": float(y.mean()) if td.task == REG else "—",
                 "目标标准差": float(y.std()) if td.task == REG and len(y) > 1 else "—",
                 "缺失率": f"{float(td.X.isna().mean().mean()) * 100:.1f}%" if td.X.shape[1] else "—"}
        bounds = {c: v for c, v in self.domain.bounds.items() if c in td.num}
        if not bounds:
            bounds = {c: {"min": float(td.X[c].min()), "max": float(td.X[c].max())} for c in td.num[:6]}
        rep = BR.build(out["target"], gates, facts, out.get("tier", "T0"), out.get("G", 0), P,
                       existing=td.X, bounds=bounds, must_record=self.domain.raw.get("must_record"),
                       seed=self.seeds("maximin", out["target"]))
        (self.run_dir / f"block_report_{_safe(out['target'])}.md").write_text(rep["markdown"], encoding="utf-8")
        out.update({"blocked": True, "gates": [g.to_dict() for g in gates], "grade": gr, "block_report": rep,
                    "card": NR.conclusion_card({"target": out["target"], "label": out["target"], "unit": out.get("unit"),
                                                "grade": gr, "n_batches": out.get("G", 0), "n_samples": td.n,
                                                "next_tips": gr["climb"], "demo": self.is_demo}, self.facts)})
        self.log("blocked", target=out["target"], gates=[g.gate for g in gates if g.level in ("hard", "release")])
        return out

    def _fold_models(self, cands, td, table, repeat=0, fold_params=None):
        """重训第 r 次重复的各折模型（与锦标赛同种子、同超参 → 与折外预测逐位一致）。"""
        models = []
        fold_of = table.folds[repeat]
        for k, (tr, va) in enumerate(table.splits(repeat)):
            ms = []
            for c in cands:
                params = c.params
                if c.tune and fold_params:
                    params = (fold_params.get(c.cid) or [None] * (k + 1))[k]
                est, _ = M.build(c.spec, td.task, td.num, td.cat, self.seeds(td.target, "model", c.cid, repeat, k),
                                 params=params, monotone=c.monotone, log_target=c.log_target)
                M.fit(est, td.X.iloc[tr], td.y[tr], None if td.sample_weight is None else td.sample_weight[tr], c.spec,
                      sigma=None if td.sigma is None else td.sigma[tr])
                ms.append(est)
            models.append(ms[0] if len(ms) == 1 else _Avg(ms, td.task, td.n_classes))
        return models, fold_of

    def _finalize(self, td, table, cands, champ_res, alpha, fold_params=None):
        out = {}
        fold_models, fold_of = self._fold_models(cands, td, table, 0, fold_params)
        if td.task == REG:
            has_std = champ_res.std is not None and len(cands) == 1
            std_fns = [(lambda X, _e=m, _s=cands[0].spec: M.predict_std(_s, _e, X)) for m in fold_models] if has_std else None
            cvp = build_cvplus(fold_models, fold_of, td.y, champ_res.oof[0], alpha,
                               champ_res.std[0] if has_std else None, std_fns)
            lo, hi, _ = cvp.interval(td.X)
            out["cvplus_half_width"] = float(np.median((hi - lo) / 2))
            out["cvplus_normalized"] = bool(cvp.normalized)
            out["sigma_diag"] = sigma_calibration_diagnostic(td.y, champ_res.oof[0],
                                                             champ_res.std[0] if champ_res.std is not None else None)
            self._cvplus = cvp
        dom = fit_domain(td.X, td.num, td.cat, float(self.policy["domain"]["knn_quantile"]),
                         float(self.policy["domain"]["mahal_quantile"]))
        a = dom.assess(td.X)
        out["domain_train"] = {"knn_thr": dom.knn_thr, "d2_thr": dom.d2_thr, "leverage": dom.leverage,
                               "train_status_counts": a["status"].value_counts().to_dict()}
        if td.task == REG:
            # 完整性检查：折外绝对误差与「折外」适用域分数的 Spearman（每折用训练折拟合适用域）
            from scipy.stats import spearmanr
            score = np.full(td.n, np.nan)
            for tr, va in table.splits(0):
                dk = fit_domain(td.X.iloc[tr], td.num, td.cat, float(self.policy["domain"]["knn_quantile"]),
                                float(self.policy["domain"]["mahal_quantile"]))
                score[va] = dk.assess(td.X.iloc[va])["score"].to_numpy()
            err = np.abs(td.y - champ_res.oof[0])
            m = np.isfinite(score)
            rho = spearmanr(err[m], score[m]).correlation if m.sum() > 4 and np.std(score[m]) > 0 else float("nan")
            out["domain_error_spearman"] = float(rho)
        out["boundary"] = [f"{c} 在 {self.facts.fmt(f'{td.target}.card.lo.{c}', float(dom.lo[i]), 4)}–"
                           f"{self.facts.fmt(f'{td.target}.card.hi.{c}', float(dom.hi[i]), 4)} 之外"
                           for i, c in enumerate(dom.num[:3])]
        imp = oof_permutation_importance(fold_models, fold_of, td.X, td.y, td.task,
                                         self.seeds(td.target, "importance"), 5, td.n_classes)
        out["importance"] = imp.to_dict(orient="records")
        # 方向：对重要性前三的数值特征算一维 ALE；top_features 保留全局前三（含类别特征）
        final = self._final_model(cands, td)
        ale_dirs = {}
        for f in [r["feature"] for r in out["importance"] if r["feature"] in td.num][:3]:
            pf = (lambda X, _m=final: _m.predict(X)) if td.task == REG else \
                (lambda X, _m=final: M.predict_proba_full(_m, X, td.n_classes)[:, -1])
            ale = ale_1d(pf, td.X, f)
            out.setdefault("ale", {})[f] = {"grid": ale["grid"].tolist(), "ale": ale["ale"].tolist(),
                                            "n": ale["n"].tolist(),
                                            "data": pd.to_numeric(td.X[f], errors="coerce").dropna().tolist()}
            d = 0
            if len(ale) >= 2:
                d = int(np.sign(ale["ale"].iloc[-1] - ale["ale"].iloc[0]))
            ale_dirs[f] = d
        tops = []
        for r_imp in out["importance"][:3]:
            f = r_imp["feature"]
            tops.append((f, ale_dirs.get(f, 0) if f in td.num else None))
        out["top_features"] = tops
        out["explain_note"] = CAUSAL_NOTE
        return {"out": out, "final": final, "domain": dom, "fold_models": fold_models, "fold_of": fold_of,
                "cvplus": getattr(self, "_cvplus", None) if td.task == REG else None}

    def _package(self, td, cands, champ_res, fin, out, alpha):
        """S8：把最终模型、CV+ 各折模型与残差、适用域统计量打成签名 .mlpkg（第 9.3 节）。"""
        from .packages import write_package
        cvp = fin.get("cvplus")
        spec0 = cands[0].spec
        stores = any(c.spec.stores_training_data for c in cands)
        mech_cols = [c for c in (getattr(self, "mechanistic_prior_cols", None) or []) if c in td.num]
        def _clean_u(u):
            return "" if u is None or str(u).strip() in ("", "-", "dimensionless", "1") else str(u).strip()

        t_bnd = self.domain.bounds.get(td.target) or {}
        contract = {"features": td.num + td.cat, "numeric": td.num, "categorical": td.cat,
                    "mechanistic_priors": bool(mech_cols), "mechanistic_cols": mech_cols,
                    "units": {c: _clean_u(self.domain.units.get(c) or unit_of(c)) for c in td.num},
                    "train_range": {c: [float(fin["domain"].lo[i]), float(fin["domain"].hi[i])]
                                    for i, c in enumerate(fin["domain"].num)},
                    "categories": fin["domain"].levels}
        man = {"run_id": self.run_id, "dataset_id": self.dataset.id, "dataset_hash": self.dataset.content_sha256,
               "domain": self.domain.id, "target": td.target, "unit": out.get("unit", ""),
               "target_hard_bounds": [t_bnd.get("min"), t_bnd.get("max")],
               "target_train_std": float(np.std(td.y,ddof=1)) if td.task==REG and len(td.y)>1 else None,
               "domain_guard_id": self.domain.v21_mode,
               "validation_protocol":"4.2.1-fold-selection",
               "task": td.task, "classes": td.classes,
               "plugins": [{"id": c.key, "cid": c.cid, "code_sha256": plugin_code_sha(c.spec),
                            "weights_license": c.spec.weights_license} for c in cands],
               "feature_contract": contract, "stores_training_data": bool(stores),
               "is_demo": bool(self.is_demo), "alpha": alpha, "policy_version": self.policy.version,
               "grade": (out.get("grade") or {}).get("label"), "protocol": "V3"}
        objs = {"final": fin["final"], "domain": fin["domain"]}
        if cvp is not None:
            objs["cvplus_fold_models"] = cvp.fold_models
            objs["cvplus_meta"] = {"fold_of": cvp.fold_of, "residuals": cvp.residuals, "alpha": cvp.alpha,
                                   "normalized": cvp.normalized, "spec_key": spec0.key}
        path = self.run_dir / "packages" / f"{_safe(td.target)}.mlpkg"
        info = write_package(path, objects=objs, manifest=man, metrics=champ_res.metrics,
                             model_card=out.get("card", {}).get("markdown", ""),
                             env_lock=(ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
                             if (ROOT / "requirements-lock.txt").exists() else "",
                             workspace=self.ws.root)
        self.ledger.add_package(info.id, self.run_id, td.target, "+".join(c.cid for c in cands), info.sha256,
                                info.hmac, info.path)
        return {"id": info.id, "sha256": info.sha256, "path": str(info.path), "stores_training_data": stores}

    def _final_model(self, cands, td):
        """全数据重训；调参模型的超参用全数据内层分组交叉验证选定（第 5.5 节）。"""
        from .selection.tournament import _tune_params
        ms = []
        for c in cands:
            params = c.params
            if c.tune:
                sel = self.policy["selection"]
                params = _tune_params(c, td, np.arange(td.n), lambda *a: self.seeds(td.target, "final_tune", *a),
                                      0, 0, int(sel["tune_inner_folds"]), int(sel["tune_max_configs"]))
            est, _ = M.build(c.spec, td.task, td.num, td.cat, self.seeds(td.target, "final", c.cid),
                             params=params, monotone=c.monotone, log_target=c.log_target)
            M.fit(est, td.X, td.y, td.sample_weight, c.spec, sigma=td.sigma)
            ms.append(est)
        return ms[0] if len(ms) == 1 else _Avg(ms, td.task, td.n_classes)

    def _physics_check(self, td, rules, dec, cmap, table):
        if not rules:
            return [], set()
        res, viol = [], set()
        x_all = {r["x"]: td.X[r["x"]] for r in rules}
        rho = {r["id"]: spearman_sign(x_all[r["x"]], td.y) for r in rules}
        verdicts = {r["id"]: {} for r in rules}
        for cid in dec.tie_set:
            c = cmap[cid]
            m = self._final_model([c], td)
            for r in rules:
                ale = ale_1d(lambda X, _m=m: _m.predict(X), td.X, r["x"])
                share = direction_share(ale, td.X[r["x"]], r["dir"])
                v = monotone_verdict(rho[r["id"]], share, r["dir"])
                verdicts[r["id"]][cid] = v
                if r["evidence_level"] == "first_principles" and v == "局部相反":
                    viol.add(cid)
        for r in rules:
            res.append({"id": r["id"], "x": r["x"], "dir": r["dir"], "evidence_level": r["evidence_level"],
                        "data_spearman": rho[r["id"]], "verdicts": verdicts[r["id"]]})
        return res, viol

    def _oof_hard_violation_share(self, td, champ_res):
        if self.guard is None or td.task != REG:
            return None
        frame = pd.DataFrame({td.target: champ_res.oof[0]})
        try:
            rep = self.guard.evaluate(frame, source="model")
            flags = rep.row_flags()
            tested = flags != "untestable"
            if not tested.any():
                return None
            return float((flags == "hard_violation").sum() / tested.sum())
        except Exception:  # noqa: BLE001
            return None

    def _cross_source(self, td, champ_res, allow_tune):
        """Rerun training-only selection for each held-out source. Never share fitted parameters."""
        from .selection.nested import _inner_table, fold_tournament, outer_prediction
        from .metrics import clf_metrics
        src = self.model_df.loc[td.row_index,self.source_key].astype("string").str.strip()
        invalid = src.isna() | src.fillna("").eq("")
        labels = src.fillna("").to_numpy(dtype=str)
        uniq = sorted(set(labels)-{""})
        per, skipped = [], []
        result = {"per_source":per,"n_sources":len(uniq),"skipped":skipped,
                  "unlabelled":int(invalid.sum()),"source_holdout":"reselect_and_refit"}
        if invalid.any():
            result["note"]="来源标识缺失，停止跨来源推断"
            return result
        metric = reg_metrics if td.task==REG else clf_metrics
        oof = np.full(td.n if td.task==REG else (td.n,td.n_classes),np.nan)
        policy=self.policy
        sel=policy["selection"]
        for i,s in enumerate(uniq):
            self._check_stop()
            va=np.flatnonzero(labels==s)
            # Never reuse a batch present in the held-out source.
            tr=np.flatnonzero((labels!=s) & ~np.isin(td.groups, td.groups[va]))
            if len(tr)<5 or (td.task==CLF and len(np.unique(td.y[tr]))<2):
                skipped.append(str(s))
                continue
            def seed(*a):
                return self.seeds(td.target,"source",str(s),*a)
            try:
                itab=_inner_table(td.subset(tr),policy,seed,i,outer_kind="group_kfold")
                if itab is None:
                    skipped.append(str(s))
                    continue
                view,options=self._prepare_fold(td,tr,itab)
                if not options:
                    skipped.append(str(s))
                    continue
                cmap,res,decision=fold_tournament(options,view.subset(tr),itab,policy,seed,
                    float(sel["tie_se_multiplier"]),allow_tune,float(sel["model_timeout_s"]),self._check_stop)
                c=cmap[decision.champion]
                predicted=outer_prediction(c,view,tr,va,policy,seed)
                if not np.isfinite(predicted).all():
                    raise ValueError("无效预测")
                details=metric(td.y[va],predicted)
                # This baseline describes variation inside the held-out source. It is
                # evaluated after prediction and never used to select or fit a model.
                yy=td.y[va]
                adequate=len(yy)>1 and len(np.unique(yy))>1
                if td.task==REG:
                    within=details["R2"] if adequate else None
                else:
                    prior=np.bincount(yy.astype(int),minlength=td.n_classes)/len(yy)
                    reference=metric(yy,np.tile(prior,(len(yy),1)))["Brier"] if adequate else 0.
                    within=1.-details["Brier"]/reference if reference>0. else None
                details["within_source_skill"]=float(within) if within is not None and np.isfinite(within) else None
                oof[va]=predicted
                per.append({"source":str(s),"n":int(len(va)),"n_train":len(tr),
                            "shared_groups":len(set(td.groups[tr]) & set(td.groups[va])),
                            "features":view.num+view.cat,"chosen":c.cid,**details})
            except (ValueError,ArithmeticError) as exc:
                skipped.append(str(s))
                self.log("held_out_source_failed",target=td.target,source=str(s),reason=str(exc)[:180])
        complete=len(per)==len(uniq) and np.isfinite(oof).all()
        result["weak_sources"]=[r["source"] for r in per
             if r["within_source_skill"] is None or r["within_source_skill"]<=0.]
        result["within_source_metric"]="R²" if td.task==REG else "Brier skill score"
        result["complete"]=bool(complete)
        if complete and len(uniq)>=3:
            m=metric(td.y,oof)
            result["metrics"]=m
            name=SORT_METRIC[td.task]
            internal=champ_res.metrics.get(name)
            result["ratio"]=float(m[name])/internal if internal and internal>0 else None
            result["metric"]=name
        else:
            result["note"]="独立来源少于 3 个或有未完成的留源折，不作迁移结论"
        return result

    def _chain_diag(self):
        """级联 DAG（V3 协议）：各阶段共用同一批次键与同一张划分表，类别输入经独热进入（D11）。"""
        from . import dag
        name = "chain_cv"
        if self.ck.has(name):
            return self.ck.load_json(name)
        df = self.model_df
        g = df[self.batch_key].astype(str)
        plan = plan_split(g, self.policy, "regression", lambda *a: self.seeds("chain_split", *a))
        out = {"tier": plan.tier, "G": plan.n_groups}
        # 第 4.1 节：链式「每个目标 ≥ 20 条」改为按 G 分档；训练的最低行数取政策文件的 min_samples
        min_t = int(self.policy["sample_tiers"]["min_samples"])
        if plan.kind == "blocked":
            # 批次太少：仍如实报告按批次分组（GroupKFold，≥ 2 组即分组）的全链结果，供诊断书引用
            cv = dag.cross_validate_chain(df, self.domain.schema, seed=self.seeds("chain_seed"), categorical=True,
                                          min_targets=min_t)
        else:
            tab = make_split_table(g, plan)
            cv = dag.cross_validate_chain(df, self.domain.schema, seed=self.seeds("chain_seed"), categorical=True,
                                          split_table=tab, min_targets=min_t)
        out.update({"method": cv["method"], "metrics": cv["metrics"],
                    "note": "全链：下游使用上游的折外预测；每折重训全部阶段，同一批次不跨训练与验证。"})
        self.ck.save_json(name, out)
        self.log("chain_cv", tier=plan.tier, method=cv["method"])
        return out

    def _want_loo(self, td):
        if self.cfg.loo_reference is not None:
            return self.cfg.loo_reference
        return td.task == REG and td.n <= int(self.policy["selection"].get("loo_reference_max_n", 60))

    def _loo_reference(self, td, cmap, dec, results=None):
        """E11：留一法对照（外部参考，不作选模依据）。均值基线只取决于数据。"""
        y = td.y
        n = len(y)
        base_pred = (y.sum() - y) / (n - 1)
        out = {"baseline_RMSE": float(np.sqrt(np.mean((y - base_pred) ** 2))), "models": {}}
        for cid in list(dict.fromkeys([dec.champion] + [c for c in ("ridge", "rf", "xgb") if c in cmap])):
            c = cmap[cid]
            if c.tune:
                # LOO is a diagnostic only. Do not mix a globally selected parameter set into it.
                out.setdefault("skipped_tuned", []).append(cid)
                continue
            c_params = c.params
            pred = np.empty(n)
            for i in range(n):
                tr = np.delete(np.arange(n), i)
                est, _ = M.build(c.spec, td.task, td.num, td.cat, self.seeds(td.target, "loo", cid, i),
                                 params=c_params, monotone=c.monotone, log_target=c.log_target)
                M.fit(est, td.X.iloc[tr], y[tr], None, c.spec)
                pred[i] = float(np.asarray(est.predict(td.X.iloc[[i]]))[0])
            out["models"][cid] = reg_metrics(y, pred)
        return out

    def _save_target_arrays(self, prefix, td, champ_res, base):
        df = pd.DataFrame({"row": td.row_index, "group": td.groups,
                           "actual": td.y if td.task == REG else [td.classes[i] for i in td.y]})
        if td.task == REG:
            df["oof"] = champ_res.oof[0]
            df["baseline"] = base.oof[0]
        else:
            for j, c in enumerate(td.classes):
                df[f"p_{c}"] = champ_res.oof[0][:, j]
        df.to_csv(self.run_dir / f"oof_{prefix}.csv", index=False, encoding="utf-8-sig")
        if td.task == REG:
            # V3.1.1：各次重复的折外预测另存一份（oof_ 文件保持原格式，回放比对不受影响）。
            # 论文图 ① 画第 1 次重复，标注的「各次重复均值 ± 标准差」从这里重算，与模型卡指标同源
            reps = np.atleast_2d(np.asarray(champ_res.oof, float))
            rf = pd.DataFrame({"row": td.row_index, "group": td.groups, "actual": td.y})
            for r in range(reps.shape[0]):
                rf[f"oof_rep{r + 1}"] = reps[r]
            rf.to_csv(self.run_dir / f"oof_reps_{prefix}.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------- 总控
    def execute(self) -> dict:
        import warnings
        try:
            with warnings.catch_warnings():
                # 收敛提示等第三方警告不影响结果；模型级失败另有记录
                warnings.simplefilter("ignore")
                return self._execute()
        finally:
            try:
                self.ledger.close()
            except Exception:  # noqa: BLE001
                pass

    def _execute(self) -> dict:
        t0 = time.time()
        self._check_stop()
        self.progress(0.02, "检查数据")
        self.s1_import()
        self._check_stop()
        self.register()
        self._check_stop()
        self.s2_doctor()
        self._check_stop()
        self.s3_hierarchy()
        results = {}
        n = max(len(self.targets), 1)
        for i, t in enumerate(self.targets):
            self._check_stop()
            name = f"{_safe(t)}__S7"
            if self.ck.has(name):
                results[t] = self.ck.load_json(name)
                continue
            p0 = 0.1 + 0.8 * i / n
            p1 = 0.1 + 0.8 * (i + 1) / n
            self.progress(p0, f"比较模型：{t}")
            r = self.analyze_target(t, p_span=(p0, p1))
            self.ck.save_json(name, r)
            results[t] = r
        self.ledger.event(self.run_id, "facts", self.facts.to_dict())
        self.chain = None
        if self.domain.dag_stages() and not self.hard and self.batch_key:
            self._check_stop()
            self.progress(0.92, "核实结果：全链分组交叉验证")
            self.chain = self._chain_diag()
        summary = self._write_outputs(results, time.time() - t0)
        self.ledger.set_stage(self.run_id, "S7", "done")
        self.progress(1.0, "完成")
        return summary

    def _write_outputs(self, results, seconds):
        man = {"run_id": self.run_id, "core_version": CORE_VERSION, "protocol": "V3",
               "created": datetime.now().isoformat(timespec="seconds"), "seconds": round(seconds, 1),
               "dataset_id": self.dataset.id, "dataset_fixed": getattr(self, "dataset_fixed", None) and self.dataset_fixed.id,
               "dataset_hash": self.dataset.content_sha256, "is_demo": self.is_demo, "mode": self.cfg.mode,
               "domain": self.domain.id, "domain_config_sha256": self.domain.sha256,
               "policy_version": self.policy.version, "seeds": self.seeds.to_dict(), "group_note": self.group_note,
               "env": {"python": platform.python_version(), "env_lock_sha256": env_lock_sha()},
               "code_commit": code_commit(), "roles": self.roles, "manual_settings": {
                   "targets": self.cfg.targets, "features": self.cfg.features, "manual_models": self.cfg.manual_models,
                   "whitelist": self.cfg.whitelist, "policy_overrides": self.cfg.policy_overrides},
               "targets": {t: {k: v for k, v in r.items() if k in ("task", "tier", "G", "n", "grade", "blocked", "split")}
                           for t, r in results.items()}}
        (self.run_dir / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=_jsonable),
                                                        encoding="utf-8")
        man["chain_cv"] = self.chain
        (self.run_dir / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=_jsonable),
                                                        encoding="utf-8")
        (self.run_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=_jsonable),
                                                   encoding="utf-8")
        from .report import model_card
        (self.run_dir / "model_card.md").write_text(model_card(man, results, self.doctor), encoding="utf-8")
        return {"run_id": self.run_id, "run_dir": str(self.run_dir), "manifest": man, "results": results,
                "chain_cv": self.chain}


class _Avg:
    """等权平均（并列集成）：回归平均预测值，分类平均概率。"""

    def __init__(self, members, task, n_classes):
        self.members, self.task, self.n_classes = members, task, n_classes

    def predict(self, X):
        if self.task == REG:
            return np.mean([m.predict(X) for m in self.members], axis=0)
        return self.predict_proba(X).argmax(1)

    def predict_proba(self, X):
        return np.mean([M.predict_proba_full(m, X, self.n_classes) for m in self.members], axis=0)

    @property
    def classes_(self):
        return np.arange(self.n_classes)


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s))


def _doctor_md(rep) -> str:
    lines = ["# 数据体检报告", "", f"- 行数 {rep.n_rows}，列数 {rep.n_cols}",
             f"- 必须处理 {len(rep.must)} 项；共 {len(rep.issues)} 项", "",
             "数据医生只能发现「看得出来」的问题；抄错但恰好合理的数值只能靠双人录入或回查原文。", ""]
    lv = {"must": "必须处理", "should": "建议处理", "info": "提示"}
    for i in rep.issues:
        lines.append(f"- **[{lv[i.level]}] {i.code} · {i.check}**：{i.text}")
    return "\n".join(lines)


def run(cfg: RunConfig, progress=None, should_stop=None, evaluator=None) -> dict:
    return Run(cfg, progress, should_stop, evaluator).execute()
