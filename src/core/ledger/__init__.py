# -*- coding: utf-8 -*-
"""资产账本 ``ledger/ledger.sqlite``（规范第 8.3 节）。WAL 模式；只追加表由触发器保护。"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

MIGRATIONS = Path(__file__).parent / "migrations"
APPEND_ONLY = ("datasets", "runs", "model_evals", "gates", "overrides", "figures", "events", "errata",
               "experience")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _j(v):
    return json.dumps(v, ensure_ascii=False, default=str) if not isinstance(v, str) else v


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._closed = False
        existed = self.path.exists()
        self.conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False,
                                    isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.migrate(backup=existed)

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @contextmanager
    def transaction(self):
        with self._lock:
            outer = (self._tx_depth == 0)
            if outer and not self.conn.in_transaction:
                self.conn.execute("BEGIN IMMEDIATE")
            self._tx_depth += 1
            try:
                yield self
            except BaseException:
                self._tx_depth -= 1
                if outer and self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
                raise
            else:
                self._tx_depth -= 1
                if outer and self.conn.in_transaction:
                    self.conn.execute("COMMIT")

    # ------------------------------------------------------------ 迁移
    def applied(self) -> set:
        try:
            return {r[0] for r in self.conn.execute("SELECT version FROM schema_migrations")}
        except sqlite3.OperationalError:
            return set()

    def migrate(self, backup=True):
        done = self.applied()
        todo = sorted(p for p in MIGRATIONS.glob("*.sql") if p.stem not in done)
        if todo and backup and done:
            bak = self.path.with_suffix(f".bak_{datetime.now():%Y%m%d_%H%M%S}")
            with self._lock, contextlib.closing(sqlite3.connect(str(bak))) as b:
                self.conn.backup(b)
        for p in todo:
            sql_text = p.read_text(encoding="utf-8")
            with self._lock:
                try:
                    self.conn.executescript(sql_text)
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
                self.conn.execute("INSERT OR IGNORE INTO schema_migrations VALUES (?, ?)", (p.stem, now()))

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self.conn.close()

    # ------------------------------------------------------------ 通用
    def _ins(self, table: str, row: dict, replace=False, ignore=False):
        cols = list(row)
        mode = "OR REPLACE " if replace else ("OR IGNORE " if ignore else "")
        sql = f"INSERT {mode}INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        with self._lock:
            cur = self.conn.execute(sql, [_j(v) if isinstance(v, (dict, list, tuple)) else v for v in row.values()])
        return cur.lastrowid

    def q(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ------------------------------------------------------------ 记录
    def add_dataset(self, rec) -> None:
        self._ins("datasets", {"id": rec.id, "file_sha256": rec.file_sha256, "content_sha256": rec.content_sha256,
                               "parent_id": rec.parent_id, "is_demo": int(rec.is_demo), "n_rows": rec.n_rows,
                               "n_cols": rec.n_cols, "note": rec.note, "created_at": now()}, ignore=True)

    def add_project(self, pid, name, kind, domain_id) -> None:
        if kind not in ("formal", "demo"):
            raise ValueError("project kind 必须是 formal 或 demo")
        self._ins("projects", {"id": pid, "name": name, "kind": kind, "domain_id": domain_id, "created_at": now()},
                  ignore=True)

    def project(self, pid):
        r = self.q("SELECT * FROM projects WHERE id=?", (pid,))
        return r[0] if r else None

    def add_run(self, **kw) -> None:
        kw.setdefault("created_at", now())
        self._ins("runs", kw)

    def run(self, run_id):
        r = self.q("SELECT * FROM runs WHERE id=?", (run_id,))
        return r[0] if r else None

    def set_stage(self, run_id, stage, status, artifact_path=None, artifact_sha256=None, started=None):
        with self.transaction():
            cur = self.q("SELECT * FROM stages WHERE run_id=? AND stage=?", (run_id, stage))
            row = {"run_id": run_id, "stage": stage, "status": status,
                   "started_at": started or (cur[0]["started_at"] if cur else now()),
                   "finished_at": now() if status in ("done", "failed") else None,
                   "artifact_path": artifact_path, "artifact_sha256": artifact_sha256}
            self._ins("stages", row, replace=True)

    def stages(self, run_id):
        return self.q("SELECT * FROM stages WHERE run_id=? ORDER BY stage", (run_id,))

    def add_model_eval(self, run_id, target, plugin_id, code_sha, params, status, metrics, reason=""):
        self._ins("model_evals", {"run_id": run_id, "target": target, "plugin_id": plugin_id,
                                  "plugin_code_sha256": code_sha, "params": params, "status": status,
                                  "metrics": metrics, "excluded_reason": reason, "created_at": now()})

    def add_gate(self, run_id, target, g):
        self._ins("gates", {"run_id": run_id, "target": target, "gate": g.gate, "level": g.level,
                            "measured": g.measured, "threshold": g.threshold, "verdict": g.text,
                            "created_at": now()})

    def add_override(self, run_id, target, gate, reason):
        self._ins("overrides", {"run_id": run_id, "target": target, "gate": gate, "reason": reason,
                                "created_at": now()})

    def overrides(self, run_id):
        return self.q("SELECT * FROM overrides WHERE run_id=? ORDER BY id", (run_id,))

    def add_package(self, pid, run_id, target, plugin_id, sha, hmac_, path, state="candidate"):
        self._ins("packages", {"id": pid, "run_id": run_id, "target": target, "plugin_id": plugin_id,
                               "sha256": sha, "hmac": hmac_, "path": str(path), "state": state,
                               "created_at": now()})

    def set_package_state(self, pid, state):
        with self._lock:
            self.conn.execute("UPDATE packages SET state=? WHERE id=?", (state, pid))

    def add_figure(self, **kw) -> str:
        """登记一张图。figures 为只追加表：同一运行重复导出结果包时，
        内容（预设与 PNG / SVG / CSV 哈希）完全相同的记录不重复登记；内容不同则以「#序号」登记为新记录，旧记录保留。
        返回实际使用的 id。"""
        with self.transaction():
            kw.setdefault("created_at", now())
            base = kw["id"]
            same = ("preset", "png_sha256", "svg_sha256", "csv_sha256")
            prev = [r for r in self.q("SELECT * FROM figures WHERE id=? OR id LIKE ? ORDER BY created_at", (base, base + "#%"))
                    if r["id"] == base or r["id"].startswith(base + "#")]          # LIKE 中的 _ 是通配符，再精确过滤
            for r in prev:
                if all(r.get(k) == kw.get(k) for k in same):
                    return r["id"]
            if prev:
                kw["id"] = f"{base}#{len(prev) + 1}"
            self._ins("figures", kw)
            return kw["id"]

    def event(self, run_id, type_, payload=None):
        self._ins("events", {"run_id": run_id, "ts": now(), "type": type_, "payload": payload or {}})

    def events(self, run_id, type_=None):
        if type_:
            return self.q("SELECT * FROM events WHERE run_id=? AND type=? ORDER BY id", (run_id, type_))
        return self.q("SELECT * FROM events WHERE run_id=? ORDER BY id", (run_id,))

    def erratum(self, ref_table, ref_id, note):
        self._ins("errata", {"ref_table": ref_table, "ref_id": str(ref_id), "note": note, "ts": now()})

    def add_experience(self, run_id, profile, policy_version, tie_set, champion):
        self._ins("experience", {"run_id": run_id, "profile": profile, "policy_version": policy_version,
                                 "tie_set": tie_set, "champion": champion, "created_at": now()})

    # ------------------------------------------------------------ 任务表
    def add_job(self, job_id, kind, spec, run_id=None):
        self._ins("jobs", {"id": job_id, "run_id": run_id, "kind": kind, "spec": spec, "status": "queued",
                           "heartbeat": None, "control_flags": {}, "progress": 0.0, "message": "",
                           "created_at": now(), "updated_at": now()})

    def update_job(self, job_id, **kw):
        kw["updated_at"] = now()
        sets = ",".join(f"{k}=?" for k in kw)
        with self._lock:
            self.conn.execute(f"UPDATE jobs SET {sets} WHERE id=?",
                              [_j(v) if isinstance(v, (dict, list, tuple)) else v for v in kw.values()] + [job_id])

    def job(self, job_id):
        r = self.q("SELECT * FROM jobs WHERE id=?", (job_id,))
        return r[0] if r else None

    def jobs(self, status=None):
        if status:
            return self.q("SELECT * FROM jobs WHERE status=? ORDER BY created_at", (status,))
        return self.q("SELECT * FROM jobs ORDER BY created_at DESC")

    def claim_job(self, job_id, from_status, **kw) -> bool:
        """原子领取任务：仅当任务仍处于 from_status 且未标记取消时改为 running，返回是否领取成功（V3.1 / V4.1）。"""
        with self.transaction():
            rows = self.q("SELECT status, control_flags FROM jobs WHERE id=?", (job_id,))
            if not rows or rows[0]["status"] != from_status:
                return False
            try:
                flags = json.loads(rows[0].get("control_flags") or "{}")
            except (TypeError, ValueError):
                flags = {}
            if flags.get("cancel"):
                self.conn.execute(
                    "UPDATE jobs SET status='cancelled', message='领取前已取消', updated_at=? WHERE id=? AND status=?",
                    (now(), job_id, from_status),
                )
                return False
            kw.update(status="running", updated_at=now())
            sets = ",".join(f"{k}=?" for k in kw)
            cur = self.conn.execute(
                f"UPDATE jobs SET {sets} WHERE id=? AND status=?",
                [_j(v) if isinstance(v, (dict, list, tuple)) else v for v in kw.values()] + [job_id, from_status],
            )
            return cur.rowcount == 1

    def heartbeat_job(self, job_id: str) -> bool:
        """仅当任务仍处于 running 状态时刷新心跳，不覆盖终态或 paused。"""
        ts = now()
        with self._lock:
            cur = self.conn.execute(
                "UPDATE jobs SET heartbeat=?, updated_at=? WHERE id=? AND status='running'",
                (ts, ts, job_id),
            )
        return cur.rowcount == 1

    def cancel_job(self, job_id: str) -> str:
        """原子取消任务：queued/paused/interrupted 直接转 cancelled；running 写入 cancel 控制位供 Worker 安全收尾；终态保持不变。"""
        with self.transaction():
            j = self.job(job_id)
            if not j:
                return "missing"
            st = j["status"]
            if st in ("done", "failed", "cancelled"):
                return st
            try:
                flags = json.loads(j.get("control_flags") or "{}")
            except (TypeError, ValueError):
                flags = {}
            flags["cancel"] = True
            flags.pop("pause", None)
            ts = now()
            if st in ("queued", "paused", "interrupted"):
                self.conn.execute(
                    "UPDATE jobs SET status='cancelled', control_flags=?, message='已由用户取消', updated_at=? WHERE id=?",
                    (_j(flags), ts, job_id),
                )
                return "cancelled"
            self.conn.execute(
                "UPDATE jobs SET control_flags=?, updated_at=? WHERE id=? AND status='running'",
                (_j(flags), ts, job_id),
            )
            return "cancelling"

    def pause_job(self, job_id: str) -> bool:
        """原子请求暂停：仅对 running 任务写入 pause 控制位，绝不直接篡改终态。"""
        with self.transaction():
            j = self.job(job_id)
            if not j or j["status"] != "running":
                return False
            try:
                flags = json.loads(j.get("control_flags") or "{}")
            except (TypeError, ValueError):
                flags = {}
            flags["pause"] = True
            self.conn.execute(
                "UPDATE jobs SET control_flags=?, updated_at=? WHERE id=? AND status='running'",
                (_j(flags), now(), job_id),
            )
            return True

    def resume_job(self, job_id: str) -> bool:
        """原子恢复任务：paused 转回 queued 并清除 pause 标志；running 尚未停下时直接清除 pause 标志；终态拒绝篡改。"""
        with self.transaction():
            j = self.job(job_id)
            if not j or j["status"] not in ("paused", "running"):
                return False
            try:
                flags = json.loads(j.get("control_flags") or "{}")
            except (TypeError, ValueError):
                flags = {}
            flags.pop("pause", None)
            if j["status"] == "paused":
                cur = self.conn.execute(
                    "UPDATE jobs SET status='queued', control_flags=?, message='已恢复排队', updated_at=? WHERE id=? AND status='paused'",
                    (_j(flags), now(), job_id),
                )
                return cur.rowcount == 1
            cur = self.conn.execute(
                "UPDATE jobs SET control_flags=?, updated_at=? WHERE id=? AND status='running'",
                (_j(flags), now(), job_id),
            )
            return cur.rowcount == 1

    def integrity_ok(self) -> bool:
        return self.q("PRAGMA integrity_check")[0]["integrity_check"] == "ok"

    def dataset_lineage_ids(self, dataset_id: str | None) -> list[str]:
        """沿 datasets.parent_id 向上回溯整条数据集血缘版本链（防环保护）。"""
        if not dataset_id:
            return []
        chain: list[str] = []
        seen: set[str] = set()
        cur: str | None = str(dataset_id)
        while cur and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            rows = self.q("SELECT parent_id FROM datasets WHERE id=?", (cur,))
            cur = rows[0]["parent_id"] if rows and rows[0].get("parent_id") else None
        return chain
