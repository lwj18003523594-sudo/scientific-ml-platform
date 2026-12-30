-- 资产账本初始结构（规范第 8.3 节）。编号迁移只进不退。
CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY, file_sha256 TEXT, content_sha256 TEXT NOT NULL, parent_id TEXT,
  is_demo INTEGER NOT NULL DEFAULT 0, n_rows INTEGER, n_cols INTEGER, note TEXT, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('formal','demo')),
  domain_id TEXT, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, project_id TEXT, dataset_id TEXT, mode TEXT, policy_version TEXT,
  domain_config_sha256 TEXT, code_commit TEXT, env_lock_sha256 TEXT, master_seed INTEGER,
  parent_run_id TEXT, protocol TEXT, created_at TEXT NOT NULL, manifest TEXT);

CREATE TABLE IF NOT EXISTS stages (
  run_id TEXT NOT NULL, stage TEXT NOT NULL, status TEXT, started_at TEXT, finished_at TEXT,
  artifact_path TEXT, artifact_sha256 TEXT, PRIMARY KEY (run_id, stage));

CREATE TABLE IF NOT EXISTS model_evals (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, target TEXT, plugin_id TEXT,
  plugin_code_sha256 TEXT, params TEXT, status TEXT, metrics TEXT, excluded_reason TEXT, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS gates (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, target TEXT, gate TEXT, level TEXT,
  measured TEXT, threshold TEXT, verdict TEXT, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS overrides (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, target TEXT, gate TEXT NOT NULL,
  reason TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS packages (
  id TEXT PRIMARY KEY, run_id TEXT, target TEXT, plugin_id TEXT, sha256 TEXT, hmac TEXT, path TEXT,
  state TEXT NOT NULL DEFAULT 'candidate' CHECK (state IN ('candidate','active','retired')), created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS figures (
  id TEXT PRIMARY KEY, run_id TEXT, kind TEXT, preset TEXT, png_sha256 TEXT, svg_sha256 TEXT,
  csv_sha256 TEXT, package_ids TEXT, dataset_id TEXT, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT NOT NULL, type TEXT NOT NULL, payload TEXT);

CREATE TABLE IF NOT EXISTS errata (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ref_table TEXT NOT NULL, ref_id TEXT NOT NULL, note TEXT NOT NULL, ts TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, run_id TEXT, kind TEXT, spec TEXT, status TEXT NOT NULL
  CHECK (status IN ('queued','running','paused','interrupted','done','failed','cancelled')),
  heartbeat TEXT, control_flags TEXT, progress REAL DEFAULT 0, message TEXT, created_at TEXT NOT NULL,
  updated_at TEXT);

CREATE TABLE IF NOT EXISTS experience (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, profile TEXT, policy_version TEXT, tie_set TEXT,
  champion TEXT, created_at TEXT NOT NULL);

-- 只追加的表：触发器拒绝 UPDATE 与 DELETE（底线 3）
CREATE TRIGGER IF NOT EXISTS datasets_no_update BEFORE UPDATE ON datasets BEGIN SELECT RAISE(ABORT, 'append-only table datasets'); END;
CREATE TRIGGER IF NOT EXISTS datasets_no_delete BEFORE DELETE ON datasets BEGIN SELECT RAISE(ABORT, 'append-only table datasets'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_update BEFORE UPDATE ON runs BEGIN SELECT RAISE(ABORT, 'append-only table runs'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON runs BEGIN SELECT RAISE(ABORT, 'append-only table runs'); END;
CREATE TRIGGER IF NOT EXISTS model_evals_no_update BEFORE UPDATE ON model_evals BEGIN SELECT RAISE(ABORT, 'append-only table model_evals'); END;
CREATE TRIGGER IF NOT EXISTS model_evals_no_delete BEFORE DELETE ON model_evals BEGIN SELECT RAISE(ABORT, 'append-only table model_evals'); END;
CREATE TRIGGER IF NOT EXISTS gates_no_update BEFORE UPDATE ON gates BEGIN SELECT RAISE(ABORT, 'append-only table gates'); END;
CREATE TRIGGER IF NOT EXISTS gates_no_delete BEFORE DELETE ON gates BEGIN SELECT RAISE(ABORT, 'append-only table gates'); END;
CREATE TRIGGER IF NOT EXISTS overrides_no_update BEFORE UPDATE ON overrides BEGIN SELECT RAISE(ABORT, 'append-only table overrides'); END;
CREATE TRIGGER IF NOT EXISTS overrides_no_delete BEFORE DELETE ON overrides BEGIN SELECT RAISE(ABORT, 'append-only table overrides'); END;
CREATE TRIGGER IF NOT EXISTS figures_no_update BEFORE UPDATE ON figures BEGIN SELECT RAISE(ABORT, 'append-only table figures'); END;
CREATE TRIGGER IF NOT EXISTS figures_no_delete BEFORE DELETE ON figures BEGIN SELECT RAISE(ABORT, 'append-only table figures'); END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'append-only table events'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'append-only table events'); END;
CREATE TRIGGER IF NOT EXISTS errata_no_update BEFORE UPDATE ON errata BEGIN SELECT RAISE(ABORT, 'append-only table errata'); END;
CREATE TRIGGER IF NOT EXISTS errata_no_delete BEFORE DELETE ON errata BEGIN SELECT RAISE(ABORT, 'append-only table errata'); END;
CREATE TRIGGER IF NOT EXISTS experience_no_update BEFORE UPDATE ON experience BEGIN SELECT RAISE(ABORT, 'append-only table experience'); END;
CREATE TRIGGER IF NOT EXISTS experience_no_delete BEFORE DELETE ON experience BEGIN SELECT RAISE(ABORT, 'append-only table experience'); END;
-- packages：只允许修改 state
CREATE TRIGGER IF NOT EXISTS packages_state_only BEFORE UPDATE ON packages
  WHEN NEW.id IS NOT OLD.id OR NEW.run_id IS NOT OLD.run_id OR NEW.sha256 IS NOT OLD.sha256 OR NEW.hmac IS NOT OLD.hmac
       OR NEW.path IS NOT OLD.path OR NEW.target IS NOT OLD.target OR NEW.plugin_id IS NOT OLD.plugin_id
  BEGIN SELECT RAISE(ABORT, 'packages: only state may change'); END;
CREATE TRIGGER IF NOT EXISTS packages_no_delete BEFORE DELETE ON packages BEGIN SELECT RAISE(ABORT, 'append-only table packages'); END;
