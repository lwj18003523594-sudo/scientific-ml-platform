# -*- coding: utf-8 -*-
"""V3 命令行（规范第 14 节阶段 1–3）。

  python -m scripts.mlp run --data <csv|xlsx> [--target 列 ...] [--domain generic|dapjet|aps|cascade|literature]
                            [--mode L2|L1|L3] [--seed N] [--no-stability] [--no-tune] [--nested]
  python -m scripts.mlp show <run_id>
  python -m scripts.mlp replay <run_id>
  python -m scripts.mlp restore --to <空目录> [--from <备份目录或 bundle>]
  python -m scripts.mlp migrate-v21 [--trust-v21-models]
  python -m scripts.mlp models list | sync
  python -m scripts.mlp new-plugin --type model --id <名称>
  python -m scripts.mlp worker [--once]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _print(s=""):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    print(s)


def cmd_run(a):
    from src.core.pipeline import RunConfig, run
    cfg = RunConfig(data=a.data, sheet=a.sheet, targets=a.target or None, domain=a.domain, mode=a.mode,
                    master_seed=a.seed, stability=not a.no_stability, tune=not a.no_tune,
                    nested=True if a.nested else None, workspace=a.workspace, run_id=a.resume,
                    project=a.project, is_demo=True if a.demo else None)
    res = run(cfg, progress=lambda f, m: _print(f"  · {m}"))
    _print(f"运行完成：{res['run_id']}（{res['run_dir']}）")
    for t, r in res["results"].items():
        g = r.get("grade", {})
        _print(f"- {t}: 可信度 {g.get('label')}（{g.get('text')}）；"
               + ("已拦截" if r.get("blocked") else f"冠军 {r['decision']['final']}"))
    return 0


def cmd_show(a):
    from src.core.pipeline import Workspace
    ws = Workspace(a.workspace)
    led = ws.ledger()
    run = led.run(a.run_id)
    if not run:
        _print(f"账本中没有运行 {a.run_id}")
        return 1
    _print(json.dumps({k: run[k] for k in ("id", "dataset_id", "mode", "policy_version", "master_seed",
                                           "code_commit", "created_at")}, ensure_ascii=False, indent=1))
    for g in led.q("SELECT target, gate, level, verdict FROM gates WHERE run_id=? ORDER BY id", (a.run_id,)):
        _print(f"  [{g['target']}] {g['gate']} {g['level']}: {g['verdict']}")
    card = ws.runs / a.run_id / "model_card.md"
    if card.exists():
        _print("")
        _print(card.read_text(encoding="utf-8")[:4000])
    return 0


def cmd_replay(a):
    from src.core.replay import replay
    rep = replay(a.run_id, workspace=a.workspace)
    _print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return 0 if rep.get("identical") else 2


def cmd_restore(a):
    from src.core.restore import restore
    rep = restore(Path(a.to), source=Path(a.source) if a.source else None, workspace=a.workspace)
    _print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return 0 if rep.get("ok") else 1


def cmd_migrate(a):
    from src.core.migrate import migrate_v21
    rep = migrate_v21(trust_v21_models=a.trust_v21_models, workspace=a.workspace)
    _print(rep["report_path"])
    return 0


def cmd_models(a):
    from src.model_zoo.admin import catalog, sync
    if a.action == "sync":
        _print(json.dumps(sync(), ensure_ascii=False, indent=1, default=str))
    else:
        for row in catalog():
            _print(f"{row['key']:10s} {row['status']:12s} 档{row['tier']}  {row['label']}")
    return 0


def cmd_new_plugin(a):
    from src.model_zoo.admin import scaffold
    _print(str(scaffold(a.type, a.id)))
    return 0


def cmd_worker(a):
    from src.worker.worker import main as wmain
    return wmain(once=a.once, workspace=a.workspace)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlp")
    ap.add_argument("--workspace", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--sheet")
    r.add_argument("--target", action="append")
    r.add_argument("--domain", default="generic")
    r.add_argument("--mode", default="L2", choices=["L1", "L2", "L3"])
    r.add_argument("--seed", type=int)
    r.add_argument("--project")
    r.add_argument("--resume")
    r.add_argument("--demo", action="store_true")
    r.add_argument("--nested", action="store_true")
    r.add_argument("--no-stability", action="store_true")
    r.add_argument("--no-tune", action="store_true")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("show")
    s.add_argument("run_id")
    s.set_defaults(fn=cmd_show)
    rp = sub.add_parser("replay")
    rp.add_argument("run_id")
    rp.set_defaults(fn=cmd_replay)
    rs = sub.add_parser("restore")
    rs.add_argument("--to", required=True)
    rs.add_argument("--from", dest="source")
    rs.set_defaults(fn=cmd_restore)
    mg = sub.add_parser("migrate-v21")
    mg.add_argument("--trust-v21-models", action="store_true")
    mg.set_defaults(fn=cmd_migrate)
    md = sub.add_parser("models")
    md.add_argument("action", choices=["list", "sync"])
    md.set_defaults(fn=cmd_models)
    npg = sub.add_parser("new-plugin")
    npg.add_argument("--type", default="model")
    npg.add_argument("--id", required=True)
    npg.set_defaults(fn=cmd_new_plugin)
    w = sub.add_parser("worker")
    w.add_argument("--once", action="store_true")
    w.set_defaults(fn=cmd_worker)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

