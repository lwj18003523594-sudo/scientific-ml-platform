# -*- coding: utf-8 -*-
"""B 组：后台任务、模型包、三通道、级联、回放与恢复（规范第 15 节 B1–B12）。"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.ledger import Ledger
from src.core.packages import PackageError, load_package, verify, write_package
from src.core.pipeline import RunConfig, Workspace, run
from tests import synth

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def base_run(tmp_path, tiny_policy):
    df = synth.linear(n=40, groups=40)
    ws = str(tmp_path / "ws")
    res = run(RunConfig(data=df, targets=["y"], workspace=ws, master_seed=1, policy_overrides=tiny_policy,
                        tune=False))
    return res, ws, df


# ---------------------------------------------------------------- B4 模型包
def test_b4_package_tamper_unsigned_version_and_ok(base_run, tmp_path):
    res, ws, df = base_run
    pkg = Path(res["results"]["y"]["package"]["path"])
    from src.core.predict import LoadedModel
    lm = LoadedModel(pkg, ws)
    first = df.head(5)
    table = lm.predict(first)["table"]
    denied = str(lm.manifest.get("grade") or "").startswith("D")
    if denied:
        assert not table["shown"].any()
        assert table.filter(items=["prediction", "lower", "upper"]).isna().all().all()
    else:
        assert table["shown"].all() and np.isfinite(table["prediction"]).all()
    # Check both exact numerical round-trip of the fitted estimator and the public mask.
    p1 = lm.objs["final"].predict(lm._X(first))
    assert len(p1) == 5 and np.isfinite(p1).all()
    code = (f"import sys, json; sys.path.insert(0, r'{ROOT}'); "
            f"from src.core.predict import LoadedModel; from tests import synth; "
            f"lm = LoadedModel(r'{pkg}', r'{ws}'); "
            f"batch = synth.linear(n=40, groups=40).head(5); "
            f"table = lm.predict(batch)['table']; "
            f"print(json.dumps([lm.objs['final'].predict(lm._X(batch)).tolist(), "
            f"table['shown'].tolist(),table['prediction'].isna().tolist(), "
            f"table.loc[table['shown'], 'prediction'].tolist()], allow_nan=False))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    values, visible, hidden, public = json.loads(out.stdout.strip().splitlines()[-1])
    assert np.allclose(values, p1, rtol=0, atol=0)
    assert visible == table["shown"].tolist() and hidden == table["prediction"].isna().tolist()
    assert public == table.loc[table["shown"], "prediction"].tolist()
    # 篡改一个字节
    bad = tmp_path / "bad.mlpkg"
    data = bytearray(pkg.read_bytes())
    with zipfile.ZipFile(pkg) as z:
        info = z.getinfo("metrics.json")
    data[info.header_offset + 40] ^= 0x01
    bad.write_bytes(bytes(data))
    with pytest.raises(PackageError):
        load_package(bad, ws)
    # 无签名
    nosig = tmp_path / "nosig.mlpkg"
    with zipfile.ZipFile(pkg) as zi, zipfile.ZipFile(nosig, "w") as zo:
        for n in zi.namelist():
            if n != "SIGNATURE":
                zo.writestr(n, zi.read(n))
    with pytest.raises(PackageError, match="没有签名"):
        load_package(nosig, ws)
    # 库版本不符
    import yaml
    from src.core.packages import _canonical, sign, load_or_create_key
    with zipfile.ZipFile(pkg) as zi:
        files = {n: zi.read(n) for n in zi.namelist() if n != "SIGNATURE"}
    man = yaml.safe_load(files["manifest.yaml"])
    man["lib_versions"]["sklearn"] = "0.9.0"
    files["manifest.yaml"] = yaml.safe_dump(man, allow_unicode=True).encode()
    ver = tmp_path / "ver.mlpkg"
    with zipfile.ZipFile(ver, "w") as zo:
        for n, b in files.items():
            zo.writestr(n, b)
        zo.writestr("SIGNATURE", sign(files, load_or_create_key(ws)))
    with pytest.raises(PackageError, match="版本"):
        load_package(ver, ws)


def test_b4_restricted_unpickler_rejects_foreign_objects(tmp_path):
    import os as _os
    p = write_package(tmp_path / "x.mlpkg", objects={"final": _os.system}, manifest={"target": "y"},
                      workspace=str(tmp_path))
    with pytest.raises(PackageError):
        load_package(p.path, str(tmp_path))


def test_stores_training_data_flag(base_run):
    res, ws, df = base_run
    led = Ledger(f"{ws}/ledger/ledger.sqlite")
    assert led.q("SELECT * FROM packages")
    man = verify(res["results"]["y"]["package"]["path"], ws)
    assert "stores_training_data" in man


# ---------------------------------------------------------------- B1 / B3 后台续跑
def _worker(ws, stale=1, once=True):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MLP_STALE_S=str(stale))
    args = [sys.executable, "-m", "src.worker.worker", "--workspace", ws, "--stale", str(stale)]
    if once:
        args.append("--once")
    return subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_b1_b3_kill_worker_midway_and_resume_bitwise_identical(tmp_path, tiny_policy):
    from src.worker.worker import submit
    df = synth.linear(n=60, groups=60)
    data = tmp_path / "d.csv"
    df.to_csv(data, index=False)
    spec = dict(data=str(data), targets=["y"], master_seed=7, policy_overrides=tiny_policy, tune=False)
    # 不中断的参照运行
    ref = run(RunConfig(workspace=str(tmp_path / "ref"), **spec))
    ws = str(tmp_path / "ws")
    led = Workspace(ws).ledger()
    job = submit(led, spec)
    p = _worker(ws)
    rid = led.job(job)["run_id"]
    deadline = time.time() + 300
    while time.time() < deadline:
        if len(led.events(rid, "s5_model_done")) >= 2:
            break
        time.sleep(0.5)
    p.kill()                                    # 中途杀死工作进程（界面不存在也照常进行 → B3）
    p.wait()
    assert led.job(job)["status"] == "running"
    time.sleep(2)
    p2 = _worker(ws)
    p2.wait(timeout=600)
    j = led.job(job)
    assert j["status"] == "done", j
    a = pd.read_csv(Path(ref["run_dir"]) / "oof_y.csv")
    b = pd.read_csv(Path(ws) / "runs" / rid / "oof_y.csv")
    assert (a["oof"].to_numpy() == b["oof"].to_numpy()).all()


# ---------------------------------------------------------------- B2 卡死的模型
HANG_PLUGIN = '''
import time
from sklearn.base import BaseEstimator, RegressorMixin
from src.model_zoo import ModelSpec, register
class Hang(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        time.sleep(3600)
        return self
    def predict(self, X):
        return X[:, 0]
def make_reg(seed=42, *, params=None):
    return Hang()
register(ModelSpec("hang", "故意卡死的模型", "测试", make_reg, None, complexity_tier=1, since="test"))
'''


def test_b2_stuck_model_terminated_others_continue(tmp_path, tiny_policy):
    from src.worker.worker import submit
    plug = tmp_path / "plugins" / "models" / "hang"
    plug.mkdir(parents=True)
    (plug / "plugin.py").write_text(HANG_PLUGIN, encoding="utf-8")
    df = synth.linear(n=30, groups=30)
    data = tmp_path / "d.csv"
    df.to_csv(data, index=False)
    pol = dict(tiny_policy)
    pol["selection.model_timeout_s"] = 8
    ws = str(tmp_path / "ws")
    led = Workspace(ws).ledger()
    job = submit(led, dict(data=str(data), targets=["y"], master_seed=1, policy_overrides=pol, tune=False,
                           mode="L3", manual_models=["hang"]))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MLP_PLUGIN_DIR=str(tmp_path / "plugins" / "models"),
               MLP_LOAD_ALL_PLUGINS="1")
    p = subprocess.Popen([sys.executable, "-m", "src.worker.worker", "--workspace", ws, "--once"], cwd=ROOT,
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.wait(timeout=600)
    j = led.job(job)
    assert j["status"] == "done", j
    res = json.loads((Path(ws) / "runs" / j["run_id"] / "results.json").read_text(encoding="utf-8"))
    lb = {r["cid"]: r for r in res["y"]["leaderboard"]}
    assert lb["hang"]["status"] == "timeout"
    assert lb["ridge"]["status"] == "ok"


# ---------------------------------------------------------------- B5 收件箱
def test_b5_inbox_unfitted_and_fitted(tmp_path, tiny_policy):
    from sklearn.linear_model import Ridge
    from src.core.channels import EXTERNAL_LABEL, export_package, scan_inbox
    ws = str(tmp_path / "ws")
    Workspace(ws)
    df = synth.linear(n=40, groups=40)
    inbox = Path(ws) / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    export_package(inbox / "a.mlpkg", estimator=Ridge(alpha=2.0), fitted=False, features=["x0", "x1", "x2", "x3"],
                   target="y", workspace=ws, plugin_id="ext_ridge2")
    fitted = Ridge().fit(df[["x0", "x1", "x2", "x3"]], df["y"])
    export_package(inbox / "b.mlpkg", estimator=fitted, fitted=True, features=["x0", "x1", "x2", "x3"],
                   target="y", workspace=ws)
    out = {r["file"]: r for r in scan_inbox(ws, data=df, target="y",
                                            run_kw={"policy_overrides": tiny_policy, "tune": False, "mode": "L3"})}
    assert out["a.mlpkg"]["status"] == "evaluated"
    assert out["b.mlpkg"]["status"] == "prediction_only" and out["b.mlpkg"]["label"] == EXTERNAL_LABEL


# ---------------------------------------------------------------- B6 插件目录
def test_b6_new_plugin_candidate_and_broken_plugin(tmp_path, monkeypatch):
    from src.model_zoo import admin
    base = tmp_path / "plugins" / "models"
    good = base / "myridge"
    good.mkdir(parents=True)
    (good / "plugin.py").write_text(admin.SCAFFOLD.format(id="myridge"), encoding="utf-8")
    bad = base / "broken"
    bad.mkdir()
    (bad / "plugin.py").write_text("def x(:\n", encoding="utf-8")
    monkeypatch.setattr(admin, "PLUGIN_DIR", base)
    monkeypatch.setattr(admin, "STATE", tmp_path / "plugins" / "models_state.json")
    rep = admin.sync()
    assert [c["id"] for c in rep["candidates"]] == ["myridge"]
    assert rep["candidates"][0]["selftest"]["ok"], rep["candidates"][0]
    assert rep["failed"][0]["id"] == "broken" and "加载失败" in rep["failed"][0]["error"]
    # 平台照常启动：加载全部插件（含语法错误的）时只记录「加载失败」
    env = dict(os.environ, MLP_PLUGIN_DIR=str(base), MLP_LOAD_ALL_PLUGINS="1")
    code = "from src import model_zoo as z; z.all_specs(); print(sorted(z.plugin_errors()))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0 and "broken" in out.stdout


# ---------------------------------------------------------------- B7 只改领域配置加派生特征
def test_b7_derived_feature_from_config_only(tmp_path, tiny_policy, monkeypatch):
    """规范 B7：只改 dapjet.yaml 增加一个派生特征 → 新特征出现在运行中；core/ 无改动。"""
    import hashlib
    import src.core.domain_config as dc

    def core_digest():
        h = hashlib.sha256()
        for p in sorted((ROOT / "src" / "core").rglob("*.py")):
            h.update(p.relative_to(ROOT).as_posix().encode() + p.read_bytes())
        return h.hexdigest()

    before = core_digest()
    dom_dir = tmp_path / "domains"
    shutil.copytree(ROOT / "config" / "domains", dom_dir)
    p = dom_dir / "dapjet.yaml"
    txt = p.read_text(encoding="utf-8")
    assert "derived_additions:" in txt
    txt = txt.replace("derived_additions:", "derived_additions:\n  - name: h2_ar_ratio_b7\n"
                      "    expr: \"H2_flow_slpm / Ar_flow_slpm\"\n    dims: dimensionless\n"
                      "    default_enabled: true", 1)
    p.write_text(txt, encoding="utf-8")
    monkeypatch.setattr(dc, "DOMAINS", dom_dir)
    acc = next((ROOT / "data" / "acceptance").glob("A_双阳极*.xlsx"))
    res = run(RunConfig(data=str(acc), domain="dapjet", targets=["particle_temperature_C"],
                        workspace=str(tmp_path / "ws"), master_seed=1, stability=False,
                        policy_overrides=tiny_policy, tune=False))
    feats = [r["feature"] for r in res["results"]["particle_temperature_C"]["importance"]]
    assert "h2_ar_ratio_b7" in feats, feats
    assert core_digest() == before


# ---------------------------------------------------------------- B9 级联无泄漏
def test_b9_noise_stage1_no_cascade_leak():
    from src.config import load_schema
    from src.core import dag
    schema = load_schema()
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({c: rng.uniform(s["min"], s["max"], n) for sec in ("structure_inputs", "process_inputs")
                       for c, s in schema[sec].items()})
    df["batch_id"] = [f"B{i // 4:02d}" for i in range(n)]
    for c in schema["process_states"]:
        df[c] = rng.normal(0, 1, n)                       # 一级目标为纯噪声
    for c in schema["defect_network"]:
        df[c] = df["particle_temperature_C"] * 2 + rng.normal(0, 0.1, n)   # 二级 = 一级实测 × 2
    cv = dag.cross_validate_chain(df, {k: v for k, v in schema.items() if k != "performance_outputs"} |
                                  {"performance_outputs": {}}, seed=0)
    r2 = cv["metrics"]["stage2"]["porosity_pct"]["R2"]
    assert r2 < 0.2, r2                                   # 若用了一级实测值，R² 会接近 1


# ---------------------------------------------------------------- B10 回填盲测
def test_b10_backfill_blind_and_challenger(base_run, tiny_policy):
    from src.core.channels import backfill
    res, ws, df = base_run
    new = synth.linear(n=12, groups=3, seed=99)
    new["batch_id"] = ["N" + str(i % 3) for i in range(12)]
    comp = backfill(res["manifest"]["dataset_id"], new, res["results"]["y"]["package"]["path"], "y", ws,
                    run_kw={"policy_overrides": tiny_policy, "tune": False, "master_seed": 1})
    assert comp["blind_test"]["n"] == 12 and "coverage" in comp["blind_test"]
    assert comp["new_dataset"] != res["manifest"]["dataset_id"]
    assert "recommend_replace" in comp["retention"]


# ---------------------------------------------------------------- B11 回放
def test_b11_replay_identical_then_env_changed(base_run, monkeypatch):
    from src.core import replay as R
    res, ws, df = base_run
    rep = R.replay(res["run_id"], workspace=ws)
    assert rep["identical"] and not rep["env_changed"]
    monkeypatch.setattr(R, "env_lock_sha", lambda: "changed")
    rep2 = R.replay(res["run_id"], workspace=ws)
    assert rep2["env_changed"] and "环境已变" in rep2["label"]


# ---------------------------------------------------------------- B12 备份恢复
def test_b12_backup_restore_signatures_valid(base_run, tmp_path):
    from src.core.restore import backup, restore
    res, ws, df = base_run
    bk = tmp_path / "bk"
    backup(bk, ws)
    rep = restore(tmp_path / "restored", source=bk)
    assert rep["ok"], rep
    assert all(p["signature_ok"] for p in rep["packages"])
