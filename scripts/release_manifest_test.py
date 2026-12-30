"""SYNTHETIC release fixtures. Retain test directories for review."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preflight as pf
import run_all
import safe_code_update as sync

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "outputs" / "release-tests"
TEST_DIR.mkdir(parents=True, exist_ok=True)
base = Path(tempfile.mkdtemp(prefix="SYNTHETIC_release_", dir=TEST_DIR))


def fixture(name, *, omitted=None, unlisted=None, tampered=None):
    root = base / name
    values = {
        "VERSION": "SYNTHETIC\n",
        "app.py": "# SYNTHETIC fixture\n",
        "requirements.txt": "# SYNTHETIC fixture\n",
        "src/quick_analysis.py": "\n".join(
            f"def {n}(): pass" for n in sorted(sync.QUICK_API)),
        "scripts/platform_check.py": "# SYNTHETIC fixture\n",
        "scripts/safe_code_update.py": "# SYNTHETIC fixture\n",
        "scripts/preflight.py": "# SYNTHETIC fixture\n",
        "docs/SYNTHETIC_extra.md": "# SYNTHETIC fixture\n",
        "SYNTHETIC_extra.command": "# SYNTHETIC fixture\n",
        "config/SYNTHETIC_new.yaml": "SYNTHETIC: true\n",
    }
    values.update({name: "# SYNTHETIC release fixture\n"
                   for name in pf.REQUIRED_RELEASE_FILES})
    for name, value in values.items():
        if name == omitted:
            continue
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value, encoding="utf-8")
    files = {p.relative_to(root).as_posix(): pf._sha(p)
             for p in pf.code_files(root)
             if p.relative_to(root).as_posix() != unlisted}
    if tampered:
        files[tampered] = "0" * 64
    (root / "CODE_MANIFEST.json").write_text(
        json.dumps({"version": "SYNTHETIC", "files": files}), encoding="utf-8")
    return root


def check(root):
    with patch.object(pf, "ROOT", root), \
         patch.object(pf, "MANIFEST", root / "CODE_MANIFEST.json"), \
         contextlib.redirect_stdout(io.StringIO()):
        pf.ERRORS.clear()
        pf.WARNINGS.clear()
        pf.check_manifest(True)
        return pf.ERRORS.copy()


complete = fixture("complete")
assert not check(complete)
assert set(pf.REQUIRED_RELEASE_FILES) == set(sync.REQUIRED_RELEASE_FILES)
sync.validate_source(complete)
paths = {p.relative_to(complete).as_posix() for p in sync.source_files(complete)}
assert set(pf.REQUIRED_RELEASE_FILES) <= paths
assert "docs/SYNTHETIC_extra.md" in paths
assert "SYNTHETIC_extra.command" in paths

for number, name in enumerate(pf.REQUIRED_RELEASE_FILES):
    missing = fixture(f"missing-{number}", omitted=name)
    errors = check(missing)
    assert errors and any(name in e for e in errors), name
    with patch.object(pf, "ROOT", missing), \
         patch.object(pf, "MANIFEST", missing / "CODE_MANIFEST.json"):
        try:
            pf.write_manifest()
        except ValueError:
            pass
        else:
            raise AssertionError(f"Missing release file accepted: {name}")
    try:
        sync.validate_source(missing)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Sync source missing {name} accepted")
    assert check(fixture(f"unlisted-{number}", unlisted=name)), name
    assert check(fixture(f"changed-{number}", tampered=name)), name

sandbox_base = base / "sandbox"
sandbox_base.mkdir()
with patch.object(run_all, "ROOT", complete), \
     patch.object(run_all.subprocess, "run") as git_calls:
    sb = run_all.make_sandbox(sandbox_base)
assert not git_calls.called
assert not check(sb)
assert all((sb / name).is_file() for name in pf.REQUIRED_RELEASE_FILES)

target = base / "config-target"
target.mkdir()
added, different = sync.config_sync_plan(complete, target)
assert [p.name for p in added] == ["SYNTHETIC_new.yaml"] and not different
print("PASS: all six required files detected when missing, unlisted or changed")
print("PASS: manifest generation and sync reject incomplete releases")
print("PASS: docs/entrypoints survive regression copying; new YAML enters sync plan")
print(f"SYNTHETIC fixtures retained at {base}")
