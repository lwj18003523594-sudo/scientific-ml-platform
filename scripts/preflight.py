# -*- coding: utf-8 -*-
"""科研机器学习平台（Windows + macOS 跨平台通用版）启动前预检。

用途：
  1) 完整性校验：核对 CODE_MANIFEST.json 逐文件 SHA-256（行尾自动归一化，Windows 与 macOS 哈希完全一致）；
  2) 环境一致性：识别内置便携运行时（runtime/python 或 runtime/python_mac）与跨平台独立环境（.venv_win / .venv_mac / .venv）；
  3) 配置与内核校验：检查 config/*.yaml、5 套 ML 领域配置、4 套研究模式 Schema 与物理边界约束配置。
"""
import argparse
import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "CODE_MANIFEST.json"
REQUIRED_RELEASE_FILES = (
    "01_Windows_启动平台.bat",
    "02_Windows_创建桌面图标.bat",
    "03_Windows_停止平台.bat",
    "04_Windows_可选安装扩展大模型.bat",
    "01_Mac_启动平台.command",
    "02_Mac_创建桌面应用.command",
    "03_Mac_停止平台.command",
    "04_Mac_可选安装扩展大模型.command",
    "使用说明_Win与Mac通用_请先看我.txt",
)

ERRORS, WARNINGS = [], []


def _ok(msg):
    print(f"[ OK ] {msg}")


def _warn(msg):
    WARNINGS.append(msg)
    print(f"[WARN] {msg}")


def _err(msg):
    ERRORS.append(msg)
    print(f"[FAIL] {msg}")


def code_files(root=None):
    root = ROOT if root is None else root
    files = [root / "VERSION", root / "requirements.txt", root / "使用说明_Win与Mac通用_请先看我.txt"]
    for part in ("src", "scripts"):
        files += [p for p in (root / part).rglob("*.py") if "__pycache__" not in p.parts]
    mig_dir = root / "src" / "core" / "ledger" / "migrations"
    if mig_dir.is_dir():
        files += sorted(mig_dir.glob("*.sql"))
    ui_dir = root / "src" / "ui"
    if ui_dir.is_dir():
        for ext in ("*.html", "*.css", "*.yaml"):
            files += sorted(ui_dir.rglob(ext))
    files += sorted(p for p in (root / "config").glob("*.yaml")
                    if not p.name.endswith(".local.yaml"))
    for sub_cfg in ("config/domains", "config/pinn", "config/figure_presets"):
        d_cfg = root / sub_cfg
        if d_cfg.is_dir():
            files += sorted(d_cfg.glob("*.yaml"))
    files += sorted(root.glob("*.bat"))
    files += sorted(root.glob("*.command"))
    files += [p for p in (root / "docs").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    assets = root / "assets"
    if assets.is_dir():
        for pattern in ("*.ico", "*.png", "*.html"):
            files += sorted(assets.glob(pattern))
    files += sorted((root / "scripts").glob("*.ps1"))
    files += sorted((root / "scripts").glob("*.sh"))
    files.append(root / ".streamlit" / "config.toml")
    for sub in ("data/demo", "data/template", "data/acceptance"):
        d = root / sub
        if d.is_dir():
            files += [p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return sorted(set(p for p in files if p.is_file()))


def _sha(p):
    # 行尾归一化后再哈希：确保 Windows (CRLF) 与 macOS (LF) 下逐文件哈希 100% 一致
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_manifest():
    missing = [f for f in REQUIRED_RELEASE_FILES if not (ROOT / f).is_file()]
    if missing:
        raise ValueError("发布文件缺失，拒绝生成清单：" + "、".join(missing))
    data = {
        "edition": "pure-ml-cross-platform",
        "version": (ROOT / "VERSION").read_text(encoding="utf-8").strip(),
        "files": {p.relative_to(ROOT).as_posix(): _sha(p) for p in code_files()},
    }
    MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    print(f"已写入 {MANIFEST.name}：{len(data['files'])} 个文件，版本 {data['version']}（Win+Mac 通用版）")


def check_manifest(strict):
    required_missing = [f for f in REQUIRED_RELEASE_FILES if not (ROOT / f).is_file()]
    if required_missing:
        _err("必要发布文件缺失：" + "、".join(required_missing))
    if not MANIFEST.exists():
        (_err if strict else _warn)("缺少 CODE_MANIFEST.json（无法逐文件核对完整性）")
        return
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if data.get("version") != ver:
        _err(f"VERSION={ver} 与清单版本 {data.get('version')} 不一致")
    listed = data.get("files", {})
    expected = set(REQUIRED_RELEASE_FILES) | {
        p.relative_to(ROOT).as_posix() for p in code_files()}
    unlisted = sorted(expected - set(listed))
    if unlisted:
        (_err if strict else _warn)("发布清单未覆盖文件：" + "、".join(unlisted[:10]))
    missing = [f for f in listed if not (ROOT / f).is_file()]
    changed = [f for f, h in listed.items()
               if (ROOT / f).is_file() and not f.startswith("config/") and _sha(ROOT / f) != h]
    if missing:
        _err("清单中的程序文件缺失（解压可能不完整）：" + "、".join(missing[:10]))
    if changed:
        msg = f"{len(changed)} 个程序文件与清单不一致：" + "、".join(changed[:8])
        (_err if strict else _warn)(msg)
    if not required_missing and not unlisted and not missing and not changed and data.get("version") == ver:
        _ok(f"源码清单核对一致（{len(listed)} 个文件，{ver} Win+Mac 通用版）")


def _req_pins():
    pins = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].split(";")[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip().lower()] = ver.strip()
    return pins


def check_env():
    py = sys.version_info
    if (3, 11) <= py[:2] <= (3, 13):
        _ok(f"Python {platform.python_version()}（{platform.system()} {platform.machine()}）")
    else:
        _warn(f"Python {platform.python_version()} 不在已验证范围 3.11–3.13")

    exe_str = str(Path(sys.executable).resolve()).lower()
    in_portable = any(
        (ROOT / rel).exists() and exe_str.startswith(str((ROOT / rel).resolve()).lower())
        for rel in ("runtime/python", "runtime/python_mac", "runtime/py_mac", ".venv_win", ".venv_mac", ".venv")
    )
    if in_portable or sys.prefix != sys.base_prefix:
        _ok("运行环境：平台独立隔离 Python 环境")
    else:
        _warn("当前未使用平台内置隔离 Python 环境运行")

    from importlib import metadata
    mods = {
        "streamlit": "streamlit", "pandas": "pandas", "numpy": "numpy",
        "scikit-learn": "sklearn", "xgboost": "xgboost", "lightgbm": "lightgbm",
        "catboost": "catboost", "ngboost": "ngboost", "scipy": "scipy",
        "joblib": "joblib", "openpyxl": "openpyxl", "PyYAML": "yaml",
        "matplotlib": "matplotlib", "plotly": "plotly", "shap": "shap",
        "pyarrow": "pyarrow", "pydantic": "pydantic",
    }
    installed = {}
    for dist, mod in mods.items():
        try:
            importlib.import_module(mod)
            installed[dist.lower()] = metadata.version(dist)
        except Exception as e:  # noqa: BLE001
            (_err if dist in ("streamlit", "pandas", "numpy", "scikit-learn", "xgboost", "PyYAML", "pyarrow")
             else _warn)(f"依赖 {dist} 不可用：{type(e).__name__}: {e}")
    for name, ver in _req_pins().items():
        have = installed.get(name)
        if have and have != ver:
            _err(f"{name} 版本 {have} ≠ requirements.txt 锁定的 {ver}（模型复现性风险）")
    if installed:
        _ok("核心 ML 依赖就绪：" + "，".join(f"{k} {v}" for k, v in sorted(installed.items())))


def check_code_and_config():
    import py_compile
    bad = []
    for p in code_files():
        if p.suffix == ".py":
            try:
                py_compile.compile(str(p), doraise=True)
            except py_compile.PyCompileError as e:
                bad.append(f"{p.relative_to(ROOT)}: {e.msg.splitlines()[-1] if e.msg else e}")
    if bad:
        _err("源码编译失败：" + "；".join(bad[:5]))
    else:
        _ok("全部源码语法编译通过")

    api = {
        "src.core.pipeline": ["RunConfig", "Workspace", "run"],
        "src.core.data.doctor": ["examine"],
        "src.core.optimize": ["optimize"],
        "src.core.spray_evolution": ["simulate_particle_evolution", "match_powder"],
        "src.model_zoo.admin": ["catalog"],
        "src.physics_guard": ["load_guard", "PhysicsGuard", "guarded_predict", "OutputGate"],
        "src.paper_v3": ["build_result_package"],
    }
    for mod, names in api.items():
        try:
            m = importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001
            _err(f"模块 {mod} 导入失败：{type(e).__name__}: {e}")
            continue
        miss = [n for n in names if not hasattr(m, n)]
        if miss:
            _err(f"模块 {mod} 缺少接口 {miss}")
    if not any(e.startswith("模块") for e in ERRORS):
        _ok("核心机器学习与物理约束模块接口齐全")

    import yaml
    for p in sorted((ROOT / "config").glob("*.yaml")):
        try:
            yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            _err(f"配置 {p.name} 无法解析：{e}")
    d_cfg = ROOT / "config" / "domains"
    if d_cfg.is_dir():
        from src.core.domain_config import load_domain
        doms = []
        for p in sorted(d_cfg.glob("*.yaml")):
            try:
                yaml.safe_load(p.read_text(encoding="utf-8"))
                load_domain(p.stem)
                doms.append(p.stem)
            except Exception as e:  # noqa: BLE001
                _err(f"领域配置 {p.name} 加载失败：{e}")
        if doms:
            _ok(f"领域配置校验通过（{len(doms)} 套：{', '.join(doms)}）")

    try:
        from src.modes import mode_ids, load_schema_for_mode
        for mid in mode_ids():
            load_schema_for_mode(mid)
        _ok("四种研究模式 Schema 可加载")
    except Exception as e:  # noqa: BLE001
        _err(f"模式 Schema 加载失败：{e}")

    try:
        from src.physics_guard import load_guard
        from src.modes import mode_ids, load_schema_for_mode
        for mid in mode_ids():
            g = load_guard(mid, schema=load_schema_for_mode(mid))
            for issue in g.config_issues:
                (_err if issue.startswith("[ERROR]") else _warn)(f"物理约束配置（{mid}）{issue}")
        _ok("物理边界约束配置通过结构校验")
    except Exception as e:  # noqa: BLE001
        _err(f"物理边界约束配置加载失败：{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args()
    if a.write_manifest:
        write_manifest()
        return 0
    print(f"== 启动前预检（Win+Mac 通用版）· {ROOT} ==")
    check_manifest(a.strict)
    check_env()
    check_code_and_config()
    print(f"== 结果：{len(ERRORS)} 个错误，{len(WARNINGS)} 个警告 ==")
    if ERRORS:
        print("存在阻断性问题：请检查压缩包是否完整解压后再启动。")
        return 1
    return 2 if WARNINGS else 0


if __name__ == "__main__":
    sys.exit(main())
