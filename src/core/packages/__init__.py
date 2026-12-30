# -*- coding: utf-8 -*-
"""签名模型包 .mlpkg（规范第 9.3 节；缺陷 D5）。

zip 内含：manifest.yaml、model/（最终流水线、CV+ 各折模型、适用域统计量）、env.lock、metrics.json、
model_card.md、SIGNATURE。SIGNATURE = HMAC-SHA256(本机密钥, 其余全部文件「路径 + sha256」规范列表)。

加载顺序（任何一步失败即拒载并说明原因）：
  ① 常数时间比对签名 → ② 核对 scikit-learn / XGBoost / numpy 等关键库的主次版本 → ③ 最后才反序列化。
反序列化使用受限 Unpickler：只允许白名单模块中的类（scikit-learn、XGBoost、numpy、scipy、本平台插件），
因此即使签名密钥泄露，包里也不能夹带任意可执行对象。

签名的含义如实说明：它只证明「包由持有本机密钥的人生成且未被改动」，不能让你自己签过的
不可信内容变得安全。不提供 ONNX 等无签名通道。
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import pickle
import secrets
import stat
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

SIGNATURE = "SIGNATURE"
KEY_LIBS = ("sklearn", "xgboost", "numpy", "scipy", "pandas")
ALLOWED_MODULE_PREFIXES = ("sklearn.", "xgboost.", "numpy", "scipy.", "pandas.", "src.model_zoo.",
                           "src.core.", "lightgbm.", "catboost.", "ngboost.", "interpret.", "tabicl.",
                           "tabpfn.", "pytabkit.", "plugins.models.", "collections", "builtins", "copyreg",
                           "_codecs", "datetime", "functools", "joblib.", "threadpoolctl",
                           "pathlib", "enum", "types", "copy")
# 按「模块 + 名称」精确放行的数据重建函数（不放行整个模块）：pandas 3 的 pyarrow 字符串列反序列化所需
ALLOWED_EXACT_NAMES = {("pyarrow.lib", "_restore_array"), ("pyarrow.lib", "py_buffer"),
                       ("pyarrow.lib", "type_for_alias")}


def _allowed(module: str, name: str) -> bool:
    if (module, name) in DENIED_NAMES:
        return False
    if (module, name) in ALLOWED_EXACT_NAMES:
        return True
    return any(module == p.rstrip(".") or module.startswith(p) for p in ALLOWED_MODULE_PREFIXES)


DENIED_NAMES = {("builtins", "eval"), ("builtins", "exec"), ("builtins", "compile"), ("builtins", "open"),
                ("builtins", "__import__"), ("builtins", "getattr"), ("builtins", "setattr"),
                ("builtins", "input"), ("builtins", "breakpoint")}


class PackageError(Exception):
    """拒载原因（三句话：发生了什么、意味着什么、怎么做）。"""


# ---------------------------------------------------------------- 路径
def resolve_path(path: str | Path, workspace=None) -> Path:
    """模型包路径纠正（V3.1）：账本与 results.json 里存的是绝对路径；整个平台文件夹被移动或改名后
    （例如从搭建目录迁到正式目录），旧路径失效。这时按「runs/<运行>/packages/<文件>」这一段改到当前工作区下。
    找不到时原样返回，由调用方给出「文件已损坏或不存在」的提示。签名校验照常进行，换位置不影响安全性。"""
    from ..policy import ROOT
    p = Path(path)
    if p.exists():
        return p
    parts = p.parts
    if "runs" in parts:
        base = Path(workspace or os.environ.get("MLP_WORKSPACE") or ROOT)
        i = len(parts) - 1 - parts[::-1].index("runs")
        cand = base.joinpath(*parts[i:])
        if cand.exists():
            return cand
    return p


# ---------------------------------------------------------------- 密钥
def key_path(workspace: str | Path | None) -> Path:
    from ..policy import ROOT
    base = Path(workspace or os.environ.get("MLP_WORKSPACE") or ROOT)
    return base / "keys" / "hmac.key"


def load_or_create_key(workspace=None) -> bytes:
    p = key_path(workspace)
    if p.exists():
        return p.read_bytes()
    p.parent.mkdir(parents=True, exist_ok=True)
    k = secrets.token_bytes(32)
    p.write_bytes(k)
    try:
        os.chmod(p, stat.S_IREAD | stat.S_IWRITE)      # 仅当前用户可读写
    except OSError:
        pass
    return k


def lib_versions() -> dict:
    out = {}
    for m in KEY_LIBS:
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def _major_minor(v):
    if not v:
        return None
    return ".".join(str(v).split(".")[:2])


def _canonical(files: dict) -> bytes:
    lines = [f"{name}\t{hashlib.sha256(data).hexdigest()}" for name, data in sorted(files.items())]
    return ("\n".join(lines) + "\n").encode("utf-8")


def sign(files: dict, key: bytes) -> str:
    return hmac.new(key, _canonical(files), hashlib.sha256).hexdigest()


# ---------------------------------------------------------------- 受限反序列化
class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in DENIED_NAMES:
            raise PackageError(f"E-PKG-010：模型包含被禁止的对象 {module}.{name}，拒载。")
        if not _allowed(module, name):
            raise PackageError(f"E-PKG-011：模型包引用了白名单以外的模块 {module}.{name}，拒载。"
                               "这意味着包里可能夹带非模型对象；请只加载由本平台生成的模型包。")
        return super().find_class(module, name)


def _restricted_loads(data: bytes):
    return _RestrictedUnpickler(io.BytesIO(data)).load()


# ---------------------------------------------------------------- 写包
@dataclass
class PackageInfo:
    id: str
    path: Path
    sha256: str
    hmac: str
    manifest: dict


def write_package(path: str | Path, *, objects: dict, manifest: dict, metrics: dict | None = None,
                  model_card: str = "", env_lock: str = "", workspace=None) -> PackageInfo:
    """objects：{名称: 可序列化对象}，存入 model/<名称>.pkl。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, obj in objects.items():
        files[f"model/{name}.pkl"] = pickle.dumps(obj, protocol=5)
    man = dict(manifest)
    man.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    man["lib_versions"] = lib_versions()
    man["format"] = "mlpkg/1"
    pid_seed = b"".join(files[k] for k in sorted(files))
    if man.get("run_id"):
        pid_seed += f"|{man['run_id']}|{man.get('target', '')}".encode("utf-8")
    pid = man.get("package_id") or ("pkg_" + hashlib.sha256(pid_seed).hexdigest()[:12])
    man["package_id"] = pid
    files["manifest.yaml"] = yaml.safe_dump(man, allow_unicode=True, sort_keys=True).encode("utf-8")
    files["metrics.json"] = json.dumps(metrics or {}, ensure_ascii=False, default=str, indent=1).encode("utf-8")
    files["model_card.md"] = (model_card or "").encode("utf-8")
    files["env.lock"] = (env_lock or "").encode("utf-8")
    key = load_or_create_key(workspace)
    sig = sign(files, key)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(name, files[name])
        z.writestr(SIGNATURE, sig)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return PackageInfo(pid, path, sha, sig, man)


# ---------------------------------------------------------------- 读包
def verify(path: str | Path, workspace=None) -> dict:
    """只校验，不反序列化。返回 manifest；失败抛 PackageError。"""
    path = resolve_path(path, workspace)
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            files = {n: z.read(n) for n in names if n != SIGNATURE}
            sig = z.read(SIGNATURE).decode("ascii").strip() if SIGNATURE in names else None
    except (zipfile.BadZipFile, KeyError, OSError) as e:
        raise PackageError(f"E-PKG-001：模型包文件已损坏或不是 .mlpkg（{type(e).__name__}）。"
                           "这意味着文件无法校验；请重新导出或向发送者索取原文件。") from None
    if not sig:
        raise PackageError("E-PKG-002：模型包没有签名，拒载（底线 4）。"
                           "没有本机有效签名的序列化文件一律不加载；V2.1 旧模型请用 mlp migrate-v21 在确认来源后补签。")
    key = load_or_create_key(workspace)
    expect = sign(files, key)
    if not hmac.compare_digest(expect, sig):
        raise PackageError("E-PKG-003：模型包签名不符，拒载。"
                           "这意味着文件被改动过，或不是用本机密钥签名的；请重新从平台导出。")
    man = yaml.safe_load(files["manifest.yaml"].decode("utf-8"))
    have = lib_versions()
    bad = [f"{m} 包内 {man['lib_versions'].get(m)} / 本机 {have.get(m)}" for m in ("sklearn", "xgboost", "numpy")
           if _major_minor(man.get("lib_versions", {}).get(m)) != _major_minor(have.get(m))
           and man.get("lib_versions", {}).get(m) is not None]
    if bad:
        raise PackageError("E-PKG-004：关键库主次版本不符，拒载：" + "；".join(bad) +
                           "。这意味着反序列化结果可能不一致；请在相同环境锁下重新训练或回放。")
    return man


def load_package(path: str | Path, workspace=None) -> tuple[dict, dict]:
    """返回 (manifest, objects)。顺序：签名 → 版本 → 受限反序列化。"""
    path = resolve_path(path, workspace)
    man = verify(path, workspace)
    objs = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.startswith("model/") and n.endswith(".pkl"):
                objs[n[6:-4]] = _restricted_loads(z.read(n))
    return man, objs


def resign_legacy_bundle(legacy_path: str | Path, out_path: str | Path, *, note: str, workspace=None,
                         confirmed: bool = False) -> PackageInfo:
    """V2.1 joblib 旧模型补签（仅 mlp migrate-v21 在用户确认来源可信后调用）。

    旧文件本身无签名：这里只在 confirmed=True 时用受限反序列化读取一次，再重新打包签名。
    """
    if not confirmed:
        raise PackageError("E-PKG-020：V2.1 旧模型文件没有签名，必须由你确认「这些是我自己的 V2.1 文件」后才能补签。")
    import joblib.numpy_pickle as jnp

    class _R(jnp.NumpyUnpickler):
        def find_class(self, module, name):
            if not _allowed(module, name):
                raise PackageError(f"E-PKG-011：旧模型文件引用了白名单以外的对象 {module}.{name}，拒绝补签。")
            return super().find_class(module, name)

    import inspect
    with open(legacy_path, "rb") as f:
        # joblib ≥ 1.5 的 NumpyUnpickler 多了必填参数 ensure_native_byte_order
        if "ensure_native_byte_order" in inspect.signature(jnp.NumpyUnpickler.__init__).parameters:
            obj = _R(str(legacy_path), f, ensure_native_byte_order=True).load()
        else:
            obj = _R(str(legacy_path), f).load()
    man = {"source": "V2.1 迁移（首次信任）", "legacy_path": str(legacy_path), "note": note,
           "kind": "v21_chain_bundle", "stores_training_data": False}
    return write_package(out_path, objects={"bundle": obj}, manifest=man, workspace=workspace)
