# -*- coding: utf-8 -*-
"""安装扩展模型（TabPFN、TabICLv2、LightGBM）并一次性下载基础模型权重——不改动现有依赖版本

V3.2.1 重写（原 V2.1 版只会用 pip、不认 --tabpfn / --tabicl，而 V3 环境由 uv 建立、没有 pip）。

步骤：
1. 把当前环境的全部包版本冻结为约束文件（scikit-learn、numpy 等核心库版本不变，已训练模型与回归基线不受影响）；
2. 按 requirements-models.txt 安装扩展模型（有 pip 用 pip，否则用 uv）；
3. 一次性下载权重到 <仓库>/weights/（或环境变量 MLP_WEIGHTS），之后完全离线：
   - TabPFN：只下 v2（Prior Labs License = Apache 2.0 + 署名）。2.5 及以上为非商用许可，本脚本不下载；
   - TabICLv2：jingang/TabICL 的 v2 回归 / 分类检查点；
   每个文件的来源、版本号与 SHA-256 写入 weights/MANIFEST.json；
4. 打印模型库状态。

用法：
  .venv\\Scripts\\python.exe scripts/install_models.py            # 装包 + 下载两种权重
  .venv\\Scripts\\python.exe scripts/install_models.py --tabpfn   # 只下载 TabPFN v2 权重（包已装时）
  .venv\\Scripts\\python.exe scripts/install_models.py --tabicl   # 只下载 TabICLv2 检查点
  加 --skip-install 跳过装包。需要联网；平台运行时永不联网。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 模型 → [(任务子目录, HF 仓库, 文件名, 许可)]
WEIGHTS = {
    "tabpfn": [
        ("reg", "Prior-Labs/TabPFN-v2-reg", "tabpfn-v2-regressor.ckpt",
         "Prior Labs License 1.1（Apache 2.0 + 第 10 条署名）"),
        ("clf", "Prior-Labs/TabPFN-v2-clf", "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
         "Prior Labs License 1.1（Apache 2.0 + 第 10 条署名）"),
    ],
    "tabicl": [
        ("reg", "jingang/TabICL", "tabicl-regressor-v2-20260212.ckpt", "BSD-3-Clause"),
        ("clf", "jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt", "BSD-3-Clause"),
    ],
}


def _weights_root() -> Path:
    from src.model_zoo.plugins import _weights
    return _weights.weights_root()


def _find_bundled_uv() -> str | None:
    import platform
    sys_name = sys.platform
    mach = platform.machine().lower()
    cands = []
    if sys_name == "win32":
        if "arm" in mach or "aarch64" in mach:
            cands.append(ROOT / "runtime" / "uv" / "win-arm64" / "uv.exe")
        cands.append(ROOT / "runtime" / "uv" / "win-x64" / "uv.exe")
    elif sys_name == "darwin":
        if "arm" in mach or "aarch64" in mach:
            cands.append(ROOT / "runtime" / "uv" / "macos-arm64" / "uv")
        cands.append(ROOT / "runtime" / "uv" / "macos-x64" / "uv")
    for c in cands:
        if c.is_file():
            return str(c)
    return shutil.which("uv")


def install_packages() -> bool:
    py = sys.executable
    has_pip = importlib.util.find_spec("pip") is not None
    uv = _find_bundled_uv()
    if has_pip:
        freeze = [py, "-m", "pip", "freeze", "--exclude-editable"]
        install = [py, "-m", "pip", "install", "--progress-bar", "off"]
    elif uv:
        freeze = [uv, "pip", "freeze", "--python", py]
        install = [uv, "pip", "install", "--python", py]
    else:
        print("找不到 pip 或内置 uv，无法安装。")
        return False
    print("== 1/3 冻结当前环境版本 ==")
    fr = subprocess.run(freeze, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if fr.returncode != 0:
        print(f"冻结当前环境失败（rc={fr.returncode}），为保护现有依赖版本已中止安装：\n{(fr.stderr or fr.stdout)[:300]}")
        return False
    pins = [ln for ln in fr.stdout.splitlines() if "==" in ln]
    if not pins:
        print("冻结清单为空，为避免覆盖现有依赖版本已中止安装。")
        return False
    cons = Path(tempfile.gettempdir()) / "dap_model_constraints.txt"
    cons.write_text("\n".join(pins) + "\n", encoding="utf-8")
    print(f"   已冻结 {len(pins)} 个包")
    # V4.2.0：若本机存在 NVIDIA 显卡（含 RTX 50 系 Blackwell sm_120）且尚未安装 CUDA 版 torch，
    # 先从官方 cu128 源安装原生支持 sm_120 的 PyTorch 并写入约束，防止普通 PyPI 覆盖为纯 CPU 版 torch
    from src.core.gpu_guard import probe_nvidia_smi, reset_gpu_probe_cache
    smi = probe_nvidia_smi()
    need_cu128 = False
    if smi.get("present"):
        try:
            import torch as _t
            need_cu128 = not bool(_t.cuda.is_available())
        except Exception:  # noqa: BLE001
            need_cu128 = True
    if need_cu128:
        print(f"== 检测到 NVIDIA 显卡（{smi.get('name')}），优先安装支持 Blackwell sm_120 的 PyTorch cu128 ==")
        rc_t = subprocess.run(
            install + ["torch", "--index-url", "https://download.pytorch.org/whl/cu128", "-c", str(cons)]
        )
        if rc_t.returncode == 0:
            fr2 = subprocess.run(freeze, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if fr2.returncode == 0:
                pins2 = [ln for ln in fr2.stdout.splitlines() if "==" in ln]
                if pins2:
                    cons.write_text("\n".join(pins2) + "\n", encoding="utf-8")
        else:
            print("   cu128 源连接超时，回退使用标准 PyPI 安装 CPU 版 PyTorch。")
    print("== 2/3 安装扩展模型（TabPFN / TabICLv2 / RealMLP / TabM / PINN / KAN） ==")
    r = subprocess.run(install + ["-r", str(ROOT / "requirements-models.txt"), "-c", str(cons)])
    if r.returncode != 0:
        print("安装失败：请检查网络后重试；平台其余功能不受影响。")
        return False
    reset_gpu_probe_cache()
    return True


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_weights(models: list[str]) -> bool:
    try:
        from huggingface_hub import hf_hub_download, model_info
    except ModuleNotFoundError:
        print("缺少 huggingface_hub，请先运行不带 --skip-install 的安装命令，或先安装 tabpfn / tabicl。")
        return False
    root = _weights_root()
    man_p = root / "MANIFEST.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {"files": []}
    ok = True
    for m in models:
        print(f"== 下载 {m} 权重 → {root / m} ==")
        for sub, repo, fn, lic in WEIGHTS[m]:
            dest_dir = root / m / sub
            dest = dest_dir / fn
            if dest.exists():
                print(f"   已存在：{dest.relative_to(root)}")
            else:
                try:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    got = Path(hf_hub_download(repo_id=repo, filename=fn, local_dir=dest_dir))
                    if got.resolve() != dest.resolve():
                        shutil.move(str(got), str(dest))
                    shutil.rmtree(dest_dir / ".cache", ignore_errors=True)   # huggingface_hub 的元数据缓存
                    print(f"   已下载：{dest.relative_to(root)}（{dest.stat().st_size / 1e6:.1f} MB）")
                except Exception as e:  # noqa: BLE001
                    print(f"   下载失败：{repo}/{fn}：{e}")
                    ok = False
                    continue
            rev = None
            try:
                rev = model_info(repo).sha
                if m == "tabpfn" and not (root / m / "LICENSE.txt").exists():   # 许可第 4、10 条：随权重保留许可文本
                    got = Path(hf_hub_download(repo_id=repo, filename="LICENSE.txt", local_dir=root / m))
                    shutil.rmtree(root / m / ".cache", ignore_errors=True)
                    print(f"   许可文本：{got.relative_to(root)}")
            except Exception as e:  # noqa: BLE001
                print(f"   （未取到仓库版本号或许可文本：{e}）")
            rec = {"model": m, "task": sub, "repo": repo, "revision": rev, "file": fn, "license": lic,
                   "path": str(dest.relative_to(root)).replace("\\", "/"), "bytes": dest.stat().st_size,
                   "sha256": _sha256(dest), "downloaded": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            manifest["files"] = [r for r in manifest["files"] if r.get("path") != rec["path"]] + [rec]
    root.mkdir(parents=True, exist_ok=True)
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tabpfn", action="store_true", help="下载 TabPFN v2 权重")
    ap.add_argument("--tabicl", action="store_true", help="下载 TabICLv2 检查点")
    ap.add_argument("--skip-install", action="store_true", help="不装包，只下载权重")
    a = ap.parse_args()
    only_weights = a.tabpfn or a.tabicl
    if not (a.skip_install or only_weights):
        if not install_packages():
            return 1
    models = [m for m, f in (("tabpfn", a.tabpfn), ("tabicl", a.tabicl)) if f] or ["tabpfn", "tabicl"]
    print("== 3/3 一次性下载基础模型权重（之后离线可用） ==")
    ok = download_weights(models)
    from src import model_zoo
    print("\n模型库状态：")
    for row in model_zoo.catalog_rows():
        print(f"  {row['模型']:<22} {row['状态']}")
    print("\n完成。请重启平台使新模型生效。" if ok else "\n部分权重未下载成功，请检查网络后重试。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
