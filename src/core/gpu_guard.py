# -*- coding: utf-8 -*-
"""NVIDIA GPU（含 RTX 50 系 Blackwell sm_120）硬件探测、算子实跑核验与自动 CPU 降级守卫（V4.2.0，绝对无头）。

解决的核心工程隐患：
1. 架构错配崩溃（Blackwell sm_120）：仅调 ``torch.cuda.is_available()`` 在旧版 CUDA 轮子（cu121/cu124）搭配
   RTX 5060 Ti（Compute Capability 12.0）时仍返回 True，真正执行张量核函数时立即抛
   ``CUDA error: no kernel image is available for execution on the device``。本模块首次判定时强制执行真实
   GEMM + 规约核函数实算，未通过则全局平滑切回 CPU，绝不让单个模型崩溃。
2. 显存争用崩溃（OOM）：同机运行 SolidWorks / ANSYS Fluent / MATLAB 时显存可能被占满；每次选设备前实时检查
   ``torch.cuda.mem_get_info()`` 剩余可用显存，低于安全阈值时自动走 CPU，并在训练/推理捕获 CUDA OOM 时清缓存重试 CPU。
3. 硬件识别失真：即便未安装 PyTorch 或仅装 CPU 版 PyTorch，仍通过无窗口 ``nvidia-smi`` 识别真实物理显卡型号与显存，
   避免界面误报「未检测到 NVIDIA 显卡」。
"""
from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from typing import Any

_CUDA_ERR_KEYWORDS = (
    "cuda",
    "cublas",
    "cudnn",
    "cusolver",
    "nvrtc",
    "no kernel image",
    "out of memory",
    "device-side assert",
    "sm_120",
    "sm_100",
    "hip",
    "accelerator",
)


@lru_cache(maxsize=1)
def probe_nvidia_smi() -> dict[str, Any]:
    """无窗口只读查询物理 NVIDIA 显卡信息（毫秒级，进程内缓存一次）。"""
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "ignore",
        "timeout": 4,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return {"present": False}
        first = r.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 4:
            return {"present": False}
        return {
            "present": True,
            "name": parts[0],
            "memory_total_mib": int(float(parts[1])) if parts[1] else None,
            "memory_free_mib": int(float(parts[2])) if parts[2] else None,
            "driver_version": parts[3],
            "compute_cap": parts[4] if len(parts) >= 5 else None,
        }
    except Exception:  # noqa: BLE001
        return {"present": False}


@lru_cache(maxsize=1)
def _verify_torch_cuda_kernel() -> dict[str, Any]:
    """在当前进程内对 cuda:0 执行一次真实 FP32 矩阵乘与同步核验，确认 sm_120 等架构算子真正可执行。"""
    if os.environ.get("MLP_FORCE_CPU") == "1":
        return {
            "torch_installed": _has_torch(),
            "cuda_available": False,
            "kernel_ok": False,
            "reason": "环境变量 MLP_FORCE_CPU=1 已显式锁定 CPU 模式",
        }
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {
            "torch_installed": False,
            "cuda_available": False,
            "kernel_ok": False,
            "reason": f"未安装 PyTorch（{type(exc).__name__}）",
        }

    torch_ver = str(getattr(torch, "__version__", ""))
    cuda_ver = str(getattr(getattr(torch, "version", None), "cuda", None) or "")
    if not torch.cuda.is_available():
        return {
            "torch_installed": True,
            "torch_version": torch_ver,
            "torch_cuda_version": cuda_ver or None,
            "cuda_available": False,
            "kernel_ok": False,
            "reason": "当前安装为 CPU 版 PyTorch 或 CUDA 运行时未启用",
        }

    try:
        dev_name = str(torch.cuda.get_device_name(0))
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
        sm_tag = f"sm_{cap[0]}{cap[1]}"
        # 实跑线性代数与逐元素核函数，彻底拦截 Blackwell sm_120 缺 cubin/PTX 导致的运行期崩溃
        a = torch.ones((16, 16), device="cuda", dtype=torch.float32)
        val = float((a @ a).sum().item())
        torch.cuda.synchronize()
        if abs(val - 4096.0) > 1e-2:
            return {
                "torch_installed": True,
                "torch_version": torch_ver,
                "torch_cuda_version": cuda_ver or None,
                "cuda_available": True,
                "device_name": dev_name,
                "capability": cap,
                "sm_tag": sm_tag,
                "kernel_ok": False,
                "reason": f"CUDA 矩阵乘数值校验异常（got {val} != 4096.0），已回退 CPU",
            }
        # 开启 TF32 矩阵加速（Ampere/Ada/Blackwell 支持，显著提速 Transformer 推理且保持单精度稳定）
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:  # noqa: BLE001
            pass
        return {
            "torch_installed": True,
            "torch_version": torch_ver,
            "torch_cuda_version": cuda_ver or None,
            "cuda_available": True,
            "device_name": dev_name,
            "capability": cap,
            "sm_tag": sm_tag,
            "kernel_ok": True,
            "reason": f"已通过 {dev_name}（{sm_tag}, CUDA {cuda_ver}）张量核函数实算校验",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "torch_installed": True,
            "torch_version": torch_ver,
            "torch_cuda_version": cuda_ver or None,
            "cuda_available": True,
            "kernel_ok": False,
            "reason": f"GPU 算子实算未通过（{type(exc).__name__}: {str(exc)[:140]}），已自动启用 CPU 回退",
        }


def _has_torch() -> bool:
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def reset_gpu_probe_cache() -> None:
    """供测试或热安装扩展包后刷新缓存。"""
    probe_nvidia_smi.cache_clear()
    _verify_torch_cuda_kernel.cache_clear()


def cuda_free_mib() -> float | None:
    """实时查询 cuda:0 当前可用显存（MiB）；失败返回 None。"""
    chk = _verify_torch_cuda_kernel()
    if not chk.get("kernel_ok"):
        return None
    try:
        import torch
        free_b, _ = torch.cuda.mem_get_info(0)
        return round(float(free_b) / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001
        return None


def select_torch_device(*, min_free_mib: float = 1024.0) -> str:
    """返回经算子实算与实时剩余显存双重核验的 PyTorch 设备名（'cuda' 或 'cpu'）。"""
    if os.environ.get("MLP_FORCE_CPU") == "1":
        return "cpu"
    chk = _verify_torch_cuda_kernel()
    if not chk.get("kernel_ok"):
        return "cpu"
    free_m = cuda_free_mib()
    if free_m is not None and free_m < float(min_free_mib):
        return "cpu"
    return "cuda"


def is_cuda_runtime_error(exc: BaseException) -> bool:
    """判断异常是否属于 GPU 架构不兼容、显存溢出或驱动层 CUDA 错误（可安全回退 CPU 重试）。"""
    cls_name = type(exc).__name__.lower()
    if "outofmemory" in cls_name or "cuda" in cls_name or "accelerator" in cls_name:
        return True
    msg = str(exc).lower()
    return any(k in msg for k in _CUDA_ERR_KEYWORDS)


def clear_cuda_cache_safely() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def sanitize_booster_gpu_params(lib: str, params: dict[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """对 XGBoost / LightGBM / CatBoost 的 GPU 相关超参做本机兼容性守卫，杜绝参数或编译缺失引发崩溃。"""
    out = dict(params or {})
    notes: list[str] = []
    smi = probe_nvidia_smi()
    has_nv = bool(smi.get("present")) and os.environ.get("MLP_FORCE_CPU") != "1"

    if lib == "lightgbm":
        # Windows 官方预编译 lightgbm 轮子未开启 -DUSE_GPU=1，传 gpu/cuda 必抛 LightGBMError
        for dk in ("device", "device_type"):
            if str(out.get(dk, "")).lower() in ("gpu", "cuda"):
                out[dk] = "cpu"
                notes.append("当前 LightGBM 预编译包未启用 GPU 树学习器，已自动平稳切换为 CPU 直方图模式")
        return out, notes

    if lib == "xgboost":
        # XGBoost 2.0/3.x 已移除 tree_method='gpu_hist'，统一规范为 tree_method='hist' + device='cuda'
        if str(out.get("tree_method", "")).lower() == "gpu_hist":
            out["tree_method"] = "hist"
            out.setdefault("device", "cuda")
            notes.append("已将旧版 tree_method=gpu_hist 自动规范为 XGBoost 3.x 标准 hist + cuda")
        dev = str(out.get("device", "")).lower()
        if dev.startswith("cuda") or dev == "gpu":
            if not has_nv:
                out["device"] = "cpu"
                notes.append("当前环境无可用 NVIDIA GPU 或已锁定 CPU，XGBoost 已自动切换为 CPU")
        return out, notes

    if lib == "catboost":
        if str(out.get("task_type", "")).upper() == "GPU" and not has_nv:
            out["task_type"] = "CPU"
            notes.append("当前环境无可用 NVIDIA GPU 或已锁定 CPU，CatBoost 已自动切换为 CPU")
        return out, notes

    return out, notes


def gpu_environment_report() -> dict[str, Any]:
    """生成完整的显卡与深度学习后端兼容性报告（供帮助页环境检查、规划器与诊断包复用）。"""
    smi = probe_nvidia_smi()
    tchk = _verify_torch_cuda_kernel()
    free_m = cuda_free_mib()
    usable = bool(tchk.get("kernel_ok"))
    dev_name = tchk.get("device_name") or smi.get("name")
    cap_str = (
        f"{tchk['capability'][0]}.{tchk['capability'][1]} ({tchk.get('sm_tag')})"
        if tchk.get("capability")
        else smi.get("compute_cap")
    )
    if usable:
        summary_zh = (
            f"已启用 {dev_name} 硬件加速（架构 {cap_str} · PyTorch {tchk.get('torch_version')} · "
            f"可用显存 {free_m if free_m is not None else smi.get('memory_free_mib', '—')} / "
            f"{smi.get('memory_total_mib', '—')} MiB，算子实算校验通过；显存紧张时自动无感降级 CPU）。"
        )
    elif smi.get("present"):
        summary_zh = (
            f"已识别物理显卡 {smi.get('name')}（{smi.get('memory_total_mib', '—')} MiB，驱动 {smi.get('driver_version')}），"
            f"当前按 CPU 安全模式运行（原因：{tchk.get('reason')}）。"
        )
    elif os.uname().sysname == "Darwin" if hasattr(os, "uname") else False:
        import platform as _plat
        chip = _plat.machine()
        try:
            r_cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                   capture_output=True, text=True, timeout=2)
            if r_cpu.returncode == 0 and r_cpu.stdout.strip():
                chip = r_cpu.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
        summary_zh = f"macOS 环境（{chip}）：内置核心模型与多线程数值核均按原生架构稳定运行。"
    else:
        summary_zh = "未检测到独立 NVIDIA 显卡，全量模型按处理器（CPU）稳定运行。"

    return {
        "nvidia_hardware": smi,
        "torch_cuda": tchk,
        "cuda_usable": usable,
        "free_vram_mib": free_m,
        "active_torch_device": select_torch_device(),
        "summary_zh": summary_zh,
    }
