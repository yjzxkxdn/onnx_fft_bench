#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import ctypes
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from ctypes import wintypes


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _stats(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _metrics(out: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    out = out.astype(np.float32, copy=False)
    ref = ref.astype(np.float32, copy=False)
    err = out - ref
    eps = 1e-12
    err_norm = float(np.linalg.norm(err.reshape(-1)))
    ref_norm = float(np.linalg.norm(ref.reshape(-1)))
    rms_err = float(np.sqrt(np.mean(err * err)))
    ref_rms = float(np.sqrt(np.mean(ref * ref)))
    return {
        "max_abs": float(np.abs(err).max()),
        "mean_abs": float(np.abs(err).mean()),
        "rms_err": rms_err,
        "rel_l2": err_norm / (ref_norm + eps),
        "snr_db": float(20.0 * np.log10((ref_rms + eps) / (rms_err + eps))),
    }


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _get_rss_mb() -> float:
    k32 = ctypes.WinDLL("Kernel32.dll")
    psapi = ctypes.WinDLL("Psapi.dll")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = k32.GetCurrentProcess()
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return float("nan")
    return float(counters.WorkingSetSize) / (1024.0 * 1024.0)


def _run_cmd(args: List[str]) -> str:
    try:
        out = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def _query_nvidia_gpu_total_mem_mb() -> float:
    out = _run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if not out:
        return float("nan")
    vals = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            vals.append(float(line.split(",")[0].strip()))
        except Exception:
            pass
    if not vals:
        return float("nan")
    return float(sum(vals))


def _query_nvidia_proc_mem_mb(pid: int) -> float:
    out = _run_cmd(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    if not out:
        return float("nan")
    total = 0.0
    found = False
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            rpid = int(parts[0])
            mem = float(parts[1])
        except Exception:
            continue
        if rpid == pid:
            total += mem
            found = True
    if not found:
        return float("nan")
    return float(total)


def _torch_rfft(x: torch.Tensor) -> torch.Tensor:
    y = torch.fft.rfft(x, dim=1)
    return torch.stack([y.real, y.imag], dim=-1)


def _torch_irfft(x: torch.Tensor, n_fft: int) -> torch.Tensor:
    y = torch.complex(x[..., 0], x[..., 1])
    return torch.fft.irfft(y, n=n_fft, dim=1)


def bench_device(root: Path, device: str, warmup: int, runs: int) -> None:
    device_obj = torch.device(device)
    backend = "cuda" if device_obj.type == "cuda" else "cpu"
    pid = os.getpid()
    rows = []
    summary_rows = []
    failures = []

    x_rfft = np.load(root / "input_rfft.npy").astype(np.float32)
    ref_rfft = np.load(root / "ref_rfft.npy").astype(np.float32)
    x_irfft = np.load(root / "input_irfft.npy").astype(np.float32)
    ref_irfft = np.load(root / "ref_irfft.npy").astype(np.float32)
    n_fft = int(ref_irfft.shape[1])

    cases = [
        ("rfft", "torch", x_rfft, ref_rfft),
        ("irfft", "torch", x_irfft, ref_irfft),
    ]

    for op, variant, np_in, ref in cases:
        tag = f"{op}_{variant}"
        case_id = f"torch::{tag}::{backend}"
        try:
            x = torch.from_numpy(np_in).to(device_obj)
            rss_before = _get_rss_mb()
            gpu_total_before = _query_nvidia_gpu_total_mem_mb()
            gpu_proc_before = _query_nvidia_proc_mem_mb(pid)
            if device_obj.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device_obj)

            with torch.no_grad():
                for _ in range(warmup):
                    _ = _torch_rfft(x) if op == "rfft" else _torch_irfft(x, n_fft=n_fft)
                if device_obj.type == "cuda":
                    torch.cuda.synchronize()

                times_ms = []
                out_last = None
                rss_peak = _get_rss_mb()
                gpu_total_peak = _query_nvidia_gpu_total_mem_mb()
                gpu_proc_peak = _query_nvidia_proc_mem_mb(pid)

                for i in range(1, runs + 1):
                    t0 = time.perf_counter()
                    out = _torch_rfft(x) if op == "rfft" else _torch_irfft(x, n_fft=n_fft)
                    if device_obj.type == "cuda":
                        torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0
                    out_last = out
                    times_ms.append(dt)

                    rss_now = _get_rss_mb()
                    gpu_total_now = _query_nvidia_gpu_total_mem_mb()
                    gpu_proc_now = _query_nvidia_proc_mem_mb(pid)
                    if not np.isnan(rss_now):
                        rss_peak = max(rss_peak, rss_now) if not np.isnan(rss_peak) else rss_now
                    if not np.isnan(gpu_total_now):
                        gpu_total_peak = max(gpu_total_peak, gpu_total_now) if not np.isnan(gpu_total_peak) else gpu_total_now
                    if not np.isnan(gpu_proc_now):
                        gpu_proc_peak = max(gpu_proc_peak, gpu_proc_now) if not np.isnan(gpu_proc_peak) else gpu_proc_now

                    rows.append(
                        {
                            "case_id": case_id,
                            "tag": tag,
                            "op": op,
                            "variant": variant,
                            "device": str(device_obj),
                            "backend": backend,
                            "iter": i,
                            "latency_ms": dt,
                            "rss_mb": rss_now,
                            "gpu_total_mem_mb": gpu_total_now,
                            "gpu_proc_mem_mb": gpu_proc_now,
                        }
                    )

            rss_after = _get_rss_mb()
            gpu_total_after = _query_nvidia_gpu_total_mem_mb()
            gpu_proc_after = _query_nvidia_proc_mem_mb(pid)
            out_np = out_last.detach().float().cpu().numpy()
            mm = _metrics(out_np, ref)
            ss = _stats(times_ms)
            summary_rows.append(
                {
                    "case_id": case_id,
                    "tag": tag,
                    "op": op,
                    "variant": variant,
                    "device": str(device_obj),
                    "backend": backend,
                    "size_bytes": 0,
                    "runs": int(runs),
                    "warmup": int(warmup),
                    "rss_mb_before": rss_before,
                    "rss_mb_peak": rss_peak,
                    "rss_mb_after": rss_after,
                    "gpu_total_mem_mb_before": gpu_total_before,
                    "gpu_total_mem_mb_peak": gpu_total_peak,
                    "gpu_total_mem_mb_after": gpu_total_after,
                    "gpu_proc_mem_mb_before": gpu_proc_before,
                    "gpu_proc_mem_mb_peak": gpu_proc_peak,
                    "gpu_proc_mem_mb_after": gpu_proc_after,
                    **mm,
                    **ss,
                }
            )
            print(
                f"[torch-fft] {case_id} mean={ss['mean_ms']:.4f}ms rel_l2={mm['rel_l2']:.3e} "
                f"snr={mm['snr_db']:.2f} rss_peak={rss_peak:.1f}MB",
                flush=True,
            )
        except Exception as exc:
            msg = f"{case_id} failed: {type(exc).__name__}: {exc}"
            failures.append(msg)
            print(f"[torch-fft][error] {msg}", flush=True)

    payload = {
        "meta": {
            "device": str(device_obj),
            "backend": backend,
            "warmup": int(warmup),
            "runs": int(runs),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "summary_rows": summary_rows,
        "raw_rows": rows,
        "failures": failures,
    }
    out = root / f"torch_fft_{backend}.json"
    _save_json(out, payload)
    print(f"[torch-fft] saved -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Torch native rFFT/iRFFT")
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    args = ap.parse_args()

    root = Path(args.output_root).resolve()
    for d in args.devices:
        if d.lower().startswith("cuda") and not torch.cuda.is_available():
            print("[torch-fft] skip cuda (not available)", flush=True)
            continue
        bench_device(root, d, args.warmup, args.runs)


if __name__ == "__main__":
    main()
