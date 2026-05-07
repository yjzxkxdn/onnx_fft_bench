#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import ctypes
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from ctypes import wintypes

from ops import (
    STFTConvBasisFP16NoCast,
    STFTConvBasisFP32,
    STFTOnnxOp,
    iSTFTOldOLAConvFP32,
    iSTFTConvBasisFP16NoCast,
    iSTFTConvBasisFP32,
    iSTFTOnnxDFT,
)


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


def _module_bytes(m: torch.nn.Module) -> int:
    total = 0
    for t in list(m.parameters()) + list(m.buffers()):
        total += int(t.numel() * t.element_size())
    return total


def _build_models(n_fft: int, hop: int, samples: int) -> List[Tuple[str, str, torch.nn.Module, str, str, str]]:
    win = torch.hann_window(n_fft)

    class _WithLength(torch.nn.Module):
        def __init__(self, m, length: int):
            super().__init__()
            self.m = m
            self.length = int(length)

        def forward(self, x):
            return self.m(x, self.length)

    return [
        ("stft", "onnx", STFTOnnxOp(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(), "input_wav.npy", "ref_stft_onnx.npy", "float32"),
        (
            "stft",
            "conv_basis_fp32",
            STFTConvBasisFP32(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(),
            "input_wav.npy",
            "ref_stft_conv_basis_fp32.npy",
            "float32",
        ),
        (
            "stft",
            "conv_basis_fp16_nocast",
            STFTConvBasisFP16NoCast(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(),
            "input_wav.npy",
            "ref_stft_conv_basis_fp16_nocast.npy",
            "float16",
        ),
        (
            "istft",
            "onnx_dft",
            _WithLength(iSTFTOnnxDFT(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(), samples),
            "input_istft.npy",
            "ref_istft_onnx_dft.npy",
            "float32",
        ),
        (
            "istft",
            "conv_basis_fp32",
            _WithLength(iSTFTConvBasisFP32(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(), samples),
            "input_istft.npy",
            "ref_istft_conv_basis_fp32.npy",
            "float32",
        ),
        (
            "istft",
            "conv_basis_fp16_nocast",
            _WithLength(iSTFTConvBasisFP16NoCast(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(), samples),
            "input_istft.npy",
            "ref_istft_conv_basis_fp16_nocast.npy",
            "float16",
        ),
        (
            "istft",
            "old_ola_conv",
            _WithLength(iSTFTOldOLAConvFP32(win_len=n_fft, win_hop=hop, fft_len=n_fft, window=win).eval(), samples),
            "input_istft.npy",
            "ref_istft_old_ola_conv.npy",
            "float32",
        ),
    ]


def bench_device(root: Path, device: str, warmup: int, runs: int) -> None:
    meta = json.loads((root / "export_meta.json").read_text(encoding="utf-8"))
    n_fft = int(meta["meta"]["n_fft"])
    hop = int(meta["meta"]["hop"])
    samples = int(round(float(meta["meta"]["seconds"]) * int(meta["meta"]["sample_rate"])))
    models = _build_models(n_fft=n_fft, hop=hop, samples=samples)

    device_obj = torch.device(device)
    backend = "cuda" if device_obj.type == "cuda" else "cpu"
    pid = os.getpid()
    rows = []
    summary_rows = []
    failures = []

    for op, variant, model, input_name, ref_name, input_dtype in models:
        tag = f"{op}_{variant}"
        case_id = f"torch::{tag}::{backend}"
        try:
            model = model.to(device_obj)
            np_in = np.load(root / input_name).astype(np.float16 if input_dtype == "float16" else np.float32)
            x = torch.from_numpy(np_in).to(device_obj)
            ref = np.load(root / ref_name).astype(np.float32)

            rss_before = _get_rss_mb()
            gpu_total_before = _query_nvidia_gpu_total_mem_mb()
            gpu_proc_before = _query_nvidia_proc_mem_mb(pid)
            if device_obj.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device_obj)

            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(x)
                if device_obj.type == "cuda":
                    torch.cuda.synchronize()

                times_ms: List[float] = []
                out_last = None
                rss_peak = _get_rss_mb()
                gpu_total_peak = _query_nvidia_gpu_total_mem_mb()
                gpu_proc_peak = _query_nvidia_proc_mem_mb(pid)
                for i in range(1, runs + 1):
                    t0 = time.perf_counter()
                    y = model(x)
                    if device_obj.type == "cuda":
                        torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0
                    out_last = y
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
            size_bytes = _module_bytes(model)
            summary_rows.append(
                {
                    "case_id": case_id,
                    "tag": tag,
                    "op": op,
                    "variant": variant,
                    "device": str(device_obj),
                    "backend": backend,
                    "input_dtype": input_dtype,
                    "size_bytes": int(size_bytes),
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
                f"[torch] {case_id} mean={ss['mean_ms']:.4f}ms rel_l2={mm['rel_l2']:.3e} "
                f"snr={mm['snr_db']:.2f} rss_peak={rss_peak:.1f}MB gpu_peak={gpu_proc_peak:.1f}MB",
                flush=True,
            )
        except Exception as exc:
            msg = f"{case_id} failed: {type(exc).__name__}: {exc}"
            failures.append(msg)
            print(f"[torch][error] {msg}", flush=True)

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
    out = root / f"torch_{backend}.json"
    _save_json(out, payload)
    print(f"[torch] saved -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Torch STFT/iSTFT variants")
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    args = ap.parse_args()

    root = Path(args.output_root).resolve()
    for d in args.devices:
        if d.lower().startswith("cuda") and not torch.cuda.is_available():
            print("[torch] skip cuda (not available)", flush=True)
            continue
        bench_device(root, d, args.warmup, args.runs)


if __name__ == "__main__":
    main()
