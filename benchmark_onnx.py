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


def _provider_short(provider: str) -> str:
    p = provider.lower()
    if "cuda" in p:
        return "cuda"
    if "dml" in p:
        return "dml"
    return "cpu"


def _enable_cuda_dll_hint_if_possible() -> str:
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        return f"enabled:{torch_lib}"
    except Exception as exc:
        return f"failed:{type(exc).__name__}:{exc}"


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


def bench_provider(root: Path, provider: str, warmup: int, runs: int, cuda_dll_hint: bool):
    import onnxruntime as ort

    meta = json.loads((root / "export_meta.json").read_text(encoding="utf-8"))
    hint = _enable_cuda_dll_hint_if_possible() if cuda_dll_hint else "disabled"
    pshort = _provider_short(provider)
    rows = []
    summary_rows = []
    failures = []
    pid = os.getpid()

    for m in meta["models"]:
        x = np.load(m["input_path"]).astype(np.float16 if m["input_dtype"] == "float16" else np.float32)
        ref = np.load(m["ref_path"]).astype(np.float32)
        case_id = f"onnx::{m['tag']}::{pshort}"
        try:
            rss_before = _get_rss_mb()
            gpu_total_before = _query_nvidia_gpu_total_mem_mb()
            gpu_proc_before = _query_nvidia_proc_mem_mb(pid)
            so = ort.SessionOptions()
            if provider != "CPUExecutionProvider":
                so.enable_mem_pattern = False
                so.enable_cpu_mem_arena = False
            sess = ort.InferenceSession(m["path"], sess_options=so, providers=[provider])
            in_name = sess.get_inputs()[0].name
            for _ in range(warmup):
                sess.run(None, {in_name: x})

            times_ms = []
            out_last = None
            rss_peak = _get_rss_mb()
            gpu_total_peak = _query_nvidia_gpu_total_mem_mb()
            gpu_proc_peak = _query_nvidia_proc_mem_mb(pid)
            for i in range(1, runs + 1):
                t0 = time.perf_counter()
                out = sess.run(None, {in_name: x})[0]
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
                        "tag": m["tag"],
                        "op": m["op"],
                        "variant": m["variant"],
                        "provider": provider,
                        "backend": pshort,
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

            mm = _metrics(out_last, ref)
            ss = _stats(times_ms)
            summary_rows.append(
                {
                    "case_id": case_id,
                    "tag": m["tag"],
                    "op": m["op"],
                    "variant": m["variant"],
                    "provider": provider,
                    "backend": pshort,
                    "input_dtype": m["input_dtype"],
                    "size_bytes": int(m["size_bytes"]),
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
                f"[bench] {case_id} mean={ss['mean_ms']:.4f}ms rel_l2={mm['rel_l2']:.3e} "
                f"snr={mm['snr_db']:.2f} rss_peak={rss_peak:.1f}MB gpu_peak={gpu_proc_peak:.1f}MB",
                flush=True,
            )
        except Exception as exc:
            msg = f"{case_id} failed: {type(exc).__name__}: {exc}"
            failures.append(msg)
            print(f"[bench][error] {msg}", flush=True)

    payload = {
        "meta": {
            "provider": provider,
            "provider_short": pshort,
            "warmup": int(warmup),
            "runs": int(runs),
            "cuda_dll_hint": hint,
            "onnxruntime_version": ort.__version__,
            "available_providers": ort.get_available_providers(),
        },
        "summary_rows": summary_rows,
        "raw_rows": rows,
        "failures": failures,
    }
    out = root / f"onnx_{pshort}.json"
    _save_json(out, payload)
    print(f"[bench] saved -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Benchmark ONNX for STFT/iSTFT/rFFT/iRFFT")
    ap.add_argument("--output_root", default="onnx_fft_bench/out")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--cuda_dll_hint", action="store_true")
    ap.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"],
        help="Providers to benchmark in order, e.g. CPUExecutionProvider CUDAExecutionProvider DmlExecutionProvider",
    )
    args = ap.parse_args()

    root = Path(args.output_root).resolve()
    for provider in args.providers:
        bench_provider(root, provider, args.warmup, args.runs, args.cuda_dll_hint)


if __name__ == "__main__":
    main()

