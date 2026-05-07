#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from ops import (
    IRFFTDFT,
    IRFFTMatFP16NoCast,
    IRFFTMatFP32,
    RFFTDFT,
    RFFTMatFP16NoCast,
    RFFTMatFP32,
    STFTConvBasisFP16NoCast,
    STFTConvBasisFP32,
    STFTOnnxDFT,
    STFTOnnxOp,
    iSTFTOldOLAConvFP32,
    iSTFTConvBasisFP16NoCast,
    iSTFTConvBasisFP32,
    iSTFTOnnxDFT,
)


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_inputs(n_fft: int, hop: int, batch: int, seconds: float, sr: int, seed: int):
    rng = np.random.default_rng(seed)
    samples = int(round(seconds * sr))
    wav = rng.standard_normal((batch, samples), dtype=np.float32)

    rfft_in = rng.standard_normal((batch, n_fft), dtype=np.float32)
    rfft_ref_t = torch.fft.rfft(torch.from_numpy(rfft_in), dim=1)
    rfft_ref = torch.stack([rfft_ref_t.real, rfft_ref_t.imag], dim=-1).cpu().numpy().astype(np.float32)

    irfft_in = rfft_ref.astype(np.float32)
    irfft_ref_t = torch.fft.irfft(torch.complex(torch.from_numpy(irfft_in[..., 0]), torch.from_numpy(irfft_in[..., 1])), n=n_fft, dim=1)
    irfft_ref = irfft_ref_t.cpu().numpy().astype(np.float32)

    stft_ref_c = np.fft.rfft(
        np.pad(wav, ((0, 0), (n_fft // 2, n_fft // 2))),
        n=n_fft,
        axis=1,
    )
    stft_ref = np.stack([stft_ref_c.real.astype(np.float32), stft_ref_c.imag.astype(np.float32)], axis=-1)

    win = torch.hann_window(n_fft)
    spec_t = torch.stft(
        torch.from_numpy(wav),
        n_fft=n_fft,
        hop_length=hop,
        window=win,
        return_complex=True,
        center=True,
        pad_mode="constant",
    )
    spec = torch.view_as_real(spec_t).numpy().astype(np.float32)

    return {
        "wav": wav,
        "rfft_in": rfft_in,
        "rfft_ref": rfft_ref,
        "irfft_in": irfft_in,
        "irfft_ref": irfft_ref,
        "stft_ref": stft_ref,
        "istft_in": spec,
        "istft_length": np.array([samples], dtype=np.int64),
    }


class _WithLength(torch.nn.Module):
    def __init__(self, m, length: int):
        super().__init__()
        self.m = m
        self.length = int(length)

    def forward(self, x):
        return self.m(x, self.length)


def main():
    ap = argparse.ArgumentParser(description="Export ONNX models for STFT/iSTFT/rFFT/iRFFT")
    ap.add_argument("--output_root", default="onnx_fft_bench/out")
    ap.add_argument("--n_fft", type=int, default=2048)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--sample_rate", type=int, default=44100)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260507)
    ap.add_argument("--opset", type=int, default=20)
    args = ap.parse_args()

    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    data = _make_inputs(args.n_fft, args.hop, args.batch, args.seconds, args.sample_rate, args.seed)
    np.save(root / "input_wav.npy", data["wav"])
    np.save(root / "input_rfft.npy", data["rfft_in"])
    np.save(root / "input_irfft.npy", data["irfft_in"])
    np.save(root / "input_istft.npy", data["istft_in"])
    np.save(root / "ref_rfft.npy", data["rfft_ref"])
    np.save(root / "ref_irfft.npy", data["irfft_ref"])

    win = torch.hann_window(args.n_fft)
    models = [
        ("rfft", "dft", RFFTDFT(args.n_fft).eval(), "input_rfft.npy", "ref_rfft.npy", "float32"),
        ("rfft", "mat_fp32", RFFTMatFP32(args.n_fft).eval(), "input_rfft.npy", "ref_rfft.npy", "float32"),
        ("rfft", "mat_fp16_nocast", RFFTMatFP16NoCast(args.n_fft).eval(), "input_rfft.npy", "ref_rfft.npy", "float16"),
        ("irfft", "dft", IRFFTDFT(args.n_fft).eval(), "input_irfft.npy", "ref_irfft.npy", "float32"),
        ("irfft", "mat_fp32", IRFFTMatFP32(args.n_fft).eval(), "input_irfft.npy", "ref_irfft.npy", "float32"),
        ("irfft", "mat_fp16_nocast", IRFFTMatFP16NoCast(args.n_fft).eval(), "input_irfft.npy", "ref_irfft.npy", "float16"),
        ("stft", "onnx", STFTOnnxOp(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(), "input_wav.npy", "", "float32"),
        ("stft", "onnx_dft_impl", STFTOnnxDFT(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(), "input_wav.npy", "", "float32"),
        ("stft", "conv_basis_fp32", STFTConvBasisFP32(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(), "input_wav.npy", "", "float32"),
        ("stft", "conv_basis_fp16_nocast", STFTConvBasisFP16NoCast(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(), "input_wav.npy", "", "float16"),
        (
            "istft",
            "onnx_dft",
            _WithLength(
                iSTFTOnnxDFT(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(),
                int(data["istft_length"][0]),
            ),
            "input_istft.npy",
            "",
            "float32",
        ),
        (
            "istft",
            "conv_basis_fp32",
            _WithLength(
                iSTFTConvBasisFP32(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(),
                int(data["istft_length"][0]),
            ),
            "input_istft.npy",
            "",
            "float32",
        ),
        (
            "istft",
            "conv_basis_fp16_nocast",
            _WithLength(
                iSTFTConvBasisFP16NoCast(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(),
                int(data["istft_length"][0]),
            ),
            "input_istft.npy",
            "",
            "float16",
        ),
        (
            "istft",
            "old_ola_conv",
            _WithLength(
                iSTFTOldOLAConvFP32(win_len=args.n_fft, win_hop=args.hop, fft_len=args.n_fft, window=win).eval(),
                int(data["istft_length"][0]),
            ),
            "input_istft.npy",
            "",
            "float32",
        ),
    ]

    exported: List[Dict[str, Any]] = []
    for op, variant, model, input_name, ref_name, input_dtype in models:
        sample_np = np.load(root / input_name)
        sample_np = sample_np.astype(np.float16 if input_dtype == "float16" else np.float32)
        sample = torch.from_numpy(sample_np)
        onnx_path = root / f"{op}_{variant}_opset{args.opset}.onnx"
        torch.onnx.export(
            model,
            (sample,),
            str(onnx_path),
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
            opset_version=args.opset,
        )
        if op in ("stft", "istft"):
            with torch.no_grad():
                ref = model(sample)
            ref_name = f"ref_{op}_{variant}.npy"
            np.save(root / ref_name, ref.detach().cpu().numpy().astype(np.float32))
        exported.append(
            {
                "op": op,
                "variant": variant,
                "tag": f"{op}_{variant}",
                "path": str(onnx_path),
                "size_bytes": int(onnx_path.stat().st_size),
                "input_path": str(root / input_name),
                "input_dtype": input_dtype,
                "ref_path": str(root / ref_name) if ref_name else "",
            }
        )
        print(f"[export] {op}_{variant} -> {onnx_path}", flush=True)

    _save_json(
        root / "export_meta.json",
        {
            "meta": {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "n_fft": int(args.n_fft),
                "hop": int(args.hop),
                "sample_rate": int(args.sample_rate),
                "seconds": float(args.seconds),
                "batch": int(args.batch),
                "seed": int(args.seed),
                "opset": int(args.opset),
                "torch_version": torch.__version__,
                "python": os.sys.version,
            },
            "models": exported,
        },
    )
    print(f"[export] meta -> {root / 'export_meta.json'}", flush=True)


if __name__ == "__main__":
    main()

