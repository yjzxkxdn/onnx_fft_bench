# ONNX FFT Bench: STFT / iSTFT / rFFT / iRFFT

这个目录提供一套统一工程，用于比较以下算子在不同实现上的：
- 模型体积
- 推理速度
- 数值精度
- 内存/显存占用

包含算子：
- `stft`
- `istft`
- `rfft`
- `irfft`

## 实现版本

### STFT
- `stft_onnx`：ONNX 原生 `STFT` 算子路径
- `stft_conv_basis_fp32`：卷积基实现（FP32）
- `stft_conv_basis_fp16_nocast`：FP16 权重 + FP16 输入（图中不插 `Cast`）
- `stft_onnx_dft_impl`：分帧卷积 + ONNX `DFT`（主要用于分析，不建议默认对外）

### iSTFT
- `istft_onnx_dft`：ONNX `DFT` 实现
- `istft_conv_basis_fp32`：卷积基实现（FP32 + polyphase OLA）
- `istft_conv_basis_fp16_nocast`：FP16 权重 + FP16 输入（无 `Cast`）
- `istft_old_ola_conv`：hnsep最旧版（含 OLA 反卷积恒等核）

### rFFT / iRFFT
- `rfft_dft` / `irfft_dft`：ONNX `DFT` 路径
- `rfft_mat_fp32` / `irfft_mat_fp32`：矩阵实现（FP32）
- `rfft_mat_fp16_nocast` / `irfft_mat_fp16_nocast`：FP16 版本（无 `Cast`）

说明：
- 从当前版本开始，`variant/tag` 已切换为中性命名，不再兼容旧版 `fast_conv*` 结果文件命名。

## 文件说明

- `ops.py`：实现与 ONNX symbolic
- `export_onnx.py`：导出 ONNX + 生成输入与参考输出
- `benchmark_onnx.py`：ONNX Runtime 基准（CPU/CUDA/DML）
- `benchmark_torch.py`：Torch 的 STFT/iSTFT 基准（CPU/CUDA）
- `benchmark_torch_fft.py`：Torch 的 rFFT/iRFFT 基准（CPU/CUDA）

## 调用方式

### 1) 导出 ONNX（推荐配置）

```bash
conda run -n <onnx_env> python onnx_fft_bench/export_onnx.py `
  --output_root onnx_fft_bench/out_big_20260507 `
  --n_fft 2048 --hop 512 --sample_rate 44100 --seconds 20 --batch 16 --seed 20260507 --opset 20
```

说明：
- `rfft/irfft` 输入固定是 `n_fft=2048`，`seconds` 只影响 `stft/istft` 的波形长度。


### 2) ONNX Runtime 基准（CPU + CUDA）

```bash
conda run -n <onnx_env> python onnx_fft_bench/benchmark_onnx.py `
  --output_root onnx_fft_bench/out_big_20260507 `
  --providers CPUExecutionProvider CUDAExecutionProvider `
  --warmup 2 --runs 10 --cuda_dll_hint
```

### 3) ONNX Runtime 基准（DML）

```bash
conda run -n <dml_env> python onnx_fft_bench/benchmark_onnx.py `
  --output_root onnx_fft_bench/out_big_20260507 `
  --providers DmlExecutionProvider `
  --warmup 2 --runs 10
```

### 4) Torch 基准（STFT / iSTFT，CPU + CUDA）

```bash
conda run -n <torch_env> python onnx_fft_bench/benchmark_torch.py `
  --output_root onnx_fft_bench/out_big_20260507 `
  --devices cpu cuda `
  --warmup 2 --runs 10
```

### 5) Torch 基准（rFFT / iRFFT，CPU + CUDA）

```bash
conda run -n <torch_env> python onnx_fft_bench/benchmark_torch_fft.py `
  --output_root onnx_fft_bench/out_big_20260507 `
  --devices cpu cuda `
  --warmup 2 --runs 10
```

## 基准结果摘录


### rFFT 对比

| Backend | Runtime | 实现 | 大小(MB) | 平均耗时(ms) | rel_l2 | SNR(dB) | RSS峰值(MB) |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | ONNX | rfft_dft | 0.001 | 2.523 | 5.13e-7 | 125.79 | 443.5 |
| CPU | ONNX | rfft_mat_fp32 | 16.016 | 1.329 | 9.68e-5 | 80.28 | 466.6 |
| CPU | ONNX | rfft_mat_fp16_nocast | 8.009 | 0.705 | 3.47e-4 | 69.18 | 467.2 |
| CPU | Torch | rfft_torch | 0.000 | 0.477 | 0.00 | 270.12 | 422.8 |
| CUDA | ONNX | rfft_dft | 0.001 | 2.226 | 5.13e-7 | 125.79 | 269.2 |
| CUDA | ONNX | rfft_mat_fp32 | 16.016 | 0.729 | 9.68e-5 | 80.28 | 355.5 |
| CUDA | ONNX | rfft_mat_fp16_nocast | 8.009 | 0.730 | 3.47e-4 | 69.18 | 563.7 |
| CUDA | Torch | rfft_torch | 0.000 | 0.475 | 2.09e-7 | 133.58 | 538.7 |
| DML | ONNX | rfft_dft | 0.001 | 0.729 | 4.97e-7 | 126.07 | 129.3 |
| DML | ONNX | rfft_mat_fp32 | 16.016 | 0.993 | 9.68e-5 | 80.28 | 243.4 |
| DML | ONNX | rfft_mat_fp16_nocast | 8.009 | 1.652 | 3.47e-4 | 69.18 | 270.4 |

### iRFFT 对比

| Backend | Runtime | 实现 | 大小(MB) | 平均耗时(ms) | rel_l2 | SNR(dB) | RSS峰值(MB) |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | ONNX | irfft_dft | 0.010 | 2.256 | 2.43e-7 | 132.28 | 451.8 |
| CPU | ONNX | irfft_mat_fp32 | 15.995 | 1.158 | 9.64e-5 | 80.32 | 468.0 |
| CPU | ONNX | irfft_mat_fp16_nocast | 7.999 | 1.231 | 3.49e-4 | 69.13 | 468.5 |
| CPU | Torch | irfft_torch | 0.000 | 0.407 | 0.00 | 240.01 | 424.0 |
| CUDA | ONNX | irfft_dft | 0.010 | 4.278 | 2.43e-7 | 132.28 | 569.1 |
| CUDA | ONNX | irfft_mat_fp32 | 15.995 | 1.281 | 9.64e-5 | 80.32 | 583.0 |
| CUDA | ONNX | irfft_mat_fp16_nocast | 7.999 | 1.099 | 5.12e-4 | 65.81 | 588.3 |
| CUDA | Torch | irfft_torch | 0.000 | 0.573 | 1.93e-7 | 134.31 | 553.6 |
| DML | ONNX | irfft_dft | 0.010 | 1.147 | 3.66e-7 | 128.72 | 281.0 |
| DML | ONNX | irfft_mat_fp32 | 15.995 | 1.339 | 9.64e-5 | 80.32 | 307.8 |
| DML | ONNX | irfft_mat_fp16_nocast | 7.999 | 1.270 | 4.64e-4 | 66.66 | 312.8 |

### STFT 对比

| Backend | Runtime | 实现 | 大小(MB) | 平均耗时(ms) | rel_l2 | SNR(dB) | RSS峰值(MB) |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | ONNX | stft_onnx | 0.010 | 422.232 | 5.12e-7 | 125.81 | 509.8 |
| CPU | ONNX | stft_conv_basis_fp32 | 16.019 | 67.056 | 8.34e-7 | 121.58 | 711.0 |
| CPU | ONNX | stft_conv_basis_fp16_nocast | 8.011 | 63.849 | 1.43e-5 | 96.91 | 606.1 |
| CPU | Torch | stft_onnx | 0.008 | 5.253 | 0.00 | 265.84 | 611.9 |
| CPU | Torch | stft_conv_basis_fp32 | 16.016 | 42.193 | 0.00 | 265.84 | 630.1 |
| CPU | Torch | stft_conv_basis_fp16_nocast | 8.008 | 3150.574 | 0.00 | 265.84 | 594.1 |
| CUDA | ONNX | stft_onnx | 0.010 | 241.140 | 5.12e-7 | 125.81 | 1002.2 |
| CUDA | ONNX | stft_conv_basis_fp32 | 16.019 | 72.857 | 2.81e-4 | 71.01 | 1120.5 |
| CUDA | ONNX | stft_conv_basis_fp16_nocast | 8.011 | 39.189 | 1.21e-4 | 78.34 | 1126.4 |
| CUDA | Torch | stft_onnx | 0.008 | 1.322 | 2.17e-7 | 133.27 | 758.2 |
| CUDA | Torch | stft_conv_basis_fp32 | 16.016 | 57.752 | 2.81e-4 | 71.01 | 808.3 |
| CUDA | Torch | stft_conv_basis_fp16_nocast | 8.008 | 5.678 | 4.48e-5 | 86.97 | 834.2 |
| DML | ONNX | stft_onnx | 0.010 | 10.614 | 4.99e-7 | 126.03 | 386.2 |
| DML | ONNX | stft_conv_basis_fp32 | 16.019 | 14.927 | 0.00 | 265.84 | 400.8 |
| DML | ONNX | stft_conv_basis_fp16_nocast | 8.011 | 9.024 | 2.32e-3 | 52.68 | 420.3 |

### iSTFT 对比（含 old OLA）

| Backend | Runtime | 实现 | 大小(MB) | 平均耗时(ms) | rel_l2 | SNR(dB) | RSS峰值(MB) |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | ONNX | istft_onnx_dft | 0.041 | 1172.788 | 2.02e-7 | 133.87 | 719.4 |
| CPU | ONNX | istft_conv_basis_fp32 | 16.037 | 110.231 | 1.96e-7 | 134.17 | 739.7 |
| CPU | ONNX | istft_conv_basis_fp16_nocast | 8.025 | 91.591 | 5.35e-4 | 65.43 | 605.6 |
| CPU | ONNX | istft_old_ola_conv | 32.028 | 117.635 | 1.96e-7 | 134.17 | 622.0 |
| CPU | Torch | istft_onnx_dft | 0.016 | 27.912 | 0.00 | 240.00 | 750.3 |
| CPU | Torch | istft_conv_basis_fp32 | 16.023 | 68.628 | 0.00 | 240.00 | 754.4 |
| CPU | Torch | istft_conv_basis_fp16_nocast | 8.012 | 1790.160 | 0.00 | 240.00 | 569.6 |
| CPU | Torch | istft_old_ola_conv | 32.023 | 76.492 | 0.00 | 240.00 | 600.6 |
| CUDA | ONNX | istft_onnx_dft | 0.041 | 498.988 | 2.02e-7 | 133.87 | 1200.0 |
| CUDA | ONNX | istft_conv_basis_fp32 | 16.037 | 184.852 | 1.43e-4 | 76.92 | 1137.1 |
| CUDA | ONNX | istft_conv_basis_fp16_nocast | 8.025 | 21.446 | 4.44e-4 | 67.06 | 1132.0 |
| CUDA | ONNX | istft_old_ola_conv | 32.028 | 235.641 | 1.85e-4 | 74.68 | 1150.3 |
| CUDA | Torch | istft_onnx_dft | 0.016 | 2.811 | 1.23e-7 | 138.22 | 904.8 |
| CUDA | Torch | istft_conv_basis_fp32 | 16.023 | 4.992 | 5.89e-7 | 124.60 | 929.4 |
| CUDA | Torch | istft_conv_basis_fp16_nocast | 8.012 | 5.345 | 4.42e-4 | 67.09 | 896.2 |
| CUDA | Torch | istft_old_ola_conv | 32.023 | 5.326 | 5.90e-7 | 124.58 | 888.4 |
| DML | ONNX | istft_onnx_dft | 0.041 | 12.987 | 3.00e-7 | 130.45 | 424.2 |
| DML | ONNX | istft_conv_basis_fp16_nocast | 8.025 | 110.956 | 5.35e-4 | 65.43 | 348.6 |
| DML | ONNX | istft_old_ola_conv | 32.028 | 249.877 | 1.96e-7 | 134.17 | 372.7 |
