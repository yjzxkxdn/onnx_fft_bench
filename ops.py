import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.onnx import symbolic_helper


def _to_dtype(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if x.dtype == dtype:
        return x
    return x.to(dtype=dtype)


def _build_dft_basis(n_fft: int, n_freq: Optional[int] = None):
    if n_freq is None:
        n_freq = n_fft
    k = torch.arange(n_freq, dtype=torch.float32)[:, None]
    n = torch.arange(n_fft, dtype=torch.float32)[None, :]
    ang = 2.0 * math.pi * k * n / float(n_fft)
    return torch.cos(ang), torch.sin(ang)


class RFFTMatFP32(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = int(n_fft)
        self.n_bins = self.n_fft // 2 + 1
        cos, sin = _build_dft_basis(self.n_fft, self.n_bins)
        self.register_buffer("cos_basis", cos, persistent=False)
        self.register_buffer("sin_basis", sin, persistent=False)

    def forward(self, x):
        real = F.linear(x, self.cos_basis)
        imag = -F.linear(x, self.sin_basis)
        return torch.stack([real, imag], dim=-1)


class RFFTMatFP16NoCast(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = int(n_fft)
        self.n_bins = self.n_fft // 2 + 1
        cos, sin = _build_dft_basis(self.n_fft, self.n_bins)
        self.register_buffer("cos_basis", cos.to(torch.float16), persistent=False)
        self.register_buffer("sin_basis", sin.to(torch.float16), persistent=False)

    def forward(self, x):
        x = _to_dtype(x, self.cos_basis.dtype)
        real = F.linear(x, self.cos_basis)
        imag = -F.linear(x, self.sin_basis)
        return torch.stack([real, imag], dim=-1)


class IRFFTMatFP32(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = int(n_fft)
        self.n_bins = self.n_fft // 2 + 1
        assert self.n_fft % 2 == 0, "IRFFTMatFP32 assumes even n_fft"
        k = torch.arange(1, self.n_bins - 1, dtype=torch.float32)[:, None]
        n = torch.arange(self.n_fft, dtype=torch.float32)[None, :]
        ang = 2.0 * math.pi * k * n / float(self.n_fft)
        self.register_buffer("cos_mid_t", torch.cos(ang).transpose(0, 1), persistent=False)
        self.register_buffer("sin_mid_t", torch.sin(ang).transpose(0, 1), persistent=False)
        sign = torch.where((torch.arange(self.n_fft) % 2) == 0, 1.0, -1.0).to(torch.float32)
        self.register_buffer("nyquist_sign", sign, persistent=False)

    def forward(self, x):
        x0 = x[:, 0, 0]
        xny = x[:, -1, 0]
        xr = x[:, 1:-1, 0]
        xi = x[:, 1:-1, 1]
        mid = 2.0 * (F.linear(xr, self.cos_mid_t) - F.linear(xi, self.sin_mid_t))
        out = x0[:, None] + xny[:, None] * self.nyquist_sign[None, :] + mid
        return out / float(self.n_fft)


class IRFFTMatFP16NoCast(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = int(n_fft)
        self.n_bins = self.n_fft // 2 + 1
        assert self.n_fft % 2 == 0, "IRFFTMatFP16NoCast assumes even n_fft"
        k = torch.arange(1, self.n_bins - 1, dtype=torch.float32)[:, None]
        n = torch.arange(self.n_fft, dtype=torch.float32)[None, :]
        ang = 2.0 * math.pi * k * n / float(self.n_fft)
        self.register_buffer("cos_mid_t", torch.cos(ang).transpose(0, 1).to(torch.float16), persistent=False)
        self.register_buffer("sin_mid_t", torch.sin(ang).transpose(0, 1).to(torch.float16), persistent=False)
        sign = torch.where((torch.arange(self.n_fft) % 2) == 0, 1.0, -1.0).to(torch.float32)
        self.register_buffer("nyquist_sign", sign.to(torch.float16), persistent=False)

    def forward(self, x):
        x = _to_dtype(x, self.cos_mid_t.dtype)
        x0 = x[:, 0, 0]
        xny = x[:, -1, 0]
        xr = x[:, 1:-1, 0]
        xi = x[:, 1:-1, 1]
        mid = 2.0 * (F.linear(xr, self.cos_mid_t) - F.linear(xi, self.sin_mid_t))
        out = x0[:, None] + xny[:, None] * self.nyquist_sign[None, :] + mid
        return out / x.new_tensor(float(self.n_fft))


def _opset_version(g):
    opset = getattr(g, "opset", None)
    if callable(opset):
        opset = opset()
    if opset is None:
        opset = getattr(symbolic_helper, "_export_onnx_opset_version", None)
    return int(opset) if opset is not None else 17


def _dft_node(g, x, n_fft: int, axis: int, inverse: int, onesided: int):
    length = g.op("Constant", value_t=torch.tensor(int(n_fft), dtype=torch.int64))
    opset = _opset_version(g)
    if opset >= 20:
        axis_c = g.op("Constant", value_t=torch.tensor(int(axis), dtype=torch.int64))
        return g.op("DFT", x, length, axis_c, inverse_i=int(inverse), onesided_i=int(onesided))
    return g.op("DFT", x, length, axis_i=int(axis), inverse_i=int(inverse), onesided_i=int(onesided))


class _RFFTDFT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n_fft):
        return torch.view_as_real(torch.fft.rfft(x, n=int(n_fft)))

    @staticmethod
    def symbolic(g, x, n_fft):
        n_fft = symbolic_helper._get_const(n_fft, "i", "n_fft")
        x3 = g.op("Unsqueeze", x, g.op("Constant", value_t=torch.tensor([2], dtype=torch.int64)))
        zero = g.op("Constant", value_t=torch.tensor(0.0, dtype=torch.float32))
        imag = g.op("Mul", x3, zero)
        xc = g.op("Concat", x3, imag, axis_i=2)
        return _dft_node(g, xc, n_fft, axis=1, inverse=0, onesided=1)


class _IRFFTDFT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n_fft):
        return torch.fft.irfft(torch.view_as_complex(x), n=int(n_fft))

    @staticmethod
    def symbolic(g, x, n_fft):
        n_fft = int(symbolic_helper._get_const(n_fft, "i", "n_fft"))
        n_bins = n_fft // 2 + 1
        starts0 = g.op("Constant", value_t=torch.tensor([0], dtype=torch.int64))
        starts1 = g.op("Constant", value_t=torch.tensor([1], dtype=torch.int64))
        end_c1 = g.op("Constant", value_t=torch.tensor([1], dtype=torch.int64))
        end_c2 = g.op("Constant", value_t=torch.tensor([2], dtype=torch.int64))
        end_mid = g.op("Constant", value_t=torch.tensor([n_bins - 1], dtype=torch.int64))
        end_ny = g.op("Constant", value_t=torch.tensor([n_bins], dtype=torch.int64))
        axes1 = g.op("Constant", value_t=torch.tensor([1], dtype=torch.int64))
        axes2 = g.op("Constant", value_t=torch.tensor([2], dtype=torch.int64))
        steps1 = g.op("Constant", value_t=torch.tensor([1], dtype=torch.int64))
        dc = g.op("Slice", x, starts0, starts1, axes1, steps1)
        mid = g.op("Slice", x, starts1, end_mid, axes1, steps1)
        ny = g.op("Slice", x, g.op("Constant", value_t=torch.tensor([n_bins - 1], dtype=torch.int64)), end_ny, axes1, steps1)
        rev_idx = g.op("Constant", value_t=torch.arange(n_bins - 3, -1, -1, dtype=torch.int64))
        mid_rev = g.op("Gather", mid, rev_idx, axis_i=1)
        mid_rev_real = g.op("Slice", mid_rev, starts0, end_c1, axes2, steps1)
        mid_rev_imag = g.op("Neg", g.op("Slice", mid_rev, starts1, end_c2, axes2, steps1))
        rev_full = g.op("Concat", mid_rev_real, mid_rev_imag, axis_i=2)
        full = g.op("Concat", dc, mid, ny, rev_full, axis_i=1)
        time_c = _dft_node(g, full, n_fft, axis=1, inverse=1, onesided=0)
        zero = g.op("Constant", value_t=torch.tensor([0], dtype=torch.int64))
        real3 = g.op("Gather", time_c, zero, axis_i=2)
        return g.op("Squeeze", real3, g.op("Constant", value_t=torch.tensor([2], dtype=torch.int64)))


class RFFTDFT(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = int(n_fft)

    def forward(self, x):
        return _RFFTDFT.apply(x, self.n_fft)


class IRFFTDFT(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = int(n_fft)

    def forward(self, x):
        return _IRFFTDFT.apply(x, self.n_fft)


class STFTConvBasisFP32(nn.Module):
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None):
        super().__init__()
        assert fft_len >= win_len
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.pad_amount = self.fft_len // 2
        self.n_bins = self.fft_len // 2 + 1
        if window is None:
            window = torch.hann_window(self.win_len)
        if self.win_len < self.fft_len:
            left_pad = (self.fft_len - self.win_len) // 2
            right_pad = left_pad + (self.fft_len - self.win_len) % 2
            window = F.pad(window, (left_pad, right_pad))
        basis = torch.fft.rfft(torch.eye(self.fft_len))
        real = basis.real.transpose(0, 1)
        imag = basis.imag.transpose(0, 1)
        kernel = torch.cat([real, imag], dim=0)[:, None, :]
        kernel = kernel * window[None, None, :]
        self.register_buffer("kernel", kernel, persistent=False)

    def forward(self, x):
        x = x[:, None, :]
        x = F.pad(x, (self.pad_amount, self.pad_amount))
        out = F.conv1d(x, self.kernel, stride=self.win_hop)
        real = out[:, :self.n_bins, :]
        imag = out[:, self.n_bins:, :]
        return torch.stack([real, imag], dim=-1)


class STFTConvBasisFP16NoCast(nn.Module):
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None):
        super().__init__()
        assert fft_len >= win_len
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.pad_amount = self.fft_len // 2
        self.n_bins = self.fft_len // 2 + 1
        if window is None:
            window = torch.hann_window(self.win_len)
        if self.win_len < self.fft_len:
            left_pad = (self.fft_len - self.win_len) // 2
            right_pad = left_pad + (self.fft_len - self.win_len) % 2
            window = F.pad(window, (left_pad, right_pad))
        basis = torch.fft.rfft(torch.eye(self.fft_len))
        real = basis.real.transpose(0, 1)
        imag = basis.imag.transpose(0, 1)
        kernel = torch.cat([real, imag], dim=0)[:, None, :]
        kernel = (kernel * window[None, None, :]).to(torch.float16)
        self.register_buffer("kernel", kernel, persistent=False)

    def forward(self, x):
        x = _to_dtype(x, self.kernel.dtype)
        x = x[:, None, :]
        x = F.pad(x, (self.pad_amount, self.pad_amount))
        out = F.conv1d(x, self.kernel, stride=self.win_hop)
        real = out[:, :self.n_bins, :]
        imag = out[:, self.n_bins:, :]
        return torch.stack([real, imag], dim=-1)


class _STFTOnnxOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, hop_length, window, n_fft):
        y = torch.stft(
            x,
            n_fft=int(n_fft),
            hop_length=int(hop_length),
            window=window,
            return_complex=False,
            center=False,
            pad_mode="constant",
        )
        return y.permute(0, 2, 1, 3)

    @staticmethod
    def symbolic(g, x, hop_length, window, n_fft):
        hop_length = symbolic_helper._get_const(hop_length, "i", "hop_length")
        n_fft = symbolic_helper._get_const(n_fft, "i", "n_fft")
        hop_c = g.op("Constant", value_t=torch.tensor(hop_length, dtype=torch.int64))
        nfft_c = g.op("Constant", value_t=torch.tensor(n_fft, dtype=torch.int64))
        return g.op("STFT", x, hop_c, window, nfft_c, onesided_i=1)


class STFTOnnxOp(nn.Module):
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None):
        super().__init__()
        assert fft_len >= win_len
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.pad_amount = self.fft_len // 2
        if window is None:
            window = torch.hann_window(self.win_len)
        if self.win_len < self.fft_len:
            left_pad = (self.fft_len - self.win_len) // 2
            right_pad = left_pad + (self.fft_len - self.win_len) % 2
            window = F.pad(window, (left_pad, right_pad))
        self.register_buffer("window", window, persistent=False)

    def forward(self, x):
        x = F.pad(x, (self.pad_amount, self.pad_amount))
        return _STFTOnnxOp.apply(x, self.win_hop, self.window, self.fft_len)


class STFTOnnxDFT(nn.Module):
    """STFT via framing-conv + ONNX DFT op (through RFFTDFT symbolic)."""

    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None):
        super().__init__()
        assert fft_len >= win_len
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.pad_amount = self.fft_len // 2
        self.n_bins = self.fft_len // 2 + 1
        if window is None:
            window = torch.hann_window(self.win_len)
        if self.win_len < self.fft_len:
            left_pad = (self.fft_len - self.win_len) // 2
            right_pad = left_pad + (self.fft_len - self.win_len) % 2
            window = F.pad(window, (left_pad, right_pad))
        eye = torch.eye(self.fft_len, dtype=torch.float32)
        gather_kernel = (eye * window[None, :])[:, None, :]  # [N,1,N]
        self.register_buffer("gather_kernel", gather_kernel, persistent=False)
        self.rfft = RFFTDFT(self.fft_len)

    def forward(self, x):
        x = x[:, None, :]
        x = F.pad(x, (self.pad_amount, self.pad_amount))
        frames = F.conv1d(x, self.gather_kernel, stride=self.win_hop)  # [B,N,F]
        b, _, f = frames.shape
        frames2 = frames.transpose(1, 2).reshape(b * f, self.fft_len)  # [B*F,N]
        spec = self.rfft(frames2)  # [B*F, Nb, 2]
        spec = spec.reshape(b, f, self.n_bins, 2).permute(0, 2, 1, 3).contiguous()
        return spec


class iSTFTConvBasisFP32(nn.Module):
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None, win_sqrt=False):
        super().__init__()
        assert fft_len >= win_len
        assert fft_len % win_hop == 0
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.n_phase = self.fft_len // self.win_hop
        self.pad_amount = self.fft_len // 2
        if window is None:
            window = torch.hann_window(win_len)
        self._init_kernel(window, win_sqrt=bool(win_sqrt), weight_dtype=torch.float32)

    def _init_kernel(self, window, win_sqrt: bool, weight_dtype: torch.dtype):
        tmp = torch.fft.rfft(torch.eye(self.fft_len))
        fft_kernel = torch.stack([tmp.real, tmp.imag], dim=2)
        fft_kernel = torch.cat((fft_kernel[:, :, 0], fft_kernel[:, :, 1]), dim=1)
        ifft_kernel = torch.pinverse(fft_kernel)[:, None, :]
        left_pad = (self.fft_len - self.win_len) // 2
        right_pad = left_pad + (self.fft_len - self.win_len) % 2
        window = F.pad(window, (left_pad, right_pad))
        if win_sqrt:
            self.register_buffer("norm_window", window, persistent=False)
            window = torch.sqrt(window)
        else:
            self.register_buffer("norm_window", window ** 2, persistent=False)
        ifft_kernel = (ifft_kernel * window).to(weight_dtype)
        self.register_buffer("ifft_k", ifft_kernel, persistent=False)

    def _polyphase_overlap_add(self, frames):
        b, _, t = frames.size()
        frames = frames.reshape(b, self.n_phase, self.win_hop, t)
        merged = None
        for phase in range(self.n_phase):
            part = frames[:, phase, :, :]
            shifted = F.pad(part, (phase, self.n_phase - 1 - phase))
            merged = shifted if merged is None else merged + shifted
        merged = merged.transpose(1, 2).contiguous()
        return merged.reshape(b, 1, -1)

    def forward(self, spec, length):
        if torch.is_complex(spec):
            real, imag = spec.real, spec.imag
        else:
            real, imag = spec[..., 0], spec[..., 1]
        inputs = torch.cat([real, imag], dim=1)
        outputs = F.conv_transpose1d(inputs, self.ifft_k, stride=self.win_hop)
        t = self.norm_window[None, :, None].repeat(1, 1, inputs.size(-1)).to(inputs.device)
        coff = self._polyphase_overlap_add(t)
        rm_start, rm_end = self.pad_amount, self.pad_amount + length
        outputs = outputs[..., rm_start:rm_end]
        coff = coff[..., rm_start:rm_end]
        coff = torch.where(coff > 1e-8, coff, torch.ones_like(coff))
        outputs = outputs / coff
        return outputs.squeeze(1)


class iSTFTConvBasisFP16NoCast(iSTFTConvBasisFP32):
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None, win_sqrt=False):
        super().__init__(win_len=win_len, win_hop=win_hop, fft_len=fft_len, window=window, win_sqrt=win_sqrt)
        self.ifft_k = self.ifft_k.to(torch.float16)
        self.norm_window = self.norm_window.to(torch.float16)

    def forward(self, spec, length):
        if torch.is_complex(spec):
            real, imag = spec.real, spec.imag
        else:
            real, imag = spec[..., 0], spec[..., 1]
        real = _to_dtype(real, self.ifft_k.dtype)
        imag = _to_dtype(imag, self.ifft_k.dtype)
        inputs = torch.cat([real, imag], dim=1)
        outputs = F.conv_transpose1d(inputs, self.ifft_k, stride=self.win_hop)
        t = self.norm_window[None, :, None].repeat(1, 1, inputs.size(-1)).to(inputs.device)
        coff = self._polyphase_overlap_add(t)
        rm_start, rm_end = self.pad_amount, self.pad_amount + length
        outputs = outputs[..., rm_start:rm_end]
        coff = coff[..., rm_start:rm_end]
        coff = torch.where(coff > 1e-8, coff, torch.ones_like(coff))
        outputs = outputs / coff
        return outputs.squeeze(1)


class iSTFTOldOLAConvFP32(nn.Module):
    """Legacy iSTFT: synthesis conv_transpose + OLA identity conv_transpose."""

    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None, win_sqrt=False):
        super().__init__()
        assert fft_len >= win_len
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.pad_amount = self.fft_len // 2
        self.win_sqrt = bool(win_sqrt)
        if window is None:
            window = torch.hann_window(self.win_len)
        self._init_kernel(window)

    def _init_kernel(self, window):
        tmp = torch.fft.rfft(torch.eye(self.fft_len))
        fft_kernel = torch.stack([tmp.real, tmp.imag], dim=2)
        fft_kernel = torch.cat((fft_kernel[:, :, 0], fft_kernel[:, :, 1]), dim=1)
        ifft_kernel = torch.pinverse(fft_kernel)[:, None, :]
        left_pad = (self.fft_len - self.win_len) // 2
        right_pad = left_pad + (self.fft_len - self.win_len) % 2
        window = F.pad(window, (left_pad, right_pad))
        if self.win_sqrt:
            self.register_buffer("padded_window", window, persistent=False)
            window = torch.sqrt(window)
        else:
            self.register_buffer("padded_window", window ** 2, persistent=False)
        ifft_kernel = ifft_kernel * window
        ola_kernel = torch.eye(self.fft_len)[:, None, :self.fft_len]
        self.register_buffer("ifft_k", ifft_kernel, persistent=False)
        self.register_buffer("ola_k", ola_kernel, persistent=False)

    def forward(self, spec, length):
        if torch.is_complex(spec):
            real, imag = spec.real, spec.imag
        else:
            real, imag = spec[..., 0], spec[..., 1]
        inputs = torch.cat([real, imag], dim=1)
        outputs = F.conv_transpose1d(inputs, self.ifft_k, stride=self.win_hop)
        t = self.padded_window[None, :, None].repeat(1, 1, inputs.size(-1)).to(inputs.device)
        coff = F.conv_transpose1d(t, self.ola_k, stride=self.win_hop)
        rm_start, rm_end = self.pad_amount, self.pad_amount + length
        outputs = outputs[..., rm_start:rm_end]
        coff = coff[..., rm_start:rm_end]
        coff = torch.where(coff > 1e-8, coff, torch.ones_like(coff))
        outputs = outputs / coff
        return outputs.squeeze(1)


class _InverseDFT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spec, n_fft):
        time = torch.fft.ifft(torch.view_as_complex(spec), n=int(n_fft), dim=1)
        return torch.view_as_real(time)

    @staticmethod
    def symbolic(g, spec, n_fft):
        n_fft = symbolic_helper._get_const(n_fft, "i", "n_fft")
        dft_length = g.op("Constant", value_t=torch.tensor(n_fft, dtype=torch.int64))
        opset = _opset_version(g)
        if opset >= 20:
            axis = g.op("Constant", value_t=torch.tensor(1, dtype=torch.int64))
            return g.op("DFT", spec, dft_length, axis, inverse_i=1, onesided_i=0)
        return g.op("DFT", spec, dft_length, axis_i=1, inverse_i=1, onesided_i=0)


class iSTFTOnnxDFT(nn.Module):
    def __init__(self, win_len=1024, win_hop=512, fft_len=1024, window=None, win_sqrt=False):
        super().__init__()
        assert fft_len >= win_len
        assert fft_len % win_hop == 0
        self.win_len = int(win_len)
        self.win_hop = int(win_hop)
        self.fft_len = int(fft_len)
        self.n_phase = self.fft_len // self.win_hop
        self.pad_amount = self.fft_len // 2
        if window is None:
            window = torch.hann_window(win_len)
        left_pad = (self.fft_len - self.win_len) // 2
        right_pad = left_pad + (self.fft_len - self.win_len) % 2
        window = F.pad(window, (left_pad, right_pad))
        if win_sqrt:
            self.register_buffer("norm_window", window, persistent=False)
            window = torch.sqrt(window)
        else:
            self.register_buffer("norm_window", window ** 2, persistent=False)
        self.register_buffer("synthesis_window", window, persistent=False)

    def _build_full_spectrum(self, real, imag):
        n_bins = real.size(1)
        mirror_src_real = real[:, 1:n_bins - 1, :]
        mirror_src_imag = imag[:, 1:n_bins - 1, :]
        mirror_real = torch.flip(mirror_src_real, dims=[1])
        mirror_imag = -torch.flip(mirror_src_imag, dims=[1])
        real_full = torch.cat([real, mirror_real], dim=1)
        imag_full = torch.cat([imag, mirror_imag], dim=1)
        return torch.stack([real_full, imag_full], dim=-1)

    def _polyphase_overlap_add(self, frames):
        b, _, t = frames.size()
        frames = frames.reshape(b, self.n_phase, self.win_hop, t)
        merged = None
        for phase in range(self.n_phase):
            part = frames[:, phase, :, :]
            shifted = F.pad(part, (phase, self.n_phase - 1 - phase))
            merged = shifted if merged is None else merged + shifted
        merged = merged.transpose(1, 2).contiguous()
        return merged.reshape(b, 1, -1)

    def forward(self, spec, length):
        if torch.is_complex(spec):
            real, imag = spec.real, spec.imag
        else:
            real, imag = spec[..., 0], spec[..., 1]
        full_spec = self._build_full_spectrum(real, imag)
        frames = _InverseDFT.apply(full_spec, self.fft_len)[..., 0]
        frames = frames * self.synthesis_window[None, :, None]
        outputs = self._polyphase_overlap_add(frames)
        t = self.norm_window[None, :, None].repeat(1, 1, frames.size(-1)).to(frames.device)
        coff = self._polyphase_overlap_add(t)
        rm_start, rm_end = self.pad_amount, self.pad_amount + length
        outputs = outputs[..., rm_start:rm_end]
        coff = coff[..., rm_start:rm_end]
        coff = torch.where(coff > 1e-8, coff, torch.ones_like(coff))
        outputs = outputs / coff
        return outputs.squeeze(1)
