"""Metric functions for Block A, registered in success_criteria.md, 2026-12-05 (fourth).

All image tensors are channels-last (N, H, W, C), float32, like the rest of the pipeline.
Per-patch, per-band outputs are (N, C). Nothing here touches the global RNG.
`test_block_a_metrics.py` checks every function on inputs with a known answer.
"""

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

# SSIM (Wang et al. 2004): 11-tap Gaussian, sigma 1.5, valid region.
SSIM_WIN, SSIM_SIGMA, SSIM_K1, SSIM_K2 = 11, 1.5, 0.01, 0.03
# GMSD (Xue et al. 2014): 8-bit images, 2x2 average downsampling, Prewitt, c = 170.
GMSD_C = 170.0
# 16 log-spaced rings between wavelengths 20 m (Nyquist at 10 m) and 2,560 m (patch size).
N_RINGS = 16
PIXEL_M = 10.0
# Registered band-pass passband of the DoG sigma 2-8 filter (2026-12-05 second amendment).
PASSBAND_M = (92.0, 476.0)
INDEX_DN_FLOOR = 100.0   # same as eval_kid_indices.py
WATER_NDWI = 0.0
MAX_SHIFT = 3


def _nchw(x):
    return x.permute(0, 3, 1, 2)


def _gauss1d(size, sigma, device):
    x = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _sep_conv_valid(t, k):
    """Depthwise separable convolution of NCHW with a 1-D kernel, no padding."""
    c = t.shape[1]
    t = F.conv2d(t, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(t, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def to_dn(x, lo, hi):
    """[-1, 1] -> DN with per-band clip limits lo, hi (tensors of shape (C,))."""
    return lo + (x + 1.0) * 0.5 * (hi - lo)


def ssim_per_band(x, y, data_range):
    """SSIM and its contrast-structure term per patch and band.

    x, y in DN. data_range is a float or a (C,) tensor. Both inputs are centred on the
    target's patch mean before the second moments are taken, so float32 does not lose the
    variance of smooth patches to cancellation; the luminance term uses the true means.
    """
    t_x, t_y = _nchw(x), _nchw(y)
    c0 = t_y.mean((2, 3), keepdim=True)
    xc, yc = t_x - c0, t_y - c0
    k = _gauss1d(SSIM_WIN, SSIM_SIGMA, x.device)
    mx, my = _sep_conv_valid(xc, k), _sep_conv_valid(yc, k)
    vx = (_sep_conv_valid(xc * xc, k) - mx * mx).clamp(min=0)
    vy = (_sep_conv_valid(yc * yc, k) - my * my).clamp(min=0)
    cxy = _sep_conv_valid(xc * yc, k) - mx * my
    L = torch.as_tensor(data_range, dtype=torch.float32, device=x.device)
    L = L.view(1, -1, 1, 1) if L.ndim else L
    c1, c2 = (SSIM_K1 * L) ** 2, (SSIM_K2 * L) ** 2
    mx, my = mx + c0, my + c0
    lum = (2 * mx * my + c1) / (mx * mx + my * my + c1)
    cs = (2 * cxy + c2) / (vx + vy + c2)
    return (lum * cs).mean((2, 3)), cs.mean((2, 3))


def psnr_per_band(x, y, max_val):
    """PSNR in dB per patch and band; max_val a float or (C,) tensor in the units of x."""
    mse = ((x - y) ** 2).mean((1, 2)).clamp(min=1e-10)
    m = torch.as_tensor(max_val, dtype=torch.float32, device=x.device)
    return 10.0 * torch.log10(m * m / mse)


def gmsd_per_band(x, y, range_dn):
    """Gradient magnitude similarity deviation per patch and band (lower is better).

    Each band is scaled to 8 bits by its range (only the scale matters for gradients).
    """
    s = (255.0 / torch.as_tensor(range_dn, dtype=torch.float32, device=x.device))
    t_x, t_y = _nchw(x * s), _nchw(y * s)
    t_x, t_y = F.avg_pool2d(t_x, 2), F.avg_pool2d(t_y, 2)
    c = t_x.shape[1]
    hx = torch.tensor([[1.0, 0.0, -1.0]] * 3, device=x.device) / 3.0
    kx = hx.view(1, 1, 3, 3).expand(c, 1, 3, 3)
    ky = hx.t().contiguous().view(1, 1, 3, 3).expand(c, 1, 3, 3)

    def gm(t):
        t = F.pad(t, (1, 1, 1, 1), mode="replicate")
        gx, gy = F.conv2d(t, kx, groups=c), F.conv2d(t, ky, groups=c)
        return torch.sqrt(gx * gx + gy * gy)

    gx_, gy_ = gm(t_x), gm(t_y)
    gms = (2 * gx_ * gy_ + GMSD_C) / (gx_ * gx_ + gy_ * gy_ + GMSD_C)
    return gms.flatten(2).std(-1, correction=0)


def sam_deg(x, y):
    """Mean spectral angle in degrees per patch, over pixels with non-zero spectra."""
    x, y = x.double(), y.double()
    dot = (x * y).sum(-1)
    nx, ny = x.norm(dim=-1), y.norm(dim=-1)
    ok = (nx > 0) & (ny > 0)
    cos = (dot / (nx * ny).clamp(min=1e-12)).clamp(-1.0, 1.0)
    ang = torch.rad2deg(torch.acos(cos)) * ok
    return (ang.sum((1, 2)) / ok.sum((1, 2)).clamp(min=1)).float()


def ring_edges():
    """Ring edges in cycles per pixel, from 1/256 (2,560 m) to 0.5 (20 m), log-spaced."""
    return np.logspace(math.log10(1.0 / 256.0), math.log10(0.5), N_RINGS + 1)


def ring_wavelengths_m():
    e = ring_edges()
    return PIXEL_M / np.sqrt(e[:-1] * e[1:])


def passband_rings():
    lam = ring_wavelengths_m()
    return [i for i, w in enumerate(lam) if PASSBAND_M[0] <= w <= PASSBAND_M[1]]


class RingSpectra:
    """Radially binned power and cross spectra of prediction f against target r.

    Fields are mean-removed per patch and band, multiplied by a 2D Hann window, and
    transformed with rfft2. Bins with 0 < kx < Nyquist stand for two bins of the full
    spectrum and are weighted 2. Per patch it returns ring sums of P_ff, P_rr and Re P_fr;
    it also accumulates the complex cross-spectrum summed over patches, which magnitude-
    squared coherence needs.
    """

    def __init__(self, size, n_bands, device):
        n = size
        w1 = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(n, device=device) / (n - 1))
        self.window = (w1[:, None] * w1[None, :]).view(1, 1, n, n)
        fy = torch.fft.fftfreq(n, device=device)
        fx = torch.fft.rfftfreq(n, device=device)
        rho = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        weight = torch.full_like(rho, 2.0)
        weight[:, 0] = 1.0
        if n % 2 == 0:
            weight[:, -1] = 1.0
        edges = torch.tensor(ring_edges(), dtype=torch.float32, device=device)
        ring = torch.bucketize(rho.contiguous(), edges, right=True) - 1
        inside = (ring >= 0) & (ring < N_RINGS)
        onehot = torch.zeros(rho.numel(), N_RINGS, device=device)
        idx = torch.nonzero(inside.flatten(), as_tuple=False).squeeze(1)
        onehot[idx, ring.flatten()[idx]] = weight.flatten()[idx]
        self.onehot = onehot
        self.weight = weight
        self.n_bins = torch.zeros(N_RINGS, device=device).index_add_(
            0, ring.flatten()[idx], torch.ones_like(idx, dtype=torch.float32))
        self.sum_fr = torch.zeros(n_bands, n, n // 2 + 1, dtype=torch.complex64, device=device)
        self.sum_ff = torch.zeros(n_bands, n, n // 2 + 1, device=device)
        self.sum_rr = torch.zeros(n_bands, n, n // 2 + 1, device=device)

    def _fft(self, x):
        t = _nchw(x)
        t = (t - t.mean((2, 3), keepdim=True)) * self.window
        return torch.fft.rfft2(t)

    def __call__(self, f, r):
        Ff, Fr = self._fft(f), self._fft(r)
        p_ff = Ff.real ** 2 + Ff.imag ** 2
        p_rr = Fr.real ** 2 + Fr.imag ** 2
        p_fr = Ff * torch.conj(Fr)
        self.sum_fr += p_fr.sum(0)
        self.sum_ff += p_ff.sum(0)
        self.sum_rr += p_rr.sum(0)
        n, c = p_ff.shape[:2]
        ring = lambda p: (p.reshape(n, c, -1) @ self.onehot)
        return ring(p_ff), ring(p_rr), ring(p_fr.real)

    def msc(self):
        """Ring-pooled magnitude-squared coherence per band: (C, N_RINGS) numerator and
        denominator, so several runs can be summarised consistently."""
        num = (self.sum_fr.real ** 2 + self.sum_fr.imag ** 2).flatten(1) @ self.onehot
        den = (self.sum_ff * self.sum_rr).flatten(1) @ self.onehot
        return num, den


def shift_corr(f, r, max_shift=MAX_SHIFT):
    """Correlation of f shifted by s px against r, s = -max..+max, along x then y.

    Interior crop of width max_shift on every side. Returns (N, 2, 2*max+1), averaged over
    bands. The peak sits at s = +d when f is r displaced by +d px (f[x] = r[x - d]).
    """
    m = max_shift
    n, h, w, _ = r.shape
    rc = r[:, m:h - m, m:w - m, :]
    out = torch.zeros(n, 2, 2 * m + 1, device=r.device)
    for j, s in enumerate(range(-m, m + 1)):
        fx = f[:, m:h - m, m + s:w - m + s, :]
        fy = f[:, m + s:h - m + s, m:w - m, :]
        out[:, 0, j] = _pearson(fx, rc).mean(1)
        out[:, 1, j] = _pearson(fy, rc).mean(1)
    return out


def _pearson(a, b):
    a = a - a.mean((1, 2), keepdim=True)
    b = b - b.mean((1, 2), keepdim=True)
    return (a * b).mean((1, 2)) / (a.pow(2).mean((1, 2)).sqrt() *
                                   b.pow(2).mean((1, 2)).sqrt() + 1e-12)


def grad_mag(x):
    """Central-difference gradient magnitude of an NHWC tensor, replicate border."""
    t = F.pad(_nchw(x), (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (t[:, :, 1:-1, 2:] - t[:, :, 1:-1, :-2])
    gy = 0.5 * (t[:, :, 2:, 1:-1] - t[:, :, :-2, 1:-1])
    return torch.sqrt(gx * gx + gy * gy).permute(0, 2, 3, 1)


def index_sums(f_dn, r_dn, b3, b4, b8):
    """Per-patch sums for pooled NDVI / NDWI MAE and bias, as in eval_kid_indices.py.

    Valid pixels: target B8+B4 and B3+B8 at least INDEX_DN_FLOOR. Water: valid and target
    NDWI > 0. Returns {f"{index}_{subset}_{ae|e|n}": (N,)} with subset all / water / land.
    """
    def nd(dn):
        nir, red, green = dn[..., b8], dn[..., b4], dn[..., b3]
        return ((nir - red) / (nir + red).clamp(min=1e-6),
                (green - nir) / (green + nir).clamp(min=1e-6))

    r_ndvi, r_ndwi = nd(r_dn)
    f_ndvi, f_ndwi = nd(f_dn)
    valid = ((r_dn[..., b8] + r_dn[..., b4]) >= INDEX_DN_FLOOR) & \
            ((r_dn[..., b3] + r_dn[..., b8]) >= INDEX_DN_FLOOR)
    water = valid & (r_ndwi > WATER_NDWI)
    land = valid & ~(r_ndwi > WATER_NDWI)
    out = {}
    for name, f, r in (("ndvi", f_ndvi, r_ndvi), ("ndwi", f_ndwi, r_ndwi)):
        d = f - r
        for sub, m in (("all", valid), ("water", water), ("land", land)):
            mf = m.float()
            out[f"{name}_{sub}_ae"] = (d.abs() * mf).sum((1, 2))
            out[f"{name}_{sub}_e"] = (d * mf).sum((1, 2))
            out[f"{name}_{sub}_n"] = mf.sum((1, 2))
    return out


def cover_fractions(r_dn, b3, b4, b8):
    """Per-patch pixel shares of the eval_kid_indices.py classes, from the target."""
    nir, red, green = r_dn[..., b8], r_dn[..., b4], r_dn[..., b3]
    ndvi = (nir - red) / (nir + red).clamp(min=1e-6)
    ndwi = (green - nir) / (green + nir).clamp(min=1e-6)
    water = ndwi > WATER_NDWI
    cls = (water, ~water & (ndvi > 0.5), ~water & (ndvi > 0.2) & (ndvi <= 0.5),
           ~water & (ndvi <= 0.2))
    return torch.stack([c.float().mean((1, 2)) for c in cls], 1)


def within_season_derangement(scenes, seasons):
    """Permutation where every patch draws the SAR of another scene of its own season.

    Applies arm_probe's roll-by-largest-scene derangement inside each season.
    """
    from arm_probe import _scene_derangement
    n = len(scenes)
    perm = np.arange(n)
    groups = defaultdict(list)
    for i, s in enumerate(seasons):
        groups[s].append(i)
    for idx in groups.values():
        sub, _ = _scene_derangement([scenes[i] for i in idx])
        perm[idx] = np.asarray(idx)[sub]
    bad_scene = sum(scenes[perm[i]] == scenes[i] for i in range(n))
    bad_season = sum(seasons[perm[i]] != seasons[i] for i in range(n))
    return perm, bad_scene, bad_season
