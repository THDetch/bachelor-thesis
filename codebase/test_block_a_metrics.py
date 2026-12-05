"""Sanity test for the Block A metrics and intervals, on inputs with known answers.

Runs the exact functions eval_block_a.py and analyse_block_a.py use. Must print ALL PASS
before Block A is scored (success_criteria.md, 2026-12-05 fourth amendment). CPU is enough:

    python test_block_a_metrics.py
"""

import math

import numpy as np
import torch

import block_a_metrics as M
from analyse_block_a import boot, unit_sums
from report_log import save_output

GEN = torch.Generator().manual_seed(0)


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {name:52} got {got:+.4f}  want {want:+.4f} +- {tol}")
    return ok


def check_true(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name:52} {detail}")
    return bool(cond)


def noise(n, size=256, c=1):
    return torch.randn(n, size, size, c, generator=GEN)


def smooth(n, sigma=1.0, size=256, c=1):
    from arm_probe import _blur
    x = _blur(noise(n, size, c), sigma)
    return x / x.std()


def spectra(f, r):
    rs = M.RingSpectra(f.shape[1], f.shape[-1], f.device)
    ff, rr, fr = rs(f, r)
    ff, rr, fr = ff.sum((0, 1)), rr.sum((0, 1)), fr.sum((0, 1))
    num, den = rs.msc()
    return {"ratio": ff / rr, "R": fr / torch.sqrt(ff * rr), "beta": fr / rr,
            "msc": num.sum(0) / den.sum(0)}, rs


def ring_near(wavelength_m):
    return int(np.argmin(np.abs(M.ring_wavelengths_m() - wavelength_m)))


def main():
    ok = True

    print("SSIM (in DN; 11-tap Gaussian, K2 0.03)")
    x = 2000 + 300 * smooth(4, 2.0)
    s, cs = M.ssim_per_band(x, x, 10000.0)
    ok &= check("identical: SSIM", s.mean().item(), 1.0, 1e-4)
    ok &= check("identical: contrast-structure", cs.mean().item(), 1.0, 1e-4)
    a, b = 2000 + 100 * noise(4), 2000 + 100 * noise(4)
    _, cs = M.ssim_per_band(a, b, 10000.0)
    # The audit's example: unrelated windows of std 100 DN, C2 = 300^2 -> about 0.82.
    ok &= check("unrelated, std 100 DN, L 10000: contrast-structure", cs.mean().item(), 0.82, 0.02)
    _, cs = M.ssim_per_band(a, b, 1000.0)
    ok &= check_true("unrelated, L 1000: contrast-structure drops below 0.1",
                     cs.mean().item() < 0.1, f"got {cs.mean().item():.4f}")

    print("\nPSNR and GMSD")
    ok &= check("offset 100 DN, MAX 10000: PSNR", M.psnr_per_band(x + 100, x, 10000.0)
                .mean().item(), 40.0, 1e-3)
    g = M.gmsd_per_band(x, x, 2000.0)
    ok &= check("identical: GMSD", g.mean().item(), 0.0, 1e-6)
    g = M.gmsd_per_band(x + 100 * noise(4), x, 2000.0)
    ok &= check_true("added noise: GMSD > 0.01", g.mean().item() > 0.01,
                     f"got {g.mean().item():.4f}")

    print("\nSAM")
    y = 1000 + 500 * torch.rand(2, 16, 16, 13, generator=GEN)
    ok &= check("identical spectra: SAM deg", M.sam_deg(y, y).mean().item(), 0.0, 1e-3)
    ok &= check("scaled spectra (x2): SAM deg", M.sam_deg(2 * y, y).mean().item(), 0.0, 1e-3)
    e1 = torch.zeros(1, 4, 4, 2)
    e1[..., 0] = 1
    e2 = torch.zeros(1, 4, 4, 2)
    e2[..., 1] = 1
    ok &= check("orthogonal spectra: SAM deg", M.sam_deg(e1, e2).item(), 90.0, 1e-3)

    print("\nRing spectra")
    r = smooth(32, 1.0)
    rs = M.RingSpectra(256, 1, r.device)
    t = (M._nchw(r) - M._nchw(r).mean((2, 3), keepdim=True)) * rs.window
    half = (torch.fft.rfft2(t).abs() ** 2 * rs.weight).sum().item()
    full = (torch.fft.fft2(t).abs() ** 2).sum().item()
    ok &= check("rfft2 bin weights reproduce full-spectrum power", half / full, 1.0, 1e-4)
    pb = M.passband_rings()
    lam = M.ring_wavelengths_m()
    ok &= check_true("passband rings lie inside 92-476 m", len(pb) > 0 and
                     all(92 <= lam[i] <= 476 for i in pb),
                     f"rings {pb}, {lam[pb[0]]:.0f}-{lam[pb[-1]]:.0f} m")
    sp, _ = spectra(r, r)
    for k in ("ratio", "R", "beta", "msc"):
        ok &= check(f"identical: {k} (all rings)", sp[k].mean().item(), 1.0, 1e-4)
    sp, _ = spectra(0.5 * r, r)
    ok &= check("half amplitude: gain beta", sp["beta"].mean().item(), 0.5, 1e-4)
    ok &= check("half amplitude: power ratio", sp["ratio"].mean().item(), 0.25, 1e-4)
    ok &= check("half amplitude: real coherency", sp["R"].mean().item(), 1.0, 1e-4)
    sp, _ = spectra(smooth(32, 1.0), r)
    ok &= check("independent: real coherency (passband)", sp["R"][pb].mean().item(), 0.0, 0.05)
    shifted = torch.roll(r, 2, dims=2)
    sp, _ = spectra(shifted, r)
    i50, i400 = ring_near(50.0), ring_near(400.0)
    # A consistent 2 px shift keeps magnitude-squared coherence high but lowers the real
    # coherency where the shift is a sizeable fraction of the wavelength.
    ok &= check_true("2 px shift: MSC stays high (passband mean > 0.8)",
                     sp["msc"][pb].mean().item() > 0.8,
                     f"got {sp['msc'][pb].mean().item():.3f}")
    ok &= check_true("2 px shift: real coherency at 50 m < 0.3",
                     sp["R"][i50].item() < 0.3, f"got {sp['R'][i50].item():.3f}")
    ok &= check_true("2 px shift: real coherency at 400 m > 0.9",
                     sp["R"][i400].item() > 0.9, f"got {sp['R'][i400].item():.3f}")

    print("\nShift test")
    r4 = smooth(8, 1.5, c=4)
    sc = M.shift_corr(torch.roll(r4, 2, dims=2), r4).mean(0)
    ok &= check("f = r moved +2 px in x: peak shift (x)", float(sc[0].argmax() - M.MAX_SHIFT),
                2.0, 0)
    ok &= check("f = r moved +2 px in x: peak shift (y)", float(sc[1].argmax() - M.MAX_SHIFT),
                0.0, 0)
    sc = M.shift_corr(torch.roll(r4, -1, dims=1), r4).mean(0)
    ok &= check("f = r moved -1 px in y: peak shift (y)", float(sc[1].argmax() - M.MAX_SHIFT),
                -1.0, 0)
    ok &= check("peak correlation", sc[1].max().item(), 1.0, 1e-4)

    print("\nShuffled-SAR permutation")
    scenes = [f"s{i // 7}" for i in range(70)]
    seasons = ["spring" if i < 35 else "fall" for i in range(70)]
    perm, bad_scene, bad_season = M.within_season_derangement(scenes, seasons)
    ok &= check("patches keeping their own scene", bad_scene, 0, 0)
    ok &= check("patches drawing from another season", bad_season, 0, 0)
    ok &= check_true("is a permutation", sorted(perm.tolist()) == list(range(70)))

    print("\nIndex sums")
    dn = 50 + 3000 * torch.rand(3, 8, 8, 13, generator=GEN)
    pred = dn * (1 + 0.1 * torch.rand(3, 8, 8, 13, generator=GEN))
    got = M.index_sums(pred, dn, 2, 3, 7)
    d, p = dn.double().numpy(), pred.double().numpy()
    ndvi_t = (d[..., 7] - d[..., 3]) / (d[..., 7] + d[..., 3])
    ndvi_p = (p[..., 7] - p[..., 3]) / (p[..., 7] + p[..., 3])
    valid = ((d[..., 7] + d[..., 3]) >= 100) & ((d[..., 2] + d[..., 7]) >= 100)
    want = (np.abs(ndvi_p - ndvi_t) * valid).sum() / valid.sum()
    ok &= check("pooled NDVI MAE", (got["ndvi_all_ae"].sum() / got["ndvi_all_n"].sum()).item(),
                float(want), 1e-5)

    print("\nScene bootstrap (analyse_block_a.py)")
    codes = np.repeat(np.arange(10), 5)
    vals = np.full(50, 0.3)
    draws = np.random.default_rng(1).integers(0, 10, (500, 10))
    stats = boot(lambda a, b: a / b, [unit_sums(vals, codes, 10), unit_sums(np.ones(50), codes, 10)],
                 draws)
    ok &= check("constant data: interval width", float(np.ptp(stats)), 0.0, 1e-12)
    vals = np.random.default_rng(2).normal(0.3, 0.05, 50)
    stats = boot(lambda a, b: a / b, [unit_sums(vals, codes, 10), unit_sums(np.ones(50), codes, 10)],
                 draws)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    ok &= check_true("noisy data: interval contains the mean", lo <= vals.mean() <= hi,
                     f"[{lo:.4f}, {hi:.4f}] vs {vals.mean():.4f}")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    save_output("test_block_a_metrics")
    raise SystemExit(0 if main() else 1)
