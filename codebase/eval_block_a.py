"""Block A: per-patch re-scoring of the nine 13-band finals at epoch 50.

Registered in success_criteria.md, 2026-12-05 (fourth amendment) before any number existed.
Re-scores the same models on the same patches; nothing is selected and the registered
verdict is not revisited. Test outputs are diagnostic.

For every run it writes <run>/pix2pix/block_a_<split>.npz with per-patch, per-band metrics
for the model's own prediction (prefix m_) and for a prediction from another scene's SAR of
the same season (prefix s_), ring spectra, the shift test and ring-pooled coherence. Once
per split it writes dataset_all_seasons_scenesplit/block_a_targets_<split>.npz with the
model-independent quantities: cover fractions, SAR structure, SAR-optical edge alignment,
and the two no-skill baselines.

    python test_block_a_metrics.py                 # must print ALL PASS first
    SPLIT=val  python eval_block_a.py
    SPLIT=test python eval_block_a.py              # refuses to overwrite; FORCE=1 to recover
    LIMIT=48 SPLIT=val python eval_block_a.py      # smoke test, writes *_smoke files
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).parent
gan_repo_path = THIS_DIR / "mymodels/pytorch-CycleGAN-and-pix2pix"
if gan_repo_path.is_dir():
    sys.path.insert(0, str(gan_repo_path))

import bands
import block_a_metrics as M
from arm_probe import _blur, _corr, BP_SIGMA_LO, BP_SIGMA_HI, HF_SIGMA

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLIT = os.environ.get("SPLIT", "val")
EPOCH = 50
MODEL_NAME = "pix2pix"
NORM_G = "batch"
BATCH = int(os.environ.get("BATCH", 16))
GPU_ID = int(os.environ.get("GPU_ID", 0))
LIMIT = int(os.environ.get("LIMIT", 0))
FORCE = os.environ.get("FORCE") == "1"
TAG = f"{SPLIT}_smoke" if LIMIT else SPLIT
SEASONS = ("spring", "summer", "fall", "winter")

ARMS = ("L1-only", "A3", "A3-g3")
SEEDS = (42, 43, 44)
RUNS = [(f"{a}_s{s}", f"trained_arm_{a}_s{s}") for a in ARMS for s in SEEDS]

STRETCH_FILE = "saturation_train_25697.json"
BASELINE_FILE = "baselines.json"

if bands.N_BANDS != 13:
    raise SystemExit("Block A scores the 13-band finals; unset S2_BANDS.")
NATIVE = bands.indices(bands.NATIVE_10M)
B3, B4, B8 = bands.indices(("B3", "B4", "B8"))
RGB = bands.indices(bands.RGB)


def scenes_and_seasons(split):
    with open(os.path.join(DATA_DIR, f"{split}_pairs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    return ([f"{r['roi_group']}_{r['season']}_{r['roi_id']}" for r in rows],
            [r["season"] for r in rows])


def load_generator(save_dir, c_in, c_out, size, device):
    from mymodels.cp2pwrapper import Pix2PixWrapper
    g_path = os.path.join(save_dir, f"{MODEL_NAME}_epoch_{EPOCH:03d}_netG.pth")
    if os.path.isfile(g_path):
        state = torch.load(g_path, map_location=device)
    else:
        ck = os.path.join(save_dir, "checkpoint_last.pt")
        if not os.path.isfile(ck):
            return None
        ckpt = torch.load(ck, map_location=device, weights_only=False)
        if ckpt.get("epoch", -1) + 1 != EPOCH:
            return None
        state = ckpt["netG"]
    netG = Pix2PixWrapper(in_channels=c_in, out_channels=c_out, img_size=size,
                          norm=NORM_G).to(device)
    netG.load_state_dict(state)
    return netG.eval()


def load_lpips(device):
    try:
        import lpips
        return lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    except Exception as e:                                   # noqa: BLE001
        print(f"[LPIPS] unavailable ({type(e).__name__}: {e}); LPIPS is stored as NaN")
        return None


class Context:
    """Frozen training-split constants, as registered."""

    def __init__(self, device):
        with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
            clip = {int(k): v for k, v in json.load(f).items()}
        self.lo = torch.tensor([clip[i + 1][0] for i in range(13)], device=device)
        self.hi = torch.tensor([clip[i + 1][1] for i in range(13)], device=device)
        with open(os.path.join(DATA_DIR, STRETCH_FILE)) as f:
            pct = json.load(f)["percentiles_dn"]
        self.range_dn = torch.tensor([pct[b]["p99"] - pct[b]["p1"] for b in bands.ALL],
                                     device=device)
        self.rgb_lo = torch.tensor([pct[bands.ALL[i]]["p2"] for i in RGB], device=device)
        self.rgb_hi = torch.tensor([pct[bands.ALL[i]]["p98"] for i in RGB], device=device)

    def dn(self, x):
        return M.to_dn(x, self.lo, self.hi)

    def lpips_input(self, dn):
        rgb = (dn[..., RGB] - self.rgb_lo) / (self.rgb_hi - self.rgb_lo)
        return (rgb.clamp(0, 1) * 2 - 1).permute(0, 3, 1, 2).contiguous()


def patch_metrics(pred, real, ctx, lp):
    """Per-patch metrics of a prediction against the target, both in [-1, 1]."""
    f_dn, r_dn = ctx.dn(pred), ctx.dn(real)
    out = {"l1_band": (pred - real).abs().mean((1, 2)),
           "rmse_dn_band": ((f_dn - r_dn) ** 2).mean((1, 2)).sqrt(),
           "psnr_fixed_band": M.psnr_per_band(f_dn, r_dn, 10000.0),
           "psnr_range_band": M.psnr_per_band(f_dn, r_dn, ctx.range_dn),
           "gmsd_band": M.gmsd_per_band(f_dn, r_dn, ctx.range_dn),
           "sam_deg": M.sam_deg(f_dn, r_dn)}
    out["ssim_fixed_band"], out["cs_fixed_band"] = M.ssim_per_band(f_dn, r_dn, 10000.0)
    out["ssim_range_band"], _ = M.ssim_per_band(f_dn, r_dn, ctx.range_dn)
    f_bp = _blur(pred, BP_SIGMA_LO) - _blur(pred, BP_SIGMA_HI)
    r_bp = _blur(real, BP_SIGMA_LO) - _blur(real, BP_SIGMA_HI)
    out["bp_corr_band"] = _corr(f_bp, r_bp)
    out["bp_ratio_band"] = f_bp.std((1, 2)) / (r_bp.std((1, 2)) + 1e-12)
    f_hf, r_hf = pred - _blur(pred, HF_SIGMA), real - _blur(real, HF_SIGMA)
    out["hf_corr_band"] = _corr(f_hf, r_hf)
    out["hf_ratio_band"] = f_hf.std((1, 2)) / (r_hf.std((1, 2)) + 1e-12)
    out.update(M.index_sums(f_dn, r_dn, B3, B4, B8))
    if lp is not None:
        out["lpips"] = lp(ctx.lpips_input(f_dn), ctx.lpips_input(r_dn)).flatten()
    else:
        out["lpips"] = torch.full((pred.shape[0],), float("nan"), device=pred.device)
    return out, f_bp, r_bp


def guarded_path(path):
    """The test split is scored once; val and smoke files may be regenerated."""
    if SPLIT == "test" and not LIMIT and os.path.isfile(path) and not FORCE:
        print(f"{path} exists; the test split is scored once. Set FORCE=1 only to recover "
              f"from a crash.")
        return None
    return path


def median_index_constants():
    """Per-season median NDVI / NDWI of valid training pixels, sampled as baselines.py."""
    import baselines as bl
    lo, hi = bl.load_clip()
    train = bl.sample_split("train", bl.SAMPLE_STRIDE, np.random.default_rng(bl.SEED))
    out = {}
    for s, px in train.items():
        ndvi, ndwi, valid = bl.indices(bl.to_dn(px, lo, hi))
        out[s] = (float(np.median(ndvi[valid])), float(np.median(ndwi[valid])))
    return out


def targets_pass(X, Y, idx, perm, ctx, device):
    path = guarded_path(os.path.join(DATA_DIR, f"block_a_targets_{TAG}.npz"))
    if path is None:
        return
    _, seasons = scenes_and_seasons(SPLIT)
    with open(os.path.join(DATA_DIR, BASELINE_FILE)) as f:
        med_bands = {s: torch.tensor(v, device=device)
                     for s, v in json.load(f)["medians_normalized"].items() if s in SEASONS}
    med_idx = median_index_constants()
    print("[TARGETS] per-season median NDVI / NDWI of training pixels: " + ", ".join(
        f"{s} {v[0]:+.3f} / {v[1]:+.3f}" for s, v in med_idx.items()))
    acc = {}

    def add(d):
        for k, v in d.items():
            acc.setdefault(k, []).append(v.detach().float().cpu().numpy())

    with torch.no_grad():
        for s in range(0, len(idx), BATCH):
            sl = idx[s:s + BATCH]
            sar = torch.from_numpy(np.asarray(X[sl], dtype=np.float32)).to(device)
            real = torch.from_numpy(np.asarray(Y[sl], dtype=np.float32)).to(device)
            r_dn = ctx.dn(real)
            seas = [seasons[i] for i in sl]
            base = torch.stack([med_bands[x] for x in seas])[:, None, None, :].expand_as(real)
            b_dn = ctx.dn(base)
            d = {"cover_frac": M.cover_fractions(r_dn, B3, B4, B8),
                 "sar_bp_std": (_blur(sar, BP_SIGMA_LO) - _blur(sar, BP_SIGMA_HI)).std((1, 2)),
                 "base_l1_band": (base - real).abs().mean((1, 2))}
            d.update({f"base_{k}": v for k, v in M.index_sums(b_dn, r_dn, B3, B4, B8).items()})
            # Median-index constant: a flat NDVI / NDWI map per season. Only the index sums
            # are meaningful, so they are computed directly against the target indices.
            nir, red, green = r_dn[..., B8], r_dn[..., B4], r_dn[..., B3]
            r_ndvi = (nir - red) / (nir + red).clamp(min=1e-6)
            r_ndwi = (green - nir) / (green + nir).clamp(min=1e-6)
            valid = ((nir + red) >= M.INDEX_DN_FLOOR) & ((green + nir) >= M.INDEX_DN_FLOOR)
            water = valid & (r_ndwi > M.WATER_NDWI)
            land = valid & ~(r_ndwi > M.WATER_NDWI)
            c_ndvi = torch.tensor([med_idx[x][0] for x in seas], device=device)[:, None, None]
            c_ndwi = torch.tensor([med_idx[x][1] for x in seas], device=device)[:, None, None]
            for name, c, r in (("ndvi", c_ndvi, r_ndvi), ("ndwi", c_ndwi, r_ndwi)):
                e = c - r
                for sub, m in (("all", valid), ("water", water), ("land", land)):
                    mf = m.float()
                    d[f"medidx_{name}_{sub}_ae"] = (e.abs() * mf).sum((1, 2))
                    d[f"medidx_{name}_{sub}_e"] = (e * mf).sum((1, 2))
                    d[f"medidx_{name}_{sub}_n"] = mf.sum((1, 2))
            # Data-level registration: do SAR edges line up with optical edges?
            g_opt = M.grad_mag(_blur(real[..., [B8]], 2.0))
            g_sar = M.grad_mag(_blur(sar, 2.0))
            d["sar_edge_shift"] = torch.stack(
                [M.shift_corr(g_sar[..., [p]], g_opt) for p in range(sar.shape[-1])], 1)
            add(d)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out.update(index=np.asarray(idx), perm=np.asarray(perm)[idx],
               med_idx_ndvi=np.array([med_idx[s][0] for s in SEASONS]),
               med_idx_ndwi=np.array([med_idx[s][1] for s in SEASONS]),
               seasons=np.array(SEASONS))
    np.savez(path, **out)
    print(f"[TARGETS] wrote {path}")


def run_pass(arm, run_dir, X, Y, idx, perm, ctx, lp, device):
    save_dir = os.path.join(run_dir, MODEL_NAME)
    path = guarded_path(os.path.join(save_dir, f"block_a_{TAG}.npz"))
    if path is None:
        return
    c_in, c_out, size = X.shape[-1], len(bands.LAYOUT), X.shape[1]
    netG = load_generator(save_dir, c_in, c_out, size, device)
    if netG is None:
        print(f"{arm}: no epoch-{EPOCH} generator, skipping")
        return
    spec_m = M.RingSpectra(size, len(NATIVE), device)
    spec_s = M.RingSpectra(size, len(NATIVE), device)
    acc = {}

    def add(prefix, d):
        for k, v in d.items():
            acc.setdefault(prefix + k, []).append(v.detach().float().cpu().numpy())

    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(idx), BATCH):
            sl = idx[s:s + BATCH]
            real_A = torch.from_numpy(np.asarray(X[sl], dtype=np.float32)).to(device)
            shuf_A = torch.from_numpy(np.asarray(X[perm[sl]], dtype=np.float32)).to(device)
            real_B = torch.from_numpy(np.asarray(Y[sl], dtype=np.float32)).to(device)
            fake = netG(real_A)
            fake_s = netG(shuf_A)

            m, f_bp, r_bp = patch_metrics(fake, real_B, ctx, lp)
            sm, _, _ = patch_metrics(fake_s, real_B, ctx, lp)
            add("m_", m)
            add("s_", sm)
            ff, rr, fr = spec_m(fake[..., NATIVE], real_B[..., NATIVE])
            add("m_", {"spec_ff": ff, "spec_rr": rr, "spec_fr": fr})
            ff, rr, fr = spec_s(fake_s[..., NATIVE], real_B[..., NATIVE])
            add("s_", {"spec_ff": ff, "spec_rr": rr, "spec_fr": fr})
            add("m_", {"bp_shift": M.shift_corr(f_bp[..., NATIVE], r_bp[..., NATIVE])})
    out = {k: np.concatenate(v) for k, v in acc.items()}
    for prefix, sp in (("m_", spec_m), ("s_", spec_s)):
        num, den = sp.msc()
        out[prefix + "msc_num"] = num.cpu().numpy()
        out[prefix + "msc_den"] = den.cpu().numpy()
    out.update(index=np.asarray(idx), ring_wavelength_m=M.ring_wavelengths_m(),
               native_bands=np.array(bands.NATIVE_10M), all_bands=np.array(bands.ALL))
    np.savez(path, **out)
    l1 = out["m_l1_band"].mean()
    bp = out["m_bp_corr_band"][:, NATIVE].mean()
    print(f"{arm:12} L1 {l1:.5f}  bp_corr_10m {bp:.4f}  shuffled bp_corr "
          f"{out['s_bp_corr_band'][:, NATIVE].mean():+.4f}  ({time.time() - t0:.0f} s)  -> {path}")


def main():
    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    X = np.load(os.path.join(DATA_DIR, f"X_{SPLIT}.npy"), mmap_mode="r")
    Y = np.load(os.path.join(DATA_DIR, f"y_{SPLIT}.npy"), mmap_mode="r")
    scenes, seasons = scenes_and_seasons(SPLIT)
    if len(scenes) != len(X):
        raise SystemExit(f"{len(scenes)} CSV rows for {len(X)} patches")
    perm, bad_scene, bad_season = M.within_season_derangement(scenes, seasons)
    if bad_scene or bad_season:
        raise SystemExit(f"shuffle failed: {bad_scene} same-scene, {bad_season} other-season")
    idx = np.arange(len(X))
    if LIMIT:
        idx = np.unique(np.linspace(0, len(X) - 1, LIMIT).astype(int))
    print(bands.describe())
    print(f"[BLOCK A] {SPLIT}: {len(idx)} of {len(X)} patches, {len(set(scenes))} scenes, "
          f"device {device}, batch {BATCH}{', SMOKE' if LIMIT else ''}")
    print(f"[BLOCK A] rings {M.N_RINGS} from {M.ring_wavelengths_m()[0]:.0f} m to "
          f"{M.ring_wavelengths_m()[-1]:.0f} m; passband rings {M.passband_rings()}")
    ctx = Context(device)
    lp = load_lpips(device)
    targets_pass(X, Y, idx, perm, ctx, device)
    for arm, run_dir in RUNS:
        run_pass(arm, run_dir, X, Y, idx, perm, ctx, lp, device)


if __name__ == "__main__":
    from report_log import save_output
    save_output(f"eval_block_a_{TAG}")
    main()
