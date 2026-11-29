"""KID, spectral-index, L1 and band-pass metrics on a full split, per run.

Frozen spec: see the 2026-11-14 (third) amendment in success_criteria.md. Nothing here
is tunable after the fact - the stretch windows are the training-split p2-p98 already
recorded in saturation_train_25697.json, and the band triples, resize and water
threshold are fixed below.

    python eval_kid_indices.py                       # 20-epoch arms, val
    FINALS=1 python eval_kid_indices.py              # 9 finals, epoch 50, val
    FINALS=1 SPLIT=test python eval_kid_indices.py   # 9 finals, test - once only

    # 13- vs 10-band comparison, both scored on the 10 bands they share:
    FINALS=1 COMMON10=1 python eval_kid_indices.py
    FINALS=1 S2_BANDS=10 python eval_kid_indices.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torchmetrics.image.kid import KernelInceptionDistance

THIS_DIR = Path(__file__).parent
gan_repo_path = THIS_DIR / "mymodels/pytorch-CycleGAN-and-pix2pix"
if gan_repo_path.is_dir():
    sys.path.insert(0, str(gan_repo_path))

from mymodels.cp2pwrapper import Pix2PixWrapper
from arm_probe import _blur, _corr, BP_SIGMA_LO, BP_SIGMA_HI, HF_SIGMA
import bands

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLIT = os.environ.get("SPLIT", "val")
FINALS = os.environ.get("FINALS") == "1"
MODEL_NAME = "pix2pix"
NORM_G = "batch"
EPOCH = int(os.environ.get("EPOCH", 50 if FINALS else 20))
BATCH = 32
GPU_ID = int(os.environ.get("GPU_ID", 0))

# A 10-band model can only be scored on its 10 bands; a 13-band model is scored on the
# same 10 when it is being compared with one.
COMMON10 = os.environ.get("COMMON10") == "1" or bands.N_BANDS == 10
METRIC_LAYOUT = bands.SURFACE if COMMON10 else bands.LAYOUT
SUFFIX = "_c10" if COMMON10 else ""

# Training-split p2-p98 per band, the same frozen file that set the figure windows.
# Never regenerate these from validation or test data.
STRETCH_FILE = "saturation_train_25697.json"
STRETCH_PCT = ("p2", "p98")

if FINALS:
    _arms = ("L1-only", "A3", "A3-g3") if bands.N_BANDS == 13 else ("L1-only", "A3-g3")
    RUNS = [(f"{a}_s{s}{bands.RUN_SUFFIX}", f"trained_arm_{a}_s{s}{bands.RUN_SUFFIX}")
            for a in _arms for s in (42, 43, 44)]
else:
    RUNS = [(a, f"trained_arm_{a}")
            for a in ("A_base", "A0", "A1", "A3", "A3-g3", "A3-g10", "L1-only")]

# The test split is scored exactly once, after every selection decision is final.
OUT_NAME = ("kid_indices" if SPLIT == "val" else f"kid_indices_{SPLIT}") + SUFFIX + ".json"
FORCE = os.environ.get("FORCE") == "1"

# Inception takes 3 of 13 bands. True colour, then false colour so NIR is measured too.
TRIPLES = {"rgb": ("B4", "B3", "B2"), "false_colour": ("B8", "B4", "B3")}
KID_SUBSET_SIZE = 1000
KID_SUBSETS = 100
KID_SEED = 42
INCEPTION_SIZE = 299

B = {n: METRIC_LAYOUT.index(n) for n in ("B2", "B3", "B4", "B8")}
NATIVE = bands.indices(bands.NATIVE_10M, METRIC_LAYOUT)
SURF = bands.indices(bands.SURFACE, METRIC_LAYOUT)

# Reflectance floor for the index denominators. Below this the ratio is dominated by
# sensor noise and its sign is arbitrary.
INDEX_DN_FLOOR = 100.0
WATER_NDWI = 0.0

# Same thresholds as split_composition.py; val/test are greener and less bare than train,
# so L1 is also reported per ground-truth class.
COVER_CLASSES = ("water", "dense_veg", "sparse_veg", "bare_urban")


def to_dn(x, clip, idx):
    lo, hi = clip[bands.ALL.index(METRIC_LAYOUT[idx]) + 1]
    return lo + (x + 1.0) * 0.5 * (hi - lo)


def to_uint8(dn, lo, hi):
    return ((dn - lo) / (hi - lo)).clamp(0, 1).mul(255).round().to(torch.uint8)


def stack_triple(dn, names, stretch):
    chans = [to_uint8(dn[..., B[n]], *stretch[n]) for n in names]
    x = torch.stack(chans, dim=1).float()
    x = torch.nn.functional.interpolate(
        x, size=(INCEPTION_SIZE, INCEPTION_SIZE), mode="bilinear",
        align_corners=False, antialias=True)
    return x.round().clamp(0, 255).to(torch.uint8)


def indices(dn):
    nir, red, green = dn[..., B["B8"]], dn[..., B["B4"]], dn[..., B["B3"]]
    ndvi = (nir - red) / (nir + red).clamp(min=1e-6)
    ndwi = (green - nir) / (green + nir).clamp(min=1e-6)
    return ndvi, ndwi


def main():
    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(DATA_DIR, STRETCH_FILE)) as f:
        pct = json.load(f)["percentiles_dn"]
    stretch = {n: (pct[n][STRETCH_PCT[0]], pct[n][STRETCH_PCT[1]]) for n in B}
    for n, (lo, hi) in stretch.items():
        print(f"stretch {n}: {lo:.0f} - {hi:.0f} DN  (train {STRETCH_PCT[0]}"
              f"-{STRETCH_PCT[1]})")
    with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): tuple(v) for k, v in json.load(f).items()}

    X = np.load(os.path.join(DATA_DIR, f"X_{SPLIT}.npy"), mmap_mode="r")
    Y = np.load(os.path.join(DATA_DIR, f"y_{SPLIT}.npy"), mmap_mode="r")
    n, h, _, c_in = X.shape
    c_model = len(bands.LAYOUT)
    c_out = len(METRIC_LAYOUT)
    # Indices into the model's output that make up the scored layout.
    score_sel = bands.indices(METRIC_LAYOUT)
    print(bands.describe())
    print(f"[EVAL] scored on {c_out} bands: {', '.join(METRIC_LAYOUT)}")
    print(f"[EVAL] KID/NDVI/NDWI {B}, native 10 m {NATIVE}, surface {SURF}")
    assert all(METRIC_LAYOUT[B[k]] == k for k in B)
    print(f"{SPLIT} split: {n} patches, {c_in} -> {c_model} channels, {h}px\n")

    results = {}
    for arm, run_dir in RUNS:
        save_dir = f"{run_dir}/{MODEL_NAME}"
        out_path = os.path.join(save_dir, OUT_NAME)
        if SPLIT == "test" and os.path.isfile(out_path) and not FORCE:
            print(f"{arm}: {out_path} exists; the test split is scored once. "
                  f"Set FORCE=1 only to recover from a crash.")
            continue

        g_path = os.path.join(save_dir, f"{MODEL_NAME}_epoch_{EPOCH:03d}_netG.pth")
        if not os.path.isfile(g_path):
            ck = os.path.join(save_dir, "checkpoint_last.pt")
            if not os.path.isfile(ck):
                print(f"{arm}: no epoch-{EPOCH} generator, skipping")
                continue
            ckpt = torch.load(ck, map_location=device, weights_only=False)
            if ckpt.get("epoch", -1) + 1 != EPOCH:
                print(f"{arm}: checkpoint_last.pt is not epoch {EPOCH}, skipping")
                continue
            state = ckpt["netG"]
        else:
            state = torch.load(g_path, map_location=device)

        netG = Pix2PixWrapper(in_channels=c_in, out_channels=c_model,
                              img_size=h, norm=NORM_G).to(device)
        netG.load_state_dict(state)
        netG.eval()

        torch.manual_seed(KID_SEED)
        kid = {k: KernelInceptionDistance(subset_size=KID_SUBSET_SIZE,
                                          subsets=KID_SUBSETS,
                                          normalize=False).to(device)
               for k in TRIPLES}

        acc = {k: dict(n=0.0, ae=0.0, err=0.0) for k in
               ("ndvi", "ndwi", "ndvi_water", "ndwi_water",
                "ndvi_land", "ndwi_land")}
        masked_px = 0.0
        total_px = 0.0
        l1_sum, l1_n = 0.0, 0
        cls_sum = {c: 0.0 for c in COVER_CLASSES}
        cls_n = {c: 0 for c in COVER_CLASSES}
        # Near-zero bias can hide a squashed range; pooled moments over valid pixels.
        spread = {k: dict(f1=0.0, f2=0.0, r1=0.0, r2=0.0, n=0) for k in ("ndvi", "ndwi")}
        bp_c, bp_r, hf_c, hf_r = [], [], [], []
        native = NATIVE
        # B1, B9, B10 describe the atmosphere, not the surface SAR sees; scored separately.
        land_b = SURF
        band_sum = np.zeros(c_out)
        pp_l1, pp_l1_land, pp_ndvi = [], [], []

        with torch.no_grad():
            for s in range(0, n, BATCH):
                sl = slice(s, min(s + BATCH, n))
                real_A = torch.from_numpy(np.ascontiguousarray(X[sl])).to(device)
                real_B = torch.from_numpy(bands.select(np.ascontiguousarray(Y[sl])))
                real_B = real_B.to(device)[..., score_sel]
                fake_B = netG(real_A)[..., score_sel]

                abs_err = (fake_B - real_B).abs()
                l1_sum += float(abs_err.sum())
                l1_n += fake_B.numel()
                band_sum += abs_err.sum((0, 1, 2)).double().cpu().numpy()
                pp_l1.append(abs_err.mean((1, 2, 3)).cpu().numpy())
                pp_l1_land.append(abs_err[..., land_b].mean((1, 2, 3)).cpu().numpy())

                f_bp = _blur(fake_B, BP_SIGMA_LO) - _blur(fake_B, BP_SIGMA_HI)
                r_bp = _blur(real_B, BP_SIGMA_LO) - _blur(real_B, BP_SIGMA_HI)
                bp_c.append(_corr(f_bp, r_bp)[:, native].cpu().numpy())
                bp_r.append((f_bp.std((1, 2)) / (r_bp.std((1, 2)) + 1e-12))
                            [:, native].cpu().numpy())
                f_hf = fake_B - _blur(fake_B, HF_SIGMA)
                r_hf = real_B - _blur(real_B, HF_SIGMA)
                hf_c.append(_corr(f_hf, r_hf)[:, native].cpu().numpy())
                hf_r.append((f_hf.std((1, 2)) / (r_hf.std((1, 2)) + 1e-12))
                            [:, native].cpu().numpy())

                r_dn = torch.stack(
                    [to_dn(real_B[..., i], clip, i) for i in range(c_out)], -1)
                f_dn = torch.stack(
                    [to_dn(fake_B[..., i], clip, i) for i in range(c_out)], -1)

                for key, names in TRIPLES.items():
                    kid[key].update(stack_triple(r_dn, names, stretch), real=True)
                    kid[key].update(stack_triple(f_dn, names, stretch), real=False)

                r_ndvi, r_ndwi = indices(r_dn)
                f_ndvi, f_ndwi = indices(f_dn)

                px_err = (fake_B - real_B).abs().mean(-1)
                is_water = r_ndwi > WATER_NDWI
                for c, m in (("water", is_water),
                             ("dense_veg", ~is_water & (r_ndvi > 0.5)),
                             ("sparse_veg", ~is_water & (r_ndvi > 0.2) & (r_ndvi <= 0.5)),
                             ("bare_urban", ~is_water & (r_ndvi <= 0.2))):
                    cls_sum[c] += float(px_err[m].sum())
                    cls_n[c] += int(m.sum())

                nir, red, green = (r_dn[..., B["B8"]], r_dn[..., B["B4"]],
                                   r_dn[..., B["B3"]])
                valid = ((nir + red) >= INDEX_DN_FLOOR) & \
                        ((green + nir) >= INDEX_DN_FLOOR)
                water = valid & (r_ndwi > WATER_NDWI)
                land = valid & ~(r_ndwi > WATER_NDWI)
                masked_px += float((~valid).sum())
                total_px += float(valid.numel())

                vf = valid.float()
                pp_ndvi.append(((f_ndvi - r_ndvi).abs() * vf).sum((1, 2)).div(
                    vf.sum((1, 2)).clamp(min=1)).cpu().numpy())

                for name, f, r in (("ndvi", f_ndvi, r_ndvi), ("ndwi", f_ndwi, r_ndwi)):
                    fv, rv = f[valid].double(), r[valid].double()
                    sp = spread[name]
                    sp["f1"] += float(fv.sum())
                    sp["f2"] += float((fv * fv).sum())
                    sp["r1"] += float(rv.sum())
                    sp["r2"] += float((rv * rv).sum())
                    sp["n"] += fv.numel()
                    for suffix, m in (("", valid), ("_water", water), ("_land", land)):
                        d = (f - r)[m]
                        a = acc[name + suffix]
                        a["n"] += d.numel()
                        a["ae"] += float(d.abs().sum())
                        a["err"] += float(d.sum())

        row = {"epoch": EPOCH, "split": SPLIT, "n_patches": int(n),
               "model_bands": list(bands.LAYOUT), "scored_bands": list(METRIC_LAYOUT),
               "kid_subset_size": KID_SUBSET_SIZE, "kid_subsets": KID_SUBSETS,
               "index_dn_floor": INDEX_DN_FLOOR,
               "stretch_dn": {k: list(v) for k, v in stretch.items()},
               "masked_fraction": masked_px / max(total_px, 1.0),
               "L1": l1_sum / max(l1_n, 1),
               "L1_land_bands": float(np.concatenate(pp_l1_land).mean()),
               "L1_band": (band_sum / (n * h * h)).tolist(),
               "bp_corr_10m": float(np.concatenate(bp_c).mean()),
               "bp_ratio_10m": float(np.concatenate(bp_r).mean()),
               "hf_corr_10m": float(np.concatenate(hf_c).mean()),
               "hf_ratio_10m": float(np.concatenate(hf_r).mean())}
        for key in TRIPLES:
            m, sd = kid[key].compute()
            row[f"kid_{key}_mean"] = float(m)
            row[f"kid_{key}_std"] = float(sd)
        for name, a in acc.items():
            row[f"{name}_mae"] = a["ae"] / max(a["n"], 1.0)
            row[f"{name}_bias"] = a["err"] / max(a["n"], 1.0)
        total = max(sum(cls_n.values()), 1)
        for c in COVER_CLASSES:
            row[f"L1_{c}"] = cls_sum[c] / max(cls_n[c], 1)
            row[f"frac_{c}"] = cls_n[c] / total
        for name, sp in spread.items():
            n_ = max(sp["n"], 1)
            fm, rm = sp["f1"] / n_, sp["r1"] / n_
            fs = max(sp["f2"] / n_ - fm * fm, 0.0) ** 0.5
            rs = max(sp["r2"] / n_ - rm * rm, 0.0) ** 0.5
            row[f"{name}_pred_mean"], row[f"{name}_real_mean"] = fm, rm
            row[f"{name}_pred_std"], row[f"{name}_real_std"] = fs, rs
            row[f"{name}_spread_ratio"] = fs / rs if rs else float("nan")

        with open(out_path, "w") as f:
            json.dump(row, f, indent=2)
        np.savez(os.path.join(save_dir, f"per_patch_{SPLIT}{SUFFIX}.npz"),
                 l1=np.concatenate(pp_l1), l1_land=np.concatenate(pp_l1_land),
                 ndvi_mae=np.concatenate(pp_ndvi))
        results[arm] = row

        print(f"{arm:12} L1 {row['L1']:.5f}  BPcorr10m {row['bp_corr_10m']:.4f}  "
              f"KID rgb {row['kid_rgb_mean']:.4f}+-{row['kid_rgb_std']:.4f}  "
              f"false {row['kid_false_colour_mean']:.4f}"
              f"+-{row['kid_false_colour_std']:.4f}  "
              f"NDVI mae {row['ndvi_mae']:.4f} bias {row['ndvi_bias']:+.4f}  "
              f"NDWI mae {row['ndwi_mae']:.4f} bias {row['ndwi_bias']:+.4f}")

    if not results:
        return
    print(f"\n{'run':12} {'L1':>8} {'BPcorr':>7} {'KID rgb':>8} {'KID fc':>8} "
          f"{'NDVI mae':>9} {'NDVI bias':>10} {'NDWI mae':>9} {'NDWI bias':>10}")
    for a in results:
        r = results[a]
        print(f"{a:12} {r['L1']:8.5f} {r['bp_corr_10m']:7.4f} {r['kid_rgb_mean']:8.4f} "
              f"{r['kid_false_colour_mean']:8.4f} {r['ndvi_mae']:9.4f} "
              f"{r['ndvi_bias']:+10.4f} {r['ndwi_mae']:9.4f} {r['ndwi_bias']:+10.4f}")

    print(f"\n{'run':12}" + "".join(f"{'L1 ' + c:>16}" for c in COVER_CLASSES))
    for a in results:
        r = results[a]
        print(f"{a:12}" + "".join(f"{r['L1_' + c]:16.5f}" for c in COVER_CLASSES))
    r = next(iter(results.values()))
    print(f"{'pixel share':12}" + "".join(f"{100 * r['frac_' + c]:15.1f}%"
                                          for c in COVER_CLASSES))


if __name__ == "__main__":
    from report_log import save_output
    save_output(f"eval_{'finals' if FINALS else 'arms'}_{SPLIT}{bands.RUN_SUFFIX}{SUFFIX}")
    main()
