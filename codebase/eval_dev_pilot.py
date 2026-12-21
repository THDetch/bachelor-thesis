"""Development pilot: discriminator LR 5e-5 vs 2e-4 for A3-g3, seed 42, outer fold 0.

A development diagnostic, separate from the 35-run final inventory (plan change log
2026-12-20). Both runs are trained with the fold-mode recipe (FOLD=0, 80,000 updates) under
CV_ROOT=trained_dev; only LR_D differs. This script reads ONLY fold 0's inner_val role: the
outer test fold is never loaded.

  1. Run integrity: complete, same initial weights and batch order (pairing), LR_D as named.
  2. Training trajectories from history.csv: non-finite values, D outputs, margins M (real -
     fake) and C (real - shuffled SAR), GAN/L1 gradient ratio, inner-val L1, probe band-pass
     correlation; figure of all curves.
  3. Final weights on the full inner_val role (fold-0 training windows for every rendering):
     per patch L1 (13 bands, 10 surface bands), band-pass and high-pass correlation and
     band-pass std ratio (native 10 m bands), LPIPS (AlexNet, B4/B3/B2), NDVI MAE; KID true
     and false colour. Paired differences (2e-4 minus 5e-5) with 95% intervals from resampling
     whole geographic groups of the inner_val role.

Files: reports/dev_pilot/dev_pilot_lrD.json (table), dev_pilot_per_patch.csv,
dev_pilot_curves.png, and reports/dev_pilot_lrD.txt.

    python eval_dev_pilot.py
    SMOKE=1 ...   # tests only: allow missing torchmetrics / lpips (KID, LPIPS become NaN)
"""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
gan_repo_path = HERE / "mymodels/pytorch-CycleGAN-and-pix2pix"
if gan_repo_path.is_dir():
    sys.path.insert(0, str(gan_repo_path))
sys.path.insert(0, str(HERE))

import bands  # noqa: E402
import folds  # noqa: E402
from arm_probe import _blur, _corr, BP_SIGMA_LO, BP_SIGMA_HI, HF_SIGMA  # noqa: E402

FOLD = 0
DEV_ROOT = os.environ.get("DEV_ROOT", str(HERE / "trained_dev"))
RUNS = (("lrD 5e-5 (core)", "cv_f0_A3-g3_s42", 5e-5),
        ("lrD 2e-4", "cv_f0_A3-g3_s42_lrD0.0002", 2e-4))
DATA_DIR = os.environ.get("DATA_DIR", str(HERE / "dataset_all_seasons_scenesplit"))
FOLD_STATS = os.environ.get("FOLD_STATS", str(HERE / "geo_folds" / f"fold_stats_f{FOLD}.json"))
OUT_DIR = os.path.join(os.environ.get("REPORTS_DIR") or str(HERE / "reports"), "dev_pilot")
SMOKE = os.environ.get("SMOKE") == "1"
BATCH = 32
N_BOOT = 2000
BOOT_SEED = 0
# KID exactly as eval_kid_indices.py, with fold-0 training windows instead of the old split's.
TRIPLES = {"rgb": ("B4", "B3", "B2"), "false_colour": ("B8", "B4", "B3")}
KID_SUBSET_SIZE, KID_SUBSETS, KID_SEED, INCEPTION_SIZE = 1000, 100, 42, 299
INDEX_DN_FLOOR = 100.0
NATIVE = bands.indices(bands.NATIVE_10M, bands.ALL)
SURF = bands.indices(bands.SURFACE, bands.ALL)
IDX = {b: bands.ALL.index(b) for b in ("B2", "B3", "B4", "B8")}
PATCH_METRICS = ("l1_13", "l1_surface10", "sam_deg", "bp_corr_10m", "bp_std_ratio_10m",
                 "hf_corr_10m", "lpips", "ndvi_mae")
FLAT_STD = 1e-6          # band-pass / high-pass std below this: correlation undefined (NaN)
HIST_COLS = ("train_G_GAN", "train_G_L1_raw", "val_L1", "train_D_loss", "train_D_out_real",
             "train_D_out_fake", "train_D_out_mismatch", "probe_margin_real_fake",
             "probe_margin_real_shuf", "probe_bp_corr_10m", "train_gan_l1_grad_ratio", "lr_D")


def perceptual_tools(device):
    kid_cls, lp = None, None
    try:
        from torchmetrics.image.kid import KernelInceptionDistance as kid_cls
    except Exception as e:                                         # noqa: BLE001
        if not SMOKE:
            raise SystemExit(f"torchmetrics KID unavailable ({e}); install it or use SMOKE=1")
    try:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    except Exception as e:                                         # noqa: BLE001
        if not SMOKE:
            raise SystemExit(f"lpips unavailable ({e}); install it or use SMOKE=1")
    return kid_cls, lp


def load_generator(run_dir, device):
    from mymodels.cp2pwrapper import Pix2PixWrapper
    net = Pix2PixWrapper(in_channels=2, out_channels=13, img_size=256, norm="batch").to(device)
    net.load_state_dict(torch.load(os.path.join(run_dir, "pix2pix_final_netG.pth"),
                                   map_location=device))
    return net.eval()


def read_history(run_dir):
    with open(os.path.join(run_dir, "history.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in ("step",) + HIST_COLS:
        out[k] = np.array([float(r[k]) if r.get(k) not in (None, "", "None") else np.nan
                           for r in rows])
    out["d_collapse_flag"] = [r.get("d_collapse_flag") == "True" for r in rows]
    return out


def trajectory_summary(h):
    last = slice(-10, None)
    finite = {k: bool(np.all(np.isfinite(h[k][~np.isnan(h[k])]))) for k in HIST_COLS}
    return {
        "epochs": int(len(h["step"])), "final_step": int(h["step"][-1]),
        "all_logged_values_finite": all(finite.values()),
        "nonfinite_columns": [k for k, v in finite.items() if not v],
        "d_collapse_epochs": int(sum(h["d_collapse_flag"])),
        "D_out_fake_min": float(np.nanmin(h["train_D_out_fake"])),
        "D_out_fake_last10": float(np.nanmean(h["train_D_out_fake"][last])),
        "D_out_real_last10": float(np.nanmean(h["train_D_out_real"][last])),
        "margin_M_real_fake_last10": float(np.nanmean(h["probe_margin_real_fake"][last])),
        "margin_C_real_shuf_last10": float(np.nanmean(h["probe_margin_real_shuf"][last])),
        "gan_l1_grad_ratio_last10": float(np.nanmean(h["train_gan_l1_grad_ratio"][last])),
        "inner_val_L1_final": float(h["val_L1"][-1]),
        "inner_val_L1_min": float(np.nanmin(h["val_L1"])),
        "inner_val_L1_min_epoch": int(np.nanargmin(h["val_L1"]) + 1),
        "probe_bp_corr_final": float(h["probe_bp_corr_10m"][-1]),
    }


def to_uint8(dn, lo, hi):
    return ((dn - lo) / (hi - lo)).clamp(0, 1).mul(255).round().to(torch.uint8)


def stack_triple(dn, names, win):
    x = torch.stack([to_uint8(dn[..., IDX[n]], *win[n]) for n in names], 1).float()
    x = torch.nn.functional.interpolate(x, size=(INCEPTION_SIZE, INCEPTION_SIZE),
                                        mode="bilinear", align_corners=False, antialias=True)
    return x.round().clamp(0, 255).to(torch.uint8)


def score(predict, ds, ctx, device, kid_cls, lp):
    """predict(x, idx) -> normalised (N, H, W, 13) prediction for dataset positions idx; a
    generator can be passed directly (called as net(x))."""
    from block_a_metrics import sam_deg
    if isinstance(predict, torch.nn.Module):
        net = predict
        predict = lambda x, idx: net(x)                                # noqa: E731
    lo, hi, win = ctx
    n = len(ds)
    per = {k: np.empty(n) for k in PATCH_METRICS}
    kid = None
    if kid_cls is not None:
        torch.manual_seed(KID_SEED)
        sub = min(KID_SUBSET_SIZE, n)
        kid = {k: kid_cls(subset_size=sub, subsets=KID_SUBSETS, normalize=False).to(device)
               for k in TRIPLES}
    rgb = [IDX["B4"], IDX["B3"], IDX["B2"]]
    rgb_lo = torch.tensor([win[b][0] for b in ("B4", "B3", "B2")], device=device)
    rgb_hi = torch.tensor([win[b][1] for b in ("B4", "B3", "B2")], device=device)
    with torch.no_grad():
        for s in range(0, n, BATCH):
            idx = range(s, min(s + BATCH, n))
            pairs = [ds.arrays(i) for i in idx]
            x = torch.from_numpy(np.stack([p[0] for p in pairs])).to(device)
            real = torch.from_numpy(np.stack([p[1] for p in pairs])).to(device)
            pred = predict(x, list(idx))
            sl = slice(s, s + len(pairs))
            err = (pred - real).abs()
            per["l1_13"][sl] = err.mean((1, 2, 3)).cpu().numpy()
            per["l1_surface10"][sl] = err[..., SURF].mean((1, 2, 3)).cpu().numpy()
            f_bp = _blur(pred, BP_SIGMA_LO) - _blur(pred, BP_SIGMA_HI)
            r_bp = _blur(real, BP_SIGMA_LO) - _blur(real, BP_SIGMA_HI)
            flat = f_bp.std((1, 2)) < FLAT_STD
            per["bp_corr_10m"][sl] = _corr(f_bp, r_bp).masked_fill(flat, float("nan"))[
                :, NATIVE].mean(1).cpu().numpy()
            per["bp_std_ratio_10m"][sl] = (f_bp.std((1, 2)) / (r_bp.std((1, 2)) + 1e-12))[
                :, NATIVE].mean(1).cpu().numpy()
            f_hf, r_hf = pred - _blur(pred, HF_SIGMA), real - _blur(real, HF_SIGMA)
            per["hf_corr_10m"][sl] = _corr(f_hf, r_hf).masked_fill(
                f_hf.std((1, 2)) < FLAT_STD, float("nan"))[:, NATIVE].mean(1).cpu().numpy()
            f_dn, r_dn = lo + (pred + 1) * 0.5 * (hi - lo), lo + (real + 1) * 0.5 * (hi - lo)
            per["sam_deg"][sl] = sam_deg(f_dn, r_dn).cpu().numpy()
            if lp is not None:
                to_lp = lambda d: (((d[..., rgb] - rgb_lo) / (rgb_hi - rgb_lo)).clamp(0, 1)  # noqa
                                   * 2 - 1).permute(0, 3, 1, 2).contiguous()
                per["lpips"][sl] = lp(to_lp(f_dn), to_lp(r_dn)).flatten().cpu().numpy()
            else:
                per["lpips"][sl] = np.nan
            g, r_, nir = (r_dn[..., IDX[b]] for b in ("B3", "B4", "B8"))
            valid = ((nir + r_) >= INDEX_DN_FLOOR) & ((g + nir) >= INDEX_DN_FLOOR)
            ndvi = lambda d: (d[..., IDX["B8"]] - d[..., IDX["B4"]]) / (           # noqa
                d[..., IDX["B8"]] + d[..., IDX["B4"]]).clamp(min=1e-6)
            ae = (ndvi(f_dn) - ndvi(r_dn)).abs() * valid
            per["ndvi_mae"][sl] = (ae.sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)).cpu().numpy()
            if kid is not None:
                for k, names in TRIPLES.items():
                    kid[k].update(stack_triple(r_dn, names, win), real=True)
                    kid[k].update(stack_triple(f_dn, names, win), real=False)
    kid_out = {}
    for k in TRIPLES:
        if kid is None:
            kid_out[k] = (float("nan"), float("nan"))
        else:
            m, sd = kid[k].compute()
            kid_out[k] = (float(m), float(sd))
    return per, kid_out


def group_bootstrap(diff, groups):
    """95% interval of the mean paired difference, resampling whole groups (patch-weighted)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        draws[b] = sums[pick].sum() / cnt[pick].sum()
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], len(uniq)


def plot_curves(hists, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ("#257de0", "#f47230")                 # validated categorical slots 1-2
    titles = {"train_G_GAN": "G adversarial loss (train)", "train_G_L1_raw": "G L1 (train)",
              "val_L1": "L1 (inner validation)", "train_D_loss": "D loss (train)",
              "train_D_out_real": "D output, real (train)",
              "train_D_out_fake": "D output, generated (train)",
              "train_D_out_mismatch": "D output, wrong SAR (train)",
              "probe_margin_real_fake": "probe margin M = D(real) - D(fake)",
              "probe_margin_real_shuf": "probe margin C = D(real) - D(shuffled SAR)",
              "probe_bp_corr_10m": "probe band-pass correlation (10 m)",
              "train_gan_l1_grad_ratio": "GAN / L1 gradient norm at G output",
              "lr_D": "discriminator learning rate"}
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.5), constrained_layout=True)
    for ax, key in zip(axes.flat, HIST_COLS):
        for (label, h), c in zip(hists.items(), colours):
            ax.plot(h["step"] / 1000, h[key], color=c, lw=2, label=label)
        ax.set_title(titles[key], fontsize=10, color="#191919")
        ax.set_xlabel("update (thousands)", fontsize=8, color="#666666")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.tick_params(labelsize=8, colors="#666666")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Development pilot, fold 0, A3-g3 seed 42: discriminator LR "
                 "(inner validation only; one value per epoch)", fontsize=12, color="#191919")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device(f"cuda:{os.environ.get('GPU_ID', 0)}" if torch.cuda.is_available()
                          else "cpu")
    kid_cls, lp = perceptual_tools(device)
    print(f"fold {FOLD}, inner_val only; device {device}; runs under {DEV_ROOT}")
    if SMOKE:
        print("SMOKE=1: missing KID / LPIPS packages are tolerated (values NaN)")

    # 1. integrity ------------------------------------------------------------------------
    dirs, done, cfg = {}, {}, {}
    for label, name, lr in RUNS:
        d = os.path.join(DEV_ROOT, name, "pix2pix")
        dirs[label] = d
        with open(os.path.join(d, "run_complete.json")) as f:
            done[label] = json.load(f)
        with open(os.path.join(d, "config.json")) as f:
            cfg[label] = json.load(f)
        c = cfg[label]
        if not (done[label]["complete"] and c["fold"] == FOLD and c["arm"] == "A3-g3"
                and c["seed"] == 42 and math.isclose(c["lr_initial_D"], lr)):
            raise SystemExit(f"{name}: not a complete fold-{FOLD} A3-g3 seed-42 run at lr_D {lr}")
    a, b = (done[r[0]] for r in RUNS)
    pairing = {"same_initial_weights": a["init_fingerprint"] == b["init_fingerprint"],
               "same_batch_order": a["batch_order_sha1"] == b["batch_order_sha1"],
               "same_steps": a["steps_done"] == b["steps_done"]}
    print(f"\n=== 1. integrity === steps {a['steps_done']} / {b['steps_done']}; pairing {pairing}")
    only_lr = {k for k in cfg[RUNS[0][0]] if cfg[RUNS[0][0]][k] != cfg[RUNS[1][0]].get(k)}
    expected = {"lr_initial_D", "run_name", "save_dir"}
    print(f"  config keys that differ: {sorted(only_lr)}  (expected only {sorted(expected)})")

    # 2. trajectories ---------------------------------------------------------------------
    hists = {label: read_history(dirs[label]) for label in dirs}
    traj = {label: trajectory_summary(h) for label, h in hists.items()}
    print("\n=== 2. training trajectories ===")
    for k in traj[RUNS[0][0]]:
        print(f"  {k:32} " + "  ".join(f"{str(traj[l][k]):>22}" for l in traj))
    plot_curves(hists, os.path.join(OUT_DIR, "dev_pilot_curves.png"))

    # 3. inner-val scoring -----------------------------------------------------------------
    with open(FOLD_STATS) as f:
        st = json.load(f)
    if st["outer_fold"] != FOLD or st["role"] != "train":
        raise SystemExit(f"{FOLD_STATS} is not fold {FOLD}'s training statistics")
    pct = st["percentiles_dn"]
    win = {n: (pct[n]["p2"], pct[n]["p98"]) for n in IDX}
    with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): v for k, v in json.load(f).items()}
    lo = torch.tensor([clip[i + 1][0] for i in range(13)], device=device)
    hi = torch.tensor([clip[i + 1][1] for i in range(13)], device=device)
    ds = folds.FoldDataset(FOLD, "inner_val", DATA_DIR)
    assert ds.role == "inner_val"
    print(f"\n=== 3. final weights on fold {FOLD} inner_val: {len(ds)} patches, "
          f"{len(set(ds.groups))} groups; windows (fold {FOLD} train p2-p98) {win} ===")
    per, kid = {}, {}
    for label in dirs:
        per[label], kid[label] = score(load_generator(dirs[label], device), ds,
                                       (lo, hi, win), device, kid_cls, lp)
    l0, l1 = RUNS[0][0], RUNS[1][0]
    table = []
    for m in PATCH_METRICS:
        v0, v1 = float(np.nanmean(per[l0][m])), float(np.nanmean(per[l1][m]))
        d = per[l1][m] - per[l0][m]
        if np.all(np.isfinite(d)):
            ci, n_groups = group_bootstrap(d, np.array(ds.groups))
        else:
            ci, n_groups = [float("nan")] * 2, len(set(ds.groups))
        table.append({"metric": m, l0: v0, l1: v1, "diff_2e-4_minus_5e-5": v1 - v0,
                      "ci95_group_bootstrap": ci})
    for k in TRIPLES:
        table.append({"metric": f"kid_{k}", l0: kid[l0][k][0], l1: kid[l1][k][0],
                      "diff_2e-4_minus_5e-5": kid[l1][k][0] - kid[l0][k][0],
                      "subset_std": [kid[l0][k][1], kid[l1][k][1]],
                      "ci95_group_bootstrap": None})
    print(f"  {'metric':18} {l0:>16} {l1:>12} {'diff':>10}  95% group interval")
    for r in table:
        ci = r["ci95_group_bootstrap"]
        cis = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else f"subset std {r['subset_std']}"
        print(f"  {r['metric']:18} {r[l0]:16.5f} {r[l1]:12.5f} "
              f"{r['diff_2e-4_minus_5e-5']:+10.5f}  {cis}")
    print("  lower is better: l1, lpips, ndvi_mae, kid; higher is better: bp/hf corr; "
          "bp_std_ratio: 1 = target amplitude")

    with open(os.path.join(OUT_DIR, "dev_pilot_per_patch.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["manifest_row", "scene", "group", "run"] + list(PATCH_METRICS))
        for label in dirs:
            for i in range(len(ds)):
                w.writerow([int(ds.rows["manifest_row"][i]), ds.scenes[i], ds.groups[i], label]
                           + [round(float(per[label][m][i]), 6) for m in PATCH_METRICS])
    with open(os.path.join(OUT_DIR, "dev_pilot_lrD.json"), "w") as f:
        json.dump({"fold": FOLD, "role": "inner_val", "patches": len(ds),
                   "groups": len(set(ds.groups)), "pairing": pairing,
                   "config_keys_differing": sorted(only_lr), "trajectories": traj,
                   "table": table, "windows_dn": win, "smoke": SMOKE,
                   "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "unit": "geographic group"}},
                  f, indent=2)
    print(f"\nfiles in {OUT_DIR}: dev_pilot_lrD.json, dev_pilot_per_patch.csv, "
          f"dev_pilot_curves.png")


if __name__ == "__main__":
    from report_log import save_output
    save_output("dev_pilot_lrD")
    main()
