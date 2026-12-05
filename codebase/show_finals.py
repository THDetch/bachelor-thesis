"""Qualitative panels of the 13-band finals (epoch 50): the same patches for every arm.

Figures in reports/finals_panels/<split>_s<seed>/:
  true_colour.png   SAR | L1-only | A3 | A3-g3 | target, B4/B3/B2
  false_colour.png  the same in B8/B4/B3; near-infrared makes vegetation red
  bandpass_B8.png   the band-pass field of B8 (DoG sigma 2-8, structures repeating every
                    ~90-480 m): red/blue where the pattern is brighter/darker than its
                    surroundings. Shows where predicted mid-scale structure lines up with
                    the target and where it is invented.
  bands_<i>.png     all 13 bands of patch i, L1-only / A3-g3 / target (old appendix format)

Patches are evenly spaced through the split (the probe's rule), so nothing is hand-picked;
INDICES overrides that and must then be stated in any caption. Every model panel is titled
with that patch's L1 and band-pass correlation. Display windows are frozen training-split
statistics (saturation_train_25697.json, and the band-pass window from training patches),
never the patches shown. SAR: R = VV [-25, 0] dB, G = VH [-32.5, 0] dB, B = VV/VH, i.e.
VV - VH in dB over [0, 15] dB.

    SPLIT=val python show_finals.py
    SPLIT=test N=6 SEED=43 python show_finals.py
    SCENE=ROIs1158_spring_26 SPLIT=test N=4 python show_finals.py   # one scene, still by rule
    INDICES=12,503,2011 SPLIT=test python show_finals.py
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import bands
from arm_probe import _blur, _corr, BP_SIGMA_LO, BP_SIGMA_HI
from eval_block_a import load_generator

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLIT = os.environ.get("SPLIT", "val")
N = int(os.environ.get("N", 8))
SEED = int(os.environ.get("SEED", 42))
INDICES = os.environ.get("INDICES")
SCENE = os.environ.get("SCENE")
N_BAND_FIGS = int(os.environ.get("N_BAND_FIGS", 2))
GPU_ID = int(os.environ.get("GPU_ID", 0))
ARMS = ("L1-only", "A3", "A3-g3")
OUT_DIR = os.path.join(os.environ.get("REPORTS_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reports"), "finals_panels",
    f"{SPLIT}_s{SEED}" + (f"_{SCENE}" if SCENE else ""))
GAMMA = 1 / 2.2               # same display gamma as infer_generate_optical.py
SAR_RATIO_DB = (0.0, 15.0)
BP_WINDOW_PATCHES = 64        # training patches that set the band-pass display window

NATIVE = bands.indices(bands.NATIVE_10M, bands.ALL)
B8 = bands.ALL.index("B8")


def stretch(dn, lo, hi, gamma=GAMMA):
    v = np.clip((dn - lo) / (hi - lo), 0, 1)
    return v ** gamma if gamma else v


def composite(dn, names, pct):
    return np.stack([stretch(dn[..., bands.ALL.index(b)], pct[b]["p2"], pct[b]["p98"])
                     for b in names], -1)


def sar_rgb(x):
    vv = (x[..., 0] + 1) / 2 * 25.0 - 25.0
    vh = (x[..., 1] + 1) / 2 * 32.5 - 32.5
    return np.stack([stretch(vv, -25.0, 0.0, None), stretch(vh, -32.5, 0.0, None),
                     stretch(vv - vh, *SAR_RATIO_DB, None)], -1)


def bandpass(y):
    t = torch.from_numpy(np.ascontiguousarray(y))
    return (_blur(t, BP_SIGMA_LO) - _blur(t, BP_SIGMA_HI)).numpy()


def main():
    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)
    X = np.load(os.path.join(DATA_DIR, f"X_{SPLIT}.npy"), mmap_mode="r")
    Y = np.load(os.path.join(DATA_DIR, f"y_{SPLIT}.npy"), mmap_mode="r")
    with open(os.path.join(DATA_DIR, f"{SPLIT}_pairs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(DATA_DIR, "saturation_train_25697.json")) as f:
        pct = json.load(f)["percentiles_dn"]
    with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): v for k, v in json.load(f).items()}
    lo = np.array([clip[i + 1][0] for i in range(13)], dtype=np.float32)
    hi = np.array([clip[i + 1][1] for i in range(13)], dtype=np.float32)
    to_dn = lambda y: lo + (y + 1) * 0.5 * (hi - lo)

    scenes = [f"{r['roi_group']}_{r['season']}_{r['roi_id']}" for r in rows]
    if INDICES:
        idx = np.array([int(i) for i in INDICES.split(",")])
        rule = f"explicit INDICES {INDICES}"
    elif SCENE:
        own = np.array([i for i, s in enumerate(scenes) if s == SCENE])
        if not len(own):
            raise SystemExit(f"no patch of scene {SCENE} in {SPLIT}")
        idx = own[np.linspace(0, len(own) - 1, min(N, len(own))).astype(int)]
        rule = f"{len(idx)} patches evenly spaced through scene {SCENE}"
    else:
        idx = np.linspace(0, len(X) - 1, N).astype(int)
        rule = f"{N} patches evenly spaced through {SPLIT}"
    x = np.asarray(X[idx], dtype=np.float32)
    y = np.asarray(Y[idx], dtype=np.float32)
    print(f"[PANELS] {rule}: {idx.tolist()}, seed {SEED}, epoch 50, device {device}")

    preds = {}
    for arm in ARMS:
        save_dir = os.path.join(f"trained_arm_{arm}_s{SEED}", "pix2pix")
        g = load_generator(save_dir, x.shape[-1], 13, x.shape[1], device)
        if g is None:
            print(f"[PANELS] {arm}: no epoch-50 generator in {save_dir}, skipping")
            continue
        with torch.no_grad():
            preds[arm] = g(torch.from_numpy(x).to(device)).cpu().numpy()
    if not preds:
        raise SystemExit("no generators found")

    bp_true = bandpass(y)
    score = {}
    for arm, p in preds.items():
        bp = bandpass(p)
        corr = _corr(torch.from_numpy(bp), torch.from_numpy(bp_true)).numpy()[:, NATIVE].mean(1)
        score[arm] = (np.abs(p - y).mean((1, 2, 3)), corr)

    # Band-pass display window from training patches, never from the patches shown.
    Yt = np.load(os.path.join(DATA_DIR, "y_train.npy"), mmap_mode="r")
    ti = np.linspace(0, len(Yt) - 1, BP_WINDOW_PATCHES).astype(int)
    bp_w = float(np.percentile(np.abs(bandpass(np.asarray(Yt[ti, :, :, B8:B8 + 1],
                                                          np.float32))), 99))

    labels = [f"#{i}  {rows[i]['season']} {rows[i]['roi_group']}_{rows[i]['roi_id']}" for i in idx]
    print(f"\n{'patch':34}" + "".join(f"{a + ' L1':>14}{a + ' bp r':>14}" for a in preds))
    for k, lab in enumerate(labels):
        print(f"{lab:34}" + "".join(f"{score[a][0][k]:14.4f}{score[a][1][k]:+14.3f}" for a in preds))

    cols = ["SAR (VV, VH, VV/VH)"] + list(preds) + ["target"]

    def grid(name, render, title_note, cmap=None, vlim=None):
        fig, axes = plt.subplots(len(idx), len(cols), figsize=(2.3 * len(cols), 2.4 * len(idx)),
                                 squeeze=False)
        for r in range(len(idx)):
            panels = [("sar", None)] + [(a, preds[a][r]) for a in preds] + [("target", y[r])]
            for c, (key, img) in enumerate(panels):
                ax = axes[r, c]
                if key == "sar":
                    ax.imshow(sar_rgb(x[r]))
                else:
                    shown = render(img)
                    ax.imshow(shown, cmap=cmap, vmin=-vlim if vlim else None,
                              vmax=vlim if vlim else None, interpolation="nearest")
                if key in score:
                    ax.set_title(f"L1 {score[key][0][r]:.3f}  r {score[key][1][r]:+.2f}", fontsize=7)
                if r == 0:
                    ax.text(0.5, 1.18, cols[c], transform=ax.transAxes, ha="center", fontsize=9,
                            weight="bold")
                if c == 0:
                    ax.set_ylabel(labels[r], fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{title_note}  |  {SPLIT}, seed {SEED}, epoch 50  |  {rule}\n"
                     f"titles: L1 over 13 bands (normalised units); r = band-pass correlation, "
                     f"native 10 m bands", fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = os.path.join(OUT_DIR, name)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"[PANELS] wrote {os.path.relpath(path)}")

    grid("true_colour.png", lambda p: composite(to_dn(p), ("B4", "B3", "B2"), pct),
         "true colour B4/B3/B2, training p2-p98 windows")
    grid("false_colour.png", lambda p: composite(to_dn(p), ("B8", "B4", "B3"), pct),
         "false colour B8/B4/B3, training p2-p98 windows")
    grid("bandpass_B8.png", lambda p: bandpass(p[None, ..., [B8]])[0, ..., 0],
         f"B8 band-pass (DoG 2-8 px), window +-{bp_w:.3f} = training p99", cmap="RdBu_r",
         vlim=bp_w)

    for k in range(min(N_BAND_FIGS, len(idx))):
        show = [a for a in ("L1-only", "A3-g3") if a in preds]
        fig, axes = plt.subplots(len(show) + 1, 13, figsize=(13 * 1.25, 1.4 * (len(show) + 1)),
                                 squeeze=False)
        for r, (lab, img) in enumerate([(a, preds[a][k]) for a in show] + [("target", y[k])]):
            dn = to_dn(img)
            for b, name in enumerate(bands.ALL):
                ax = axes[r, b]
                ax.imshow(stretch(dn[..., b], pct[name]["p2"], pct[name]["p98"], None),
                          cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(name, fontsize=8)
                if b == 0:
                    ax.set_ylabel(lab, fontsize=8)
        fig.suptitle(f"{labels[k]}: all 13 bands, training p2-p98 window per band", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        path = os.path.join(OUT_DIR, f"bands_{idx[k]}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"[PANELS] wrote {os.path.relpath(path)}")


if __name__ == "__main__":
    from report_log import save_output
    save_output(f"show_finals_{SPLIT}_s{SEED}" + (f"_{SCENE}" if SCENE else ""))
    main()
