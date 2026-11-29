"""Side-by-side panels for chosen scenes: SAR, L1-only, A3-g3, ground truth, and a SWIR
composite of the ground truth that separates snow (cyan) from cloud (white).

Works from the prepared .npy arrays, so no GeoTIFF reading is needed. Needs torch and
the epoch-50 generators, so run it on the training machine:

    python show_scenes.py                                    # default test scenes
    SPLIT=val python show_scenes.py ROIs1868_summer_76
    python show_scenes.py ROIs1158_spring_26 ROIs2017_winter_69
"""

import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

THIS_DIR = Path(__file__).parent
gan_repo_path = THIS_DIR / "mymodels/pytorch-CycleGAN-and-pix2pix"
if gan_repo_path.is_dir():
    sys.path.insert(0, str(gan_repo_path))

from mymodels.cp2pwrapper import Pix2PixWrapper
from myutils import (_sar_rgb_from_norm_percentile, _s2_pair_to_rgb_shared,
                     _s2_to_rgb_percentile)

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLIT = os.environ.get("SPLIT", "test")
EPOCH = 50
SEED = int(os.environ.get("SEED", 42))
MODELS = ("L1-only", "A3-g3")
N_PER_SCENE = 4
OUT_DIR = THIS_DIR / "reports" / "scenes"

# Worst cloud/snow scene, the scene where L1-only loses most, another losing scene,
# and the best scene for contrast.
DEFAULT_SCENES = {
    "test": ["ROIs1158_spring_26", "ROIs2017_winter_69", "ROIs1970_fall_19",
             "ROIs1158_spring_123"],
    "val": ["ROIs1868_summer_76", "ROIs1970_fall_81"],
}

SWIR_IDX = (11, 7, 3)   # B11, B8, B4


def load_generator(arm, c_in, c_out, h, device):
    d = f"trained_arm_{arm}_s{SEED}/pix2pix"
    p = f"{d}/pix2pix_epoch_{EPOCH:03d}_netG.pth"
    if os.path.isfile(p):
        state = torch.load(p, map_location=device)
    else:
        state = torch.load(f"{d}/checkpoint_last.pt", map_location=device,
                           weights_only=False)["netG"]
    g = Pix2PixWrapper(in_channels=c_in, out_channels=c_out, img_size=h, norm="batch")
    g.load_state_dict(state)
    return g.to(device).eval()


def main():
    scenes = sys.argv[1:] or DEFAULT_SCENES[SPLIT]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(DATA_DIR, f"{SPLIT}_pairs.csv"), newline="") as f:
        ids = [f"{r['roi_group']}_{r['season']}_{r['roi_id']}" for r in csv.DictReader(f)]
    X = np.load(os.path.join(DATA_DIR, f"X_{SPLIT}.npy"), mmap_mode="r")
    Y = np.load(os.path.join(DATA_DIR, f"y_{SPLIT}.npy"), mmap_mode="r")
    _, h, _, c_in = X.shape
    c_out = Y.shape[-1]
    gens = {a: load_generator(a, c_in, c_out, h, device) for a in MODELS}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        idx = [i for i, s in enumerate(ids) if s == scene]
        if not idx:
            print(f"{scene}: not in the {SPLIT} split")
            continue
        pick = [idx[int(k)] for k in np.linspace(0, len(idx) - 1, N_PER_SCENE)]

        xa = torch.from_numpy(np.ascontiguousarray(X[pick])).to(device)
        yb = torch.from_numpy(np.ascontiguousarray(Y[pick])).to(device)
        with torch.no_grad():
            preds = {a: g(xa) for a, g in gens.items()}

        sar = _sar_rgb_from_norm_percentile(xa)
        rgb = {}
        for a, p in preds.items():
            rgb[a], gt = _s2_pair_to_rgb_shared(p, yb)
        swir = _s2_to_rgb_percentile(yb, SWIR_IDX)
        err = {a: (p - yb).abs().mean((1, 2, 3)).cpu().numpy() for a, p in preds.items()}

        cols = ["SAR (VV, VH, VV/VH)"] + [f"{a}" for a in MODELS] + \
               ["ground truth", "GT SWIR: snow cyan, cloud white"]
        fig, axes = plt.subplots(len(pick), len(cols), figsize=(3.2 * len(cols), 3.2 * len(pick)))
        for r, i in enumerate(pick):
            tiles = [sar[r]] + [rgb[a][r] for a in MODELS] + [gt[r], swir[r]]
            for c, t in enumerate(tiles):
                ax = axes[r, c]
                ax.imshow(t)
                ax.set_xticks([])
                ax.set_yticks([])
                title = cols[c] if r == 0 else ""
                if 1 <= c <= len(MODELS):
                    title += ("\n" if title else "") + f"L1 {err[MODELS[c - 1]][r]:.3f}"
                ax.set_title(title, fontsize=9)
            axes[r, 0].set_ylabel(f"patch {i}", fontsize=8)
        fig.suptitle(f"{scene} ({SPLIT}, seed {SEED}, epoch {EPOCH})", fontsize=11)
        fig.tight_layout()
        out = OUT_DIR / f"{SPLIT}_{scene}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"{scene}: {len(idx)} patches, showing {pick} -> {out.relative_to(THIS_DIR)}")


if __name__ == "__main__":
    main()
