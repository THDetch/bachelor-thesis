"""Which scenes drive the model-vs-baseline result, and is the test "water" class snow?

Needs per_patch_<split>.npz from eval_kid_indices.py and baseline_per_patch_<split>.npz
from baselines.py, plus the prepared y arrays for the brightness check.

    python scene_diagnostics.py            # test
    SPLIT=val python scene_diagnostics.py
"""

import csv
import json
import os
from collections import defaultdict

import numpy as np

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLIT = os.environ.get("SPLIT", "test")
ARMS = ("L1-only", "A3-g3")
SEEDS = (42, 43, 44)
B2, B3, B4, B8 = 1, 2, 3, 7
CHUNK = 64
# Open water is dark in the visible; snow, ice and cloud are bright.
BRIGHT_DN = 2000.0


def main():
    with open(os.path.join(DATA_DIR, f"{SPLIT}_pairs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    scene = np.array([f"{r['roi_group']}_{r['season']}_{r['roi_id']}" for r in rows])
    season = np.array([r["season"] for r in rows])

    base = np.load(os.path.join(DATA_DIR, f"baseline_per_patch_{SPLIT}.npz"))
    model = {}
    for a in ARMS:
        z = [np.load(f"trained_arm_{a}_s{s}/pix2pix/per_patch_{SPLIT}.npz") for s in SEEDS]
        model[a] = {k: np.mean([x[k] for x in z], 0) for k in ("l1", "l1_land", "ndvi_mae")}

    with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): v for k, v in json.load(f).items()}
    lo = np.array([clip[b + 1][0] for b in range(13)], dtype=np.float32)
    hi = np.array([clip[b + 1][1] for b in range(13)], dtype=np.float32)

    y = np.load(os.path.join(DATA_DIR, f"y_{SPLIT}.npy"), mmap_mode="r")
    wet_n = np.zeros(len(y))
    wet_vis = np.zeros(len(y))
    for s in range(0, len(y), CHUNK):
        dn = lo + (np.asarray(y[s:s + CHUNK], dtype=np.float32) + 1.0) * 0.5 * (hi - lo)
        g, n = dn[..., B3], dn[..., B8]
        wet = (g - n) / np.maximum(g + n, 1e-6) > 0
        vis = dn[..., [B2, B3, B4]].mean(-1)
        wet_n[s:s + len(dn)] = wet.sum((1, 2))
        wet_vis[s:s + len(dn)] = (vis * wet).sum((1, 2))

    px = y.shape[1] * y.shape[2]
    by = defaultdict(list)
    for i, sc in enumerate(scene):
        by[sc].append(i)

    out = []
    for sc, idx in by.items():
        idx = np.array(idx)
        wn = wet_n[idx].sum()
        out.append({
            "scene": sc, "season": season[idx[0]], "n": len(idx),
            "ndwi_pos_frac": wn / (len(idx) * px),
            "ndwi_pos_vis_dn": wet_vis[idx].sum() / wn if wn else float("nan"),
            "base": base["per_season_l1"][idx].mean(),
            "base_land": base["per_season_l1_land"][idx].mean(),
            **{f"{a}": model[a]["l1"][idx].mean() for a in ARMS},
            **{f"{a}_land": model[a]["l1_land"][idx].mean() for a in ARMS},
        })

    # Contribution to the pooled gap: (model - baseline) x patches in the scene.
    for r in out:
        r["gap_weight"] = (r["L1-only"] - r["base"]) * r["n"]
    out.sort(key=lambda r: -r["gap_weight"])

    print(f"=== {SPLIT}: per scene, L1 over all bands (seed means), sorted by where "
          f"L1-only loses most to the per-season baseline ===")
    print(f"{'scene':26} {'seas':6} {'n':>4} {'NDWI>0':>7} {'vis DN':>7} "
          f"{'base':>7} {'L1-only':>8} {'A3-g3':>7} {'skill':>6}")
    for r in out:
        flag = "  <- bright" if r["ndwi_pos_vis_dn"] > BRIGHT_DN and r["ndwi_pos_frac"] > 0.05 else ""
        print(f"{r['scene']:26} {r['season']:6} {r['n']:4d} {100 * r['ndwi_pos_frac']:6.1f}% "
              f"{r['ndwi_pos_vis_dn']:7.0f} {r['base']:7.4f} {r['L1-only']:8.4f} "
              f"{r['A3-g3']:7.4f} {1 - r['L1-only'] / r['base']:+6.2f}{flag}")

    def pooled(keep):
        sel = np.isin(scene, [r["scene"] for r in keep])
        b, b_l = base["per_season_l1"][sel].mean(), base["per_season_l1_land"][sel].mean()
        return {a: (1 - model[a]["l1"][sel].mean() / b,
                    1 - model[a]["l1_land"][sel].mean() / b_l) for a in ARMS}

    print(f"\n=== pooled skill vs per-season baseline (all bands / surface bands only) ===")
    for label, keep in (("all scenes", out),
                        ("without worst scene", out[1:]),
                        ("without worst 2", out[2:]),
                        ("without bright-water scenes",
                         [r for r in out if not (r["ndwi_pos_vis_dn"] > BRIGHT_DN
                                                 and r["ndwi_pos_frac"] > 0.05)])):
        p = pooled(keep)
        print(f"  {label:28} ({len(keep):2d} scenes)  " + "   ".join(
            f"{a} {p[a][0]:+.2f} / {p[a][1]:+.2f}" for a in ARMS))

    neg = sum(1 for r in out if r["L1-only"] > r["base"])
    print(f"\n  scenes where L1-only is worse than the per-season baseline: {neg} of {len(out)}")


if __name__ == "__main__":
    from report_log import save_output
    save_output(f"scene_diagnostics_{SPLIT}")
    main()
