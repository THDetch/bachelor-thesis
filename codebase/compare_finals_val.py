"""Registered comparison on the 3-seed finals, full split, from kid_indices*.json.

    python compare_finals_val.py              # validation
    SPLIT=test python compare_finals_val.py   # test
"""

import json
import os
import numpy as np

SPLIT = os.environ.get("SPLIT", "val")
FNAME = "kid_indices.json" if SPLIT == "val" else f"kid_indices_{SPLIT}.json"

from report_log import save_output
save_output(f"compare_finals_{SPLIT}")

ARMS = ("L1-only", "A3", "A3-g3")
SEEDS = (42, 43, 44)
T975 = 4.303
CLS = ("water", "dense_veg", "sparse_veg", "bare_urban")

R = {}
for a in ARMS:
    for s in SEEDS:
        R[(a, s)] = json.load(open(f"trained_arm_{a}_s{s}/pix2pix/{FNAME}"))

missing = [k for k, v in R.items() if "L1_water" not in v]
if missing:
    print(f"[WARN] no per-class L1 in: {missing}")

KEYS = ["L1", "bp_corr_10m", "bp_ratio_10m", "hf_corr_10m", "hf_ratio_10m",
        "kid_rgb_mean", "kid_false_colour_mean", "ndvi_mae", "ndvi_bias",
        "ndwi_mae", "ndwi_bias", "ndvi_land_mae", "ndwi_water_mae", "ndwi_water_bias"]
KEYS += [k for k in ("ndvi_spread_ratio", "ndwi_spread_ratio")
         if all(k in v for v in R.values())]
KEYS += [f"L1_{c}" for c in CLS if "L1_water" in R[("L1-only", 42)]]

print(f"=== full {SPLIT} split, epoch 50, mean +- sd over 3 seeds ===")
print(f"{'metric':18}" + "".join(f"{a:>22}" for a in ARMS))
for k in KEYS:
    row = f"{k:18}"
    for a in ARMS:
        v = [R[(a, s)][k] for s in SEEDS]
        row += f"{np.mean(v):>13.5f} +-{np.std(v, ddof=1):<7.5f}"
    print(row)

print("\n=== paired vs L1-only (diff, 95% t-CI, n=3), per-seed signs ===")
for t in ("A3", "A3-g3"):
    print(f"\n  {t} - L1-only")
    for k in KEYS:
        d = np.array([R[(t, s)][k] - R[("L1-only", s)][k] for s in SEEDS])
        base = np.mean([R[("L1-only", s)][k] for s in SEEDS])
        h = T975 * d.std(ddof=1) / np.sqrt(3)
        print(f"    {k:18} {d.mean():+.5f} [{d.mean() - h:+.5f}, {d.mean() + h:+.5f}]  "
              f"{100 * d.mean() / abs(base):+7.1f}%  "
              + "".join("+" if x > 0 else "-" for x in d))

print(f"\n=== registered rule, A3-g3 vs L1-only, seed means, full {SPLIT} split ===")
m = lambda a, k: np.mean([R[(a, s)][k] for s in SEEDS])
t, c = "A3-g3", "L1-only"
p = m(t, "bp_corr_10m") > m(c, "bp_corr_10m")
print(f"  PRIMARY bp_corr_10m  {m(t,'bp_corr_10m'):.4f} vs {m(c,'bp_corr_10m'):.4f}  "
      f"{'PASS' if p else 'FAIL'}")
for k in ("L1", "ndvi_mae", "ndwi_mae"):
    lim = 1.05 * m(c, k)
    print(f"  GUARD   {k:11} {m(t, k):.5f} vs limit {lim:.5f}  "
          f"{'PASS' if m(t, k) <= lim else 'FAIL'}")
print("  per seed primary: " + ", ".join(
    f"s{s} {'PASS' if R[(t, s)]['bp_corr_10m'] > R[(c, s)]['bp_corr_10m'] else 'FAIL'}"
    for s in SEEDS))

if "frac_water" in R[("L1-only", 42)]:
    print(f"\n  {SPLIT} pixel share: " + ", ".join(
        f"{cl} {100 * R[('L1-only', 42)]['frac_' + cl]:.1f}%" for cl in CLS))
