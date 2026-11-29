"""13-band vs 10-band finals, both scored on the 10 bands they share.

Seeds are replicates, not pairs: the output layer differs, so initialisation differs.
Differences are therefore unpaired: mean +- sd per layout, Welch interval on the gap.

    python compare_bands.py              # validation
    SPLIT=test python compare_bands.py   # test
"""

import json
import os

import numpy as np

from report_log import save_output

SPLIT = os.environ.get("SPLIT", "val")
FNAME = ("kid_indices" if SPLIT == "val" else f"kid_indices_{SPLIT}") + "_c10.json"
ARMS = ("L1-only", "A3-g3")
SEEDS = (42, 43, 44)
LAYOUTS = {"13": "", "10": "_b10"}

# Two-sided 97.5% t quantiles; Welch df for two samples of 3 lies between 2 and 4.
T975 = {2: 4.303, 3: 3.182, 4: 2.776}

KEYS = ["L1", "bp_corr_10m", "bp_ratio_10m", "hf_corr_10m", "kid_rgb_mean",
        "kid_false_colour_mean", "ndvi_mae", "ndwi_mae", "ndvi_spread_ratio",
        "L1_water", "L1_dense_veg", "L1_sparse_veg", "L1_bare_urban"]


def load(arm, suffix):
    rows = []
    for s in SEEDS:
        p = f"trained_arm_{arm}_s{s}{suffix}/pix2pix/{FNAME}"
        if os.path.isfile(p):
            with open(p) as f:
                rows.append(json.load(f))
    return rows


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se else 4
    t = T975[min(4, max(2, int(np.floor(df))))]
    d = b.mean() - a.mean()
    return d, d - t * se, d + t * se


def main():
    save_output(f"compare_bands_{SPLIT}")
    data = {(a, L): load(a, suf) for a in ARMS for L, suf in LAYOUTS.items()}
    missing = [f"{a} {L}-band ({len(r)}/3)" for (a, L), r in data.items() if len(r) < 3]
    if missing:
        print(f"[WARN] incomplete: {', '.join(missing)}")

    for (a, L), rows in data.items():
        for r in rows:
            assert r.get("scored_bands") and len(r["scored_bands"]) == 10, \
                f"{a} {L}-band was not scored on the common 10 bands"

    print(f"=== {SPLIT} split, scored on the 10 shared bands, mean +- sd over seeds ===")
    print(f"{'metric':20}" + "".join(f"{a + ' ' + L + 'b':>22}" for a in ARMS for L in LAYOUTS))
    for k in KEYS:
        line = f"{k:20}"
        for a in ARMS:
            for L in LAYOUTS:
                v = [r[k] for r in data[(a, L)] if k in r]
                line += f"{np.mean(v):>13.5f} +-{np.std(v, ddof=1):<6.4f}" if len(v) > 1 \
                    else f"{'n/a':>22}"
        print(line)

    print(f"\n=== 10-band minus 13-band, Welch 95% interval (unpaired, n=3 each) ===")
    for a in ARMS:
        if len(data[(a, "13")]) < 2 or len(data[(a, "10")]) < 2:
            continue
        print(f"\n  {a}")
        for k in KEYS:
            x13 = [r[k] for r in data[(a, "13")]]
            x10 = [r[k] for r in data[(a, "10")]]
            d, lo, hi = welch(x13, x10)
            sig = "  *" if lo > 0 or hi < 0 else ""
            print(f"    {k:20} {d:+.5f} [{lo:+.5f}, {hi:+.5f}]  "
                  f"{100 * d / abs(np.mean(x13)):+6.1f}%{sig}")

    print("\n  * interval excludes 0")
    names = data[(ARMS[0], "10")][0]["scored_bands"] if data[(ARMS[0], "10")] else None
    if names:
        print(f"\n=== per band L1, mean over seeds ({SPLIT}) ===")
        print(f"{'band':5}" + "".join(f"{a + ' ' + L + 'b':>16}" for a in ARMS for L in LAYOUTS))
        for i, n in enumerate(names):
            print(f"{n:5}" + "".join(
                f"{np.mean([r['L1_band'][i] for r in data[(a, L)]]):16.5f}"
                for a in ARMS for L in LAYOUTS))


if __name__ == "__main__":
    main()
