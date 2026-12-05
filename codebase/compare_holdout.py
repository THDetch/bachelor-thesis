"""Where does the train/val gap come from? Finals scored on patches at increasing distance
from the training data: seen patches, unseen overlapping patches of training scenes,
unseen disjoint patches of training scenes, unseen scenes (val, test).

    python compare_holdout.py
"""

import json
import os

import numpy as np

from report_log import save_output

DATA_DIR = "dataset_all_seasons_scenesplit"
ARMS = ("L1-only", "A3", "A3-g3")
SEEDS = (42, 43, 44)
SETS = [("train_sample", "seen patches"),
        ("holdout_overlap", "unseen, overlaps a training patch"),
        ("holdout_disjoint", "unseen, same scenes, no shared pixels"),
        ("val", "unseen scenes"),
        ("test", "unseen scenes")]
KEYS = ["L1", "bp_corr_10m", "ndvi_mae", "ndwi_mae", "kid_rgb_mean"]


def fname(s):
    return "kid_indices.json" if s == "val" else f"kid_indices_{s}.json"


def load(arm, s):
    out = []
    for seed in SEEDS:
        p = f"trained_arm_{arm}_s{seed}/pix2pix/{fname(s)}"
        if os.path.isfile(p):
            with open(p) as f:
                out.append(json.load(f))
    return out


def baseline_l1(s):
    for p in (f"baselines_{s}.json", "baselines.json",
              "baselines_holdout_overlap_holdout_disjoint_train_sample.json"):
        p = os.path.join(DATA_DIR, p)
        if os.path.isfile(p):
            with open(p) as f:
                b = json.load(f)["baselines"]
            if s in b:
                return b[s]["per_season"]["L1"]
    return None


def main():
    save_output("compare_holdout")
    R = {(a, s): load(a, s) for a in ARMS for s, _ in SETS}
    have = [s for s, _ in SETS if all(len(R[(a, s)]) == 3 for a in ARMS)]
    missing = [s for s, _ in SETS if s not in have]
    if missing:
        print(f"[WARN] incomplete sets (need 3 seeds x 3 arms): {', '.join(missing)}")

    for k in KEYS:
        print(f"\n=== {k}, mean +- sd over seeds ===")
        print(f"{'set':18} {'what':40}" + "".join(f"{a:>20}" for a in ARMS))
        for s, what in SETS:
            if s not in have:
                continue
            line = f"{s:18} {what:40}"
            for a in ARMS:
                v = [r[k] for r in R[(a, s)]]
                line += f"{np.mean(v):>12.5f} +-{np.std(v, ddof=1):<6.4f}"
            print(line)

    if {"train_sample", "val"} <= set(have):
        print("\n=== where each set sits between seen patches (0) and unseen val scenes (1), L1 ===")
        print("    registered reading: < 0.5 means the val gap is mostly scene novelty")
        for s, what in SETS:
            if s not in have or s in ("train_sample", "val"):
                continue
            line = f"  {s:18}"
            for a in ARMS:
                pos = [(r["L1"] - t["L1"]) / (v["L1"] - t["L1"])
                       for r, t, v in zip(R[(a, s)], R[(a, "train_sample")], R[(a, "val")])]
                line += f"   {a} {np.mean(pos):+.2f} +-{np.std(pos, ddof=1):.2f}"
            print(line)

    print("\n=== L1 skill vs the per-season median baseline (0 = no skill) ===")
    for s, what in SETS:
        if s not in have:
            continue
        b = baseline_l1(s)
        if b is None:
            print(f"  {s:18} baseline not computed")
            continue
        print(f"  {s:18} baseline {b:.5f}  " + "  ".join(
            f"{a} {1 - np.mean([r['L1'] for r in R[(a, s)]]) / b:+.2f}" for a in ARMS))

    if {"holdout_overlap", "val"} <= set(have):
        print("\n=== random-split inflation: L1 on overlapping same-scene patches vs unseen scenes ===")
        for a in ARMS:
            o = np.mean([r["L1"] for r in R[(a, "holdout_overlap")]])
            v = np.mean([r["L1"] for r in R[(a, "val")]])
            print(f"  {a:8} overlap {o:.5f}  val {v:.5f}  -> a patch-level split would report "
                  f"{100 * (1 - o / v):.0f}% lower L1")


if __name__ == "__main__":
    main()
