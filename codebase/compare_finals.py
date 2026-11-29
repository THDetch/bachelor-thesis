"""Registered A3-g3 vs L1-only comparison on the 3-seed finals, from history.csv only.

    python compare_finals.py
"""

import csv
import numpy as np

ARMS = ["L1-only", "A3", "A3-g3"]
LAM = {"L1-only": 0, "A3": 1, "A3-g3": 3}
SEEDS = [42, 43, 44]
W = (48, 50)
T975_DF2 = 4.303

from report_log import save_output
save_output("compare_finals_history")


def load(a, s):
    with open(f"trained_arm_{a}_s{s}/pix2pix/history.csv", newline="") as f:
        return [{k: (float(v) if v not in ("", "None") else None) for k, v in r.items()}
                for r in csv.DictReader(f)]


def wm(rows, k, w=W):
    v = [r[k] for r in rows if w[0] <= int(r["epoch"]) <= w[1] and r[k] is not None]
    return float(np.mean(v)) if len(v) == w[1] - w[0] + 1 else None


H = {(a, s): load(a, s) for a in ARMS for s in SEEDS}

KEYS = [("bp_corr_10m", "probe_bp_corr_10m"), ("bp_ratio_10m", "probe_bp_ratio_10m"),
        ("hf_corr_10m", "probe_hf_corr_10m"), ("hf_ratio_10m", "probe_hf_ratio_10m"),
        ("val_L1", "val_L1"), ("train_L1", "train_G_L1_raw"),
        ("M", "probe_margin_real_fake"), ("M_lo", "probe_margin_real_fake_lo"),
        ("C", "probe_margin_real_shuf"), ("C_lo", "probe_margin_real_shuf_lo"),
        ("D_out_fake", "train_D_out_fake"), ("G_GAN", "train_G_GAN")]

V = {(a, s): {n: wm(H[(a, s)], k) for n, k in KEYS} for a in ARMS for s in SEEDS}
for a in ARMS:
    for s in SEEDS:
        v = V[(a, s)]
        v["correct"] = v["bp_corr_10m"] * v["bp_ratio_10m"]
        v["wrong"] = np.sqrt(1 - v["bp_corr_10m"] ** 2) * v["bp_ratio_10m"]

print(f"=== per seed, mean of epochs {W[0]}-{W[1]} ===")
cols = ["bp_corr_10m", "bp_ratio_10m", "correct", "wrong", "hf_corr_10m", "val_L1",
        "M", "M_lo", "C_lo"]
print(f"{'arm':8} {'seed':>4} " + " ".join(f"{c:>12}" for c in cols))
for a in ARMS:
    for s in SEEDS:
        v = V[(a, s)]
        print(f"{a:8} {s:4d} " + " ".join(
            f"{v[c]:12.5f}" if c == "val_L1" else f"{v[c]:12.4f}" for c in cols))
    print()

print("=== across seeds: mean +- sd (n=3) ===")
cols2 = ["bp_corr_10m", "bp_ratio_10m", "correct", "wrong", "hf_corr_10m",
         "hf_ratio_10m", "val_L1", "M", "C", "D_out_fake", "G_GAN"]
S = {}
for a in ARMS:
    S[a] = {c: (np.mean([V[(a, s)][c] for s in SEEDS]),
                np.std([V[(a, s)][c] for s in SEEDS], ddof=1)) for c in cols2}
print(f"{'metric':14}" + "".join(f"{a + ' (l=' + str(LAM[a]) + ')':>24}" for a in ARMS))
for c in cols2:
    p = 5 if c == "val_L1" else 4
    print(f"{c:14}" + "".join(f"{S[a][c][0]:>14.{p}f} +- {S[a][c][1]:<6.{p}f}" for a in ARMS))

print("\n=== paired by seed vs L1-only (same seed = same data order and init) ===")
for t in ["A3", "A3-g3"]:
    print(f"\n  {t} - L1-only")
    for c in ["bp_corr_10m", "correct", "wrong", "hf_corr_10m", "val_L1"]:
        d = np.array([V[(t, s)][c] - V[("L1-only", s)][c] for s in SEEDS])
        rel = np.array([d[i] / V[("L1-only", s)][c] for i, s in enumerate(SEEDS)])
        half = T975_DF2 * d.std(ddof=1) / np.sqrt(3)
        signs = "".join("+" if x > 0 else "-" for x in d)
        print(f"    {c:12} mean {d.mean():+.5f} [{d.mean()-half:+.5f}, {d.mean()+half:+.5f}]"
              f"  rel {100*rel.mean():+6.1f}%  per-seed {signs}")

print("\n=== pre-registered comparison, A3-g3 vs L1-only, seed means ===")
t, c = S["A3-g3"], S["L1-only"]
print(f"  PRIMARY bp_corr_10m  {t['bp_corr_10m'][0]:.4f} vs {c['bp_corr_10m'][0]:.4f}  "
      f"-> {'PASS' if t['bp_corr_10m'][0] > c['bp_corr_10m'][0] else 'FAIL'}")
lim = 1.05 * c["val_L1"][0]
print(f"  GUARD   val_L1       {t['val_L1'][0]:.5f} vs limit {lim:.5f}  "
      f"-> {'PASS' if t['val_L1'][0] <= lim else 'FAIL'}")
print(f"  per seed primary: " + ", ".join(
    f"s{s} {'PASS' if V[('A3-g3', s)]['bp_corr_10m'] > V[('L1-only', s)]['bp_corr_10m'] else 'FAIL'}"
    for s in SEEDS))

print("\n=== pre-registered abort: adversarial seed with M at chance (per-epoch CI lo, 48-50) ===")
for a in ["A3", "A3-g3"]:
    for s in SEEDS:
        lo = [r["probe_margin_real_fake_lo"] for r in H[(a, s)] if W[0] <= int(r["epoch"]) <= W[1]]
        flag = "AT CHANCE -> exclude from texture claim" if min(lo) <= 0 else "ok"
        print(f"  {a:6} s{s}  M {V[(a, s)]['M']:+.4f}  min CI lo {min(lo):+.4f}  {flag}")

print("\n=== 20-epoch arm (seed 42, old cudnn) vs 50-epoch final seed 42 ===")
import json, os
for a in ARMS:
    bf = f"trained_arm_{a}/pix2pix/probe_backfill.json"
    old = None
    if os.path.isfile(bf):
        old = json.load(open(bf)).get("probe_bp_corr_10m")
    if old is None:
        with open(f"trained_arm_{a}/pix2pix/history.csv", newline="") as f:
            rr = list(csv.DictReader(f))
        if "probe_bp_corr_10m" in rr[0] and rr[19]["probe_bp_corr_10m"]:
            old = float(rr[19]["probe_bp_corr_10m"])
    new = V[(a, 42)]["bp_corr_10m"]
    print(f"  {a:8} 20 ep {old if old is None else round(old, 4)}   50 ep {new:.4f}")

print("\n=== trajectory of the primary, seed means ===")
for a in ARMS:
    pts = []
    for e in (10, 20, 30, 35, 40, 45, 50):
        pts.append(np.mean([H[(a, s)][e - 1]["probe_bp_corr_10m"] for s in SEEDS]))
    print(f"  {a:8} " + " ".join(f"{p:.4f}" for p in pts) + "   (ep 10,20,30,35,40,45,50)")
