"""Development comparison on fold 0's inner validation: baselines, L1-only and the two GAN pilots.

Same patches, same metric code (eval_dev_pilot.score), same fold-0 training windows for every
method. Fold 0's outer-test patches are never loaded. Nothing is selected or tuned here.

Methods (fixed in advance):
  median, all seasons          fold-0 training per-band median (normalised), one constant
  median, per season           fold-0 training per-band median of the patch's season
  MLP VV/VH, seed 42           baselines_cv/mlp_sar_f0_s42.npz (pixelwise, plan 4.1)
  MLP VV/VH + season, seed 42  baselines_cv/mlp_sar_season_f0_s42.npz
  L1-only, seed 42             trained_dev/cv_f0_L1-only_s42 (final weights)
  A3-g3 lr_D 5e-5, seed 42     trained_dev/cv_f0_A3-g3_s42
  A3-g3 lr_D 2e-4, seed 42     trained_dev/cv_f0_A3-g3_s42_lrD0.0002

Checks that the three networks are paired (same initial weights, same batch order, 80,000
updates) and differ in config only where expected. Metrics: L1 (13 and 10 surface bands),
SAM, band-pass / high-pass correlation and band-pass std ratio (native 10 m bands; undefined
for flat predictions), LPIPS, NDVI MAE, KID true / false colour. L1 skill against the
per-season median (pooled ratio), and paired differences, both with 95% intervals from
resampling whole geographic groups.

Files: reports/dev_pilot/ladder.json, ladder_per_patch.csv, reports/dev_ladder.txt.
"""
import csv
import json
import math
import os
from collections import OrderedDict

import numpy as np
import torch

import eval_dev_pilot as E
import folds
import pixel_mlp

BASE_DIR = os.environ.get("BASELINES_DIR", str(E.HERE / "baselines_cv"))
MLP_SEED = 42
NETS = (  # label, run name, expected config differences from the core GAN run
    ("L1-only", "cv_f0_L1-only_s42", {"arm", "lambda_GAN", "run_name", "save_dir"}),
    ("A3-g3 lrD 5e-5", "cv_f0_A3-g3_s42", set()),
    ("A3-g3 lrD 2e-4", "cv_f0_A3-g3_s42_lrD0.0002", {"lr_initial_D", "run_name", "save_dir"}),
)
CORE = "A3-g3 lrD 5e-5"
CONTRASTS = (("A3-g3 lrD 5e-5", "L1-only"), ("A3-g3 lrD 2e-4", "L1-only"),
             ("A3-g3 lrD 2e-4", "A3-g3 lrD 5e-5"), ("L1-only", "MLP VV/VH + season"),
             ("MLP VV/VH + season", "median, per season"), ("MLP VV/VH", "median, all seasons"))
SKILL_REF = "median, per season"
EXPECT_STEPS = int(os.environ.get("EXPECT_STEPS", 80000))   # tests only change this


def load_stats():
    with open(E.FOLD_STATS) as f:
        st = json.load(f)
    if st["outer_fold"] != E.FOLD or st["role"] != "train":
        raise SystemExit(f"{E.FOLD_STATS} is not fold {E.FOLD}'s training statistics")
    return st


def context(st, device):
    pct = st["percentiles_dn"]
    win = {n: (pct[n]["p2"], pct[n]["p98"]) for n in E.IDX}
    with open(os.path.join(E.DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): v for k, v in json.load(f).items()}
    lo = torch.tensor([clip[i + 1][0] for i in range(13)], device=device)
    hi = torch.tensor([clip[i + 1][1] for i in range(13)], device=device)
    return lo, hi, win


def net_dirs():
    return OrderedDict((label, os.path.join(E.DEV_ROOT, name, "pix2pix"))
                       for label, name, _ in NETS)


def check_networks():
    """Completeness, pairing and config differences of the three networks."""
    done, cfg = {}, {}
    for label, d in net_dirs().items():
        for fn, store in (("run_complete.json", done), ("config.json", cfg)):
            path = os.path.join(d, fn)
            if not os.path.exists(path):
                raise SystemExit(f"{label}: {path} missing (train it first, see the plan change log)")
            with open(path) as f:
                store[label] = json.load(f)
        c = cfg[label]
        if not (done[label]["complete"] and c["fold"] == E.FOLD and c["seed"] == 42
                and done[label]["steps_done"] == c["total_steps"] == EXPECT_STEPS):
            raise SystemExit(f"{label}: not a complete fold-{E.FOLD} seed-42 {EXPECT_STEPS}-update run")
    core = done[CORE]
    out = {}
    for label, name, expected in NETS:
        diff = {k for k in cfg[CORE] if cfg[CORE][k] != cfg[label].get(k)}
        out[label] = {"same_initial_weights": done[label]["init_fingerprint"] == core["init_fingerprint"],
                      "same_batch_order": done[label]["batch_order_sha1"] == core["batch_order_sha1"],
                      "config_keys_differing": sorted(diff),
                      "config_as_expected": diff == expected,
                      "arm": cfg[label]["arm"], "lambda_GAN": cfg[label]["lambda_GAN"],
                      "lr_D": cfg[label]["lr_initial_D"]}
    return out


def predictors(ds, device, st):
    """Ordered label -> predict(x, idx) for every method, for dataset `ds`."""
    seasons = list(ds.seasons)
    med = st["medians_normalized"]
    med_t = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in med.items()}
    out = OrderedDict()

    def const_all(x, idx):
        return med_t["all"].expand(x.shape[0], x.shape[1], x.shape[2], 13)

    def const_season(x, idx):
        return torch.stack([med_t[seasons[i]].expand(x.shape[1], x.shape[2], 13) for i in idx])

    out["median, all seasons"] = const_all
    out["median, per season"] = const_season
    for variant, label in (("sar", "MLP VV/VH"), ("sar_season", "MLP VV/VH + season")):
        path = os.path.join(BASE_DIR, f"mlp_{variant}_f{E.FOLD}_s{MLP_SEED}.npz")
        model, meta = pixel_mlp.load_npz(path)
        if meta.get("fold") != E.FOLD or meta.get("variant") != variant:
            raise SystemExit(f"{path}: meta {meta.get('fold')}/{meta.get('variant')} unexpected")

        def mlp(x, idx, model=model, meta=meta):
            p = pixel_mlp.predict(model, meta, x.cpu().numpy(), [seasons[i] for i in idx],
                                  device=device)
            return torch.from_numpy(p).to(device)
        out[label] = mlp
    for label, d in net_dirs().items():
        net = E.load_generator(d, device)
        out[label] = lambda x, idx, net=net: net(x)
    return out


def boot_draws(groups, n=E.N_BOOT, seed=E.BOOT_SEED):
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), (n, len(uniq)))
    return inv, len(uniq), picks


def ratio_ci(num, den, inv, n_groups, picks):
    """95% interval of sum(num) / sum(den) under group resampling (patch-weighted)."""
    sn = np.bincount(inv, weights=num, minlength=n_groups)
    sd = np.bincount(inv, weights=den, minlength=n_groups)
    r = sn[picks].sum(1) / sd[picks].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main():
    from report_log import save_output
    save_output("dev_ladder")
    os.makedirs(E.OUT_DIR, exist_ok=True)
    device = torch.device(f"cuda:{os.environ.get('GPU_ID', 0)}" if torch.cuda.is_available()
                          else "cpu")
    kid_cls, lp = E.perceptual_tools(device)
    pairing = check_networks()
    print(f"fold {E.FOLD}, inner_val only; device {device}")
    print("\n=== 1. networks: pairing against the core GAN run ===")
    for label, r in pairing.items():
        print(f"  {label:16} arm {r['arm']:8} lambda_GAN {r['lambda_GAN']:<4} lr_D {r['lr_D']:<8g} "
              f"same init {r['same_initial_weights']}, same batches {r['same_batch_order']}, "
              f"config diff {r['config_keys_differing']} (as expected: {r['config_as_expected']})")
    if not all(r["same_initial_weights"] and r["same_batch_order"] for r in pairing.values()):
        raise SystemExit("networks are not paired; stop")

    st = load_stats()
    ctx = context(st, device)
    ds = folds.FoldDataset(E.FOLD, "inner_val", E.DATA_DIR)
    assert ds.role == "inner_val"
    groups = np.array(ds.groups)
    print(f"\n=== 2. scoring on fold {E.FOLD} inner_val: {len(ds)} patches, "
          f"{len(set(ds.groups))} groups, {len(set(ds.scenes))} scenes ===")
    per, kid = OrderedDict(), OrderedDict()
    for label, fn in predictors(ds, device, st).items():
        per[label], kid[label] = E.score(fn, ds, ctx, device, kid_cls, lp)
        print(f"  scored {label}")

    inv, n_groups, picks = boot_draws(groups)
    table = []
    for label in per:
        row = {"method": label}
        for m in E.PATCH_METRICS:
            v = per[label][m]
            row[m] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        for k in E.TRIPLES:
            row[f"kid_{k}"] = kid[label][k][0]
            row[f"kid_{k}_subset_std"] = kid[label][k][1]
        ref = per[SKILL_REF]["l1_13"]
        row["l1_skill_vs_season_median"] = 1 - per[label]["l1_13"].sum() / ref.sum()
        lo_, hi_ = ratio_ci(per[label]["l1_13"], ref, inv, n_groups, picks)
        row["l1_skill_ci95"] = [1 - hi_, 1 - lo_]
        table.append(row)

    contrasts = []
    for a, b in CONTRASTS:
        rec = {"contrast": f"{a} minus {b}"}
        for m in E.PATCH_METRICS:
            d = per[a][m] - per[b][m]
            if np.all(np.isfinite(d)):
                ci, _ = E.group_bootstrap(d, groups)
                rec[m] = {"diff": float(d.mean()), "ci95": ci}
            else:
                rec[m] = {"diff": float("nan"), "ci95": None, "note": "undefined for a flat prediction"}
        for k in E.TRIPLES:
            rec[f"kid_{k}"] = {"diff": kid[a][k][0] - kid[b][k][0], "ci95": None}
        contrasts.append(rec)

    cols = ("l1_13", "sam_deg", "bp_corr_10m", "bp_std_ratio_10m", "lpips", "ndvi_mae",
            "kid_rgb", "kid_false_colour")
    print("\n=== 3. table (lower is better except bp corr; bp std ratio 1 = target amplitude) ===")
    print(f"  {'method':22}" + "".join(f"{c:>13}" for c in cols) + f"{'L1 skill [95% group CI]':>32}")
    for r in table:
        sk = r["l1_skill_ci95"]
        print(f"  {r['method']:22}" + "".join(
            f"{r[c]:13.4f}" if math.isfinite(r[c]) else f"{'undef.':>13}" for c in cols)
              + f"   {r['l1_skill_vs_season_median']:+.3f} [{sk[0]:+.3f}, {sk[1]:+.3f}]")
    print("\n=== 4. paired differences (mean over patches, 95% group interval) ===")
    for rec in contrasts:
        print(f"  {rec['contrast']}")
        for m in ("l1_13", "sam_deg", "bp_corr_10m", "lpips", "ndvi_mae"):
            c = rec[m]
            ci = f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]" if c["ci95"] else "undefined"
            print(f"      {m:12} {c['diff']:+.4f}  {ci}")
        print("      " + ", ".join(f"kid_{k} {rec[f'kid_{k}']['diff']:+.4f}" for k in E.TRIPLES))

    with open(os.path.join(E.OUT_DIR, "ladder_per_patch.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["manifest_row", "scene", "season", "group", "method"] + list(E.PATCH_METRICS))
        for label in per:
            for i in range(len(ds)):
                w.writerow([int(ds.rows["manifest_row"][i]), ds.scenes[i], ds.seasons[i],
                            ds.groups[i], label]
                           + [round(float(per[label][m][i]), 6) for m in E.PATCH_METRICS])
    with open(os.path.join(E.OUT_DIR, "ladder.json"), "w") as f:
        json.dump({"fold": E.FOLD, "role": "inner_val", "patches": len(ds),
                   "groups": n_groups, "mlp_seed": MLP_SEED, "pairing": pairing,
                   "windows_dn": ctx[2], "table": table, "contrasts": contrasts,
                   "skill_reference": SKILL_REF, "smoke": E.SMOKE,
                   "bootstrap": {"n": E.N_BOOT, "seed": E.BOOT_SEED, "unit": "geographic group"}},
                  f, indent=2)
    print(f"\nfiles in {E.OUT_DIR}: ladder.json, ladder_per_patch.csv")


if __name__ == "__main__":
    main()
