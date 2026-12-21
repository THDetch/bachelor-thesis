"""Smoke test of eval_dev_ladder.py and show_dev_panels.py on tiny synthetic runs (CPU).

Builds three paired 4-update runs (L1-only, A3-g3 lr_D 5e-5 and 2e-4), two MLP files, fold
statistics and raw GeoTIFFs for every synthetic patch, then checks: pairing and expected config
differences, seven methods scored on exactly the inner_val patches, flat medians give undefined
correlations and the per-season median has skill 0, panel selection is deterministic and lies in
the right roles, the raw-file check passes, and a GeoTIFF with B4/B8 swapped is caught.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_train_cv as T  # noqa: E402

results = []
SEASONS = ("spring", "summer", "fall", "winter")


def ok(name, cond, detail=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))


def write_tifs(data, tifdir):
    import rasterio
    for sp in ("train", "val", "test"):
        X = np.load(os.path.join(data, f"X_{sp}.npy"))
        Y = np.load(os.path.join(data, f"y_{sp}.npy"))
        path = os.path.join(data, f"{sp}_pairs.csv")
        rows = list(csv.DictReader(open(path, newline="")))
        for i, r in enumerate(rows):
            s1 = np.stack([-25.0 + (X[i, ..., 0] + 1) * 12.5, -32.5 + (X[i, ..., 1] + 1) * 16.25])
            s2 = np.moveaxis((Y[i] + 1) * 5000.0, -1, 0)
            for kind, arr in (("s1", s1), ("s2", s2)):
                p = os.path.join(tifdir, f"{sp}_{i}_{kind}.tif")
                with rasterio.open(p, "w", driver="GTiff", height=256, width=256,
                                   count=arr.shape[0], dtype="float32") as dst:
                    dst.write(arr.astype(np.float32))
                r[f"{kind}_path"] = p
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    from report_log import save_output
    save_output("test_dev_ladder_panels")
    tmp = tempfile.mkdtemp()
    try:
        data, man, _, _, _ = T.make_data(tmp)
        shutil.copy(os.path.join(HERE, "dataset_all_seasons_scenesplit", "S2_clip.json"), data)
        shutil.copy(os.path.join(HERE, "dataset_all_seasons_scenesplit", "S1_clip.json"), data)
        tifdir = os.path.join(tmp, "tifs")
        os.makedirs(tifdir)
        write_tifs(data, tifdir)
        for arm, lr in (("L1-only", "5e-5"), ("A3-g3", "5e-5"), ("A3-g3", "2e-4")):
            code, log = T.train(tmp, DATA_DIR=data, FOLD_MANIFEST=man, FOLD=0, TOTAL_STEPS=4,
                                ARM=arm, SEED=42, LR_D=lr)
            ok(f"training {arm} lr_D {lr} exits 0", code == 0, log[-1500:] if code else "")
        if not all(results):
            return
        os.environ["FOLD_MANIFEST"] = man
        import folds
        import pixel_mlp
        base = os.path.join(tmp, "baselines_cv")
        os.makedirs(base)
        for v in pixel_mlp.VARIANTS:
            pixel_mlp.save_npz(pixel_mlp.build(v), os.path.join(base, f"mlp_{v}_f0_s42.npz"),
                               {"variant": v, "fold": 0, "seed": 42})
        sat = json.load(open(os.path.join(HERE, "dataset_all_seasons_scenesplit",
                                          "saturation_train_25697.json")))
        stats = os.path.join(tmp, "fold_stats_f0.json")
        med = {k: [0.1 * j for j in range(-6, 7)] for k in ("all",) + SEASONS}
        json.dump({"outer_fold": 0, "role": "train", "percentiles_dn": sat["percentiles_dn"],
                   "medians_normalized": med}, open(stats, "w"))
        rep = os.path.join(tmp, "rep")
        env = dict(os.environ, DEV_ROOT=os.path.join(tmp, "runs"), DATA_DIR=data, FOLD_MANIFEST=man,
                   FOLD_STATS=stats, REPORTS_DIR=rep, BASELINES_DIR=base, CUDA_VISIBLE_DEVICES="",
                   SMOKE="1", EXPECT_STEPS="4")

        p = subprocess.run([sys.executable, os.path.join(HERE, "eval_dev_ladder.py")], env=env,
                           capture_output=True, text=True)
        ok("eval_dev_ladder exits 0", p.returncode == 0, (p.stdout + p.stderr)[-2500:])
        if p.returncode:
            return
        js = json.load(open(os.path.join(rep, "dev_pilot", "ladder.json")))
        ok("all three networks paired with the core run",
           all(r["same_initial_weights"] and r["same_batch_order"] for r in js["pairing"].values()))
        ok("config differences exactly as expected (L1-only: arm, lambda_GAN; 2e-4: lr_D)",
           all(r["config_as_expected"] for r in js["pairing"].values()),
           {k: r["config_keys_differing"] for k, r in js["pairing"].items()})
        t = {r["method"]: r for r in js["table"]}
        ok("seven methods in the table", len(t) == 7, list(t))
        ok("flat median predictions: band-pass correlation undefined",
           all(np.isnan(t[m]["bp_corr_10m"]) for m in ("median, all seasons", "median, per season")))
        ok("per-season median has L1 skill 0 against itself",
           abs(t["median, per season"]["l1_skill_vs_season_median"]) < 1e-12)
        ok("network metrics finite",
           all(np.isfinite(t[m][k]) for m in ("L1-only", "A3-g3 lrD 5e-5", "A3-g3 lrD 2e-4")
               for k in ("l1_13", "sam_deg", "bp_corr_10m", "ndvi_mae")))
        inner = set(np.flatnonzero(folds.mask(0, "inner_val")).tolist())
        rows = list(csv.DictReader(open(os.path.join(rep, "dev_pilot", "ladder_per_patch.csv"))))
        ok("per-patch rows = 7 methods x inner_val, only inner_val patches",
           len(rows) == 7 * len(inner) and {int(r["manifest_row"]) for r in rows} == inner)

        p = subprocess.run([sys.executable, os.path.join(HERE, "show_dev_panels.py")], env=env,
                           capture_output=True, text=True)
        ok("show_dev_panels exits 0", p.returncode == 0, (p.stdout + p.stderr)[-2500:])
        if p.returncode:
            return
        pdir = os.path.join(rep, "dev_pilot", "panels")
        meta = json.load(open(os.path.join(pdir, "panel_patches.json")))
        ver = json.load(open(os.path.join(pdir, "verification.json")))
        for role in ("inner_val", "train"):
            sel = {m["manifest_row"] for m in meta if m["role"] == role}
            ok(f"{role}: selection non-empty and inside the role",
               sel and sel <= set(np.flatnonzero(folds.mask(0, role)).tolist()))
            ok(f"{role}: raw GeoTIFF check ok", ver[role]["status"] == "ok", ver[role]["status"])
            ok(f"{role}: a B4/B8 swap would be detected",
               all(r["max_abs_diff_y_if_B4_B8_swapped"] > 1e-3 for r in ver[role]["patches"]))
            for view in ("true_colour", "false_colour"):
                ok(f"{role} {view} figure written", os.path.exists(os.path.join(pdir, f"{role}_{view}.png")))
        import show_dev_panels as S
        ds = folds.FoldDataset(0, "inner_val", data)
        ok("selection deterministic", S.select(ds) == S.select(ds))

        # Corrupt one selected inner_val patch: swap B4 and B8 in its raw S2 file.
        import rasterio
        victim = next(m for m in meta if m["role"] == "inner_val")["s2_path"]
        with rasterio.open(victim) as src:
            a = src.read()
        a[[3, 7]] = a[[7, 3]]
        with rasterio.open(victim, "w", driver="GTiff", height=256, width=256, count=13,
                           dtype="float32") as dst:
            dst.write(a)
        p = subprocess.run([sys.executable, os.path.join(HERE, "show_dev_panels.py")], env=env,
                           capture_output=True, text=True)
        ok("swapped bands in a raw file -> MISMATCH and non-zero exit",
           p.returncode != 0 and "MISMATCH" in p.stdout + p.stderr, (p.stdout + p.stderr)[-800:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        n = len(results)
        print(f"\n{'ALL PASS' if all(results) and n else 'FAILED'}: {sum(results)}/{n}")


if __name__ == "__main__":
    main()
