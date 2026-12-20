"""CPU smoke test of the training script's fold mode (and that the old mode still runs).

Synthetic 256x256 data and a synthetic manifest; batch 2 and a handful of steps, so the real
networks run end to end on CPU. Every patch of outer fold 0's test role is filled with NaN: if
any of them reached training, validation or the probe, losses would turn NaN.

Checks
  - fold-mode runs complete exactly TOTAL_STEPS updates, last epoch partial, final weights
    and run_complete.json written; history.csv has one row per epoch
  - schedule: last update at lr / D, no update at lr = 0
  - pairing: L1-only and A3-g3 at the same seed share initial weights and batch order;
    another seed differs; LR_D=2e-4 is applied and named
  - probe and validation patches come from inner_val; losses finite (test fold never read)
  - early abort is not applied in fold mode
  - the old split mode still runs one epoch

    python test_train_cv.py          # a few minutes on CPU
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "train_pix2pix_lpips_ssim_generate_checkpoints_latest.py")
SEASONS = ("spring", "summer", "fall", "winter")
results = []


def ok(name, cond, info=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


def make_data(tmp):
    data = os.path.join(tmp, "data")
    os.makedirs(data)
    rng = np.random.default_rng(0)
    sizes = {"train": 12, "val": 4, "test": 4}
    rows = []
    for c, (sp, n) in enumerate(sizes.items()):
        for r in range(n):
            rows.append([sp, r, f"ROIs1_{SEASONS[r % 4]}_{c}{r // 2}", SEASONS[r % 4]])
    scenes = sorted({r[2] for r in rows})
    fold_of = {s: i % 5 for i, s in enumerate(scenes)}
    nan_rows = {(r[0], r[1]) for r in rows if fold_of[r[2]] == 0}       # fold 0 test role
    for sp, n in sizes.items():
        x = rng.uniform(-1, 1, (n, 256, 256, 2)).astype(np.float32)
        y = rng.uniform(-0.9, 0.9, (n, 256, 256, 13)).astype(np.float32)
        for (s2, r) in nan_rows:
            if s2 == sp:
                x[r] = np.nan
                y[r] = np.nan
        np.save(os.path.join(data, f"X_{sp}.npy"), x)
        np.save(os.path.join(data, f"y_{sp}.npy"), y)
        with open(os.path.join(data, f"{sp}_pairs.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "roi_group", "season", "roi_id", "patch_id", "s1_path", "s2_path"])
            for rr in [q for q in rows if q[0] == sp]:
                roi, season, sid = rr[2].split("_")
                w.writerow([sp, roi, season, sid, rr[1], "x", "y"])
    man = os.path.join(tmp, "manifest.csv")
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_split", "source_row", "scene", "season", "patch", "group", "fold"]
                   + [f"role_f{k}" for k in range(5)])
        for sp, r, sc, se in rows:
            fo = fold_of[sc]
            w.writerow([sp, r, sc, se, r, "G" + sc, fo]
                       + ["test" if fo == k else "inner_val" if fo == (k + 1) % 5 else "train"
                          for k in range(5)])
    # Old-mode run must not see NaN either: give it its own clean copy.
    legacy = os.path.join(tmp, "legacy")
    shutil.copytree(data, legacy)
    for sp, n in sizes.items():
        for kind in ("X", "y"):
            a = np.load(os.path.join(legacy, f"{kind}_{sp}.npy"))
            np.save(os.path.join(legacy, f"{kind}_{sp}.npy"), np.nan_to_num(a))
    return data, man, legacy, rows, fold_of


def train(tmp, **env):
    e = dict(os.environ, NUM_WORKERS="0", BATCH_SIZE="2", CUDA_VISIBLE_DEVICES="",
             CV_ROOT=os.path.join(tmp, "runs"), **{k: str(v) for k, v in env.items()})
    p = subprocess.run([sys.executable, SCRIPT], cwd=tmp, env=e, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def run_dir(tmp, name):
    return os.path.join(tmp, "runs", name, "pix2pix")


def main():
    tmp = tempfile.mkdtemp(prefix="train_cv_test_")
    try:
        data, man, legacy, rows, fold_of = make_data(tmp)
        base = dict(DATA_DIR=data, FOLD_MANIFEST=man, FOLD=0, TOTAL_STEPS=8)
        runs = {}
        for name, extra in (("cv_f0_L1-only_s42", dict(ARM="L1-only", SEED=42)),
                            ("cv_f0_A3-g3_s42", dict(ARM="A3-g3", SEED=42)),
                            ("cv_f0_A3-g3_s43_lrD0.0002",
                             dict(ARM="A3-g3", SEED=43, LR_D="2e-4", TOTAL_STEPS=2))):
            code, log = train(tmp, **{**base, **extra})
            ok(f"{name} exits 0", code == 0, log[-1500:] if code else "")
            runs[name] = run_dir(tmp, name)
        if not all(results):
            return

        a, g, s = (json.load(open(os.path.join(runs[n], "run_complete.json"))) for n in runs)
        ca, cg, cs = (json.load(open(os.path.join(runs[n], "config.json"))) for n in runs)
        ok("8 of 8 updates, run complete", a["complete"] and a["steps_done"] == 8
           and g["complete"])
        ok("6 steps per epoch -> 2 epochs, last partial",
           ca["steps_per_epoch"] == 6 and ca["epochs_derived"] == 2)
        with open(os.path.join(runs["cv_f0_L1-only_s42"], "history.csv")) as f:
            hist = list(csv.DictReader(f))
        ok("history.csv has one row per epoch", len(hist) == 2 and hist[-1]["step"] == "8")
        ok("decay steps D = round(0.3 * 8) = 2", ca["decay_steps"] == 2)
        ok("last update at lr / D, never at 0",
           math.isclose(a["last_update_lr_G"], 1e-4 / 2) and a["last_update_lr_G"] > 0,
           f"{a['last_update_lr_G']:.2e}")
        ok("final weights written",
           os.path.isfile(os.path.join(runs["cv_f0_L1-only_s42"], "pix2pix_final_netG.pth")))
        ok("pairing: same initial weights across arms", a["init_fingerprint"] == g["init_fingerprint"])
        ok("pairing: same batch order across arms", a["batch_order_sha1"] == g["batch_order_sha1"])
        ok("another seed changes weights and order",
           s["init_fingerprint"]["G"] != a["init_fingerprint"]["G"]
           and s["batch_order_sha1"][0] != a["batch_order_sha1"][0])
        ok("LR_D=2e-4 applied and in the run name",
           cs["lr_initial_D"] == 2e-4 and ca["lr_initial_D"] == 5e-5)

        import importlib
        os.environ["FOLD_MANIFEST"] = man
        sys.path.insert(0, HERE)
        folds = importlib.import_module("folds")
        inner = set(np.flatnonzero(folds.mask(0, "inner_val")).tolist())
        test = set(np.flatnonzero(folds.mask(0, "test")).tolist())
        ok("probe patches are inner_val of fold 0",
           set(ca["probe_manifest_rows"]) <= inner and not set(ca["probe_manifest_rows"]) & test)
        ok("train / inner_val sizes match the manifest",
           ca["train_patches"] == int(folds.mask(0, "train").sum())
           and ca["inner_val_patches"] == len(inner))
        finite = all(math.isfinite(float(r[k])) for r in hist
                     for k in ("train_G_L1_raw", "val_L1", "probe_bp_corr_10m") if r[k] != "")
        ok("losses finite: NaN-filled test fold never read", finite)
        ok("early abort not applied in fold mode",
           "early_abort" in ca and "disabled" in ca["early_abort"])

        code, log = train(tmp, DATA_DIR=legacy, ARM="L1-only", SEED=42, EPOCHS=1)
        leg = os.path.join(tmp, "trained_arm_L1-only_s42", "pix2pix")
        ok("old split mode still runs one epoch", code == 0 and os.path.isfile(
            os.path.join(leg, "history.csv")), log[-1500:] if code else "")
        if code == 0:
            cl = json.load(open(os.path.join(leg, "config.json")))
            ok("old mode keeps epoch schedule and cv_mode off", cl["cv_mode"] is False
               and cl["fold"] is None and "total_steps" not in cl)
    finally:
        if os.environ.get("KEEP") == "1":
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if results and all(results) else 'FAILURES'}: "
              f"{sum(results)}/{len(results)}")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    from report_log import save_output
    save_output("test_train_cv")
    main()
