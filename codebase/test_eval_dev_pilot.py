"""Smoke test of eval_dev_pilot.py: two tiny fold-0 pilot runs on synthetic data (CPU).

Uses test_train_cv.py's synthetic data (outer fold 0's test patches are NaN), trains A3-g3
seed 42 at lr_D 5e-5 and 2e-4 for 4 updates with the real training script, then checks that
the pilot evaluation
  - confirms pairing and that only LR_D (and the run name) differ,
  - scores exactly fold 0's inner_val patches, with finite values (test fold never read),
  - writes the table, per-patch CSV and curve figure,
  - refuses to run without KID / LPIPS unless SMOKE=1,
and checks the group bootstrap on known inputs.

    python test_eval_dev_pilot.py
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


def ok(name, cond, info=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


def main():
    tmp = tempfile.mkdtemp(prefix="dev_pilot_test_")
    try:
        data, man, _, _, _ = T.make_data(tmp)
        shutil.copy(os.path.join(HERE, "dataset_all_seasons_scenesplit", "S2_clip.json"), data)
        for lr in ("5e-5", "2e-4"):
            code, log = T.train(tmp, DATA_DIR=data, FOLD_MANIFEST=man, FOLD=0, TOTAL_STEPS=4,
                                ARM="A3-g3", SEED=42, LR_D=lr)
            ok(f"pilot training lr_D {lr} exits 0", code == 0, log[-1500:] if code else "")
        if not all(results):
            return
        sat = json.load(open(os.path.join(HERE, "dataset_all_seasons_scenesplit",
                                          "saturation_train_25697.json")))
        stats = os.path.join(tmp, "fold_stats_f0.json")
        json.dump({"outer_fold": 0, "role": "train", "percentiles_dn": sat["percentiles_dn"]},
                  open(stats, "w"))
        env = dict(os.environ, DEV_ROOT=os.path.join(tmp, "runs"), DATA_DIR=data,
                   FOLD_MANIFEST=man, FOLD_STATS=stats, REPORTS_DIR=os.path.join(tmp, "rep"),
                   CUDA_VISIBLE_DEVICES="")
        script = os.path.join(HERE, "eval_dev_pilot.py")
        p = subprocess.run([sys.executable, script], env={**env, "SMOKE": "1"},
                           capture_output=True, text=True)
        ok("evaluation exits 0 (SMOKE=1)", p.returncode == 0, (p.stdout + p.stderr)[-1500:]
           if p.returncode else "")
        if p.returncode:
            return
        out = os.path.join(tmp, "rep", "dev_pilot")
        js = json.load(open(os.path.join(out, "dev_pilot_lrD.json")))
        ok("pairing confirmed", all(js["pairing"].values()), js["pairing"])
        ok("only lr_D and the run name differ in config",
           set(js["config_keys_differing"]) == {"lr_initial_D", "run_name", "save_dir"},
           js["config_keys_differing"])
        os.environ["FOLD_MANIFEST"] = man
        import folds
        inner = set(np.flatnonzero(folds.mask(0, "inner_val")).tolist())
        rows = list(csv.DictReader(open(os.path.join(out, "dev_pilot_per_patch.csv"))))
        ok("scores exactly fold 0's inner_val patches, for both runs",
           len(rows) == 2 * len(inner) and {int(r["manifest_row"]) for r in rows} == inner)
        ok("patch metrics finite (NaN test fold never read)",
           all(np.isfinite(float(r[m])) for r in rows
               for m in ("l1_13", "l1_surface10", "bp_corr_10m", "ndvi_mae")))
        t = {r["metric"]: r for r in js["table"]}
        ok("table has fidelity, alignment and perceptual rows",
           {"l1_13", "bp_corr_10m", "lpips", "kid_rgb", "kid_false_colour"} <= set(t))
        ok("trajectories read to the last update",
           all(v["final_step"] == 4 for v in js["trajectories"].values()))
        png = os.path.join(out, "dev_pilot_curves.png")
        ok("curve figure written", os.path.isfile(png) and os.path.getsize(png) > 20000)

        sys.path.insert(0, HERE)
        import importlib
        os.environ["SMOKE"] = "1"
        E = importlib.import_module("eval_dev_pilot")
        ci, ng = E.group_bootstrap(np.full(40, 0.25), np.repeat(np.arange(8), 5))
        ok("bootstrap: constant difference gives a zero-width interval",
           ng == 8 and abs(ci[0] - 0.25) < 1e-12 and abs(ci[1] - 0.25) < 1e-12)
        d = np.repeat([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 5)
        ci, _ = E.group_bootstrap(d, np.repeat(np.arange(8), 5))
        ok("bootstrap: group-level signs give a wide interval around 0",
           ci[0] < 0 < ci[1] and ci[1] - ci[0] > 0.5, ci)

        missing = False
        try:
            import lpips  # noqa: F401
            from torchmetrics.image.kid import KernelInceptionDistance  # noqa: F401
        except Exception:                                          # noqa: BLE001
            missing = True
        if missing:
            p2 = subprocess.run([sys.executable, script], env={k: v for k, v in env.items()
                                                               if k != "SMOKE"},
                                capture_output=True, text=True)
            ok("refuses to run without KID / LPIPS unless SMOKE=1", p2.returncode != 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if results and all(results) else 'FAILURES'}: "
              f"{sum(results)}/{len(results)}")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    from report_log import save_output
    save_output("test_eval_dev_pilot")
    main()
