"""Smoke test of check_train_gap.py on two tiny synthetic pilot runs (CPU).

Checks: exits 0; eval()-mode inner_val L1 reproduces the history's final val_L1; the
training sample lies in fold 0's train role only (never inner_val or test); per-season
quota respected; finite values; BatchNorm state restored (asserted inside the script).
"""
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


def ok(name, cond, detail=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))


def main():
    from report_log import save_output
    save_output("test_check_train_gap")
    tmp = tempfile.mkdtemp()
    try:
        data, man, _, _, _ = T.make_data(tmp)
        shutil.copy(os.path.join(HERE, "dataset_all_seasons_scenesplit", "S2_clip.json"), data)
        for lr in ("5e-5", "2e-4"):
            code, log = T.train(tmp, DATA_DIR=data, FOLD_MANIFEST=man, FOLD=0, TOTAL_STEPS=4,
                                ARM="A3-g3", SEED=42, LR_D=lr)
            ok(f"pilot training lr_D {lr} exits 0", code == 0, log[-1500:] if code else "")
        if not all(results):
            return
        rep = os.path.join(tmp, "rep")
        env = dict(os.environ, DEV_ROOT=os.path.join(tmp, "runs"), DATA_DIR=data,
                   FOLD_MANIFEST=man, REPORTS_DIR=rep, CUDA_VISIBLE_DEVICES="", N_PER_SEASON="1")
        p = subprocess.run([sys.executable, os.path.join(HERE, "check_train_gap.py")], env=env,
                           capture_output=True, text=True)
        ok("check_train_gap exits 0", p.returncode == 0, (p.stdout + p.stderr)[-2000:])
        if p.returncode:
            return
        js = json.load(open(os.path.join(rep, "dev_pilot", "train_gap.json")))
        os.environ["FOLD_MANIFEST"] = man
        import folds
        train = set(np.flatnonzero(folds.mask(0, "train")).tolist())
        rows = set(js["train_sample_manifest_rows"])
        ok("training sample inside fold 0 train role only", rows and rows <= train)
        seasons = folds.manifest()["season"]
        per = {s: sum(1 for r in rows if seasons[r] == s) for s in set(seasons[r] for r in rows)}
        ok("at most N_PER_SEASON patches per season", max(per.values()) <= 1, per)
        for name, r in js["runs"].items():
            ok(f"{name}: inner_val eval() reproduces history val_L1", r["reproduces_history_val"],
               (r["inner_val_eval"], r["history_final_val_L1"]))
            vals = [r[k] for k in ("train_sample_eval", "train_sample_train", "inner_val_eval",
                                   "inner_val_train")]
            ok(f"{name}: all four scores finite", np.all(np.isfinite(vals)), vals)
        ok("csv written", os.path.exists(os.path.join(rep, "dev_pilot", "train_gap.csv")))
        ok("report written", os.path.exists(os.path.join(rep, "check_train_gap.txt")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        n = len(results)
        print(f"\n{'ALL PASS' if all(results) and n else 'FAILED'}: {sum(results)}/{n}")


if __name__ == "__main__":
    main()
