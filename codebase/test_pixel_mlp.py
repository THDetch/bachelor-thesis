"""Known-answer test of pixel_mlp.py on a synthetic pixel sample.

Targets are a known function of VV/VH plus a season offset, so a working fit must
  - beat the per-band training median clearly (sar variant),
  - beat the sar variant when given the season (sar_season variant).
Every pixel of outer fold 0's test role is NaN: a finite result proves it was never read.
Also checks the stopping rule on hand-made curves, determinism per seed, that saved weights
reproduce the reported inner-val L1, predict() on patch-shaped input, and that subset runs merge.

    python test_pixel_mlp.py
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEASONS = ("spring", "summer", "fall", "winter")
N, PX = 200, 1000
results = []


def ok(name, cond, info=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


OFFSETS = np.array([-0.3, -0.1, 0.1, 0.3])


def target_with_offset(x, off):
    a = np.linspace(0.5, 1.5, 13)
    c = np.linspace(-1.0, 1.0, 13)
    return np.clip(0.5 * np.tanh(a * x[..., :1] + c * x[..., 1:2]) + off[..., None], -0.95, 0.95)


def target(x, season_idx):
    return target_with_offset(x, OFFSETS[season_idx])


def make(tmp):
    rng = np.random.default_rng(3)
    seasons = [SEASONS[i % 4] for i in range(N)]
    scenes = [f"ROIs1_{seasons[i]}_{i // 4}" for i in range(N)]
    uniq = sorted(set(scenes))
    fold_of = {s: i % 5 for i, s in enumerate(uniq)}
    man = os.path.join(tmp, "manifest.csv")
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_split", "source_row", "scene", "season", "patch", "group", "fold"]
                   + [f"role_f{k}" for k in range(5)])
        for i in range(N):
            fo = fold_of[scenes[i]]
            w.writerow(["train", i, scenes[i], seasons[i], i, "G" + scenes[i], fo]
                       + ["test" if fo == k else "inner_val" if fo == (k + 1) % 5 else "train"
                          for k in range(5)])
    pix = os.path.join(tmp, "pix")
    os.makedirs(pix)
    X = rng.uniform(-1, 1, (N, PX, 2)).astype(np.float32)
    sidx = np.array([SEASONS.index(s) for s in seasons])
    Y = target(X, np.repeat(sidx[:, None], PX, 1)).astype(np.float32)
    Y += rng.normal(0, 0.02, Y.shape).astype(np.float32)
    test0 = np.array([fold_of[s] == 0 for s in scenes])
    X[test0] = np.nan
    Y[test0] = np.nan
    np.save(os.path.join(pix, "pixel_sample_X.npy"), X)
    np.save(os.path.join(pix, "pixel_sample_y.npy"), Y)
    with open(man, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    json.dump({"seed": 1, "px_per_patch": PX, "manifest_sha256": sha},
              open(os.path.join(pix, "pixel_sample.json"), "w"))
    return man, pix, X, Y, seasons


def run(tmp, man, pix, out, **env):
    e = dict(os.environ, FOLD_MANIFEST=man, PIXEL_DIR=pix, OUT_DIR=out, CUDA_VISIBLE_DEVICES="",
             REPORTS_DIR=os.path.join(tmp, "reports"), **env)
    p = subprocess.run([sys.executable, os.path.join(HERE, "pixel_mlp.py")], env=e,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    tmp = tempfile.mkdtemp(prefix="pixel_mlp_test_")
    try:
        man, pix, X, Y, seasons = make(tmp)
        os.environ["FOLD_MANIFEST"] = man
        sys.path.insert(0, HERE)
        import folds
        import pixel_mlp as pm

        ok("stop rule: plateau stops 3 passes after the best",
           pm.stop_state([5, 4, 3, 3.5, 3.2, 3.1]) == (3, True, False))
        ok("stop rule: an equal value is not an improvement",
           pm.stop_state([5, 3, 3, 3, 3]) == (2, True, False))
        ok("stop rule: keeps going while improving", pm.stop_state([5, 4, 3]) == (3, False, False))
        ok("stop rule: flags best at pass 20",
           pm.stop_state(list(range(20, 0, -1))) == (20, True, True))
        ok("stop rule: best at 18 of 20 is not flagged",
           pm.stop_state(list(range(20, 2, -1)) + [3.5, 3.6]) == (18, True, False))

        out = os.path.join(tmp, "out")
        code, log = run(tmp, man, pix, out, FOLDS="0", SEEDS="42,43")
        ok("fits exit 0", code == 0, log[-1500:] if code else "")
        if code:
            return
        rows = list(csv.DictReader(open(os.path.join(out, "mlp_fits.csv"))))
        ok("4 fits (2 variants x 2 seeds), weights saved", len(rows) == 4 and all(
            os.path.isfile(os.path.join(out, f"mlp_{r['variant']}_f0_s{r['seed']}.npz"))
            for r in rows))
        l1 = {(r["variant"], r["seed"]): float(r["best_inner_val_l1"]) for r in rows}
        ok("inner-val L1 finite: NaN test fold never read", all(np.isfinite(v) for v in l1.values()))
        ok("selection rule respected", all(
            1 <= int(r["best_pass"]) <= int(r["passes_run"]) <= 20
            and (int(r["passes_run"]) - int(r["best_pass"]) == 3 or int(r["passes_run"]) == 20)
            for r in rows))

        tr, va = folds.mask(0, "train"), folds.mask(0, "inner_val")
        med = np.median(Y[tr].reshape(-1, 13), 0)
        base = float(np.abs(Y[va].reshape(-1, 13) - med).mean())
        # Without the season the best possible prediction uses offset 0 (any value in
        # [-0.1, 0.1] is an L1 optimum of the four offsets); with it, only the noise remains.
        xv, yv = X[va], Y[va]
        oracle_sar = float(np.abs(yv - target_with_offset(xv, np.zeros(xv.shape[:2]))).mean())
        noise_floor = 0.02 * np.sqrt(2 / np.pi)
        ok("sar MLP beats the training-median baseline",
           l1[("sar", "42")] < base - 0.05, f"{l1[('sar', '42')]:.4f} vs median {base:.4f}")
        ok("sar MLP reaches the best L1 possible without the season",
           l1[("sar", "42")] < oracle_sar + 0.01,
           f"{l1[('sar', '42')]:.4f} vs oracle {oracle_sar:.4f}")
        ok("sar_season MLP reaches the noise floor",
           l1[("sar_season", "42")] < noise_floor + 0.005,
           f"{l1[('sar_season', '42')]:.4f} vs noise {noise_floor:.4f}")

        model, meta = pm.load_npz(os.path.join(out, "mlp_sar_season_f0_s42.npz"))
        sv = [s for s, k in zip(seasons, va) if k]
        pred = pm.predict(model, meta, X[va], sv)
        ok("saved weights reproduce the reported inner-val L1",
           abs(float(np.abs(pred - Y[va]).mean()) - l1[("sar_season", "42")]) < 1e-5)
        patch = X[va][:2, :64].reshape(2, 8, 8, 2)
        p2 = pm.predict(model, meta, patch, sv[:2])
        p1 = pm.predict(model, meta, patch[1:2], sv[1])
        ok("predict on patches: shape and per-item season", p2.shape == (2, 8, 8, 13)
           and np.allclose(p2[1:2], p1, atol=1e-6))
        ok("meta records fold rows and settings", meta["fold"] == 0 and meta["settings"]["lr"] == 1e-3
           and len(meta["train_rows_sha1"]) == 40)

        w1 = dict(np.load(os.path.join(out, "mlp_sar_f0_s42.npz")))
        out2 = os.path.join(tmp, "out2")
        run(tmp, man, pix, out2, FOLDS="0", SEEDS="42", VARIANTS="sar")
        w2 = dict(np.load(os.path.join(out2, "mlp_sar_f0_s42.npz")))
        ok("same seed gives identical weights (CPU)",
           all(np.array_equal(w1[k], w2[k]) for k in w1 if k != "meta"))
        w3 = dict(np.load(os.path.join(out, "mlp_sar_f0_s43.npz")))
        ok("another seed gives different weights",
           not all(np.array_equal(w1[k], w3[k]) for k in w1 if k != "meta"))

        run(tmp, man, pix, out, FOLDS="0", SEEDS="44", VARIANTS="sar")
        rows = list(csv.DictReader(open(os.path.join(out, "mlp_fits.csv"))))
        js = json.load(open(os.path.join(out, "mlp_fits.json")))
        ok("subset runs merge into the summary files", len(rows) == 5 and len(js["fits"]) == 5)
        code, _ = run(tmp, man, pix, out, FOLDS="0", SEEDS="7")
        ok("seeds outside 42/43/44 are refused", code != 0)

        # --- held-out synthetic set: fresh pixels, same formula, never fitted or selected on
        rng = np.random.default_rng(99)
        n_h = 20000
        xh = rng.uniform(-1, 1, (n_h, 2)).astype(np.float32)
        sh = rng.integers(0, 4, n_h)
        yh = (target(xh, sh) + rng.normal(0, 0.02, (n_h, 13))).astype(np.float32)
        names_h = [SEASONS[i] for i in sh]
        m_sar, meta_sar = pm.load_npz(os.path.join(out, "mlp_sar_f0_s42.npz"))
        m_ss, meta_ss = pm.load_npz(os.path.join(out, "mlp_sar_season_f0_s42.npz"))
        h_sar = float(np.abs(pm.predict(m_sar, meta_sar, xh[:, None, :], names_h)[:, 0] - yh).mean())
        h_ss = float(np.abs(pm.predict(m_ss, meta_ss, xh[:, None, :], names_h)[:, 0] - yh).mean())
        h_oracle = float(np.abs(yh - target_with_offset(xh, np.zeros(n_h))).mean())
        ok("held-out: sar MLP within 0.005 of the no-season optimum",
           abs(h_sar - h_oracle) < 0.005, f"{h_sar:.4f} vs {h_oracle:.4f}")
        ok("held-out: sar_season MLP within 0.005 of the noise floor",
           abs(h_ss - noise_floor) < 0.005, f"{h_ss:.4f} vs {noise_floor:.4f}")

        # --- selection and reshuffling, observed pass by pass (in-process, CPU)
        import torch
        PXa = np.load(os.path.join(pix, "pixel_sample_X.npy"), mmap_mode="r")
        PYa = np.load(os.path.join(pix, "pixel_sample_y.npy"), mmap_mode="r")
        tr_t, _, _ = pm.load_role(0, "train", PXa, PYa, "cpu")
        va_t, _, _ = pm.load_role(0, "inner_val", PXa, PYa, "cpu")
        seen = []

        def record(p, model, val, perm):
            seen.append((p, {k: v.clone() for k, v in model.state_dict().items()}, val,
                         perm.clone()))

        model, res = pm.fit(tr_t, va_t, "sar", 42, "cpu", on_pass=record)
        best = res["best_pass"]
        final = model.state_dict()
        same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)      # noqa: E731
        ok("returned weights are the best pass's weights",
           same(final, seen[best - 1][1]), f"best pass {best} of {res['passes_run']}")
        ok("... and not the last pass's (whose L1 differs)",
           best == res["passes_run"] or (not same(final, seen[-1][1])
                                         and seen[-1][2] != seen[best - 1][2]))
        ok("best pass = first minimum of the observed inner-val curve",
           best == int(np.argmin([s[2] for s in seen])) + 1
           and [s[2] for s in seen] == res["val_curve"])
        ok("fit stopped exactly 3 passes after the best (or at 20)",
           len(seen) == res["passes_run"] and (len(seen) - best == 3 or len(seen) == 20))
        n_tr = len(tr_t[0])
        ok("each pass is a fresh permutation of all training pixels",
           all(torch.equal(torch.sort(s[3]).values, torch.arange(n_tr)) for s in seen)
           and all(not torch.equal(seen[i][3], seen[i + 1][3]) for i in range(len(seen) - 1)))

        # --- the still-improving flag, forced by a 2-pass limit inside this test only
        # (pass 2 is clearly better than pass 1 here, so the flag must be raised)
        saved_limit = pm.SETTINGS["max_passes"]
        try:
            pm.SETTINGS["max_passes"] = 2
            seen.clear()
            _, res3 = pm.fit(tr_t, va_t, "sar", 42, "cpu", on_pass=record)
            curve3 = [s[2] for s in seen]
            ok("forced limit: last pass strictly best (precondition)",
               len(curve3) == 2 and curve3[1] < curve3[0], f"curve {[round(v, 5) for v in curve3]}")
            ok("forced limit: run stops at the limit, not extended", res3["passes_run"] == 2)
            ok("forced limit: flag raised", res3["still_improving_at_limit"] is True
               and res3["best_pass"] == 2)
            out3 = os.path.join(tmp, "out3")
            pm.PIXEL_DIR, pm.OUT_DIR = pix, out3
            os.environ.update(FOLDS="0", SEEDS="42", VARIANTS="sar")
            pm.main()
            r3 = list(csv.DictReader(open(os.path.join(out3, "mlp_fits.csv"))))
            j3 = json.load(open(os.path.join(out3, "mlp_fits.json")))["fits"]["mlp_sar_f0_s42"]
            ok("forced limit: flag reaches mlp_fits.csv and mlp_fits.json",
               r3[0]["still_improving_at_limit"] == "1" and r3[0]["passes_run"] == "2"
               and j3["still_improving_at_limit"] is True)
        finally:
            pm.SETTINGS["max_passes"] = saved_limit
        ok("real limit restored to 20", pm.SETTINGS["max_passes"] == 20)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if results and all(results) else 'FAILURES'}: "
              f"{sum(results)}/{len(results)}")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    from report_log import save_output
    save_output("test_pixel_mlp")
    main()
