"""Known-answer test of folds.py, build_pixel_sample.py and fold_stats.py on synthetic arrays.

Builds tiny X/y_{train,val,test}.npy (8x8 patches) whose values encode split, row, pixel and
band, plus a synthetic manifest, then checks that
  - FoldDataset returns exactly the source rows the manifest names (channel / band selection,
    return_index),
  - the pixel sample holds the right pixels, is deterministic and does not depend on order,
  - fold statistics use only training-role patches (inner_val / test are planted with values no
    training pixel has), and medians / percentiles / windows / index medians match numpy,
  - the real frozen manifest still matches its checksum.

    python test_fold_data.py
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
H = W = 8
PX = 16
results = []


def ok(name, cond, info=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


def make_data(tmp):
    data = os.path.join(tmp, "data")
    os.makedirs(data)
    sizes = {"train": 30, "val": 10, "test": 10}
    rng = np.random.default_rng(1)
    rows = []
    seasons = ("spring", "summer", "fall", "winter")
    for c, (sp, n) in enumerate(sizes.items()):
        x = np.empty((n, H, W, 2), np.float32)
        for r in range(n):
            x[r] = (c * 100 + r) / 1000 + np.arange(H * W).reshape(H, W, 1) / 1e5 \
                + np.array([0, 0.5])
        y = rng.uniform(-0.5, 0.5, (n, H, W, 13)).astype(np.float32)
        np.save(os.path.join(data, f"X_{sp}.npy"), x)
        np.save(os.path.join(data, f"y_{sp}.npy"), y)
        for r in range(n):
            rows.append((sp, r, f"ROIs1_{seasons[r % 4]}_{c}{r // 2}", seasons[r % 4]))
    # scene -> fold round robin; roles: test = fold k, inner_val = fold (k+1) % 5, rest train
    scenes = sorted({r[2] for r in rows})
    fold_of = {s: i % 5 for i, s in enumerate(scenes)}
    man = os.path.join(tmp, "manifest.csv")
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_split", "source_row", "scene", "season", "patch", "group", "fold"]
                   + [f"role_f{k}" for k in range(5)])
        for sp, r, sc, se in rows:
            fo = fold_of[sc]
            roles = ["test" if fo == k else "inner_val" if fo == (k + 1) % 5 else "train"
                     for k in range(5)]
            w.writerow([sp, r, sc, se, r, f"G{sc}", fo] + roles)
    # Plant values no training pixel has: every non-train patch of fold 0 gets +0.99 in band 0.
    fold0_nontrain = [(sp, r) for sp, r, sc, _ in rows if fold_of[sc] in (0, 1)]
    for sp in sizes:
        y = np.load(os.path.join(data, f"y_{sp}.npy"))
        for s2, r in fold0_nontrain:
            if s2 == sp:
                y[r, ..., 0] = 0.99
        np.save(os.path.join(data, f"y_{sp}.npy"), y)
    shutil.copy(os.path.join(HERE, "dataset_all_seasons_scenesplit", "S2_clip.json"), data)
    return data, man, sizes


def main():
    tmp = tempfile.mkdtemp(prefix="fold_data_test_")
    try:
        data, man, sizes = make_data(tmp)
        out = os.path.join(tmp, "out")
        env = dict(os.environ, DATA_DIR=data, FOLD_MANIFEST=man, OUT_DIR=out,
                   REPORTS_DIR=os.path.join(tmp, "reports"), PX=str(PX))
        os.environ.update({k: env[k] for k in ("DATA_DIR", "FOLD_MANIFEST")})
        sys.path.insert(0, HERE)
        import folds

        src = {sp: (np.load(os.path.join(data, f"X_{sp}.npy")),
                    np.load(os.path.join(data, f"y_{sp}.npy"))) for sp in sizes}
        m = folds.manifest()
        ok("synthetic manifest loads (no checksum for a non-default path)", len(m["fold"]) == 50)
        for k in range(5):
            n = [int(folds.mask(k, r).sum()) for r in folds.ROLES]
            if sum(n) != 50:
                break
        ok("roles partition every outer fold", sum(n) == 50)

        ds = folds.FoldDataset(2, "train", return_index=True)
        sel = folds.select(2, "train")
        good = all(np.array_equal(ds[i][0].numpy(), src[sel["source_split"][i]][0][sel["source_row"][i]])
                   and np.array_equal(ds[i][1].numpy(), src[sel["source_split"][i]][1][sel["source_row"][i]])
                   and ds[i][2] == i for i in range(len(ds)))
        ok("FoldDataset returns the manifest's source rows", good, f"{len(ds)} items")
        ds2 = folds.FoldDataset(2, "test", channel_select=1, y_select=[3, 7])
        x, y = ds2[0]
        s0 = folds.select(2, "test")
        ok("channel_select / y_select", x.shape == (H, W, 1) and y.shape == (H, W, 2)
           and np.array_equal(y.numpy(), src[s0["source_split"][0]][1][s0["source_row"][0]][..., [3, 7]])
           and ds2.y_shape == (len(ds2), H, W, 2))
        ok("splits are mixed inside one role", len(set(sel["source_split"])) > 1)
        try:
            folds.mask(5, "train")
            bad = False
        except ValueError:
            bad = True
        ok("invalid fold rejected", bad)

        p = subprocess.run([sys.executable, os.path.join(HERE, "build_pixel_sample.py")],
                           env=env, capture_output=True, text=True)
        ok("build_pixel_sample exits 0", p.returncode == 0, p.stderr[-500:])
        PXs = np.load(os.path.join(out, "pixel_sample_X.npy"))
        PYs = np.load(os.path.join(out, "pixel_sample_y.npy"))
        POS = np.load(os.path.join(out, "pixel_sample_pos.npy"))
        good = True
        for i in range(50):
            sp, r = m["source_split"][i], m["source_row"][i]
            good &= np.array_equal(PXs[i], src[sp][0][r].reshape(-1, 2)[POS[i]])
            good &= np.array_equal(PYs[i], src[sp][1][r].reshape(-1, 13)[POS[i]])
            good &= len(set(POS[i].tolist())) == PX
        ok("pixel sample holds the right pixels, no repeats", good)
        import build_pixel_sample as bps
        ok("pixel positions depend only on (split, row)",
           all(np.array_equal(POS[i], bps.positions(folds.SOURCE_SPLITS.index(m["source_split"][i]),
                                                    m["source_row"][i], H * W, PX)) for i in range(50)))
        first = POS.copy()
        subprocess.run([sys.executable, os.path.join(HERE, "build_pixel_sample.py")], env=env,
                       capture_output=True)
        ok("pixel sample is deterministic", np.array_equal(np.load(os.path.join(out,
                                                                        "pixel_sample_pos.npy")), first))

        p = subprocess.run([sys.executable, os.path.join(HERE, "fold_stats.py")], env=env,
                           capture_output=True, text=True)
        ok("fold_stats exits 0", p.returncode == 0, p.stderr[-500:])
        st = json.load(open(os.path.join(out, "fold_stats_f0.json")))
        keep = folds.mask(0, "train")
        ytr = PYs[keep].reshape(-1, 13)
        ok("fold 0 uses only training patches (planted +0.99 absent)",
           st["bands"]["B1"]["frac_at_plus_one"] == 0 and ytr[:, 0].max() < 0.5
           and st["patches"] == int(keep.sum()))
        clip = json.load(open(os.path.join(data, "S2_clip.json")))
        lo = np.array([clip[str(b + 1)][0] for b in range(13)])
        hi = np.array([clip[str(b + 1)][1] for b in range(13)])
        med = np.median(ytr, 0)
        ok("all-season medians match numpy",
           np.allclose(st["medians_normalized"]["all"], med, atol=1e-6))
        seas = np.repeat(m["season"][keep], PX)
        ok("per-season medians match numpy",
           all(np.allclose(st["medians_normalized"][s], np.median(ytr[seas == s], 0), atol=1e-6)
               for s in folds.SEASONS))
        dn = lo + (ytr.astype(np.float64) + 1) * 0.5 * (hi - lo)
        ok("percentiles match numpy (DN)",
           all(abs(st["percentiles_dn"]["B8"][f"p{q:g}"] - np.percentile(dn[:, 7], q)) < 0.05
               for q in (1, 2, 50, 98, 99)))
        rgb = [3, 2, 1]
        w_lo = round(min(np.percentile(dn[:, c], 2) for c in rgb) / 50) * 50
        w_hi = round(max(np.percentile(dn[:, c], 98) for c in rgb) / 50) * 50
        ok("display window rule", st["display_window_dn"] == [w_lo, w_hi],
           f"{st['display_window_dn']} vs {[w_lo, w_hi]}")
        g, r, n = dn[:, 2], dn[:, 3], dn[:, 7]
        valid = (n + r >= 100) & (g + n >= 100)
        ok("NDVI median over valid pixels",
           abs(st["index_medians"]["ndvi"]["all"]
               - np.median(((n - r) / np.maximum(n + r, 1e-6))[valid])) < 1e-4)
        ok("summary and sanity files written",
           os.path.isfile(os.path.join(out, "fold_stats_summary.csv"))
           and os.path.isfile(os.path.join(out, "fold_stats_sanity.json")))

        del os.environ["FOLD_MANIFEST"]
        folds._load.cache_clear()
        if os.path.isfile(folds.DEFAULT_MANIFEST):
            ok("frozen manifest matches its checksum", len(folds._load(folds.DEFAULT_MANIFEST)["fold"])
               == 32000)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASS' if all(results) else 'FAILURES'}: {sum(results)}/{len(results)}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    from report_log import save_output
    save_output("test_fold_data")
    main()
