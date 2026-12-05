"""Reference points for the finals: what a model that ignores the SAR input scores, and
the ground-truth NDVI / NDWI distribution of each split.

Two no-skill baselines, both flat images, so their band-pass correlation is 0 by
definition:
  constant    every pixel = the training-split per-band median (the best constant
              under L1, so the baseline is not handicapped)
  per-season  the same, but the median of the patch's season

Numpy only. Needs the prepared .npy arrays, so run it where the data lives:

    python baselines.py
"""

import csv
import json
import os

import numpy as np

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLITS = tuple(os.environ.get("SPLITS", "val,test").split(","))
# Non-default splits write their own JSON so the val/test results are never replaced.
TAG = "" if SPLITS == ("val", "test") else "_" + "_".join(SPLITS)
SEASONS = ("spring", "summer", "fall", "winter")
B3, B4, B8 = 2, 3, 7
# Same as arm_probe.LAND_BANDS; B1, B9, B10 are atmospheric.
LAND_BANDS = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
INDEX_DN_FLOOR = 100.0   # same as eval_kid_indices.py
WATER_NDWI = 0.0
COVER_CLASSES = ("water", "dense_veg", "sparse_veg", "bare_urban")

SAMPLE_STRIDE = 4        # every 4th training patch for the medians
PX_PER_PATCH = 1000
SEED = 42
CHUNK = 64

FINAL_ARMS = ("L1-only", "A3", "A3-g3")
FINAL_SEEDS = (42, 43, 44)


def patch_seasons(split):
    with open(os.path.join(DATA_DIR, f"{split}_pairs.csv"), newline="") as f:
        return [r["season"] for r in csv.DictReader(f)]


def load_clip():
    with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): v for k, v in json.load(f).items()}
    lo = np.array([clip[b + 1][0] for b in range(13)], dtype=np.float32)
    hi = np.array([clip[b + 1][1] for b in range(13)], dtype=np.float32)
    return lo, hi


def to_dn(x, lo, hi):
    return lo + (x + 1.0) * 0.5 * (hi - lo)


def indices(dn):
    g, r, n = dn[..., B3], dn[..., B4], dn[..., B8]
    ndvi = (n - r) / np.maximum(n + r, 1e-6)
    ndwi = (g - n) / np.maximum(g + n, 1e-6)
    return ndvi, ndwi, (n + r >= INDEX_DN_FLOOR) & (g + n >= INDEX_DN_FLOOR)


def sample_split(split, stride, rng):
    """1000 random pixels from every `stride`-th patch, keyed by season."""
    y = np.load(os.path.join(DATA_DIR, f"y_{split}.npy"), mmap_mode="r")
    seas = patch_seasons(split)
    _, h, w, _ = y.shape
    out = {s: [] for s in SEASONS}
    for i in range(0, len(y), stride):
        r = rng.integers(0, h, PX_PER_PATCH)
        c = rng.integers(0, w, PX_PER_PATCH)
        out[seas[i]].append(np.asarray(y[i, r, c, :], dtype=np.float32))
    return {s: np.concatenate(v) for s, v in out.items() if v}


def distribution(samples, lo, hi):
    px = np.concatenate(list(samples.values()))
    ndvi, ndwi, valid = indices(to_dn(px, lo, hi))
    res = {}
    for name, v in (("ndvi", ndvi[valid]), ("ndwi", ndwi[valid])):
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        res[name] = {"mean": float(v.mean()), "std": float(v.std()),
                     "p10": float(p10), "p50": float(p50), "p90": float(p90)}
    return res


def score_baseline(split, pred_for_season, lo, hi):
    """Same definitions as eval_kid_indices.py, applied to a flat prediction."""
    y = np.load(os.path.join(DATA_DIR, f"y_{split}.npy"), mmap_mode="r")
    seas = patch_seasons(split)
    l1_sum, l1_n = 0.0, 0
    band_sum = np.zeros(13)
    pp_l1, pp_l1_land, pp_ndvi = [], [], []
    cls_sum = {c: 0.0 for c in COVER_CLASSES}
    cls_n = {c: 0 for c in COVER_CLASSES}
    acc = {k: [0.0, 0.0, 0] for k in ("ndvi", "ndwi", "ndvi_water", "ndwi_water",
                                      "ndvi_land", "ndwi_land")}

    for s in range(0, len(y), CHUNK):
        blk = np.asarray(y[s:s + CHUNK], dtype=np.float32)
        pred = np.stack([pred_for_season[seas[i]]
                         for i in range(s, s + len(blk))])[:, None, None, :]

        err = np.abs(blk - pred)
        l1_sum += float(err.sum())
        l1_n += err.size
        band_sum += err.sum((0, 1, 2), dtype=np.float64)
        pp_l1.append(err.mean((1, 2, 3)))
        pp_l1_land.append(err[..., LAND_BANDS].mean((1, 2, 3)))
        px_err = err.mean(-1)

        r_ndvi, r_ndwi, valid = indices(to_dn(blk, lo, hi))
        p_ndvi, p_ndwi, _ = indices(to_dn(pred, lo, hi))

        is_water = r_ndwi > WATER_NDWI
        for c, m in (("water", is_water),
                     ("dense_veg", ~is_water & (r_ndvi > 0.5)),
                     ("sparse_veg", ~is_water & (r_ndvi > 0.2) & (r_ndvi <= 0.5)),
                     ("bare_urban", ~is_water & (r_ndvi <= 0.2))):
            cls_sum[c] += float(px_err[m].sum())
            cls_n[c] += int(m.sum())

        water = valid & is_water
        land = valid & ~is_water
        d_ndvi = np.abs(np.broadcast_to(p_ndvi, r_ndvi.shape) - r_ndvi) * valid
        pp_ndvi.append(d_ndvi.sum((1, 2)) / np.maximum(valid.sum((1, 2)), 1))
        for name, f, r in (("ndvi", p_ndvi, r_ndvi), ("ndwi", p_ndwi, r_ndwi)):
            d = np.broadcast_to(f, r.shape) - r
            for suffix, m in (("", valid), ("_water", water), ("_land", land)):
                a = acc[name + suffix]
                a[0] += float(np.abs(d[m]).sum())
                a[1] += float(d[m].sum())
                a[2] += int(m.sum())

    pp = {"l1": np.concatenate(pp_l1), "l1_land": np.concatenate(pp_l1_land),
          "ndvi_mae": np.concatenate(pp_ndvi)}
    out = {"L1": l1_sum / l1_n, "bp_corr_10m": 0.0,
           "L1_land_bands": float(pp["l1_land"].mean()),
           "L1_band": (band_sum / (len(y) * y.shape[1] * y.shape[2])).tolist()}
    for c in COVER_CLASSES:
        out[f"L1_{c}"] = cls_sum[c] / max(cls_n[c], 1)
    for k, (ae, err, n) in acc.items():
        out[f"{k}_mae"] = ae / max(n, 1)
        out[f"{k}_bias"] = err / max(n, 1)
    return out, pp


def finals_means(split):
    fname = "kid_indices.json" if split == "val" else f"kid_indices_{split}.json"
    out = {}
    for a in FINAL_ARMS:
        rows = []
        for s in FINAL_SEEDS:
            p = f"trained_arm_{a}_s{s}/pix2pix/{fname}"
            if os.path.isfile(p):
                with open(p) as f:
                    rows.append(json.load(f))
        if rows:
            out[a] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
                      if isinstance(rows[0][k], (int, float))}
    return out


def main():
    lo, hi = load_clip()
    rng = np.random.default_rng(SEED)

    train = sample_split("train", SAMPLE_STRIDE, rng)
    allpx = np.concatenate(list(train.values()))
    med_all = np.median(allpx, 0)
    med_season = {s: np.median(v, 0) for s, v in train.items()}

    with open(os.path.join(DATA_DIR, "saturation_train_25697.json")) as f:
        p50 = json.load(f)["percentiles_dn"]
    names = list(p50)
    drift = max(abs(float(to_dn(med_all, lo, hi)[i]) - p50[names[i]]["p50"])
                for i in range(13))
    print(f"sanity: sampled training medians vs saturation_train_25697.json p50, "
          f"max diff {drift:.1f} DN\n")

    result = {"medians_normalized": {"all": med_all.tolist(),
                                     **{s: v.tolist() for s, v in med_season.items()}},
              "ground_truth": {}, "baselines": {}}

    print("=== ground-truth index distribution per split ===")
    print(f"{'split':6} {'index':5} {'mean':>7} {'std':>7} {'p10':>7} {'p50':>7} {'p90':>7}")
    result["ground_truth"]["train"] = distribution(train, lo, hi)
    for sp in SPLITS:
        result["ground_truth"][sp] = distribution(sample_split(sp, 1, rng), lo, hi)
    for sp in ("train",) + SPLITS:
        for ix in ("ndvi", "ndwi"):
            d = result["ground_truth"][sp][ix]
            print(f"{sp:6} {ix:5} {d['mean']:7.3f} {d['std']:7.3f} {d['p10']:7.3f} "
                  f"{d['p50']:7.3f} {d['p90']:7.3f}")

    for sp in SPLITS:
        const, pp_c = score_baseline(sp, {s: med_all for s in SEASONS}, lo, hi)
        seas, pp_s = score_baseline(sp, med_season, lo, hi)
        result["baselines"][sp] = {"constant": const, "per_season": seas}
        np.savez(os.path.join(DATA_DIR, f"baseline_per_patch_{sp}.npz"),
                 **{f"constant_{k}": v for k, v in pp_c.items()},
                 **{f"per_season_{k}": v for k, v in pp_s.items()})

    out_path = os.path.join(DATA_DIR, f"baselines{TAG}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    keys = ["L1", "L1_land_bands", "bp_corr_10m", "ndvi_mae", "ndvi_bias", "ndwi_mae",
            "ndwi_bias", "ndvi_land_mae", "ndwi_water_mae"] + [f"L1_{c}" for c in COVER_CLASSES]
    for sp in SPLITS:
        fin = finals_means(sp)
        cols = ["constant", "per_season"] + list(fin)
        print(f"\n=== {sp} split: no-skill baselines vs finals (seed means) ===")
        print(f"{'metric':16}" + "".join(f"{c:>12}" for c in cols))
        for k in keys:
            vals = [result["baselines"][sp]["constant"][k],
                    result["baselines"][sp]["per_season"][k]] + [fin[a].get(k) for a in fin]
            print(f"{k:16}" + "".join("         n/a" if v is None else f"{v:12.4f}"
                                      for v in vals))
        if fin:
            print(f"\n  skill vs per-season baseline (1 - model / baseline; 0 = no skill)")
            for k in ("L1", "L1_land_bands", "ndvi_mae", "ndwi_mae"):
                base = result["baselines"][sp]["per_season"][k]
                print(f"    {k:14}" + "".join(
                    f"  {a} {1 - fin[a][k] / base:+.2f}" for a in fin if k in fin[a]))

    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    from report_log import save_output
    save_output(f"baselines{TAG}")
    main()
