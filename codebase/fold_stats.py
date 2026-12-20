"""Training-only statistics per outer fold (reframed_paper_plan.md 4 and 7.3).

From the fixed pixel sample (build_pixel_sample.py), using only the patches whose role is
"train" in outer fold k (never inner_val or test):

  percentiles_dn       p1 / p2 / p50 / p98 / p99 per band, in DN   (display and KID windows)
  display_window_dn    shared RGB window: min p2 .. max p98 over B4/B3/B2, rounded to 50 DN
                       (same rule as check_target_saturation.py)
  bands                mean, std, fraction at -1 / +1 per band (normalised units)
  medians_normalized   per-band median, all seasons and per season   (constant baselines)
  medians_dn           the same in DN
  index_medians        median NDVI / NDWI over valid pixels, all and per season
                       (the "median-index" constant baseline)

Keys match saturation_train_25697.json and baselines.json, so evaluation code only switches the
file. Files: geo_folds/fold_stats_f{k}.json, geo_folds/fold_stats_summary.csv, and
geo_folds/fold_stats_sanity.json: the same statistics for the old 25,697-patch training split,
compared with saturation_train_25697.json and baselines.json (both sampled differently, so
small differences are expected).

    python fold_stats.py
"""

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bands  # noqa: E402
import folds  # noqa: E402

OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "geo_folds"))
QS = (1.0, 2.0, 50.0, 98.0, 99.0)
RGB_BANDS = ("B4", "B3", "B2")
DISPLAY_PCT = (2.0, 98.0)
INDEX_DN_FLOOR = 100.0          # same as eval_kid_indices.py / baselines.py
B3, B4, B8 = (bands.ALL.index(b) for b in ("B3", "B4", "B8"))


def load_clip():
    with open(os.path.join(folds.DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): v for k, v in json.load(f).items()}
    lo = np.array([clip[b + 1][0] for b in range(len(bands.ALL))])
    hi = np.array([clip[b + 1][1] for b in range(len(bands.ALL))])
    return lo, hi


def index_values(dn):
    """NDVI, NDWI and validity per pixel (same definition as eval_kid_indices.py)."""
    g, r, n = dn[:, B3], dn[:, B4], dn[:, B8]
    ndvi = (n - r) / np.maximum(n + r, 1e-6)
    ndwi = (g - n) / np.maximum(g + n, 1e-6)
    return ndvi, ndwi, (n + r >= INDEX_DN_FLOOR) & (g + n >= INDEX_DN_FLOOR)


def stats(y, seasons, lo, hi):
    """y: (patches, px, 13) normalised; seasons: per patch."""
    flat = y.reshape(-1, y.shape[-1]).astype(np.float32, copy=False)
    code = np.array([folds.SEASONS.index(s) for s in seasons], dtype=np.int8)
    pix_code = np.repeat(code, y.shape[1])
    dn = (lo + (flat + 1.0) * 0.5 * (hi - lo)).astype(np.float32)
    pct = np.percentile(dn, QS, axis=0)
    names = list(bands.ALL)
    rgb = [names.index(b) for b in RGB_BANDS]
    win = [round(float(min(pct[QS.index(DISPLAY_PCT[0]), c] for c in rgb)) / 50) * 50,
           round(float(max(pct[QS.index(DISPLAY_PCT[1]), c] for c in rgb)) / 50) * 50]
    med = {"all": np.median(flat, 0)}
    for i, s in enumerate(folds.SEASONS):
        if (pix_code == i).any():
            med[s] = np.median(flat[pix_code == i], 0)
    ndvi, ndwi, valid = index_values(dn)
    idx_med = {}
    for name, v in (("ndvi", ndvi), ("ndwi", ndwi)):
        idx_med[name] = {"all": float(np.median(v[valid]))}
        for i, s in enumerate(folds.SEASONS):
            k = valid & (pix_code == i)
            if k.any():
                idx_med[name][s] = float(np.median(v[k]))
    return {
        "patches": int(y.shape[0]), "pixels_per_band": int(flat.shape[0]),
        "patches_per_season": {s: int((np.asarray(seasons) == s).sum()) for s in folds.SEASONS},
        "display_window_dn": win, "display_window_bands": list(RGB_BANDS),
        "display_window_percentiles": list(DISPLAY_PCT),
        "percentiles_dn": {b: {f"p{q:g}": float(pct[i, c]) for i, q in enumerate(QS)}
                           for c, b in enumerate(names)},
        "bands": {b: {"mean": float(flat[:, c].mean(dtype=np.float64)),
                      "std": float(flat[:, c].std(dtype=np.float64)),
                      "frac_at_minus_one": float((flat[:, c] <= -1).mean()),
                      "frac_at_plus_one": float((flat[:, c] >= 1).mean())}
                  for c, b in enumerate(names)},
        "medians_normalized": {k: v.astype(float).tolist() for k, v in med.items()},
        "medians_dn": {k: (lo + (v.astype(float) + 1.0) * 0.5 * (hi - lo)).tolist()
                       for k, v in med.items()},
        "index_medians": idx_med,
        "index_dn_floor": INDEX_DN_FLOOR,
    }


def main():
    meta_path = os.path.join(OUT_DIR, "pixel_sample.json")
    with open(meta_path) as f:
        meta = json.load(f)
    if meta["manifest_sha256"] != folds.manifest_sha256():
        raise SystemExit("pixel sample was built from another manifest; rebuild it")
    Y = np.load(os.path.join(OUT_DIR, "pixel_sample_y.npy"), mmap_mode="r")
    m = folds.manifest()
    if len(Y) != len(m["source_row"]):
        raise SystemExit("pixel sample and manifest differ in length")
    lo, hi = load_clip()
    common = {"source": "pixel_sample_y.npy", "px_per_patch": meta["px_per_patch"],
              "pixel_seed": meta["seed"], "manifest_sha256": folds.manifest_sha256()}
    summary = []
    for k in range(folds.N_FOLDS):
        keep = folds.mask(k, "train")
        st = stats(np.asarray(Y[keep]), m["season"][keep], lo, hi)
        st = {"outer_fold": k, "role": "train", **common, **st}
        with open(os.path.join(OUT_DIR, f"fold_stats_f{k}.json"), "w") as f:
            json.dump(st, f, indent=2)
        print(f"outer {k}: {st['patches']} training patches, display window "
              f"{st['display_window_dn']} DN, NDVI median {st['index_medians']['ndvi']['all']:.3f}"
              f", NDWI median {st['index_medians']['ndwi']['all']:.3f}")
        for c, b in enumerate(bands.ALL):
            p = st["percentiles_dn"][b]
            summary.append([k, b, round(p["p2"], 1), round(p["p50"], 1), round(p["p98"], 1)]
                           + [round(st["medians_dn"][s][c], 1) if s in st["medians_dn"] else ""
                              for s in folds.SEASONS])
    with open(os.path.join(OUT_DIR, "fold_stats_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outer_fold", "band", "p2_dn", "p50_dn", "p98_dn"]
                   + [f"median_{s}_dn" for s in folds.SEASONS])
        w.writerows(summary)

    # Sanity: the old training split, against the files the earlier evaluations used.
    keep = m["source_split"] == "train"
    old = stats(np.asarray(Y[keep]), m["season"][keep], lo, hi)
    sanity = {"patches": old["patches"]}
    sat_path = os.path.join(folds.DATA_DIR, "saturation_train_25697.json")
    if os.path.isfile(sat_path):
        with open(sat_path) as f:
            ref = json.load(f)["percentiles_dn"]
        sanity["percentile_max_abs_diff_dn"] = {
            q: max(abs(old["percentiles_dn"][b][q] - ref[b][q]) for b in bands.ALL)
            for q in ("p2", "p50", "p98")}
    base_path = os.path.join(folds.DATA_DIR, "baselines.json")
    if os.path.isfile(base_path):
        with open(base_path) as f:
            ref = json.load(f)["medians_normalized"]
        sanity["median_max_abs_diff_dn"] = {
            s: float(np.max(np.abs(np.array(old["medians_normalized"][s]) - np.array(ref[s]))
                            * 0.5 * (hi - lo)))
            for s in ref if s in old["medians_normalized"]}
    with open(os.path.join(OUT_DIR, "fold_stats_sanity.json"), "w") as f:
        json.dump(sanity, f, indent=2)
    print(f"\nsanity, old training split vs the files used so far: {json.dumps(sanity)}")
    print(f"wrote fold_stats_f0..f{folds.N_FOLDS - 1}.json, fold_stats_summary.csv, "
          f"fold_stats_sanity.json to {OUT_DIR}")


if __name__ == "__main__":
    from report_log import save_output
    save_output("fold_stats")
    main()
