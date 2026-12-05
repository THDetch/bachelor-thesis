"""Data-integrity check on the raw SEN12MS GeoTIFFs behind the scene split.

Registered with Block A (success_criteria.md, 2026-12-05 fourth amendment). Three checks:
  1. grids: every S1/S2 pair has the same CRS, transform and shape;
  2. footprints: no two scenes in different splits cover the same ground. Scene IDs being
     disjoint does not prove that; seasons were sampled separately, so a spring and a fall
     scene could in principle overlap;
  3. pixels: on every STRIDE-th patch, NaN, nodata and out-of-clip fractions per band.

Needs rasterio and the raw tif paths of the pairs CSVs, so run it where the data lives:

    python check_data_integrity.py
    STRIDE=10 python check_data_integrity.py
"""

import csv
import os
from collections import defaultdict
from itertools import combinations

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from tqdm import tqdm

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLITS = ("train", "val", "test")
STRIDE = int(os.environ.get("STRIDE", 20))
MIN_FRACTION = 0.01          # patch overlap below 1% of a patch is treated as an edge touch
S1_CLIP = {0: ("VV", -25.0, 0.0), 1: ("VH", -32.5, 0.0)}
S2_HI = 10000.0
S2_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")


def read_rows():
    rows = []
    for sp in SPLITS:
        with open(os.path.join(DATA_DIR, f"{sp}_pairs.csv"), newline="") as f:
            for r in csv.DictReader(f):
                r["scene"] = f"{r['roi_group']}_{r['season']}_{r['roi_id']}"
                r["split"] = sp
                rows.append(r)
    return rows


def header(path):
    with rasterio.open(path) as src:
        return {"crs": src.crs, "transform": tuple(src.transform)[:6], "shape": src.shape,
                "count": src.count, "nodata": src.nodata, "bounds": tuple(src.bounds),
                "dtype": src.dtypes[0]}


def grids(rows):
    print("=== 1. S1/S2 grids ===")
    bad = defaultdict(list)
    counts = defaultdict(int)
    nodata = defaultdict(set)
    for r in tqdm(rows, desc="headers"):
        h1, h2 = header(r["s1_path"]), header(r["s2_path"])
        r["h1"] = h1
        counts[(h1["count"], h2["count"])] += 1
        nodata["s1"].add(h1["nodata"])
        nodata["s2"].add(h2["nodata"])
        if h1["crs"] != h2["crs"]:
            bad["crs"].append(r["s1_path"])
        if not np.allclose(h1["transform"], h2["transform"], atol=1e-6):
            bad["transform"].append(r["s1_path"])
        if h1["shape"] != h2["shape"]:
            bad["shape"].append(r["s1_path"])
    print(f"  {len(rows)} pairs; band counts (S1, S2): {dict(counts)}")
    print(f"  nodata values: S1 {sorted(map(str, nodata['s1']))}, S2 {sorted(map(str, nodata['s2']))}")
    for k in ("crs", "transform", "shape"):
        print(f"  {k} mismatches: {len(bad[k])}" + (f", e.g. {bad[k][0]}" if bad[k] else ""))
    return not any(bad.values())


def footprints(rows):
    print("\n=== 2. footprints: do scenes of different splits cover the same ground? ===")
    by_scene = defaultdict(list)
    for r in rows:
        h = r["h1"]
        ll = transform_bounds(h["crs"], "EPSG:4326", *h["bounds"], densify_pts=21)
        by_scene[r["scene"]].append((h, ll))
    split_of = {r["scene"]: r["split"] for r in rows}
    box = {}
    for sc, items in by_scene.items():
        a = np.array([ll for _, ll in items])
        box[sc] = (a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max())
    print(f"  {len(box)} scenes; scene boxes in lon/lat")

    def inter(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    candidates = [(a, b) for a, b in combinations(sorted(box), 2) if inter(box[a], box[b])]
    print(f"  scene pairs whose lon/lat boxes intersect: {len(candidates)}")
    found = []
    for a, b in candidates:
        crs_a = by_scene[a][0][0]["crs"]
        ba = np.array([h["bounds"] for h, _ in by_scene[a]])
        bb = np.array([transform_bounds(h["crs"], crs_a, *h["bounds"], densify_pts=21)
                       for h, _ in by_scene[b]])
        w = np.clip(np.minimum(ba[:, None, 2], bb[None, :, 2]) -
                    np.maximum(ba[:, None, 0], bb[None, :, 0]), 0, None)
        hgt = np.clip(np.minimum(ba[:, None, 3], bb[None, :, 3]) -
                      np.maximum(ba[:, None, 1], bb[None, :, 1]), 0, None)
        area = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
        frac = w * hgt / area[:, None]
        n = int((frac > MIN_FRACTION).sum())
        if n:
            found.append((a, b, split_of[a], split_of[b], n, float(frac.max())))
    rel = defaultdict(list)
    for a, b, sa, sb, n, mx in found:
        rel["-".join(sorted((sa, sb)))].append((a, b, n, mx))
    print(f"  scene pairs sharing ground (patch overlap > {100 * MIN_FRACTION:.0f}%): {len(found)}")
    for k in ("train-val", "test-train", "test-val", "train-train", "val-val", "test-test"):
        v = rel.get(k, [])
        print(f"    {k:12} {len(v):4d} scene pairs, {sum(x[2] for x in v):6d} patch pairs"
              + (f", max overlap {max(x[3] for x in v):.2f}" if v else ""))
    cross = [x for k in ("train-val", "test-train", "test-val") for x in rel.get(k, [])]
    for a, b, n, mx in cross[:30]:
        print(f"      {a} ({split_of[a]}) ~ {b} ({split_of[b]}): {n} patch pairs, max {mx:.2f}")
    print("  -> " + ("no ground shared across splits" if not cross else
                     f"{len(cross)} cross-split scene pairs share ground: the split is not "
                     f"geographically disjoint"))
    return not cross


def pixels(rows):
    print(f"\n=== 3. pixel sample: every {STRIDE}th patch ===")
    acc = {sp: defaultdict(float) for sp in SPLITS}
    for r in tqdm(rows[::STRIDE], desc="pixels"):
        a = acc[r["split"]]
        with rasterio.open(r["s1_path"]) as src:
            x = src.read().astype(np.float64)
        with rasterio.open(r["s2_path"]) as src:
            y = src.read().astype(np.float64)
            nd = src.nodata
        a["n_px"] += x[0].size
        a["patches"] += 1
        for b, (name, lo, hi) in S1_CLIP.items():
            v = x[b]
            a[f"{name} nan"] += float(np.isnan(v).sum() + np.isinf(v).sum())
            a[f"{name} < {lo:g}"] += float((v < lo).sum())
            a[f"{name} > {hi:g}"] += float((v > hi).sum())
        for b, name in enumerate(S2_NAMES):
            v = y[b]
            a[f"{name} zero"] += float((v == 0).sum())
            a[f"{name} > {S2_HI:g}"] += float((v > S2_HI).sum())
            a[f"{name} nan"] += float(np.isnan(v).sum())
            if nd is not None and not np.isnan(nd):
                a[f"{name} nodata"] += float((v == nd).sum())
    keys = sorted({k for a in acc.values() for k in a if k not in ("n_px", "patches")})
    print(f"  {'percent of pixels':22}" + "".join(f"{sp:>10}" for sp in SPLITS))
    print(f"  {'patches sampled':22}" + "".join(f"{int(acc[sp]['patches']):10d}" for sp in SPLITS))
    for k in keys:
        vals = [100 * acc[sp][k] / max(acc[sp]["n_px"], 1) for sp in SPLITS]
        if max(vals) > 0:
            print(f"  {k:22}" + "".join(f"{v:10.3f}" for v in vals))
    print("  (rows that are 0 in every split are not printed)")


def main():
    rows = read_rows()
    missing = [r["s1_path"] for r in rows if not os.path.isfile(r["s1_path"])]
    if missing:
        raise SystemExit(f"{len(missing)} raw S1 files not found, e.g. {missing[0]}")
    ok_grid = grids(rows)
    ok_fp = footprints(rows)
    pixels(rows)
    print(f"\nsummary: grids {'OK' if ok_grid else 'MISMATCH'}, "
          f"footprints {'disjoint' if ok_fp else 'SHARED ACROSS SPLITS'}")


if __name__ == "__main__":
    from report_log import save_output
    save_output("check_data_integrity")
    main()
