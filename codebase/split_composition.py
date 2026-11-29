"""Land-cover composition of train / val / test, to check the splits are comparable.

Two views:
  1. S2-derived proxy from the prepared arrays (always available):
       water      NDWI > 0
       dense veg  NDVI > 0.5
       sparse veg 0.2 < NDVI <= 0.5
       bare/urban NDVI <= 0.2 and NDWI <= 0
  2. SEN12MS MODIS IGBP land cover (500 m, upsampled), if the *_lc folders exist.

    python split_composition.py
"""

import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

DATA_DIR = "dataset_all_seasons_scenesplit"
SPLITS = ("train", "val", "test")
B3, B4, B8 = 2, 3, 7
CLASSES = ("water", "dense_veg", "sparse_veg", "bare_urban")
CHUNK = 256

# SEN12MS simplified IGBP scheme (Schmitt et al. 2019)
IGBP_SIMPLE = {1: "forest", 2: "forest", 3: "forest", 4: "forest", 5: "forest",
               6: "shrubland", 7: "shrubland", 8: "savanna", 9: "savanna",
               10: "grassland", 11: "wetlands", 12: "croplands", 13: "urban",
               14: "crop/natural", 15: "snow/ice", 16: "barren", 17: "water"}


def scene_ids(split):
    with open(os.path.join(DATA_DIR, f"{split}_pairs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, [f"{r['roi_group']}_{r['season']}_{r['roi_id']}" for r in rows]


def proxy(split, clip):
    y = np.load(os.path.join(DATA_DIR, f"y_{split}.npy"), mmap_mode="r")
    to_dn = lambda a, b: clip[b + 1][0] + (a + 1.0) * 0.5 * (clip[b + 1][1] - clip[b + 1][0])
    out = np.empty((len(y), len(CLASSES)), dtype=np.float32)
    for s in range(0, len(y), CHUNK):
        blk = np.asarray(y[s:s + CHUNK], dtype=np.float32)
        g, r, n = to_dn(blk[..., B3], B3), to_dn(blk[..., B4], B4), to_dn(blk[..., B8], B8)
        ndvi = (n - r) / np.maximum(n + r, 1e-6)
        ndwi = (g - n) / np.maximum(g + n, 1e-6)
        water = ndwi > 0
        dense = ~water & (ndvi > 0.5)
        sparse = ~water & (ndvi > 0.2) & (ndvi <= 0.5)
        bare = ~water & (ndvi <= 0.2)
        for k, m in enumerate((water, dense, sparse, bare)):
            out[s:s + len(blk), k] = m.mean((1, 2))
    return out


def igbp(rows):
    try:
        import rasterio
    except ImportError:
        return None
    counts = Counter()
    for r in rows:
        p = r["s2_path"].replace("_s2", "_lc").replace("/s2_", "/lc_")
        if not os.path.isfile(p):
            return None
        with rasterio.open(p) as src:
            v, c = np.unique(src.read(1), return_counts=True)
        for vi, ci in zip(v, c):
            counts[IGBP_SIMPLE.get(int(vi), "other")] += int(ci)
    return counts


def main():
    with open(os.path.join(DATA_DIR, "S2_clip.json")) as f:
        clip = {int(k): tuple(v) for k, v in json.load(f).items()}

    frac, dom = {}, {}
    for sp in SPLITS:
        rows, scenes = scene_ids(sp)
        f = proxy(sp, clip)
        frac[sp] = f.mean(0)
        by_scene = defaultdict(list)
        for i, s in enumerate(scenes):
            by_scene[s].append(f[i])
        dom[sp] = Counter(CLASSES[int(np.argmax(np.mean(v, 0)))] for v in by_scene.values())

    print("=== 1. S2 proxy: mean pixel fraction per split ===")
    print(f"{'split':6}" + "".join(f"{c:>12}" for c in CLASSES))
    for sp in SPLITS:
        print(f"{sp:6}" + "".join(f"{100 * v:11.1f}%" for v in frac[sp]))
    print("\n    scenes by dominant class")
    print(f"{'split':6}" + "".join(f"{c:>12}" for c in CLASSES))
    for sp in SPLITS:
        n = sum(dom[sp].values())
        print(f"{sp:6}" + "".join(f"{dom[sp][c]:7d} ({100 * dom[sp][c] / n:2.0f}%)"
                                  for c in CLASSES))

    print("\n=== 2. SEN12MS MODIS IGBP land cover ===")
    lc = {}
    for sp in SPLITS:
        rows, _ = scene_ids(sp)
        lc[sp] = igbp(rows)
        if lc[sp] is None:
            print("  *_lc tiles or rasterio not available; proxy only")
            return
    names = sorted({k for c in lc.values() for k in c},
                   key=lambda k: -lc["train"].get(k, 0))
    print(f"{'class':14}" + "".join(f"{sp:>9}" for sp in SPLITS))
    for k in names:
        print(f"{k:14}" + "".join(
            f"{100 * lc[sp].get(k, 0) / sum(lc[sp].values()):8.1f}%" for sp in SPLITS))


if __name__ == "__main__":
    from report_log import save_output
    save_output("split_composition")
    main()
