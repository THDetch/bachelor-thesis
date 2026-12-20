"""Fixed pixel sample of every manifest patch: source of fold statistics and pixelwise baselines.

For each of the 32,000 patches in geo_folds/fold_manifest.csv, PX pixel positions are drawn
without replacement by np.random.default_rng([SEED, split code, source row]); the draw depends
only on the patch, not on the order or on any fold. SAR (VV, VH) and all 13 S2 bands at those
pixels are stored in manifest order, still normalised to [-1, 1]:

  geo_folds/pixel_sample_X.npy    (n, PX, 2)  float32   gitignored (*.npy)
  geo_folds/pixel_sample_y.npy    (n, PX, 13) float32
  geo_folds/pixel_sample_pos.npy  (n, PX)     int32     flat position r * W + c
  geo_folds/pixel_sample.json     seed, PX, shapes, manifest checksum, source arrays

One sequential pass over X/y_{train,val,test}.npy (about 109 GB for y). Run on the remote:

    python build_pixel_sample.py
    PX=1000 python build_pixel_sample.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import folds  # noqa: E402

OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "geo_folds"))
PX = int(os.environ.get("PX", 1000))
SEED = 20261220
CHUNK = 64

try:
    from tqdm import tqdm
except ImportError:                                    # pragma: no cover
    def tqdm(x, **_):
        return x


def positions(split_code, row, n_pix, px=None):
    rng = np.random.default_rng([SEED, int(split_code), int(row)])
    return np.sort(rng.choice(n_pix, size=px or PX, replace=False)).astype(np.int32)


def main():
    m = folds.manifest()
    n = len(m["source_row"])
    code = np.array([folds.SOURCE_SPLITS.index(s) for s in m["source_split"]])
    data_dir = folds.DATA_DIR
    X0 = np.load(os.path.join(data_dir, "X_train.npy"), mmap_mode="r")
    Y0 = np.load(os.path.join(data_dir, "y_train.npy"), mmap_mode="r")
    _, h, w, cx = X0.shape
    cy = Y0.shape[-1]
    if PX > h * w:
        raise SystemExit(f"PX={PX} exceeds the {h * w} pixels of a patch")
    os.makedirs(OUT_DIR, exist_ok=True)
    out_x = np.lib.format.open_memmap(os.path.join(OUT_DIR, "pixel_sample_X.npy"), "w+",
                                      np.float32, (n, PX, cx))
    out_y = np.lib.format.open_memmap(os.path.join(OUT_DIR, "pixel_sample_y.npy"), "w+",
                                      np.float32, (n, PX, cy))
    out_p = np.lib.format.open_memmap(os.path.join(OUT_DIR, "pixel_sample_pos.npy"), "w+",
                                      np.int32, (n, PX))
    print(f"{n} patches, {PX} pixels each, patch {h}x{w}, X {cx} / y {cy} channels")
    for c, sp in enumerate(folds.SOURCE_SPLITS):
        idx = np.flatnonzero(code == c)
        if not len(idx):
            continue
        X = np.load(os.path.join(data_dir, f"X_{sp}.npy"), mmap_mode="r")
        Y = np.load(os.path.join(data_dir, f"y_{sp}.npy"), mmap_mode="r")
        if X.shape[1:3] != (h, w) or Y.shape[1:3] != (h, w):
            raise SystemExit(f"{sp}: patch size differs from train")
        idx = idx[np.argsort(m["source_row"][idx], kind="stable")]
        for s in tqdm(range(0, len(idx), CHUNK), desc=sp):
            part = idx[s:s + CHUNK]
            rows = m["source_row"][part]
            lo, hi = int(rows.min()), int(rows.max()) + 1
            if hi - lo == len(rows):                    # consecutive rows: one block read
                bx = np.asarray(X[lo:hi], dtype=np.float32).reshape(hi - lo, h * w, cx)
                by = np.asarray(Y[lo:hi], dtype=np.float32).reshape(hi - lo, h * w, cy)
                get = lambda arr, r: arr[r - lo]          # noqa: E731
            else:
                bx = {int(r): np.asarray(X[r], np.float32).reshape(h * w, cx) for r in rows}
                by = {int(r): np.asarray(Y[r], np.float32).reshape(h * w, cy) for r in rows}
                get = lambda arr, r: arr[int(r)]          # noqa: E731
            for i, r in zip(part, rows):
                p = positions(c, r, h * w)
                out_p[i] = p
                out_x[i] = get(bx, r)[p]
                out_y[i] = get(by, r)[p]
    for a in (out_x, out_y, out_p):
        a.flush()
    meta = {"seed": SEED, "px_per_patch": PX, "patches": n, "patch_hw": [h, w],
            "x_channels": cx, "y_channels": cy, "order": "fold_manifest.csv row order",
            "draw": "np.random.default_rng([seed, split_code, source_row]).choice(h*w, px, "
                    "replace=False), sorted; split_code = index in (train, val, test)",
            "manifest": folds.manifest_path(), "manifest_sha256": folds.manifest_sha256(),
            "data_dir": data_dir}
    with open(os.path.join(OUT_DIR, "pixel_sample.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote pixel_sample_{{X,y,pos}}.npy and pixel_sample.json to {OUT_DIR}")


if __name__ == "__main__":
    from report_log import save_output
    save_output("build_pixel_sample")
    main()
