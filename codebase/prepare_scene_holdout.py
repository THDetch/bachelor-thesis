"""Evaluation sets from the TRAINING scenes, to locate the train/val gap.

The 32,000 prepared pairs are 18% of SEN12MS. The remaining patches of the 192 training
scenes were never seen in training, so they can be scored without retraining:

  holdout_disjoint  unused patches from training scenes that share no pixels with any
                    training patch: new pixels, familiar scene
  holdout_overlap   unused patches from training scenes that partly overlap a training
                    patch: what a random patch-level split puts in its test set
  train_sample      patches the models trained on, scored in eval mode like the others

Same preprocessing as prepare_data_sen_12_ms.py (copied, since that file runs on import).
Writes X_/y_<set>.npy and <set>_pairs.csv into the dataset folder.

    python prepare_scene_holdout.py
"""

import csv
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np
import rasterio
from numpy.lib.format import open_memmap
from tqdm import tqdm

os.environ.setdefault("GDAL_CACHEMAX", "64")

DATA_DIR = "dataset_all_seasons_scenesplit"
SEN12MS_DIR = "/home/dll1801/mdpi_manuscript/datasets/SEN12MS"
SEASONS = ["spring", "summer", "fall", "winter"]
N_PER_SET = 1500        # KID needs at least its subset size of 1000
CROP = 256
S1_CLIP = {"VV": (-25.0, 0.0), "VH": (-32.5, 0.0)}
S2_LO, S2_HI = 0.0, 10000.0
FIELDS = ["split", "roi_group", "season", "roi_id", "patch_id", "s1_path", "s2_path"]


def hash_score(path):
    h = hashlib.md5(os.path.basename(path).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def to_tanh(x, lo, hi):
    x = np.nan_to_num(x, nan=lo, posinf=hi, neginf=lo)
    return 2.0 * (np.clip(x, lo, hi) - lo) / (hi - lo + 1e-9) - 1.0


def load_hwc(path):
    with rasterio.open(path, sharing=False) as src:
        return np.transpose(src.read(), (1, 2, 0)).astype(np.float32)


def scene_of(s1_path):
    b = os.path.basename(s1_path).replace(".tif", "")      # ROIs1970_fall_s1_42_p327
    roi_group, season, _, roi_id, patch = b.split("_")
    return f"{roi_group}_{season}_{roi_id}", roi_group, season, roi_id, patch[1:]


def bounds(path):
    with rasterio.open(path) as src:
        b = src.bounds
    return b.left, b.bottom, b.right, b.top


def max_overlap(box, others):
    if len(others) == 0:
        return 0.0
    w = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    return float((w * h).max() / ((box[2] - box[0]) * (box[3] - box[1])))


def read_csv(split):
    with open(os.path.join(DATA_DIR, f"{split}_pairs.csv"), newline="") as f:
        return list(csv.DictReader(f))


def write_set(name, rows, sources=None):
    n = len(rows)
    X = open_memmap(os.path.join(DATA_DIR, f"X_{name}.npy"), mode="w+",
                    dtype=np.float32, shape=(n, CROP, CROP, 2))
    Y = open_memmap(os.path.join(DATA_DIR, f"y_{name}.npy"), mode="w+",
                    dtype=np.float32, shape=(n, CROP, CROP, 13))
    for i, r in enumerate(tqdm(rows, desc=name)):
        if sources is not None:
            X[i], Y[i] = sources[0][r["_idx"]], sources[1][r["_idx"]]
            continue
        x, y = load_hwc(r["s1_path"]), load_hwc(r["s2_path"])
        if x.shape != (CROP, CROP, 2) or y.shape != (CROP, CROP, 13):
            sys.exit(f"unexpected shape {x.shape} / {y.shape} for {r['s1_path']}")
        X[i, ..., 0] = to_tanh(x[..., 0], *S1_CLIP["VV"])
        X[i, ..., 1] = to_tanh(x[..., 1], *S1_CLIP["VH"])
        Y[i] = to_tanh(y, S2_LO, S2_HI)
    X.flush()
    Y.flush()
    with open(os.path.join(DATA_DIR, f"{name}_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["max_overlap"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "split": name})
    print(f"wrote {name}: {n} patches, {len({scene_of(r['s1_path'])[0] for r in rows})} scenes")


def main():
    with open(os.path.join(DATA_DIR, "split_metadata.json")) as f:
        train_scenes = set(json.load(f)["scenes"]["train"])
    used = {r["s1_path"] for sp in ("train", "val", "test") for r in read_csv(sp)}
    train_rows = read_csv("train")

    # Same discovery and hash order as the original preparation.
    candidates = []
    for season in SEASONS:
        s1_dir = sorted(glob.glob(os.path.join(SEN12MS_DIR, f"ROIs*_{season}_s1")))[0]
        s2_dir = sorted(glob.glob(os.path.join(SEN12MS_DIR, f"ROIs*_{season}_s2")))[0]
        for root, _, files in os.walk(s1_dir):
            for fn in files:
                if not fn.lower().endswith(".tif"):
                    continue
                s1 = os.path.join(root, fn)
                if s1 in used or scene_of(s1)[0] not in train_scenes:
                    continue
                rel = os.path.relpath(s1, s1_dir).split(os.sep)
                rel = [("s2_" + p[3:] if p.startswith("s1_") else p).replace("_s1_", "_s2_")
                       for p in rel]
                s2 = os.path.join(s2_dir, *rel)
                if os.path.exists(s2):
                    candidates.append((hash_score(s1), s1, s2))
    candidates.sort()
    print(f"unused patches from the {len(train_scenes)} training scenes: {len(candidates)}")

    train_boxes = defaultdict(list)
    for r in tqdm(train_rows, desc="training patch bounds"):
        train_boxes[scene_of(r["s1_path"])[0]].append(bounds(r["s1_path"]))
    train_boxes = {k: np.array(v) for k, v in train_boxes.items()}

    groups = {"holdout_disjoint": [], "holdout_overlap": []}
    for _, s1, s2 in tqdm(candidates, desc="classifying"):
        if all(len(g) >= N_PER_SET for g in groups.values()):
            break
        scene, roi_group, season, roi_id, patch = scene_of(s1)
        ov = max_overlap(bounds(s1), train_boxes[scene])
        g = groups["holdout_overlap" if ov > 0 else "holdout_disjoint"]
        if len(g) < N_PER_SET:
            g.append({"roi_group": roi_group, "season": season, "roi_id": roi_id,
                      "patch_id": patch, "s1_path": s1, "s2_path": s2,
                      "max_overlap": round(ov, 4)})

    for name, rows in groups.items():
        if not rows:
            print(f"{name}: no candidates - SEN12MS patches may not overlap at all")
            continue
        ov = np.array([r["max_overlap"] for r in rows])
        print(f"{name}: {len(rows)} patches, overlap with nearest training patch "
              f"mean {ov.mean():.2f}, max {ov.max():.2f}")
        write_set(name, rows)

    # Training patches the models saw, scored in eval mode like the other sets.
    Xt = np.load(os.path.join(DATA_DIR, "X_train.npy"), mmap_mode="r")
    Yt = np.load(os.path.join(DATA_DIR, "y_train.npy"), mmap_mode="r")
    idx = np.linspace(0, len(Xt) - 1, N_PER_SET).astype(int)
    rows = [{**train_rows[i], "_idx": i, "max_overlap": 1.0} for i in idx]
    write_set("train_sample", rows, sources=(Xt, Yt))


if __name__ == "__main__":
    from report_log import save_output
    save_output("prepare_scene_holdout")
    main()
